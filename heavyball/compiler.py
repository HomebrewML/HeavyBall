"""The HeavyBall 4 full-phase compiler boundary.

Version-sensitive Inductor access stays here. Numerical rewrites must be
qualified before adding them; the legacy unrestricted affine pass is not used.
"""

import functools
import types

import torch
from torch._higher_order_ops.wrap import wrap as functional_call
from torch._inductor.custom_graph_pass import CustomGraphPass, get_custom_graph_passes, get_hash_for_files
from torch._inductor.inductor_prims import fma as fma

MODE = "max-autotune-no-cudagraphs"


class _IntegerConstructors(CustomGraphPass):
    def __call__(self, graph):
        # Read-free Philox initialization otherwise expands recursively in lowering.
        for node in graph.nodes:
            value = node.meta.get("val")
            if (isinstance(value, torch.Tensor) and value.dtype == torch.int64
                    and node.target in (torch.ops.aten.full.default, torch.ops.prims.iota.default)):
                node.meta["inductor_realize_to_strides"] = True

    def uuid(self):
        return get_hash_for_files((__file__,))


def _storage_specialization(graph_module, example_inputs):
    from torch._subclasses.fake_tensor import extract_tensor_metadata
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass

    storages, objects = {}, {}

    def layout(value):
        if not isinstance(value, torch.Tensor):
            return None
        identity = objects.setdefault(id(value), len(objects))
        if is_traceable_wrapper_subclass(value):
            return (identity, tuple(layout(getattr(value, name)) for name in value.__tensor_flatten__()[0]))
        if not torch._C._has_storage(value):
            return identity, None
        storage = value.untyped_storage()
        base = value._base
        return (identity, storages.setdefault(storage._cdata, len(storages)),
                value.storage_offset(), storage.nbytes(), None if base is None else (
                    objects.setdefault(id(base), len(objects)), extract_tensor_metadata(base)))

    return tuple(layout(value) for value in (
        *(value for _, value in graph_module.named_parameters(remove_duplicate=False)),
        *(value for _, value in graph_module.named_buffers(remove_duplicate=False)), *example_inputs))


def _mutated_sources(graph, examples, *, require_pure=False):
    import contextlib

    from torch._dynamo import compiled_autograd
    from torch._dynamo.source import AttrSource
    from torch._functorch._aot_autograd.functional_utils import has_data_mutation, has_metadata_mutation
    from torch._functorch.aot_autograd import create_aot_state, prepare_aot_module_simplified
    from torch._guards import TracingContext
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass

    def mutations(source, original, value):
        if is_traceable_wrapper_subclass(original):
            for name in original.__tensor_flatten__()[0]:
                yield from mutations(None if require_pure else AttrSource(source, name),
                                     getattr(original, name), getattr(value, name))
        elif require_pure and (has_data_mutation(value) or
                               has_metadata_mutation(value, original, check_only_storage_mutation=False)):
            raise ValueError("transforms must not mutate inputs, captured tensors, context, or history")
        elif has_data_mutation(value) and not has_metadata_mutation(value, original, check_only_storage_mutation=True):
            yield source

    with TracingContext.patch(params_flat=None, params_flat_unwrap_subclasses=None, params_unwrapped_to_flat_index=None):
        (function, _, _, _, arguments, descriptions, config, mode, shape_env,
         _, _, _) = prepare_aot_module_simplified(graph, examples, None, None, True, False, False)
        functional_args = ()

        @functools.wraps(function)
        def collect(*values):
            nonlocal functional_args
            functional_args = values
            return function(*values)

        with contextlib.ExitStack() as stack:
            stack.enter_context(compiled_autograd._disable())
            create_aot_state(stack, collect, arguments, descriptions, config, mode, shape_env)
            sources = (None,) * len(arguments) if require_pure else config.aot_autograd_arg_pos_to_source
            return frozenset(source for root, original, value in zip(sources,
                                                                    arguments, functional_args, strict=True)
                             for source in mutations(root, original, value))


def _storage_layout(values, written, absolute):
    """Only mutable alias groups and storage-relative reads constrain layout."""
    groups = {}
    for index, value in enumerate(values):
        storage = value.untyped_storage()
        group = groups.setdefault(storage._cdata, [storage, [], False])
        group[1].append(index)
        group[2] |= written[index]
    intervals = sorted((storage.data_ptr(), storage.data_ptr() + storage.nbytes(), mutated)
                       for storage, _, mutated in groups.values() if storage.nbytes())
    end = write_end = 0
    overlap = False
    for start, stop, mutated in intervals:
        overlap |= start < write_end or (mutated and start < end)
        end = max(end, stop)
        if mutated:
            write_end = max(write_end, stop)
    layouts = []
    for storage, indices, mutated in groups.values():
        if not (mutated or absolute):
            continue
        for index in indices:
            value, base = values[index], values[index]._base
            if not absolute and len(indices) == 1:
                layouts.append((index, value.storage_offset()))
            else:
                layouts.append((index, value.storage_offset(), storage.nbytes(), None if base is None else
                                (tuple(base.shape), tuple(base.stride()), base.storage_offset(), base.dtype)))
    return overlap, tuple(sorted(layouts))


def _storage_partition_guard(builder, guard, *, sources, written, absolute):
    from torch._dynamo.guards import _get_closure_vars
    from torch._dynamo.source import AttrSource
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass

    def leaves(source):
        value = builder.get(source)
        if is_traceable_wrapper_subclass(value):
            for name in value.__tensor_flatten__()[0]:
                yield from leaves(AttrSource(source, name))
        elif isinstance(value, torch.Tensor) and torch._C._has_storage(value):
            yield source, torch._C._storage_id(value), source in written

    values = tuple(item for source in sources for item in leaves(source))
    groups = {storage: source for source, storage, mutated in values if mutated}
    pairs = [(groups[storage], source) for source, storage, _ in values
             if storage in groups and source != groups[storage]]
    readonly = '(' + ''.join(f'{source.name}, ' for source, storage, _ in values if storage not in groups) + ')'
    representatives = '(' + ''.join(f'{source.name}, ' for source in groups.values()) + ')'
    code = [f'not ___hb_has_alias({readonly}, {{}}, {representatives})']
    code.extend(f'___hb_storage_id({a.name}) == ___hb_storage_id({b.name})' for a, b in pairs)
    arguments = '(' + ''.join(f'{source.name}, ' for source, _, _ in values) + ')'
    mutations = tuple(mutated for _, _, mutated in values)
    expected = _storage_layout(tuple(builder.get(source) for source, _, _ in values), mutations, absolute)
    if expected[0]:
        raise ValueError("mutable tensors overlap through distinct storage objects")
    code.append(f'___hb_storage_layout({arguments}, {mutations!r}, {absolute!r}) == ___hb_expected_layout')
    guard.set_export_info('STORAGE_PARTITION', None, code, None)
    builder.add_python_lambda_leaf_guard_to_root(code, ['tensor storage aliasing changed'], {
        **_get_closure_vars(), '___hb_has_alias': torch._C._any_output_is_alias_to_input_or_output,
        '___hb_storage_id': torch._C._storage_id, '___hb_storage_layout': _storage_layout,
        '___hb_expected_layout': expected})


def _guard_storage_partition(gm, examples):
    from torch._dynamo.guards import install_guard

    sources = tuple(node.meta['grapharg'].source for node in gm.graph.nodes
                    if node.op == 'placeholder' and node.meta.get('grapharg') is not None
                    and node.meta['grapharg'].is_tensor)
    attributes = getattr(gm, '_param_name_to_source', None) or {}
    sources += tuple(attributes[name] for name, _ in (*gm.named_parameters(remove_duplicate=False),
                                                    *gm.named_buffers(remove_duplicate=False)) if name in attributes)
    sources = tuple(dict.fromkeys(sources))
    if sources:
        written = _mutated_sources(gm, examples)
        absolute = any('as_strided' in str(node.target) for module in gm.modules()
                       if isinstance(module, torch.fx.GraphModule) for node in module.graph.nodes)
        install_guard(sources[0].make_guard(functools.partial(_storage_partition_guard,
                                                            sources=sources, written=written, absolute=absolute)))


def heavyball_backend(graph_module, example_inputs, *, mode=None, options=None):
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass

    def negative_input(value):
        if not isinstance(value, torch.Tensor):
            return False
        if is_traceable_wrapper_subclass(value):
            return any(negative_input(getattr(value, name)) for name in value.__tensor_flatten__()[0])
        return value.is_neg()

    # Inductor's input loaders on this build omit the lazy-negative storage bit.
    # Read-only public bindings resolve it eagerly; mutable aliases cannot be copied.
    if torch.version.git_version == "cf30153c4c131c8164ee7798e5022d810682e2cb" and any(
            negative_input(value) for value in (
                *example_inputs, *graph_module.parameters(), *graph_module.buffers())):
        raise ValueError("resolve lazy-negative read-only inputs before the numerical phase; lazy-negative mutable storage is unsupported")
    for module in graph_module.modules():
        if isinstance(module, torch.fx.GraphModule):
            for node in module.graph.nodes:
                if node.op == "call_function" and node.target is functional_call:
                    body = getattr(module, node.args[0].target)
                    inputs = [n.meta["example_value"] for n in body.graph.nodes if n.op == "placeholder"]
                    _mutated_sources(body, inputs, require_pure=True)
    _guard_storage_partition(graph_module, example_inputs)
    if any(str(node.target) == "heavyball.hvp_request.default" for node in graph_module.graph.nodes):
        from .derivatives import compile_derivative

        return compile_derivative(graph_module, example_inputs, mode=mode, options=options)
    from torch import _inductor
    from torch._inductor.codecache import FxGraphCachePickler
    from torch._inductor.compile_fx import compile_fx, compile_fx_inner
    from torch.compiler import config

    settings = dict(_inductor.list_mode_options(mode or MODE))
    if options:
        settings.update(options)
    # Observation kernel inputs and persistent encodings are precision boundaries,
    # so their downcast/upcast pairs must survive fusion in this optimizer graph.
    settings["emulate_precision_casts"] = True
    # libdevice otherwise flushes FP32 subnormals even for native ldexp/frexp.
    settings["eager_numerics.disable_ftz"] = True
    decompositions = None
    if torch.version.git_version == "cf30153c4c131c8164ee7798e5022d810682e2cb":
        previous = settings.get("post_grad_custom_post_pass", _inductor.config.post_grad_custom_post_pass)
        settings["post_grad_custom_post_pass"] = get_custom_graph_passes(previous) + (_IntegerConstructors(),)
        # This build's template cache omits input aliasing and can reuse a Gram
        # kernel for a distinct-input matmul. Keep fusion and autotuning enabled.
        settings["enable_caching_generated_triton_templates"] = False
        # Joint no-op removal drops contiguous clones before addmm fusion changes
        # branch strides. Retain those layout boundaries for conditional graphs.
        if any(str(node.target) == "cond" for module in graph_module.modules()
               if isinstance(module, torch.fx.GraphModule) for node in module.graph.nodes):
            settings["disabled_passes"] = settings.get("disabled_passes", _inductor.config.disabled_passes) + ",remove_noop_ops"
            # ConcatKernel retargets shared producers into padded output strides,
            # invalidating the layout already captured by conditional consumers.
            if any(node.target in (torch.cat, torch.ops.aten.cat.default) for module in graph_module.modules()
                   if isinstance(module, torch.fx.GraphModule) for node in module.graph.nodes):
                settings["force_pointwise_cat"] = True
            # Scheduler DCE ignores a conditional's collective effects when its
            # local result is empty. Every participating rank must retain it.
            if any("c10d" in str(node.target) for module in graph_module.modules()
                   if isinstance(module, torch.fx.GraphModule) for node in module.graph.nodes):
                settings["use_dce"] = False
                # Native ordering misses collectives nested in conditionals.
                # Reordering them across direct collectives can diverge by rank.
                settings["reorder_for_locality"] = False
                settings["reorder_for_peak_memory"] = False
                settings["reorder_for_compute_comm_overlap"] = False
                # The fused assertion returns no value; with DCE disabled its
                # dummy store fails. Keep the native ATen assertion in the graph.
                for module in graph_module.modules():
                    if isinstance(module, torch.fx.GraphModule):
                        for node in module.graph.nodes:
                            if node.target in (torch._assert_async, torch.ops.aten._assert_async.msg):
                                node.meta.setdefault("custom", {})["fallback_to_eager"] = True
                # Cat decomposition discards empty operands before AOT DCE,
                # erasing their conditional collective producers on empty ranks.
                from torch._inductor.decomposition import select_decomp_table

                with _inductor.config.patch(settings):
                    decompositions = {op: fn for op, fn in select_decomp_table().items()
                                      if op is not torch.ops.aten.cat.default}
        # This build emits incompatible SIMD widths for FP64 frexp exponents.
        # Keep the same captured arithmetic with scalar CPU code generation.
        frexp_inputs = [node.args[0].meta.get("example_value", node.args[0].meta.get("val"))
                        for module in graph_module.modules() if isinstance(module, torch.fx.GraphModule)
                        for node in module.graph.nodes if "frexp" in str(node.target)
                        and isinstance(node.args[0], torch.fx.Node)]
        if any(isinstance(value, torch.Tensor) and value.device.type == "cpu"
               and value.dtype == torch.float64 for value in frexp_inputs):
            settings["cpp.simdlen"] = 1
    if settings.get("triton.cudagraphs", False):
        raise ValueError("HeavyBall numerical phases do not enable CUDA graph capture")
    # Both AOT and FX caches omit storage metadata their lowered code can depend on.
    key = FxGraphCachePickler(graph_module).get_hash((
        config.cache_key_tag, _storage_specialization(graph_module, example_inputs)))
    tagged = config.patch(cache_key_tag="heavyball:" + key)
    with tagged:
        # Backward compilation can occur after this context has exited.
        return compile_fx(graph_module, example_inputs, config_patches=settings,
                          decompositions=decompositions, inner_compile=tagged(compile_fx_inner))


def isolate(function):
    # Dynamo's cache belongs to a code object. Independent bound plans must not
    # consume one shared method's specialization limit or pin unrelated optimizers.
    bound = isinstance(function, types.MethodType)
    original = function.__func__ if bound else function
    if isinstance(original, types.FunctionType):
        private = types.FunctionType(original.__code__.replace(), original.__globals__, original.__name__,
                                     original.__defaults__, original.__closure__)
        private.__kwdefaults__ = original.__kwdefaults__
        function = types.MethodType(private, function.__self__) if bound else private
    return function


def compile_phase(function, *, options=None):
    function = isolate(function)
    backend = heavyball_backend if options is None else functools.partial(heavyball_backend, options=options)
    return torch.compile(function, backend=backend, fullgraph=True, dynamic=False, mode=MODE)


def store(destination, value):
    # PyTorch 2.13 CPU Inductor can eliminate a direct floating scalar copy_.
    # This aliasing view retains the logical scalar and its terminal mutation.
    target = destination.view(1) if destination.ndim == 0 else destination
    target.copy_(value)
