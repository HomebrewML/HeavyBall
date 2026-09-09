"""Compiled placement adapters over model-owned DTensor shards."""

import copy
import math
from dataclasses import dataclass, replace
from functools import reduce as reduce_types
from itertools import product

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as collectives
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate
from torch.distributed.tensor import Shard as TensorShard
from torch.utils._pytree import tree_flatten, tree_leaves, tree_map, tree_unflatten

from . import compiler


@dataclass(frozen=True)
class Shard:
    """Place coupled histories/work on owners in an explicit participating mesh.

    The initial adapter accepts a one-dimensional CUDA mesh covering each logical
    parameter. A model shard submesh or an explicitly flattened HSDP mesh can be
    used; ownership is nonredundant within that chosen group, not the world.
    """

    mesh: DeviceMesh

    def __post_init__(self):
        if not isinstance(self.mesh, DeviceMesh) or self.mesh.device_type != "cuda":
            raise ValueError("owner execution requires a CUDA DeviceMesh")
        if self.mesh.ndim != 1:
            raise NotImplementedError("owner execution currently requires an explicit one-dimensional mesh")
        if self.mesh.get_coordinate() is None:
            raise ValueError("the current rank must participate in the owner mesh")


def placement_mesh(parameters):
    distributed = [isinstance(p, DTensor) for p in parameters]
    if not any(distributed):
        return None
    if not all(distributed):
        raise ValueError("one optimizer cannot mix local tensors and DTensors")
    mesh = parameters[0].device_mesh
    if mesh.device_type != "cuda" or mesh.get_coordinate() is None:
        raise ValueError("distributed optimizer parameters require a participating CUDA mesh")
    for parameter in parameters:
        if parameter.device_mesh != mesh:
            raise ValueError("distributed optimizer parameters must share one model mesh")
        if not all(isinstance(placement, (Replicate, TensorShard)) for placement in parameter.placements):
            raise ValueError("complete gradients and parameters require Replicate or Shard placements, not Partial")
    return mesh


def reduce(value, operation, mesh):
    for dimension in range(mesh.ndim):
        value = collectives.all_reduce(value, operation, (mesh, dimension))
    return value


def agree(value, mesh):
    return reduce(value.to(torch.int32), "min", mesh).to(torch.bool)


def bind_reduction(parameters, shard_local):
    # Captured DTensor mesh objects cannot be operands of mapped torch.cond branches.
    groups = {name: tuple(str(parameter.device_mesh.get_group(dimension).group_name)
                          for dimension, placement in enumerate(parameter.placements) if isinstance(placement, TensorShard))
              for name, parameter in parameters.items()} if shard_local else {}

    def combine(values, operation):
        if operation not in ("sum", "max"):
            raise ValueError("logical scalar reductions support sum or max")
        if not isinstance(values, dict):
            if len(parameters) != 1:
                raise ValueError("collection reductions require named scalar contributions")
            values = {next(iter(parameters)): values}
        if not values or any(name not in parameters or value.ndim != 0 for name, value in values.items()):
            raise ValueError("logical reductions require scalar contributions from declared members")
        results = []
        for name, value in values.items():
            for group in groups.get(name, ()):
                value = collectives.all_reduce(value, operation, group)
            results.append(value)
        packed = torch.stack(results)
        return packed.sum() if operation == "sum" else packed.amax()

    return combine


def checkpoint_layout(value):
    layout = (tuple(value.shape), tuple(value.stride()), str(value.dtype))
    if isinstance(value, DTensor):
        return ("DTensor", layout, tuple(value.device_mesh.shape),
                tuple(value.device_mesh.mesh.flatten().tolist()), tuple(map(str, value.placements)))
    return ("Tensor", layout)


def checkpoint_consensus(error, transfers, mesh, device):
    """Agree on restore metadata, not on transfer success or tensor contents."""
    message = None if error is None else f"checkpoint metadata rejected: {error}"
    with torch.cuda.device(device):
        for dimension, size in enumerate(mesh.shape):
            gathered = [None] * size
            dist.all_gather_object(gathered, (message, transfers), group=mesh.get_group(dimension))
            errors = [failure for failure, _ in gathered if failure is not None]
            if errors:
                message = errors[0]
            elif any(layout != transfers for _, layout in gathered):
                message = "checkpoint transfer layouts disagree across model-mesh ranks"
    if message is not None:
        raise ValueError(message)


def _tile(parameter, coordinate):
    shape, offset = list(parameter.shape), [0] * parameter.ndim
    for placement, count, index in zip(parameter.placements, parameter.device_mesh.shape, coordinate):
        if isinstance(placement, TensorShard):
            axis = placement.dim % parameter.ndim
            chunk = (shape[axis] + count - 1) // count
            start = min(shape[axis], index * chunk)
            offset[axis] += start
            shape[axis] = min(chunk, shape[axis] - start)
    return tuple(offset), tuple(shape)


def bind_movement(parameter):
    """Bind native gather/slice actions without mesh objects in conditional operands."""
    mesh = parameter.device_mesh
    shape, stages = list(parameter.shape), []
    for dimension, placement in enumerate(parameter.placements):
        if isinstance(placement, TensorShard):
            axis = placement.dim % parameter.ndim
            size = shape[axis]
            width = (size + mesh.size(dimension) - 1) // mesh.size(dimension)
            stages.append((axis, size, width, str(mesh.get_group(dimension).group_name)))
            start = min(size, mesh.get_coordinate()[dimension] * width)
            shape[axis] = min(width, size - start)
    offset, shape = _tile(parameter, mesh.get_coordinate())
    full_shape = tuple(parameter.shape)

    def whole(value):
        for axis, size, width, group in reversed(stages):
            padding = list(value.shape)
            padding[axis] = width - value.shape[axis]
            value = torch.cat((value, value.new_zeros(padding)), dim=axis)
            value = collectives.all_gather_tensor(value.contiguous(), axis, group).narrow(axis, 0, size)
        return value

    def local(value):
        if tuple(value.shape) != full_shape:
            raise ValueError("a coupled operation changed the declared parameter shape")
        for axis, (start, size) in enumerate(zip(offset, shape)):
            value = value.narrow(axis, start, size)
        return value.clone(memory_format=torch.contiguous_format)

    return whole, local


def owner_layout(parameter, mesh):
    ranks = tuple(dist.get_process_group_ranks(mesh.get_group()))
    model = parameter.device_mesh
    coordinates = dict(zip(model.mesh.flatten().tolist(), product(*(range(n) for n in model.shape))))
    if not all(rank in coordinates for rank in ranks):
        raise ValueError("the owner mesh must be contained in the model mesh")
    tiles = tuple(_tile(parameter, coordinates[rank]) for rank in ranks)
    if tuple(parameter.to_local().shape) != tiles[mesh.get_local_rank()][1]:
        raise ValueError("model shard shape does not match the declared DTensor placements")
    seen, sources = set(), []
    for tile in tiles:
        sources.append(tile not in seen)
        seen.add(tile)
    sizes = tuple(math.prod(shape) for _, shape in tiles)
    if sum(size for size, source in zip(sizes, sources) if source) != parameter.numel():
        raise ValueError("the owner mesh does not cover the full logical parameter")
    return tuple(parameter.shape), tiles, tuple(sources), sizes


def bind_owner_movement(parameter, mesh, owner):
    shape, tiles, sources, sizes = owner_layout(parameter, mesh)
    rank, group = mesh.get_local_rank(), str(mesh.get_group().group_name)
    local_shape = tiles[rank][1]
    receive = tuple(size if source else 0 for size, source in zip(sizes, sources))

    def whole(value):
        if tuple(value.shape) != local_shape:
            raise ValueError("an owner input changed its model-local shape")
        packed = value.reshape(-1) if sources[rank] else value.new_empty(0)
        gathered = collectives.all_to_all_single(packed,
            list(receive) if rank == owner else [0] * len(sizes),
            [packed.numel() if target == owner else 0 for target in range(len(sizes))], group)
        if rank != owner:
            return gathered
        result = value.new_empty(shape)
        for piece, (offset, extent), source in zip(torch.split(gathered, receive), tiles, sources):
            if source:
                selection = tuple(slice(start, start + length) for start, length in zip(offset, extent))
                result[selection] = piece.reshape(extent)
        return result

    def local(value):
        if rank == owner:
            if tuple(value.shape) != shape:
                raise ValueError("an owner proposal changed the declared parameter shape")
            outgoing = torch.cat([value[tuple(slice(start, start + length)
                                              for start, length in zip(offset, extent))].reshape(-1)
                                  for offset, extent in tiles])
        else:
            outgoing = value.new_empty(0)
        result = collectives.all_to_all_single(outgoing,
            [math.prod(local_shape) if source == owner else 0 for source in range(len(sizes))],
            list(sizes) if rank == owner else [0] * len(sizes), group)
        return result.reshape(local_shape).clone(memory_format=torch.contiguous_format)

    return whole, local


@dataclass(frozen=True)
class Coupled:
    inner: object
    whole: object
    local: object
    reduction: object
    history: object = None
    owner: object = None
    owner_group: object = None
    output_dtypes: object = None
    transition_uses_context: bool = True

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def schema(self, path="recipe"):
        return {} if self.owner is False else self.inner.schema(path)

    def apply(self, direction, state, configs, context, path="recipe"):
        return self.run(direction, state, configs, context, path, None)

    def transition(self, parameter, state, configs, context, training, path="recipe"):
        return self.run(parameter, state, configs, context, path, training)

    def run(self, value, state, configs, context, path, training):
        from .transforms import _Result, apply_recipe, transition_recipe

        inputs = (self.inputs(context) if training is None or self.transition_uses_context else
                  {**context, "reduce": self.reduction, "deferred_history": ()})
        inputs["history_prepare"] = self.whole if self.owner is None else None
        whole = self.whole(value)
        if self.owner is not None and training is None and any(callable(spec.initial) for spec in self.history.values()):
            # ponytail: gather initializer inputs on warm calls too; gate collectively if measured traffic warrants it.
            inputs["initialization_parameter"] = self.whole(context["initialization_parameter"])
        if self.owner is not False:
            prepared = self.prepare(state, inputs, training is None)
            result = (apply_recipe(self.inner, whole, prepared, configs, inputs, path) if training is None else
                      transition_recipe(self.inner, whole, prepared, configs, inputs, training, path))
        if self.owner is None:
            return result._replace(value=self.local(result.value))
        prototype = tree_leaves(value)[0]
        names = tuple(value) if isinstance(value, dict) else ()
        if self.owner:
            expected = (tree_map(lambda p: p.dtype, value) if training is not None else self.output_dtypes)
            if tree_flatten(result.value)[1] != tree_flatten(expected)[1] or any(
                    actual.dtype != dtype for actual, dtype in zip(tree_leaves(result.value), tree_leaves(expected))):
                raise ValueError("an owner proposal changed its bound result precision or structure")
            flags = (result.ready, result.valid, result.is_iterate,
                     *(result.member_ready[name] if result.member_ready is not None else True for name in names))
            if any(not isinstance(flag, bool) and
                   (not isinstance(flag, torch.Tensor) or flag.shape != () or flag.dtype != torch.bool) for flag in flags):
                raise ValueError("owner proposals require scalar boolean readiness, validity and iterate flags")
            if training is not None and result.is_iterate is not True:
                raise ValueError("persistent-mode transitions must propose explicit iterates")
            packet = torch.stack([torch.as_tensor(flag, device=prototype.device, dtype=torch.int32) for flag in flags])
            output = result.value
        else:
            packet = prototype.new_zeros(3 + len(names), dtype=torch.int32)
            output = (tree_map(lambda p: p.new_empty(0), value) if training is not None else
                      tree_map(lambda dtype: prototype.new_empty(0, dtype=dtype), self.output_dtypes))
            result = _Result(output, state, False, state, training is not None)
        packet = tuple(flag.clone() for flag in collectives.all_reduce(packet, "sum", self.owner_group).to(torch.bool))
        return result._replace(value=self.local(output), ready=packet[0], valid=packet[1],
                               is_iterate=packet[2] if training is None else True,
                               member_ready=dict(zip(names, packet[3:])) if names else None)

    def prepare(self, state, context, initialize):
        from .state import prepare_history

        if self.history is None:
            return state
        schema = {key: spec for key, spec in self.history.items() if key in state}
        history = prepare_history(schema, context["initialization_parameter"], state,
                                  {key: state[key].dtype for key in schema}, context["history_initialized"],
                                  torch.stack(tree_leaves(context["active"])).any(), encoded=False,
                                  initialize=initialize, prepare=self.whole if self.owner is None else None)
        return {**state, **history}

    def inputs(self, context):
        from .transforms import Transform

        needed = self.inner.context if isinstance(self.inner, Transform) else ("parameter", "gradient")
        return {**context, **{key: self.whole(context[key]) for key in ("parameter", "gradient") if key in needed},
                "reduce": self.reduction, "deferred_history": ()}


def infer_boundaries(recipe, parameters, configurations, terminals, *, output_dtypes=None):
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from torch._subclasses.fake_tensor import FakeCopyMode, FakeTensor, FakeTensorMode

    from .domains import BoundMap
    from .numerics import compute_dtype
    from .transforms import Chain, WeightedSum

    boundaries, dtypes, structures = {}, {}, {}
    if output_dtypes is not None:
        output_dtypes.clear()

    @torch._dynamo.allow_in_graph
    def record(path, matches, *values):
        if not all(isinstance(value, FakeTensor) for value in values):
            raise TypeError("placement inference requires abstract tensors")
        shapes = tuple(tuple(value.shape) for value in values)
        entry = matches and all(all(isinstance(size, int) for size in shape) for shape in shapes)
        entry = entry and shapes == expected[path]
        boundaries[path] = boundaries.get(path, True) and entry
        observed = tuple(value.dtype for value in values)
        dtypes[path] = observed if dtypes.get(path, observed) == observed else None
        return values

    expected = {}

    def probe(node, point, path):
        if type(node) in (Chain, WeightedSum, BoundMap):
            points = tuple(point[name] for name in node.names) if isinstance(node, BoundMap) else (point,) * len(node.children)
            node = replace(node, children=tuple(probe(child, p, f"{path}/{i}")
                                                for i, (child, p) in enumerate(zip(node.children, points))))
        leaves, structure = tree_flatten(point)
        expected[path] = tuple(tuple(value.shape) for value in leaves)
        structures[path] = structure

        def observe(value):
            leaves, output_structure = tree_flatten(value)
            return tree_unflatten(record(path, output_structure == structure, *leaves), output_structure)

        named = point if isinstance(point, dict) else {"parameter": point}
        return Coupled(node, lambda value: value, observe, bind_reduction(named, False))

    apply = compiler.isolate(probe(recipe, parameters, "recipe").apply)
    try:
        with FakeTensorMode(allow_non_fake_inputs=True, allow_fallback_kernels=False, shape_env=ShapeEnv()) as mode:
            point = tree_map(lambda p: torch.empty(tuple(p.shape), dtype=compute_dtype(p.dtype), device=p.device), parameters)
            device = tree_leaves(point)[0].device
            with FakeCopyMode(mode):
                configs, terminal = copy.deepcopy((configurations, terminals))
            compute = reduce_types(torch.promote_types, (p.dtype for p in tree_leaves(point)))
            state = {key: spec.initialize(point, torch.empty(spec.shape_for(point), device=device,
                        dtype=spec.compute_dtype_for(point, point[spec.owner].dtype if spec.owner is not None else compute)))
                     for key, spec in recipe.schema().items()}
            gradient = tree_map(torch.empty_like, point)
            active = tree_map(lambda p: torch.empty((), device=device, dtype=torch.bool), point)
            named = point if isinstance(point, dict) else {"parameter": point}
            context = {"parameter": point, "gradient": gradient, "active": active,
                       "observation": tree_map(lambda p: None, point), "logical_names": tuple(named),
                       "update_clock": torch.empty((), device=device, dtype=torch.int64),
                       "lr": terminal[0][0], "weight_decay": terminal[0][1], "reduce": bind_reduction(named, False)}
            if isinstance(point, dict):
                context.update(member_configs=dict(zip(point, configs)), member_terminal=dict(zip(point, terminal)))
            torch.compile(apply, backend="eager", fullgraph=True, dynamic=False)(gradient, state, configs[0], context)
        if output_dtypes is not None:
            output_dtypes.update({path: tree_unflatten(dtypes[path], structures[path])
                                  for path, matches in boundaries.items() if matches and dtypes[path] is not None})
        return boundaries, None
    except Exception as error:
        # Unproved intermediate coordinates stay in one coupled mathematical region.
        message = str(error).split("\n", 1)[0]
        return {}, f"{type(error).__name__}: {message}"
    finally:
        torch._dynamo.reset_code(apply.__func__.__code__)


def bind_occurrences(recipe, parameters, configurations, terminals, *, owned=False):
    from .domains import BoundMap
    from .transforms import Chain, Transform, WeightedSum

    storage, deferred, coupled = {}, [], []
    output_dtypes = {}
    boundaries, inference_error = (infer_boundaries(recipe, parameters, configurations, terminals,
                                                   output_dtypes=output_dtypes if owned else None)
        if owned or type(recipe) in (Chain, WeightedSum, BoundMap) and not recipe.shard_local else ({}, None))

    def transition_uses_context(recipe):
        # Public transition callbacks consume their explicit parameter and training flag.
        if type(recipe) is Transform:
            return False
        if type(recipe) in (Chain, BoundMap):
            return any(transition_uses_context(child) for child in recipe.children
                       if getattr(child, "has_transition", False))
        return True

    def lower(recipe, parameters, path):
        if (type(recipe) in (Chain, WeightedSum, BoundMap) and (recipe.shard_local or
                all(boundaries.get(f"{path}/{i}", False) for i in range(len(recipe.children))))):
            points = tuple(parameters[name] for name in recipe.names) if isinstance(recipe, BoundMap) else (parameters,) * len(recipe.children)
            return replace(recipe, children=tuple(lower(child, point, f"{path}/{i}")
                                                  for i, (child, point) in enumerate(zip(recipe.children, points))))
        schema = recipe.schema(path)
        local = getattr(recipe, "shard_local", False) is True and all(
            all(field.shape == "parameter" and (not isinstance(parameters, dict) or field.owner is not None)
                or field.shape_for(parameters) == ()
                for field in (spec.storage_specs(parameters, key).values()
                              if spec.encoding is None or spec.encoding.shard_local or spec.shape != "parameter" else (spec,)))
            for key, spec in schema.items())
        for key, spec in schema.items():
            storage.update({field: local and (field == key or spec.encoding is None or spec.encoding.shard_local)
                            for field in spec.storage_specs(parameters, key)})
        if local:
            return recipe
        named = parameters if isinstance(parameters, dict) else {"parameter": parameters}
        whole, select = bind_tree_movement(parameters)

        deferred.extend(schema)
        coupled.append(path)
        return Coupled(recipe, whole, select, bind_reduction(named, False), schema,
                       output_dtypes=output_dtypes.get(path), transition_uses_context=transition_uses_context(recipe))

    bound = lower(recipe, parameters, "recipe")
    return bound, storage, tuple(deferred), tuple(coupled), inference_error



def bind_tree_movement(parameters, mesh=None, owner=None):
    named = parameters if isinstance(parameters, dict) else {"parameter": parameters}
    movements = {name: bind_movement(parameter) if mesh is None else bind_owner_movement(parameter, mesh, owner)
                 for name, parameter in named.items()}

    def whole(value):
        return ({name: movements[name][0](value[name]) for name in named} if isinstance(parameters, dict)
                else movements["parameter"][0](value))

    def local(value):
        if isinstance(parameters, dict):
            if not isinstance(value, dict) or tuple(value) != tuple(named):
                raise ValueError("a coupled proposal changed the declared group members")
            return {name: movements[name][1](value[name]) for name in named}
        return movements["parameter"][1](value)

    return whole, local


def bind_policy(policy, parameter, mesh=None, owner=None):
    if getattr(policy, "shard_local", False) is True:
        return policy
    whole, local = bind_movement(parameter) if mesh is None else bind_owner_movement(parameter, mesh, owner)
    execute = mesh is None or mesh.get_local_rank() == owner

    def apply(parameter, direction, *, lr, weight_decay):
        parameter = whole(parameter)
        direction = whole(direction)
        value = (compiler.functional_call(policy, parameter, direction, lr=lr, weight_decay=weight_decay).expand_as(parameter)
                 if execute else direction.new_empty(0))
        return local(value.to(direction.dtype))

    return apply


def bind_parameter_codec(codec, parameter, mesh=None, owner=None):
    if codec is None or codec.shard_local:
        return codec
    whole, local = bind_movement(parameter) if mesh is None else bind_owner_movement(parameter, mesh, owner)
    execute = mesh is None or mesh.get_local_rank() == owner

    def decode(primary, auxiliary, *, dtype):
        primary = whole(primary)
        value = codec.decode(primary, auxiliary, dtype) if execute else primary.new_empty(0, dtype=dtype)
        return local(value)

    def encode(value, primary, auxiliary):
        value, primary = whole(value), whole(primary)
        encoded, updated = codec.encode(value, primary, auxiliary) if execute else (primary.new_empty(0), {})
        return local(encoded), updated

    return replace(codec, encode_action=encode, decode_action=decode, auxiliary=codec.auxiliary if execute else {})


def plan_owners(optimizer):
    from .domains import BoundMap
    from .transforms import Chain, WeightedSum

    if optimizer.execution is None:
        return None
    if optimizer._mesh is None:
        raise ValueError("owner execution requires model-owned DTensor parameters")
    mesh = optimizer.execution.mesh
    ranks = tuple(dist.get_process_group_ranks(mesh.get_group()))
    rank = mesh.get_local_rank()
    regions = {}

    def record(key, point, schema, anchor):
        parameters = tree_leaves(point)
        for parameter in parameters:
            owner_layout(parameter, mesh)
        fields = {field: storage for path, spec in schema.items()
                  for field, storage in spec.storage_specs(point, path).items()}
        shapes = [spec.shape_for(point) for spec in fields.values()]
        persistent = sum(math.prod(shape) * torch.empty((), device="meta", dtype=spec.dtype_for(point)).element_size()
                         for shape, spec in zip(shapes, fields.values()))
        coordinates = sum(p.numel() for p in parameters)
        costs = (persistent, coordinates + sum(map(math.prod, shapes)),
                 sum(shape[0] ** 3 for shape in shapes if len(shape) == 2 and shape[0] == shape[1]),
                 coordinates + max(map(math.prod, shapes), default=0))
        regions[key] = (point, fields, anchor, costs)

    def visit(node, point, domain, path="recipe"):
        if isinstance(node, Coupled):
            record((domain.identity, path), point, node.inner.schema(path), domain.indices[0])
        elif type(node) in (Chain, WeightedSum, BoundMap):
            points = tuple(point[name] for name in node.names) if isinstance(node, BoundMap) else (point,) * len(node.children)
            for i, (child, member) in enumerate(zip(node.children, points)):
                visit(child, member, domain, f"{path}/{i}")

    for domain in optimizer._domains:
        point = domain.values(optimizer._parameters)
        visit(optimizer._physical_recipes[domain.identity], point, domain)
        for path, spec in optimizer._schemas[domain.indices[0]].items():
            if (optimizer._state_placement[domain.identity].get(path) and spec.shape == "parameter"
                    and spec.encoding is not None and not spec.encoding.shard_local):
                auxiliary = {key: replace(field, shape=field.shape_for(point), dtype=field.dtype_for(point))
                             for key, field in spec.storage_specs(point, path).items() if key != path}
                record((domain.identity, path + "/@encoding"), spec.parameter_for(point), auxiliary, domain.indices[0])
    for i, (parameter, domain) in enumerate(zip(optimizer._parameters, optimizer._domain_for_parameter)):
        policy = getattr(domain.recipe, "parameter_policy", None) or optimizer.parameter_policy
        if getattr(policy, "shard_local", False) is not True:
            record((optimizer._identities[i], "@policy"), parameter, {}, i)
        if optimizer.parameter_encoding is not None and not optimizer.parameter_encoding.shard_local:
            fields = {key: spec for key, spec in optimizer._storage_schemas[i].items() if key.startswith("@parameter/@")}
            record((optimizer._identities[i], "@encoding"), parameter, fields, i)

    totals = [sum(entry[3][axis] for entry in regions.values()) for axis in range(4)]
    scores = {key: sum(value / total for value, total in zip(entry[3], totals) if total)
              for key, entry in regions.items()}
    loads, owners = [0.0] * len(ranks), {}
    for key in regions:
        if key in optimizer._owners:
            owners[key] = optimizer._owners[key]
            loads[owners[key]] += scores[key]
    # ponytail: analytical cost proxies, replace with measured costs when qualified.
    for key in sorted(regions, key=lambda key: (-scores[key], key)):
        if key not in owners:
            owners[key] = min(range(len(ranks)), key=lambda index: (loads[index], index))
            loads[owners[key]] += scores[key]
            optimizer._owners[key] = owners[key]

    def bind(node, point, domain, path="recipe"):
        if isinstance(node, Coupled):
            owner = owners[(domain.identity, path)]
            if node.output_dtypes is None:
                raise ValueError(f"owner output shape and dtype could not be established for {domain.identity}:{path}")
            whole, local = bind_tree_movement(point, mesh, owner)
            return replace(node, whole=whole, local=local, owner=rank == owner,
                           owner_group=str(mesh.get_group().group_name))
        if type(node) in (Chain, WeightedSum, BoundMap):
            points = tuple(point[name] for name in node.names) if isinstance(node, BoundMap) else (point,) * len(node.children)
            return replace(node, children=tuple(bind(child, member, domain, f"{path}/{i}")
                                                for i, (child, member) in enumerate(zip(node.children, points))))
        return node

    for domain in optimizer._domains:
        optimizer._physical_recipes[domain.identity] = bind(optimizer._physical_recipes[domain.identity],
                                                          domain.values(optimizer._parameters), domain)
    homes = {(anchor, field): owners[key] for key, (_, fields, anchor, _) in regions.items() for field in fields}
    balance = tuple(tuple(sum(entry[3][axis] for key, entry in regions.items() if owners[key] == owner)
                          for axis in range(4)) for owner in range(len(ranks)))
    return {"ranks": ranks, "rank": rank, "owners": owners, "homes": homes, "balance": balance}


def owner_checkpoint(optimizer):
    plan = optimizer._owner_plan
    if plan is None or not plan["owners"]:
        return None
    return {"ranks": plan["ranks"],
            "occurrences": tuple((key, plan["ranks"][owner]) for key, owner in sorted(plan["owners"].items()))}


def allocate_state(parameter, spec, shard_local):
    parameter = spec.parameter_for(parameter)
    if shard_local and spec.shape == "parameter":
        value = torch.zeros_like(parameter.to_local(), dtype=spec.dtype_for(parameter))
        return DTensor.from_local(value, parameter.device_mesh, parameter.placements,
                                  shape=parameter.shape, stride=parameter.stride())
    device = next(iter(parameter.values())).device if isinstance(parameter, dict) else parameter.device
    return torch.zeros(spec.shape_for(parameter), dtype=spec.dtype_for(parameter), device=device)


def restore_state(value, target, mesh):
    if isinstance(value, DTensor) and mesh is not None and value.device_mesh != mesh:
        raise ValueError("restore DTensor checkpoints onto the current mesh before loading optimizer state")
    value = value.detach()
    if isinstance(target, DTensor):
        if isinstance(value, DTensor):
            if value.device_mesh != target.device_mesh:
                raise ValueError("restore DTensor checkpoints onto the current mesh before loading optimizer state")
        else:
            value = DTensor.from_local(value.to(device=target.device), target.device_mesh,
                                       [Replicate()] * target.device_mesh.ndim)
        return value.redistribute(placements=target.placements).clone()
    if isinstance(value, DTensor):
        value = value.full_tensor()
    return value.to(device=target.device, copy=True)


class Placement:
    """Model shards on one side, the optimizer's logical parameters on the other.

    Reads the optimizer once, here, and owns everything the distributed step needs
    afterwards. The step itself is one compiled graph including its collectives.
    """

    def __init__(self, optimizer):
        self.mesh = optimizer._mesh
        self.run = optimizer._numerical_phase
        self.phase = compiler.compile_phase(self.step)

    def __call__(self, parameters, gradients, states, active, observations, configs, terminal,
                 gradient_scale, observation_scale, overflows, base_parameters=None, restore_buffers=(),
                 parameter_sources=None, transition=None):
        if base_parameters is not None or restore_buffers or any(value is not None for value in observations):
            raise NotImplementedError("distributed evaluation and observation phases are not yet supported")
        for parameter, gradient in zip(parameters, gradients):
            if (not isinstance(gradient, DTensor) or gradient.device_mesh != parameter.device_mesh
                    or gradient.placements != parameter.placements):
                raise ValueError("gradient placement must match its model-owned parameter")
        # Bind aliases, not DTensor subclass view provenance, at the compiler boundary.
        return self.phase(tuple(p.to_local() for p in parameters), tuple(g.to_local() for g in gradients),
                          tuple({key: value.to_local() if isinstance(value, DTensor) else value
                                 for key, value in state.items()} for state in states),
                          active, observations, configs, terminal, gradient_scale, observation_scale, overflows,
                          tuple(p.to_local() for p in parameter_sources), transition)

    def presence(self, active):
        """Which parameters every rank agrees carry a gradient, and whether they agree at all."""
        counted = active.to(torch.int32)
        minimum, maximum = reduce(counted, "min", self.mesh), reduce(counted, "max", self.mesh)
        return minimum, (minimum == maximum).all()

    def step(self, parameters, gradients, states, active, observations, configs, terminal,
             gradient_scale, observation_scale, overflows, parameter_sources, transition):
        minimum, consistent = self.presence(active)
        result = self.run(parameters, gradients, states, minimum.to(torch.bool), observations,
                          self.encoding_epochs(configs), terminal, gradient_scale, observation_scale,
                          (*overflows, (~consistent).to(torch.float32)), mesh=self.mesh,
                          transition=transition, parameter_sources=parameter_sources)
        torch._assert_async(consistent, "gradient presence must agree across every model-mesh rank")
        return result

    def encoding_epochs(self, configs):
        if "@parameter_encoding" not in configs[0]:
            return configs
        epochs = reduce(torch.stack([config["@parameter_encoding"] for config in configs]), "sum", self.mesh)
        return tuple({**config, "@parameter_encoding": epoch} for config, epoch in zip(configs, epochs))


def bind_phase(optimizer):
    return Placement(optimizer)
