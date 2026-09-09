"""HeavyBall 4's model-owned storage boundary and complete numerical phase."""

import copy
import hashlib
import inspect
import math
import marshal
from dataclasses import fields, is_dataclass, replace
from functools import partial, reduce

import torch
from torch.distributed.tensor import DTensor

from . import compiler, numerics
from .adaptive import adamc, ademamix, adopt, nadam, rmsprop, scion, sign_laprop, unscaled_adamw
from .compat import amp_inputs, record_amp_result
from .distributed import (
    Shard,
    agree,
    allocate_state,
    bind_occurrences,
    bind_parameter_codec,
    bind_phase,
    bind_policy,
    bind_reduction,
    checkpoint_consensus,
    checkpoint_layout,
    owner_checkpoint,
    placement_mesh,
    plan_owners,
    restore_state,
)
from .distributed import (
    reduce as placement_reduce,
)
from .domains import bind_domains
from .geometry import (
    Every,
    heavy_soap_ademamix,
    heavy_soap_nadam,
    heavy_solp,
    heavysoap,
    soap,
    soap_ademamix,
    soap_nadam,
    solp,
)
from .kl import heavy_klshampoo, heavy_klsoap, klshampoo, klsoap
from .low_rank import psgd_lra
from .observations import Contributions, DenseContributions, Examples, Relative, bind_observations
from .orthogonal import hyperball_adamw, laprop_ortho, muon, muon_adamw, muon_laprop, ortho_laprop
from .programs import evaluate_step, sam
from .registration import ModelObservations
from .state import Codec, StateSpec, initializer_identity, prepare_operation
from .transforms import (
    _recipe,
    _Result,
    Transform,
    adamw,
    apply_recipe,
    chain,
    debiased_momentum,
    decoupled_update,
    laprop,
    sfadamw,
    sgd,
    snat,
    transition_recipe,
    truegrad,
    trust_region,
)


def _assert_same_configuration(left, right):
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return  # Device schedules share the same caller contract as their coefficients.
    elif isinstance(left, dict):
        for key in left:
            _assert_same_configuration(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        for a, b in zip(left, right):
            _assert_same_configuration(a, b)
    elif is_dataclass(left):
        for field in fields(left):
            _assert_same_configuration(getattr(left, field.name), getattr(right, field.name))
    elif left != right:
        raise ValueError("shared group operations require matching mathematical configuration")


def _cells(value, device):
    if isinstance(value, bool) or isinstance(value, str) or value is None:
        return value
    if isinstance(value, (float, int)):
        return torch.tensor(value, dtype=torch.float64, device=device)
    if isinstance(value, torch.Tensor):
        return value.to(device=device).resolve_neg()
    if is_dataclass(value):
        # Keep the validated policy type while binding its runtime cells.
        instance = object.__new__(type(value))
        for field in fields(value):
            object.__setattr__(instance, field.name, _cells(getattr(value, field.name), device))
        return instance
    if isinstance(value, tuple):
        return tuple(_cells(x, device) for x in value)
    if isinstance(value, list):
        return [_cells(x, device) for x in value]
    if isinstance(value, dict):
        return {key: _cells(x, device) for key, x in value.items()}
    return value


def _checkpoint_config(value):
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if is_dataclass(value):
        return {"type": type(value).__name__, **{f.name: _checkpoint_config(getattr(value, f.name)) for f in fields(value)}}
    if isinstance(value, dict):
        return {k: _checkpoint_config(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_checkpoint_config(v) for v in value]
    return value


def _has_tensor(value):
    if isinstance(value, torch.Tensor):
        return True
    if is_dataclass(value):
        value = tuple(getattr(value, field.name) for field in fields(value))
    if isinstance(value, dict):
        value = tuple(value.values())
    return isinstance(value, (tuple, list)) and any(map(_has_tensor, value))


def _structure(value, *, portable=False, runtime=False, omit_configuration=False, exact=False, local_device=None):
    """Host metadata only; runtime tensor contents never define a binding."""
    def structure(part):
        return _structure(part, portable=portable, runtime=runtime, omit_configuration=omit_configuration,
                          exact=exact, local_device=local_device)

    if runtime and not exact and isinstance(value, (int, float)) and not isinstance(value, bool):
        return ("coefficient",)
    if isinstance(value, (bool, int, float)):
        return (type(value).__name__, value)
    if isinstance(value, torch.Tensor):
        device = value.device.type if portable else str(value.device)
        layout = (type(value).__module__, type(value).__qualname__, tuple(value.shape), tuple(value.stride()),
                  str(value.dtype), str(value.layout), device, value.requires_grad, value.is_conj(), value.is_neg(),
                  value.storage_offset())
        if isinstance(value, DTensor):
            layout += (tuple(value.device_mesh.shape), tuple(value.device_mesh.mesh.flatten().tolist()),
                       tuple(map(str, value.placements)))
        return layout
    if isinstance(value, dict):
        return ("dict", tuple((structure(key), structure(part)) for key, part in value.items()))
    if isinstance(value, (tuple, list)):
        return (type(value).__name__, tuple(map(structure, value)))
    if is_dataclass(value):
        def field_value(field):
            if isinstance(value, Transform) and field.name == "config":
                return tuple((key, _structure(part, portable=portable, runtime=key not in value.static,
                                             exact=exact or key in value.static, local_device=local_device))
                             for key, part in value.config.items() if exact or not omit_configuration or key in value.static)
            return structure(getattr(value, field.name))
        return (type(value).__module__, type(value).__qualname__, tuple(
            (field.name, field_value(field)) for field in fields(value)))
    if isinstance(value, partial):
        return ("partial", structure(value.func), structure(value.args), structure(value.keywords))
    if inspect.ismethod(value):
        return ("method", structure(value.__func__), structure(value.__self__))
    if inspect.isfunction(value):
        token = hashlib.sha256(marshal.dumps(value.__code__)).hexdigest() if portable else value
        return ("function", value.__module__, value.__qualname__, token,
                structure(value.__defaults__), structure(value.__kwdefaults__), getattr(value, "shard_local", None))
    if inspect.isbuiltin(value):
        return ("builtin", value.__module__, value.__qualname__) if portable else value
    if callable(value):
        return ("callable", type(value).__module__, type(value).__qualname__,
                structure(vars(value)) if hasattr(value, "__dict__") else str(value))
    if isinstance(value, torch.device):
        local_cuda = value.type == "cuda" and (value.index is None or value == local_device)
        return ("device", value.type if portable and local_cuda else str(value))
    if value is None or isinstance(value, (str, bytes, torch.dtype, torch.layout, torch.memory_format, range, slice)):
        return value
    raise TypeError(f"binding metadata requires tensors, dataclasses or immutable values, got {type(value).__name__}")


def _assert_observation_matches(observation, gradient, root, checked, storage_dtype):
    """The rows must reproduce the gradient the caller handed us.

    Contraction orders round differently, so the allowance scales with the
    observation's own energy, which survives an aggregate that nearly cancels.
    """
    rounding = max(64 * torch.finfo(gradient.dtype).eps, 2 * torch.finfo(observation.prototype.dtype).eps,
                   2 * torch.finfo(storage_dtype).eps)
    matches = ((observation.sum() - gradient).abs() <= rounding * (root + gradient.abs())).all()
    torch._assert_async((~checked) | matches,
                        "gradient and observation disagree; provide an explicit contribution transform")


def _validate_parameter_writes(parameters, activity=None):
    intervals = []
    for i, parameter in enumerate(parameters):
        if not (parameter.grad is not None if activity is None else activity[i]):
            continue
        value = parameter.to_local() if isinstance(parameter, DTensor) else parameter
        if value.numel():
            extent = 1 + sum((size - 1) * stride for size, stride in zip(value.shape, value.stride()))
            block, covered, periods = value.element_size(), value.element_size(), []
            for stride, size in sorted((stride * value.element_size(), size)
                                       for size, stride in zip(value.shape, value.stride()) if size > 1):
                if stride < covered:
                    raise ValueError("parameter has overlapping or ambiguous internal strides")
                covered += (size - 1) * stride
                if stride == block:
                    block *= size
                else:
                    periods.append(stride)
            intervals.append((value.data_ptr(), value.data_ptr() + extent * value.element_size(),
                              block, math.gcd(*periods)))
    pending = []
    for start, stop, block, period in sorted(intervals):
        pending = [region for region in pending if region[1] > start]
        for previous, _, previous_block, previous_period in pending:
            lattice = math.gcd(period, previous_period)
            offset = (start - previous) % lattice if lattice else 0
            if not (lattice and offset >= previous_block and lattice - offset >= block):
                raise ValueError("active parameter write regions overlap or have ambiguous strided overlap; "
                                 "tied weights require one logical parameter")
        pending.append((start, stop, block, period))


class Optimizer(torch.optim.Optimizer):
    """Compile one complete step, including state initialization and terminal stores.

    Model parameters and gradients retain their objects, storage, and lifecycle.
    Unnamed iterables use stable group/parameter ordering for checkpoint identity.
    """

    _step_supports_amp_scaling = True

    def __init__(self, params, recipe, *, lr=1e-3, weight_decay=0.0, contributions=None, program=None, execution=None,
                 parameter_policy=decoupled_update, parameter_encoding=None, validate_observations=False):
        if execution is not None and not isinstance(execution, Shard):
            raise TypeError("execution must be None or hb.Shard(mesh)")
        self.execution = execution
        self._owners = {}
        self._owner_plan = None
        self.recipe = _recipe(recipe)
        self.parameter_policy = parameter_policy
        if parameter_encoding is not None and not isinstance(parameter_encoding, Codec):
            raise TypeError("parameter_encoding must be a Codec")
        self.parameter_encoding = parameter_encoding
        if not isinstance(validate_observations, bool):
            raise TypeError("validate_observations must be a static boolean")
        self.validate_observations = validate_observations
        self._parameter_stamps, self._parameter_epochs = {}, {}
        self.program = program
        self.training = True
        self._mesh = None
        self.evaluation_role = None
        self._evaluation_pending = False
        self.model = params if isinstance(params, torch.nn.Module) else None
        self._names = ({id(p): name for name, p in self.model.named_parameters()} if self.model is not None else {})
        self._phase = None
        self._bound = False
        self._config_cache = {}
        self._terminal_cache = {}
        self._observer = None
        super().__init__(self.model.parameters() if self.model is not None else params,
                         {"lr": lr, "weight_decay": weight_decay})
        self._bind()
        if self.recipe.needs_observations and self.model is not None:
            observed = [p for p, recipe in zip(self._parameters, self._recipes) if recipe.needs_observations]
            self._observer = ModelObservations(self.model, observed, contributions or Examples())
        elif contributions is not None and not self.recipe.needs_observations:
            raise ValueError("this recipe does not consume contributions")

    def add_param_group(self, param_group):
        param_group = dict(param_group)
        params = param_group["params"]
        params = [params] if isinstance(params, torch.Tensor) else list(params)
        param_group["params"] = params
        if self._bound:
            if any(domain.grouped for domain in self._domains):
                raise ValueError("changing group domain membership requires an explicit new optimizer plan")
            if self._observer is not None:
                raise ValueError("adding parameters to an observation subscription requires explicit model rebinding")
            if any(p.device != self._parameters[0].device for p in params):
                raise ValueError("this local execution plan requires parameters on one device")
        for p in params:
            if isinstance(p, DTensor) and (self.program is not None or self.recipe.needs_observations):
                raise NotImplementedError("distributed evaluation and observation programs are not yet supported")
            if not p.is_floating_point() or p.layout != torch.strided:
                raise ValueError("parameters must be dense floating tensors")
        for key in ("lr", "weight_decay"):
            value = param_group.get(key, self.defaults[key])
            if not isinstance(value, torch.Tensor) and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{key} must be finite and nonnegative")
        placement_mesh([p for group in self.param_groups for p in group["params"]] + params)
        super().add_param_group(param_group)
        if self._bound:
            self._bind()

    def _bind(self, *, allocate=True):
        if self._bound:
            self._check_parameter_mutations()
        self._config_cache.clear()
        parameters, identities, groups = [], [], []
        for group_index, group in enumerate(self.param_groups):
            for index, p in enumerate(group["params"]):
                parameters.append(p)
                identities.append(self._names.get(id(p), f"group/{group_index}/parameter/{index}"))
                groups.append(group_index)
        if len({p.device for p in parameters}) != 1:
            raise ValueError("this local execution plan requires parameters on one device")
        if len({id(p) for p in parameters}) != len(parameters):
            raise ValueError("each logical parameter must occur once; tied module uses share that occurrence")
        self._parameters, self._identities, self._groups = tuple(parameters), tuple(identities), tuple(groups)
        self._mesh = placement_mesh(parameters)
        self._domains = bind_domains(self.recipe, parameters, identities)
        memberships = {i: domain for domain in self._domains for i in domain.indices}
        self._domain_for_parameter = tuple(memberships[i] for i in range(len(parameters)))
        self._recipes = tuple(domain.recipe for domain in self._domain_for_parameter)
        mapped = {id(domain): domain.grouped and hasattr(domain.recipe, "parameter_configurations")
                  and bool(domain.recipe.parameter_configurations()) for domain in self._domains}
        self._mapped_configuration = tuple(mapped[id(domain)] for domain in self._domain_for_parameter)
        domain_values = {id(domain): domain.values(parameters) for domain in self._domains}
        self._schema_parameters = tuple(domain_values[id(domain)] for domain in self._domain_for_parameter)
        self._schemas = tuple(domain.recipe.schema() if i == domain.indices[0] else {}
                              for i, domain in enumerate(self._domain_for_parameter))
        storage_schemas = []
        for p, parameter, schema in zip(parameters, self._schema_parameters, self._schemas):
            if self.parameter_encoding is not None and any(path.startswith("@parameter") for path in schema):
                raise ValueError("parameter encoding reserves the @parameter storage namespace")
            entries = [item for path, spec in schema.items() for item in spec.storage_specs(parameter, path).items()]
            if self.parameter_encoding is not None:
                if self.parameter_encoding.dtype not in (None, p.dtype):
                    raise ValueError("parameter encoding cannot change model-owned parameter dtype")
                encoded = StateSpec("parameter", encoding=self.parameter_encoding).storage_specs(p, "@parameter")
                entries.extend((path, spec) for path, spec in encoded.items() if path != "@parameter")
                entries.extend((("@parameter/reference", StateSpec("encoding_reference", dtype=p.dtype)),
                                ("@parameter/epoch", StateSpec("encoding_epoch", shape=(), dtype=torch.int64))))
            if len(dict(entries)) != len(entries):
                raise ValueError("logical history and encoding fields have overlapping storage paths")
            storage_schemas.append(dict(entries))
        self._storage_schemas = tuple(storage_schemas)
        self._physical_recipes, self._state_placement, self._deferred_history, self._coupled_occurrences = {}, {}, {}, {}
        self._placement_inference = {}
        configurations, terminals = self._configs() if self._mesh is not None else ((), ())
        for domain in self._domains:
            recipe, storage, deferred, coupled, inference_error = (bind_occurrences(domain.recipe, domain_values[id(domain)],
                tuple(configurations[i] for i in domain.indices), tuple(terminals[groups[i]] for i in domain.indices),
                owned=self.execution is not None)
                if self._mesh is not None else (domain.recipe, {}, (), (), None))
            self._physical_recipes[domain.identity] = recipe
            self._state_placement[domain.identity] = storage
            self._deferred_history[domain.identity] = deferred
            self._coupled_occurrences[domain.identity] = coupled
            self._placement_inference[domain.identity] = inference_error
        self._shard_local = (self._mesh is not None,) * len(parameters)
        self._owner_plan = plan_owners(self)
        physical = {domain.identity: self._physical_recipes[domain.identity].schema() for domain in self._domains}
        self._physical_schemas = tuple({path: spec for path, spec in schema.items()
            if path in physical[domain.identity]}
            for domain, schema in zip(self._domain_for_parameter, self._schemas))
        if self._mesh is not None:
            for domain, schema in zip(self._domain_for_parameter, self._physical_schemas):
                point = domain_values[id(domain)]
                for path, spec in tuple(schema.items()):
                    if (self._state_placement[domain.identity].get(path) and spec.shape == "parameter"
                            and spec.encoding is not None and not spec.encoding.shard_local):
                        schema[path] = replace(spec, encoding=bind_parameter_codec(spec.encoding, spec.parameter_for(point),
                            None if self.execution is None else self.execution.mesh,
                            None if self._owner_plan is None else self._owner_plan["owners"][(domain.identity, path + "/@encoding")]))
        self._resident_storage_schemas = tuple({path: spec for path, spec in schema.items()
            if self._owner_plan is None or self._owner_plan["homes"].get((i, path), self._owner_plan["rank"]) == self._owner_plan["rank"]}
            for i, schema in enumerate(self._storage_schemas))
        self._bind_policies()
        self._parameter_reductions = tuple(bind_reduction({"parameter": p}, local)
                                          for p, local in zip(parameters, self._shard_local))
        self._parameter_codecs = tuple(bind_parameter_codec(self.parameter_encoding, p,
            None if self.execution is None else self.execution.mesh,
            None if self._owner_plan is None else self._owner_plan["owners"].get((self._identities[i], "@encoding")))
            if local else self.parameter_encoding for i, (p, local) in enumerate(zip(parameters, self._shard_local)))
        self._reductions = {domain.identity: bind_reduction(dict(zip(domain.names, (parameters[i] for i in domain.indices))),
                                                          self._mesh is not None) for domain in self._domains}
        self._dummy = [None] * len(parameters)
        self._dummy_parameters = [None] * len(parameters)
        for i, (p, schema) in (enumerate(zip(parameters, self._resident_storage_schemas)) if allocate else ()):
            state = self.state[p]
            for path, spec in schema.items():
                if path not in state:
                    state[path] = allocate_state(p if path.startswith("@parameter/") else self._schema_parameters[i],
                                                 spec, False if path.startswith("@parameter/@") and not self.parameter_encoding.shard_local
                                                 else self._state_placement[self._domain_for_parameter[i].identity]
                                                 .get(path, self._shard_local[i]))
            if i == self._domain_for_parameter[i].indices[0]:
                state.setdefault("@initialized", torch.zeros((), dtype=torch.bool, device=p.device))
                state.setdefault("@updates", torch.zeros((), dtype=torch.int64, device=p.device))
        if allocate and self.parameter_encoding is not None:
            for p in parameters:
                self._parameter_epochs.setdefault(id(p), torch.ones((), dtype=torch.int64, device=p.device))
            self._remember_parameters()
        if self._mesh is None:
            # Separate blocks keep scalar assertions outside neighboring tensor padding.
            self._phase = compiler.compile_phase(self._numerical_phase, options={
                "combo_kernels": True, "combo_kernel_per_subkernel_blocks": True})
        else:
            self._phase = bind_phase(self)
        self._bound = True
        configs, terminal = self._configs()
        self._binding_metadata = self._binding_structure(configs, terminal)
        self._bound_recipe = self.recipe
        self._bound_topology = self._topology()
        self._bound_history = self._history_contract()

    def _topology(self, *, portable=False):
        parameters = tuple(tuple(_structure(p, portable=portable) if portable else (id(p), _structure(p))
                                 for p in group["params"]) for group in self.param_groups)
        mesh = None if self.execution is None else self.execution.mesh
        owners = None if mesh is None else (tuple(mesh.shape), tuple(mesh.mesh.flatten().tolist()))
        return parameters, owners

    def _binding_structure(self, configs, terminal, *, portable=False):
        return (self._topology(portable=portable),
                _structure((self.recipe, self.parameter_policy, self.parameter_encoding, self.program,
                            self.validate_observations, configs, terminal), portable=portable,
                           local_device=self._parameters[0].device))

    def _check_binding(self):
        configs, terminal = self._configs()
        if self.recipe is not self._bound_recipe or self._binding_structure(configs, terminal) != self._binding_metadata:
            raise ValueError("structural optimizer configuration changed; call rebind() before execution")
        return configs, terminal

    def _history_contract(self):
        schemas = []
        for model, point, logical, storage in zip(self._parameters, self._schema_parameters,
                                                 self._schemas, self._storage_schemas):
            schemas.append(tuple(tuple((path, spec.kind, spec.shape_for(model if path.startswith("@parameter/") else point),
                spec.dtype_for(model if path.startswith("@parameter/") else point), spec.version, spec.owner,
                spec.initialized_by, _structure(initializer_identity(spec.initial)), _structure(spec.encoding))
                for path, spec in schema.items()) for schema in (logical, storage)))
        return (tuple((domain.identity, domain.names) for domain in self._domains), tuple(schemas),
                _structure(self.recipe, omit_configuration=True), _structure(self.parameter_encoding),
                _structure(self.program), self.recipe.needs_observations)

    @torch.no_grad()
    def rebind(self):
        """Rebuild compatible structure while preserving history and unchanged storage.

        Call collectively with synchronized configuration on the model mesh, at
        a completed window. Parameter/domain membership, topology and history
        meaning must remain compatible. Hidden mutable callback state is the
        extension author's responsibility; callbacks must be pure during binding.
        """
        previous = self.__dict__
        self.__dict__ = previous.copy()
        try:
            self.state = copy.copy(self.state)
            self.state.update({p: dict(state) for p, state in self.state.items()})
            for name in ("_config_cache", "_terminal_cache", "_owners", "_parameter_epochs", "_parameter_stamps"):
                setattr(self, name, dict(getattr(self, name)))
            records, error, descriptor = [], None, None
            try:
                if self._evaluation_pending or self._observer is not None and self._observer.pending:
                    raise RuntimeError("rebind requires a completed evaluation and observation window")
                if self._topology() != previous["_bound_topology"]:
                    raise ValueError("rebind cannot change logical parameters or model/owner topology")
                self._bound = False  # Staging must not advance aliased correction epochs.
                self._bind(allocate=False)
                if self._bound_history != previous["_bound_history"]:
                    raise ValueError("rebind requires compatible logical history and algorithm declarations")
                if self._owner_plan is not None and self._owner_plan["owners"] != previous["_owner_plan"]["owners"]:
                    raise ValueError("rebind cannot change optimizer history owners")
                for i, (p, schema) in enumerate(zip(self._parameters, self._resident_storage_schemas)):
                    for path, spec in schema.items():
                        point = p if path.startswith("@parameter/") else self._schema_parameters[i]
                        local = (False if path.startswith("@parameter/@") and not self.parameter_encoding.shard_local
                                 else self._state_placement[self._domain_for_parameter[i].identity]
                                 .get(path, self._shard_local[i]))
                        old, owner = self.state[p][path], spec.parameter_for(point)
                        desired_dtensor = local and spec.shape == "parameter"
                        if (isinstance(old, DTensor) == desired_dtensor and (not desired_dtensor or
                                old.device_mesh == owner.device_mesh and old.placements == owner.placements)):
                            continue
                        records.append((i, path, allocate_state(point, spec, local), old))
                configs, terminal = self._configs()
                descriptor = (self._binding_structure(configs, terminal, portable=True),
                              self._coupled_occurrences, self._state_placement,
                              tuple((self._identities[i], path, checkpoint_layout(old), checkpoint_layout(target))
                                    for i, path, target, old in records))
            except Exception as failure:
                error = failure
            mesh, device = previous["_mesh"], previous["_parameters"][0].device
            if mesh is not None:
                checkpoint_consensus(error, descriptor, mesh, device)
            elif error is not None:
                raise error
            for i, path, target, old in records:
                self.state[self._parameters[i]][path] = restore_state(old, target, mesh)
            if mesh is not None:
                checkpoint_consensus(None, descriptor, mesh, device)
        except Exception:
            self.__dict__ = previous
            raise
        return self

    def _bind_policies(self):
        self._policies = []
        for i, (p, domain, local) in enumerate(zip(self._parameters, self._domain_for_parameter, self._shard_local)):
            policy = getattr(domain.recipe, "parameter_policy", None) or self.parameter_policy
            self._policies.append(bind_policy(policy, p, None if self.execution is None else self.execution.mesh,
                None if self._owner_plan is None else self._owner_plan["owners"].get((self._identities[i], "@policy"))) if local else policy)
        self._bound_parameter_policy = self.parameter_policy

    def inactive_slot(self, index, *, parameter=False):
        """Per-parameter slots keep missing-gradient identity stable across steps."""
        slots = self._dummy_parameters if parameter else self._dummy
        if slots[index] is None:
            p = self._parameters[index]
            value = (torch.zeros_like(p) if isinstance(p, DTensor) else
                     torch.empty_strided(p.shape, p.stride(), dtype=p.dtype, device=p.device).zero_())
            slots[index] = torch.nn.Parameter(value, requires_grad=p.requires_grad) if parameter else value
        return slots[index]

    def _configs(self):
        device = self._parameters[0].device
        configs, sources, built, changed = [], [], {}, False
        for i, (recipe, group_index) in enumerate(zip(self._recipes, self._groups)):
            group = self.param_groups[group_index]
            mapped = self._mapped_configuration[i]
            key = group_index, id(recipe), self._identities[i] if mapped else None
            if key not in built:
                declared = recipe.configurations_for(self._identities[i]) if mapped else recipe.configurations()
                values = {path: {key: group.get(path, {}).get(key, group.get(key, value))
                                 for key, value in config.items()}
                          for path, config in declared.items()}
                cached = self._config_cache.get(key)
                tensor_value = _has_tensor(values)
                if tensor_value or cached is None or cached[0] != values:
                    changed = True
                    cached = self._config_cache[key] = (
                        None if tensor_value else copy.deepcopy(values), _cells(values, device))
                built[key] = cached[1], values
            configs.append(built[key][0])
            sources.append(built[key][1])
        terminal = []
        for index, group in enumerate(self.param_groups):
            values = (group["lr"], group["weight_decay"])
            if any(isinstance(value, torch.Tensor) for value in values):
                changed = True
                terminal.append(_cells(values, device))
            else:
                cached = self._terminal_cache.get(index)
                if cached is None or cached[0] != values:
                    changed = True
                    cached = self._terminal_cache[index] = (values, _cells(values, device))
                terminal.append(cached[1])
        if changed:
            try:
                for domain in self._domains:
                    if not domain.grouped:
                        continue
                    local = (domain.recipe.parameter_configurations()
                             if hasattr(domain.recipe, "parameter_configurations") else ())
                    shared = tuple(key for key in domain.recipe.configurations() if key not in local)
                    representatives = {self._groups[j]: j for j in domain.indices}
                    anchor = domain.indices[0]
                    for group, j in representatives.items():
                        for key in shared:
                            _assert_same_configuration(sources[anchor][key], sources[j][key])
                        for key in ("lr", "weight_decay"):
                            if key in getattr(domain.recipe, "shared_context", ()):
                                _assert_same_configuration(self.param_groups[self._groups[anchor]][key],
                                                           self.param_groups[group][key])
            except ValueError:
                self._config_cache.clear()
                raise
        return tuple(configs), tuple(terminal)

    def _parameter_stamp(self, p):
        value = p.to_local() if isinstance(p, DTensor) else p
        return p._version, value.untyped_storage()._cdata, value.storage_offset(), tuple(value.shape), tuple(value.stride())

    def _remember_parameters(self):
        if self.parameter_encoding is not None:
            self._parameter_stamps = {id(p): self._parameter_stamp(p) for p in self._parameters}

    def _check_parameter_mutations(self):
        if self.parameter_encoding is not None:
            for p in self._parameters:
                if self._parameter_stamps[id(p)] != self._parameter_stamp(p):
                    self._parameter_epochs[id(p)].add_(1)
            self._remember_parameters()

    def _numerical_phase(self, parameters, gradients, states, active, observations, configs, terminal,
                         gradient_scale, observation_scale, overflows, base_parameters=None, restore_buffers=(),
                         mesh=None, parameter_sources=None, transition=None):
        # Parameters own the storage. The recipe reads the evaluation point, which a program can move.
        point = parameters if base_parameters is None else base_parameters
        if parameter_sources is not None and base_parameters is None:
            point = tuple(torch.where(active[i], p, source)
                          for i, (p, source) in enumerate(zip(parameters, parameter_sources)))
        indices = tuple(range(len(parameters)))
        positions = {index: position for position, index in enumerate(indices)}
        domains = tuple(domain for domain in self._domains if domain.indices[0] in positions)
        members = tuple(tuple(positions[i] for i in domain.indices) for domain in domains)
        anchors = tuple(member[0] for member in members)
        schemas = tuple(self._physical_schemas[domain.indices[0]] for domain in domains)
        groups = tuple(self._groups[i] for i in indices)
        visible_point = point
        parameter_auxiliary = []
        parameter_valid = []
        if self.parameter_encoding is not None:
            decoded = []
            for index, p, old, config in zip(indices, point, states, configs):
                valid = (old["@parameter/epoch"] == config["@parameter_encoding"]) & (p == old["@parameter/reference"]).all()
                valid = self._parameter_reductions[index]((~valid).to(torch.int32), "max") == 0
                auxiliary = {key: torch.where(valid, old[f"@parameter/@{key}"], 0)
                             for key in self._parameter_codecs[index].auxiliary}
                dtype = numerics.compute_dtype(p.dtype)
                decoded.append(torch.cond(valid,
                    lambda p, auxiliary: self._parameter_codecs[index].decode(p, auxiliary, dtype),
                    lambda p, auxiliary: p.to(dtype=dtype, memory_format=torch.contiguous_format, copy=True), (p, auxiliary)))
                parameter_auxiliary.append(auxiliary)
                parameter_valid.append(valid)
            point = tuple(decoded)

        accepted = torch.ones((), dtype=torch.bool, device=active.device)
        for overflow in overflows:
            accepted = accepted & (overflow == 0)
        for scale in (gradient_scale, observation_scale):
            accepted = accepted & torch.isfinite(scale) & (scale > 0)
        safe_gradient_scale = torch.where(accepted, gradient_scale, torch.ones_like(gradient_scale))
        safe_observation_scale = torch.where(accepted, observation_scale, torch.ones_like(observation_scale))
        decoded_gradients, decoded_observations = [], []
        for i, (p, g, observation) in enumerate(zip(point, gradients, observations)):
            storage_dtype = g.dtype
            compute = numerics.compute_dtype(p.dtype)
            g = torch.where(active[i], g.to(compute), torch.zeros_like(p, dtype=compute)) / safe_gradient_scale
            accepted = accepted & ((~active[i]) | torch.isfinite(g).all())
            if observation is not None:
                observation = Contributions.scaled(observation, safe_observation_scale)
                if self.validate_observations:
                    root = observation.root_square_sum()
                    accepted = accepted & ((~active[i]) | torch.isfinite(root).all())
                    _assert_observation_matches(observation, g, root, active[i] & accepted, storage_dtype)
            decoded_gradients.append(g)
            decoded_observations.append(observation)

        if mesh is not None:
            accepted = agree(accepted, mesh)

        def domain_values(domain, member, values):
            return dict(zip(domain.names, (values[j] for j in member))) if domain.grouped else values[member[0]]

        domain_points = tuple(domain_values(domain, member, point) for domain, member in zip(domains, members))
        domain_states = tuple(states[anchor] for anchor in anchors)
        computes = tuple(reduce(torch.promote_types, (decoded_gradients[j].dtype for j in member)) for member in members)
        events = tuple(active[list(member)].any() for member in members)
        if transition is not None:
            events = tuple(event & old["@initialized"] for event, old in zip(events, domain_states))
        new_parameters, update_masks = list(point), [None] * len(point)
        new_states, domain_ready, encoded_parameters = [], [], {}
        numeric_ok = torch.ones_like(accepted)
        for i, (domain, member, p, old, schema) in enumerate(zip(domains, members, domain_points, domain_states, schemas)):
            anchor = member[0]
            usable = events[i] & accepted
            compute = computes[i]
            deferred = self._deferred_history[domain.identity]
            local = {}
            gradients = [torch.where(active[j] & accepted, decoded_gradients[j], 0) for j in member]
            observations = [None if decoded_observations[j] is None else
                            Contributions.masked(decoded_observations[j], active[j] & accepted) for j in member]

            def pack(values):
                return dict(zip(domain.names, values)) if domain.grouped else values[0]

            g = pack(gradients)
            lr, decay = terminal[groups[anchor]]
            context = {"gradient": g, "parameter": pack([point[j].to(decoded_gradients[j].dtype) for j in member]),
                       "observation": pack(observations), "active": pack([active[j] & accepted for j in member]),
                       "update_clock": old["@updates"], "lr": lr, "weight_decay": decay,
                       "logical_names": domain.names, "reduce": self._reductions[domain.identity],
                       "deferred_history": deferred,
                       "history_initialized": old["@initialized"], "initialization_parameter": p,
                       "history_storage": old, "history_specs": schema, "history_initialize": transition is None}
            if domain.grouped:
                context.update(member_configs=dict(zip(domain.names, (configs[j] for j in member))),
                               member_terminal=dict(zip(domain.names, (terminal[groups[j]] for j in member))))
            if transition is not None:
                local = prepare_operation(schema, pack([point[j].to(compute) for j in member]), local, context)
            if transition is None:
                result = apply_recipe(self._physical_recipes[domain.identity], g, local, configs[anchor], context)
            elif getattr(domain.recipe, "has_transition", False):
                paths = tuple(schema)

                def change(*operands):
                    parameter = pack(operands[:len(member)])
                    history = dict(zip(paths, operands[len(member):]))
                    proposal = transition_recipe(self._physical_recipes[domain.identity], parameter, history, configs[anchor], context, transition)
                    if not proposal.is_iterate:
                        raise ValueError("persistent-mode transitions must propose explicit iterates")
                    if domain.grouped and (not isinstance(proposal.value, dict)
                                           or tuple(proposal.value) != domain.names):
                        raise ValueError("a mode proposal changed the declared group members or their order")
                    values = tuple(proposal.value.values()) if domain.grouped else (proposal.value,)
                    output = (*values, *(proposal.state[key] for key in paths),
                              *(proposal.retained[key] for key in paths), proposal.ready,
                              torch.as_tensor(proposal.valid, dtype=torch.bool, device=accepted.device),
                              *((proposal.member_ready[name] if proposal.member_ready is not None else torch.ones_like(accepted))
                                for name in domain.names if domain.grouped))
                    return tuple(value.clone(memory_format=torch.contiguous_format) for value in output)

                def keep(*operands):
                    values = tuple(value.clone(memory_format=torch.contiguous_format) for value in operands)
                    return (*values, *(value.clone() for value in values[len(member):]),
                            torch.zeros_like(accepted), torch.ones_like(accepted),
                            *(torch.zeros_like(accepted) for name in domain.names if domain.grouped))

                output = torch.cond(usable, change, keep,
                                    (*(point[j].to(compute) for j in member), *(local[key] for key in paths)))
                count = len(member)
                flags = count + 2 * len(paths)
                result = _Result(pack(output[:count]), dict(zip(paths, output[count:count + len(paths)])),
                                 output[flags], dict(zip(paths, output[count + len(paths):flags])), True,
                                 dict(zip(domain.names, output[flags + 2:])) if domain.grouped else None, output[flags + 1])
                torch._assert_async((~usable) | (~result.valid) | result.ready, "a persistent-mode transition must be ready")
            else:
                result = _Result(context["parameter"], local, torch.zeros_like(accepted), local,
                                 True)
            logical_proposed = {path: torch.where(result.ready & (
                                    result.member_ready[schema[path].owner]
                                    if result.member_ready is not None and schema[path].owner is not None else True),
                                    value, result.retained[path])
                                for path, value in result.state.items()}
            proposed = {key: encoded for path, value in logical_proposed.items()
                        for key, encoded in schema[path].encode(value, old, path, usable & (
                            context["active"][schema[path].owner] if schema[path].owner is not None else True) & (
                            old[schema[path].initialized_by]
                            if transition is not None and schema[path].initialized_by is not None else True)).items()}
            for path in proposed:
                if proposed[path].shape != old[path].shape:
                    raise ValueError("a transform changed a declared state shape")
            if domain.grouped and (not isinstance(result.value, dict) or tuple(result.value) != domain.names):
                raise ValueError("a proposal changed the declared group members")
            values = tuple(result.value.values()) if domain.grouped else (result.value,)
            finite = torch.ones_like(accepted) & result.valid
            for key, value in logical_proposed.items():
                finite = finite & ((~context["active"][schema[key].owner] if schema[key].owner is not None else False)
                                   | torch.isfinite(value).all())
            for member_index, (j, value) in enumerate(zip(member, values)):
                policy = self._policies[indices[j]]
                lr, decay = terminal[groups[j]]
                ready = result.ready & (result.member_ready[domain.names[member_index]]
                                        if result.member_ready is not None else True)
                if value.shape != point[j].shape:
                    raise ValueError("a proposal changed the declared parameter shape")

                def explicit(parameter, value, lr, decay):
                    return value.clone(memory_format=torch.contiguous_format)

                def update(parameter, value, lr, decay):
                    if self.parameter_encoding is not None and point[j].dtype != value.dtype:
                        # Reconstruct in the declared terminal precision before
                        # the policy; casting an earlier decode loses its residual.
                        parameter = torch.cond(parameter_valid[j],
                            lambda primary, auxiliary: self._parameter_codecs[indices[j]].decode(primary, auxiliary, value.dtype),
                            lambda primary, auxiliary: primary.to(dtype=value.dtype,
                                memory_format=torch.contiguous_format, copy=True),
                            (visible_point[j], parameter_auxiliary[j]))
                    else:
                        parameter = parameter.to(value.dtype)
                    return compiler.functional_call(policy, parameter, value, lr=lr,
                                                     weight_decay=decay).to(dtype=value.dtype,
                                                                           memory_format=torch.contiguous_format, copy=True)

                operands = (point[j].to(value.dtype), value, lr, decay)
                candidate = ((explicit if result.is_iterate else update)(*operands)
                             if isinstance(result.is_iterate, bool) else
                             torch.cond(result.is_iterate, explicit, update, operands))
                finite = finite & ((~active[j]) | (~ready) | torch.isfinite(candidate).all())
                if self.parameter_encoding is not None:
                    keys = tuple(self._parameter_codecs[indices[j]].auxiliary)

                    def encode(value, primary, *auxiliary):
                        encoded, updated = self._parameter_codecs[indices[j]].encode(value, primary, dict(zip(keys, auxiliary)))
                        return (encoded, *(updated[key] for key in keys))

                    output = torch.cond(usable & active[j] & ready, encode,
                        lambda value, *storage: tuple(part.clone(memory_format=torch.contiguous_format) for part in storage),
                        (candidate, visible_point[j], *(parameter_auxiliary[j][key] for key in keys)))
                    candidate = output[0]
                    encoded_parameters[j] = {f"@parameter/@{key}": value for key, value in zip(keys, output[1:])}
                    encoded_parameters[j].update({"@parameter/reference": candidate,
                                                   "@parameter/epoch": configs[j]["@parameter_encoding"]})
                    for value in output:
                        finite = finite & ((~active[j]) | (~ready) | torch.isfinite(value).all())
                else:
                    candidate = candidate.to(visible_point[j].dtype)
                    finite = finite & ((~active[j]) | (~ready) | torch.isfinite(candidate).all())
                new_parameters[j], update_masks[j] = candidate, ready & events[i]
            for path, spec in schema.items():
                for key in spec.storage_specs(p, path):
                    finite = finite & ((~context["active"][spec.owner] if spec.owner is not None else False)
                                       | torch.isfinite(proposed[key]).all())
            numeric_ok = numeric_ok & ((~events[i]) | finite)
            new_states.append(proposed)
            domain_ready.append(result.ready & (torch.stack(tuple(result.member_ready.values())).any()
                                                if result.member_ready is not None else True))

        if mesh is not None:
            numeric_ok = agree(numeric_ok, mesh)
        commit = accepted & numeric_ok
        if base_parameters is not None:
            # Restore every trial point before updates can touch overlapping storage.
            for p, base in zip(parameters, base_parameters):
                compiler.store(p, base)
        for i, (p, candidate, ready) in enumerate(zip(parameters, new_parameters, update_masks)):
            applied = commit & active[i] & ready
            p.copy_(torch.where(applied, candidate, p))
            for path, value in encoded_parameters.get(i, {}).items():
                compiler.store(states[i][path], torch.where(applied, value, states[i][path]))
        for old, proposed, event, ready in zip(domain_states, new_states, events, domain_ready):
            observed = commit & event
            for path in proposed:
                compiler.store(old[path], torch.where(observed, proposed[path], old[path]))
            if transition is None:
                old["@updates"].add_((observed & ready).to(torch.int64))
                old["@initialized"].logical_or_(observed)
        for target, saved in restore_buffers:
            compiler.store(target, saved)
        return commit, (~accepted).to(torch.float32), accepted & ~numeric_ok

    @torch.no_grad()
    def step(self, closure=None, *, loss=None, observations=None, scaler=None, grad_scaler=None):
        if self._evaluation_pending:
            raise RuntimeError("nested optimizer steps cannot commit an evaluation transaction")
        if not self.training and any(getattr(domain.recipe, "has_transition", False) for domain in self._domains):
            raise RuntimeError("call train() before stepping an optimizer with persistent evaluation iterates")
        if self._mesh is not None and (loss is not None or self.program is not None):
            raise NotImplementedError("distributed evaluation programs are not yet supported")
        if scaler is not None and grad_scaler is not None:
            raise ValueError("pass scaler or grad_scaler, not both")
        scaler = scaler if scaler is not None else grad_scaler
        if loss is not None or self.program is not None:
            if closure is not None or observations is not None or loss is None:
                raise ValueError("evaluation programs require loss= and own their observations")
            self._check_binding()
            return evaluate_step(self, loss, scaler)
        return self._ordinary_step(closure, observations=observations, grad_scaler=scaler)

    @torch.no_grad()
    def _ordinary_step(self, closure=None, *, observations=None, grad_scaler=None,
                       base_parameters=None, parameter_targets=None, restore_buffers=(), extra_overflows=(),
                       transition=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        configs, terminal = self._check_binding()
        if not self._evaluation_pending:
            self._check_parameter_mutations()
        activity = [p.grad is not None if transition is None else getattr(recipe, "has_transition", False)
                    for p, recipe in zip(self._parameters, self._recipes)]
        _validate_parameter_writes(self._parameters, activity)
        device = self._parameters[0].device
        gradient_scale, observation_scale, overflows = (amp_inputs(self, grad_scaler, device) if transition is None else
                                                       (torch.ones((), device=device), torch.ones((), device=device), ()))
        active = torch.tensor(activity, dtype=torch.bool, device=device)
        gradients = tuple(p.grad.resolve_neg() if p.grad is not None and transition is None else self.inactive_slot(i)
                          for i, p in enumerate(self._parameters))
        parameters = []
        for i, p in enumerate(self._parameters):
            if activity[i]:
                target = p
            elif parameter_targets is not None:
                # A program may need to restore a parameter missing from its trial gradient.
                target = parameter_targets[i]
            else:
                target = self.inactive_slot(i, parameter=True)
            parameters.append(target)
        parameters = tuple(parameters)
        # Read and write bindings stay disjoint as activity changes. Inactive
        # recipes read the live point inside the phase without mutating its version.
        sources = tuple(self.inactive_slot(i, parameter=True) if target is p else p
                        for i, (p, target) in enumerate(zip(self._parameters, parameters)))
        for p, g in zip(self._parameters, gradients):
            if g.layout != torch.strided or g.shape != p.shape or g.device != p.device:
                raise ValueError("gradients must match the bound dense parameter layout and device")
        if self.recipe.needs_observations and transition is None:
            if observations is None:
                if self._observer is None:
                    raise ValueError("this recipe requires model registration or explicit contribution operators")
                observations = self._observer.bind()
            missing = [name for name, p, recipe, present in zip(
                self._identities, self._parameters, self._recipes, activity)
                if present and recipe.needs_observations and observations.get(p) is None]
            if missing:
                raise ValueError(f"missing contribution operator for active parameters: {', '.join(missing)}")
            bound_observations = tuple(observations.get(p, DenseContributions(p.new_empty((0, *p.shape))))
                                       if recipe.needs_observations else None
                                       for p, recipe in zip(self._parameters, self._recipes))
        else:
            if observations is not None:
                raise ValueError("this recipe does not consume observations")
            bound_observations = (None,) * len(self._parameters)
        if self.parameter_encoding is not None:
            configs = tuple({**config, "@parameter_encoding": self._parameter_epochs[id(p)]}
                            for config, p in zip(configs, self._parameters))
        try:
            if self.recipe.needs_observations and transition is None:
                bound_observations = bind_observations(bound_observations)
            self.last_step_accepted, self._last_found_inf, self.last_numerical_failure = self._phase(parameters, gradients,
                                                 tuple(self.state[p] for p in self._parameters), active,
                                                 bound_observations, configs, terminal,
                                                 gradient_scale, observation_scale, (*overflows, *extra_overflows),
                                                 base_parameters, restore_buffers, parameter_sources=sources,
                                                 transition=transition)
            if transition is None:
                record_amp_result(self, grad_scaler, self._last_found_inf)
        finally:
            self._remember_parameters()
            if self._observer is not None:
                self._observer.clear()
        return loss

    @torch.no_grad()
    def train(self, mode=True):
        if not isinstance(mode, bool):
            raise TypeError("training mode must be boolean")
        if self._evaluation_pending or (self._observer is not None and self._observer.pending):
            raise RuntimeError("persistent mode changes require a completed evaluation and observation window")
        if mode != self.training:
            if any(getattr(domain.recipe, "has_transition", False) for domain in self._domains):
                self._ordinary_step(transition=mode)
                if not self.last_step_accepted:
                    raise RuntimeError("persistent-mode transition failed; parameters, history and training mode were retained")
            self.training = mode
        return self

    def eval(self):
        return self.train(False)

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        if self._observer is not None:
            self._observer.clear()

    def examples(self, identities):
        """Declare stable atom identities for repeated pieces across model forwards."""
        if self._observer is None:
            raise ValueError("example identities require a registered observation producer")
        return self._observer.examples(identities)

    def close(self):
        if self._observer is not None:
            self._observer.close()

    def state_dict(self):
        if self._evaluation_pending:
            raise RuntimeError("resumable checkpoints require a completed evaluation program")
        if self._observer is not None and self._observer.pending:
            raise RuntimeError("resumable checkpoints require a completed observation window")
        self._check_binding()
        self._check_parameter_mutations()
        result = super().state_dict()
        if self.parameter_encoding is not None:
            epochs = torch.stack([self._parameter_epochs[id(p)] for p in self._parameters])
            # Checkpoints contain completed tensors, not asynchronous collective wrappers.
            result["heavyball_parameter_epochs"] = epochs if self._mesh is None else placement_reduce(epochs, "sum", self._mesh).clone()
        result["heavyball_training"] = self.training
        result["heavyball"] = {"version": 4, "parameters": self._identities,
                               "domains": [(domain.identity, domain.names) for domain in self._domains],
                               "parameter_policy": f"{self.parameter_policy.__module__}.{self.parameter_policy.__qualname__}",
                               "parameter_encoding": None if self.parameter_encoding is None else self.parameter_encoding.describe(),
                               "program": None if self.program is None else _checkpoint_config(self.program.describe()),
                               "observations": None if self._observer is None else _checkpoint_config(self._observer.describe()),
                               "recipe": _checkpoint_config(self.recipe.describe()),
                               "schemas": [{path: {"kind": spec.kind, "shape": spec.shape_for(p),
                                                    "dtype": str(spec.dtype_for(p)), "version": spec.version, "owner": spec.owner,
                                                    "initialized_by": spec.initialized_by,
                                                    "initial": _checkpoint_config(initializer_identity(spec.initial)),
                                                    "encoding": None if spec.encoding is None else spec.encoding.describe()}
                                            for path, spec in schema.items()}
                                           for p, schema in zip(self._schema_parameters, self._schemas)],
                               "storage_schemas": [{path: {"shape": spec.shape_for(model if path.startswith("@parameter/") else p),
                                                          "dtype": str(spec.dtype_for(model if path.startswith("@parameter/") else p)),
                                                          "kind": spec.kind, "version": spec.version}
                                                    for path, spec in schema.items()}
                                                   for model, p, schema in zip(self._parameters, self._schema_parameters, self._storage_schemas)]}
        placement = owner_checkpoint(self)
        if placement is not None:
            result["heavyball_execution"] = placement
        return result

    def load_state_dict(self, state_dict):
        records, transfers, error = [], [], None
        try:
            if self._observer is not None and self._observer.pending:
                raise RuntimeError("restore requires a completed observation window")
            metadata = state_dict.get("heavyball", {})
            training = state_dict.get("heavyball_training", True)
            if not isinstance(training, bool):
                raise ValueError("checkpoint training mode must be boolean")
            expected = self.state_dict()
            if metadata != expected["heavyball"]:
                raise ValueError("checkpoint algorithm, logical identity/order, or state schema does not match")
            if state_dict.get("heavyball_execution") != expected.get("heavyball_execution"):
                raise ValueError("owner checkpoints currently require the same explicit mesh and owner assignment")
            saved_groups = state_dict["param_groups"]
            if self.parameter_encoding is not None:
                saved_epochs = state_dict.get("heavyball_parameter_epochs")
                if (not isinstance(saved_epochs, torch.Tensor) or saved_epochs.dtype != torch.int64
                        or saved_epochs.shape != (len(self._parameters),) or saved_epochs.is_meta):
                    raise ValueError("checkpoint parameter encoding epochs do not match")
            if [len(g["params"]) for g in saved_groups] != [len(g["params"]) for g in self.param_groups]:
                raise ValueError("checkpoint parameter groups do not match")
            saved_ids = [key for group in saved_groups for key in group["params"]]
            for i, (p, key) in enumerate(zip(self._parameters, saved_ids)):
                previous, saved = self.state[p], state_dict["state"][key]
                if set(saved) != set(previous):
                    raise ValueError("checkpoint state fields do not match")
                for path, target in previous.items():
                    value = saved[path]
                    if not isinstance(value, torch.Tensor) or value.shape != target.shape or value.dtype != target.dtype:
                        raise ValueError(f"checkpoint state shape/dtype mismatch: {path}")
                    if value.is_meta or value.layout != target.layout:
                        raise ValueError(f"checkpoint state requires materialized matching-layout tensors: {path}")
                    if isinstance(value, DTensor):
                        if self._mesh is not None and value.device_mesh != self._mesh:
                            raise ValueError("restore DTensor checkpoints onto the current mesh before loading optimizer state")
                        if self._owner_plan is not None and (i, path) in self._owner_plan["homes"]:
                            raise ValueError("owner-local histories require ordinary full tensors, not DTensor checkpoint fields")
                    if self._owner_plan is None or (i, path) not in self._owner_plan["homes"]:
                        transfers.append((self._identities[i], path, checkpoint_layout(value), checkpoint_layout(target)))
                records.append((previous, saved))
        except Exception as failure:
            error = failure
        # Metadata consensus precedes any collective transfer or history store.
        if self._mesh is not None:
            checkpoint_consensus(error, tuple(transfers), self._mesh, self._parameters[0].device)
        elif error is not None:
            raise error
        loaded = [{path: restore_state(saved[path], target, self._mesh) for path, target in previous.items()}
                  for previous, saved in records]
        for i, (p, values) in enumerate(zip(self._parameters, loaded)):
            self.state[p] = values
            if self.parameter_encoding is not None:
                self._parameter_epochs[id(p)].fill_(1)
            if self.parameter_encoding is not None and "@parameter/epoch" in values:
                values["@parameter/epoch"].copy_(torch.where(values["@parameter/epoch"] == saved_epochs[i].to(p.device),
                    self._parameter_epochs[id(p)] * (1 if self._mesh is None else self._mesh.size()),
                    torch.zeros_like(values["@parameter/epoch"])))
        for group, saved in zip(self.param_groups, saved_groups):
            group.update(copy.deepcopy({key: value for key, value in saved.items() if key != "params"}))
        self.training = training
        self._remember_parameters()

    def explain(self):
        ownership = owner_checkpoint(self)
        coupled_policies = [i for i, (policy, domain) in enumerate(zip(self._policies, self._domain_for_parameter))
                            if policy is not (getattr(domain.recipe, "parameter_policy", None) or self.parameter_policy)]
        coupled_codecs = [i for i, codec in enumerate(self._parameter_codecs) if codec is not self.parameter_encoding]
        coupled_history_codecs = {domain.identity: [path for path, spec in self._physical_schemas[domain.indices[0]].items()
            if spec.encoding is not self._schemas[domain.indices[0]][path].encoding] for domain in self._domains}
        homes = {} if self._owner_plan is None else self._owner_plan["homes"]
        logical_bytes = []
        for i, (p, point, schema) in enumerate(zip(self._parameters, self._schema_parameters, self._storage_schemas)):
            size = 9 if self._domain_for_parameter[i].indices[0] == i else 0
            for path, spec in schema.items():
                parameter = p if path.startswith("@parameter/") else point
                size += math.prod(spec.shape_for(parameter)) * torch.empty((), device="meta", dtype=spec.dtype_for(parameter)).element_size()
            logical_bytes.append(size)
        scratch = []
        for gradient, parameter in zip(self._dummy, self._dummy_parameters):
            buffers = [value.to_local() if isinstance(value, DTensor) else value
                       for value in (gradient, parameter) if value is not None]
            scratch.append(sum({value.untyped_storage()._cdata: value.untyped_storage().nbytes()
                                for value in buffers}.values()))
        return {"architecture": "HeavyBall 4", "recipe": _checkpoint_config(self.recipe.describe()),
                "bound_recipes": [_checkpoint_config(recipe.describe()) for recipe in self._recipes],
                "parameters": [{"identity": name, "shape": tuple(p.shape), "dtype": str(p.dtype),
                                "binding_scratch_bytes": scratch[i],
                                "history_owners": {path: self._owner_plan["ranks"][owner]
                                                   for (index, path), owner in homes.items() if index == i},
                                "state_bytes": sum((value.to_local() if isinstance(value, DTensor) else value).numel()
                                                   * value.element_size() for value in self.state[p].values()),
                                "logical_state_bytes": logical_bytes[i],
                                "state_placement": {path: tuple(map(str, value.placements)) if isinstance(value, DTensor)
                                                    else "owner" if (i, path) in homes
                                                    else "replicated" if self._mesh is not None else "local"
                                                    for path, value in self.state[p].items()}}
                               for i, (name, p) in enumerate(zip(self._identities, self._parameters))],
                "compilation": {"fullgraph": True, "dynamic": False, "mode": compiler.MODE},
                "placement": ("local" if self._mesh is None else
                              {"strategy": "owners" if ownership is not None else "occurrences" if any(self._coupled_occurrences.values()) or any(coupled_history_codecs.values()) or coupled_policies or coupled_codecs else "shard_local" if all(self._shard_local) else "replicated_compute",
                               "coupled_occurrences": self._coupled_occurrences,
                               "unproved_shape_inference": self._placement_inference,
                               "coupled_parameter_policies": coupled_policies,
                               "coupled_parameter_codecs": coupled_codecs,
                               "coupled_history_codecs": coupled_history_codecs,
                               "owner_mesh": None if ownership is None else ownership["ranks"],
                               "owners": None if ownership is None else ownership["occurrences"],
                               "owner_cost_estimates": None if ownership is None else {
                                   "fields": ("persistent_bytes", "recurring_work_proxy", "refresh_work_proxy", "workspace_proxy"),
                                   "per_owner": self._owner_plan["balance"], "status": "analytical, not hardware-qualified"},
                               "parameter_execution": ["model_local" if local else "owner" if ownership is not None else "replicated_compute"
                                                       for local in self._shard_local],
                               "mesh_shape": tuple(self._mesh.shape),
                               "model_placements": [tuple(map(str, p.placements)) for p in self._parameters]}),
                "observation_partition": "weighted examples" if self.recipe.needs_observations else None,
                "binding_scratch_bytes": sum(scratch),
                "peak_bytes": None, "peak_estimate_status": "lifetime planner not yet qualified"}


def _named_optimizer(name, recipe, lr, weight_decay=0.):
    recipe_parameters = inspect.signature(recipe).parameters
    lr = recipe_parameters["lr"].default if "lr" in recipe_parameters else lr
    parameters = [inspect.Parameter("params", inspect.Parameter.POSITIONAL_OR_KEYWORD),
                  inspect.Parameter("lr", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=lr),
                  inspect.Parameter("weight_decay", inspect.Parameter.KEYWORD_ONLY, default=weight_decay)]
    parameters.extend(parameter for key, parameter in recipe_parameters.items() if key != "lr")
    parameters.append(inspect.Parameter("execution", inspect.Parameter.KEYWORD_ONLY, default=None))
    signature = inspect.Signature(parameters)

    def initialize(self, *args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        config = dict(bound.arguments)
        params, rate, decay, execution = (config.pop(key) for key in ("params", "lr", "weight_decay", "execution"))
        if "lr" in recipe_parameters:
            config["lr"] = rate
        Optimizer.__init__(self, params, recipe(**config), lr=rate, weight_decay=decay, execution=execution)

    initialize.__name__ = "__init__"
    initialize.__qualname__ = f"{name}.__init__"
    initialize.__signature__ = signature.replace(parameters=[
        inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD), *parameters])
    return type(name, (Optimizer,), {"__init__": initialize, "__signature__": signature, "__module__": __name__,
                                    "__doc__": f"Named composition of {recipe.__module__}.{recipe.__name__}."})


SOLP = _named_optimizer("SOLP", solp, .003, .01)
KLSOAP = _named_optimizer("KLSOAP", klsoap, .003, .01)
HeavyKLSOAP = _named_optimizer("HeavyKLSOAP", heavy_klsoap, .003, .01)
KLShampoo = _named_optimizer("KLShampoo", klshampoo, .003, .01)
HeavyKLShampoo = _named_optimizer("HeavyKLShampoo", heavy_klshampoo, .003, .01)
HeavySOLP = _named_optimizer("HeavySOLP", heavy_solp, .003, .01)
SOAPNAdam = _named_optimizer("SOAPNAdam", soap_nadam, .003, .01)
HeavySOAPNAdam = _named_optimizer("HeavySOAPNAdam", heavy_soap_nadam, .003, .01)
SOAPAdEMAMix = _named_optimizer("SOAPAdEMAMix", soap_ademamix, .003, .01)
HeavySOAPAdEMAMix = _named_optimizer("HeavySOAPAdEMAMix", heavy_soap_ademamix, .003, .01)
RMSprop = _named_optimizer("RMSprop", rmsprop, .0025)
NAdam = _named_optimizer("NAdam", nadam, .002)
AdEMAMix = _named_optimizer("AdEMAMix", ademamix, .001)
UnscaledAdamW = _named_optimizer("UnscaledAdamW", unscaled_adamw, .0025)
ADOPT = _named_optimizer("ADOPT", adopt, .0025)
SignLaProp = _named_optimizer("SignLaProp", sign_laprop, .0025)
Scion = _named_optimizer("Scion", scion, .0025)
AdamC = _named_optimizer("AdamC", adamc, .0025)
HyperBallAdamW = _named_optimizer("HyperBallAdamW", hyperball_adamw, .0025)
Muon = _named_optimizer("Muon", muon, .0025)
MuonAdamW = _named_optimizer("MuonAdamW", muon_adamw, .0025)
MuonLaProp = _named_optimizer("MuonLaProp", muon_laprop, .0025)
OrthoLaProp = _named_optimizer("OrthoLaProp", ortho_laprop, .0025)
LaPropOrtho = _named_optimizer("LaPropOrtho", laprop_ortho, .0025)


class AdamW(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, *, execution=None):
        super().__init__(params, adamw(betas=betas, eps=eps), lr=lr, weight_decay=weight_decay, execution=execution)


class SFAdamW(Optimizer):
    def __init__(self, params, lr=0.0025, betas=(0.9, 0.99), eps=1e-6, weight_decay=0., *,
                 warmup_steps=0, r=0., weight_lr_power=2., execution=None):
        super().__init__(params, sfadamw(betas=betas, eps=eps, warmup_steps=warmup_steps,
                                        r=r, weight_lr_power=weight_lr_power),
                         lr=lr, weight_decay=weight_decay, execution=execution)


class SAM(Optimizer):
    def __init__(self, params, *, base=None, lr=1e-3, weight_decay=0.0, rho=0.05,
                 adaptive=False, eta=0.0, contributions=None):
        super().__init__(params, adamw() if base is None else base, lr=lr, weight_decay=weight_decay,
                         contributions=contributions, program=sam(rho=rho, adaptive=adaptive, eta=eta))


class SGD(Optimizer):
    def __init__(self, params, lr=1e-3, beta=0.9, weight_decay=0.0, *, execution=None):
        super().__init__(params, sgd(beta=beta), lr=lr, weight_decay=weight_decay, execution=execution)


class LaProp(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, *, execution=None):
        super().__init__(params, laprop(betas=betas, eps=eps), lr=lr, weight_decay=weight_decay, execution=execution)


class PSGDLRA(Optimizer):
    def __init__(self, params, lr=.001, beta=.9, weight_decay=0., *, rank=None, precond_lr=.1,
                 preconditioner_update_probability=None, precond_init_scale=None, momentum_into_precond_update=True,
                 delayed=False, seed=0, eps=1e-8, update_clipping=True, execution=None):
        if not isinstance(update_clipping, bool):
            raise TypeError("update_clipping must be a static boolean")
        recipe = chain(debiased_momentum(beta=beta), psgd_lra(
            rank=rank, precond_lr=precond_lr, preconditioner_update_probability=preconditioner_update_probability,
            precond_init_scale=precond_init_scale, momentum_into_precond_update=momentum_into_precond_update,
            delayed=delayed, seed=seed, eps=eps), *((trust_region(),) if update_clipping else ()))
        super().__init__(params, recipe, lr=lr, weight_decay=weight_decay, execution=execution)


class TrueGrad(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, contributions=Examples(), *, execution=None):
        super().__init__(params, truegrad(betas=betas, eps=eps), lr=lr, weight_decay=weight_decay,
                         contributions=contributions, execution=execution)


class SNAT(Optimizer):
    def __init__(self, params, lr=1e-3, damping=Relative(), weight_decay=0.0, contributions=Examples(), *,
                 dtype=torch.float64, solver="direct", max_iterations=128, rtol=None, atol=0., execution=None):
        super().__init__(params, snat(damping=damping, dtype=dtype, solver=solver,
                                     max_iterations=max_iterations, rtol=rtol, atol=atol), lr=lr, weight_decay=weight_decay,
                         contributions=contributions, execution=execution)


class SOAP(Optimizer):
    def __init__(self, params, lr=3e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, *,
                 inner=None, refresh=None, shampoo_beta=0.95, axes=None, precondition_1d=False,
                 method="qr", iterations=1, max_precond_dim=2048, contributions=None, execution=None):
        recipe = soap(inner=inner, betas=betas, eps=eps, refresh=refresh or Every(10),
                      beta=shampoo_beta, axes=axes, precondition_1d=precondition_1d,
                      method=method, iterations=iterations, max_precond_dim=max_precond_dim)
        super().__init__(params, recipe, lr=lr, weight_decay=weight_decay, contributions=contributions, execution=execution)


class HeavySOAP(Optimizer):
    def __init__(self, params, lr=3e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, *,
                 inner=None, refresh=None, shampoo_beta=0.95, axes=None, precondition_1d=False,
                 method="qr", iterations=1, max_precond_dim=2048, contributions=None, execution=None):
        recipe = heavysoap(inner=inner, betas=betas, eps=eps, refresh=refresh or Every(10),
                           beta=shampoo_beta, axes=axes, precondition_1d=precondition_1d,
                           method=method, iterations=iterations, max_precond_dim=max_precond_dim)
        super().__init__(params, recipe, lr=lr, weight_decay=weight_decay, contributions=contributions, execution=execution)
