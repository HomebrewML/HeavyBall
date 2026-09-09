"""Public tensor transforms and explicit composition, with occurrence-owned state."""

import functools
import inspect
import math
from dataclasses import dataclass, replace
from typing import NamedTuple

import torch
from torch.utils._pytree import tree_flatten, tree_leaves, tree_map, tree_unflatten

from . import numerics
from .compiler import functional_call
from .observations import Absolute, Relative, snat_direction
from .state import RMS, Scalar, Vector, prepare_operation


def apply_recipe(recipe, direction, state, configs, context, path="recipe"):
    from .distributed import Coupled
    from .domains import BoundMap
    from .geometry import InFrame

    if type(recipe) not in (Chain, WeightedSum, Graft, BoundMap, InFrame, Coupled):
        state = prepare_operation(recipe.schema(path), direction, state, context)
    return recipe.apply(direction, state, configs, context, path)


def transition_recipe(recipe, parameter, state, configs, context, training, path="recipe"):
    state = prepare_operation(recipe.schema(path), parameter, state, context)
    return recipe.transition(parameter, state, configs, context, training, path)


@dataclass(frozen=True)
class Proposal:
    """Functional effects: application candidates and observation fallbacks.

    Supply exactly one of direction or iterate. ``state`` contains every declared
    application candidate; ``retained`` overrides fields accepted even when the
    final composition is unready. Omitted fallbacks retain the input history.
    Explicit iterates bypass learning-rate and decay arithmetic, including at lr=0.
    ``valid=False`` rejects the whole optimizer window, even if a later transform
    returns a finite or unready result. It reports a numerical outcome, not seeding.
    """

    direction: object = None
    state: object = None
    ready: object = True
    retained: object = None
    iterate: object = None
    valid: object = True


class _Result(NamedTuple):
    value: object
    state: dict
    ready: object
    retained: dict
    is_iterate: object
    member_ready: object = None
    valid: object = True


def decoupled_update(parameter, direction, *, lr, weight_decay):
    """Default parameter policy; explicit iterates bypass this arithmetic."""
    return numerics.add_scaled(direction, -lr, numerics.scale(parameter, 1 - lr * weight_decay))


decoupled_update.shard_local = True


@dataclass(frozen=True)
class Transform:
    function: object
    states: dict
    config: dict
    context: tuple = ()
    stateful: bool = True
    version: int = 1
    shard_local: bool = False
    static: tuple = ()
    transition_function: object = None
    output_dtype: object = None
    validate_function: object = None
    collection: bool = False

    @property
    def has_transition(self):
        return self.transition_function is not None

    @property
    def shared_context(self):
        return self.context

    def transition(self, parameter, state, configs, context, training, path="recipe"):
        action = replace(self, function=self.transition_function, context=("training",), stateful=True)
        return apply_recipe(action, parameter, state, configs, {**context, "training": training}, path)

    def bind(self, parameter):
        if self.validate_function is not None:
            self.validate_function(self.config, parameter)
        return self

    def result_dtype(self, dtype):
        return self.output_dtype or dtype

    def schema(self, path="recipe"):
        return {f"{path}/{name}": spec for name, spec in self.states.items()}

    def configurations(self, path="recipe"):
        return {path: {key: value for key, value in self.config.items() if key not in self.static}}

    def apply(self, direction, state, configs, context, path="recipe"):
        local = {name: state[f"{path}/{name}"] for name in self.states}
        kwargs = {key: self.config[key] for key in self.static}
        kwargs.update(configs[path])
        kwargs.update({name: context[name] for name in self.context})
        def evaluate(direction, local):
            prototype = tree_leaves(direction)[0]
            result = (self.function(direction, local, **kwargs) if self.stateful else
                      self.function(direction, **kwargs))
            if not isinstance(result, Proposal):
                output, updated = result if self.stateful else (result, {})
                result = Proposal(direction=output, state=updated)
            if (result.direction is None) == (result.iterate is None):
                raise ValueError("a proposal requires exactly one direction or explicit iterate")
            updated = {} if result.state is None else result.state
            if set(updated) != set(self.states):
                raise ValueError("a transform must return exactly its declared state fields")
            fallback = {} if result.retained is None else result.retained
            if not set(fallback) <= set(self.states):
                raise ValueError("proposal fallbacks must name declared state fields")
            for values in (updated, fallback):
                if any(value.shape != local[name].shape for name, value in values.items()):
                    raise ValueError("a proposal changed a declared state shape")
            output = result.direction if result.iterate is None else result.iterate
            if self.output_dtype is not None and any(value.dtype != self.output_dtype for value in tree_leaves(output)):
                raise ValueError("a transform result does not match its declared output_dtype")
            # Nested conditional capture requires independent, matching-layout outputs.
            def independent(values):
                return {name: value.clone(memory_format=torch.contiguous_format)
                        for name, value in values.items()}

            if not isinstance(result.ready, bool) and not (
                    isinstance(result.ready, torch.Tensor) and result.ready.dtype == torch.bool):
                raise ValueError("proposal readiness must be a scalar boolean")
            ready = torch.as_tensor(result.ready, dtype=torch.bool, device=prototype.device).clone()
            if ready.ndim != 0:
                raise ValueError("proposal readiness must be a scalar boolean")
            if not isinstance(result.valid, bool) and not (
                    isinstance(result.valid, torch.Tensor) and result.valid.dtype == torch.bool and result.valid.ndim == 0):
                raise ValueError("proposal validity must be a scalar boolean")
            valid = torch.as_tensor(result.valid, dtype=torch.bool, device=prototype.device).clone()
            output = tree_map(lambda value: value.clone(memory_format=torch.contiguous_format), output)
            return _Result(output,
                           independent(updated), ready, independent({**local, **fallback}),
                           result.iterate is not None, valid=valid)

        result = functional_call(evaluate, direction, local)
        return _Result(result.value, {**state, **{f"{path}/{name}": value for name, value in result.state.items()}},
                       result.ready, {**state, **{f"{path}/{name}": value for name, value in result.retained.items()}},
                       result.is_iterate, valid=result.valid)

    @property
    def needs_observations(self):
        return "observation" in self.context

    def describe(self):
        return {"transform": f"{self.function.__module__}.{self.function.__qualname__}", "version": self.version,
                "transition": (None if self.transition_function is None else
                               f"{self.transition_function.__module__}.{self.transition_function.__qualname__}"),
                "config": self.config, "static": self.static, "output_dtype": str(self.output_dtype),
                "collection": self.collection,
                "state": {name: spec.kind for name, spec in self.states.items()}}


def transform(function=None, *, state=None, version=1, shard_local=False, static=(), transition=None, output_dtype=None,
              validate=None, collection=False):
    """Decorate one tensor function; numerical config becomes runtime tensor cells.

    Optional observation, gradient, parameter, active, update_clock, lr and
    weight_decay arguments request those inputs. reduce(values, operation) combines
    named scalar contributions over logical members, counting replicas once;
    a parameter-local transform supplies one scalar. Operations are sum/max,
    and callers supply the appropriate identity for empty local coordinates.
    Return Proposal for seed-only
    effects or explicit iterates; ordinary (direction, state) remains supported.
    An ordinary stateless callable can also be passed directly to chain().
    static names structural options, such as axes and iteration counts.
    shard_local=True asserts that parameter-shaped initialization and updates
    commute with slicing when using declared logical reductions, and scalar
    histories/readiness agree even on empty shards.
    transition(parameter, state, *, training, **config) returns a Proposal with
    an explicit iterate for gradient-independent train/eval transitions.
    output_dtype declares changed result precision for conditional wrappers;
    ordinary composition preserves actual result dtypes without this declaration.
    collection=True receives all selected named tensors and owns shared history;
    ordinary transforms map over members when composed with a collection operation.
    """
    if not isinstance(shard_local, bool):
        raise TypeError("shard_local must be a static boolean")
    if not isinstance(collection, bool):
        raise TypeError("collection must be a static boolean")
    if output_dtype is not None and (not isinstance(output_dtype, torch.dtype) or not output_dtype.is_floating_point):
        raise TypeError("output_dtype must be a floating torch dtype")

    def decorate(fn):
        signature = inspect.signature(fn)
        names = tuple(signature.parameters)
        stateful = len(names) > 1 and names[1] == "state"
        if state and not stateful:
            raise TypeError("stateful transforms receive (direction, state, ...)")
        context = tuple(name for name in ("observation", "gradient", "parameter", "active", "update_clock",
                                         "lr", "weight_decay", "reduce") if name in names)
        public = signature.replace(parameters=[p for name, p in signature.parameters.items()
                                               if name not in (*names[:2 if stateful else 1], *context)])
        if isinstance(static, str) or any(name not in public.parameters for name in static):
            raise ValueError("static must name configuration arguments")

        @functools.wraps(fn)
        def factory(**kwargs):
            bound = public.bind(**kwargs)
            bound.apply_defaults()
            if validate is not None:
                validate(bound.arguments, None)
            return Transform(fn, dict(state or {}), dict(bound.arguments), context, stateful, version, shard_local,
                             tuple(static), transition, output_dtype, validate, collection)

        factory.__signature__ = public
        return factory

    return decorate(function) if function is not None else decorate


def _recipe(value):
    if hasattr(value, "bind"):
        return value
    if callable(value):
        return transform(value)()
    raise TypeError("a recipe must be a transform, composition, or stateless tensor function")


@dataclass(frozen=True)
class Chain:
    children: tuple

    @property
    def collection(self):
        return any(getattr(child, "collection", False) for child in self.children)

    @property
    def shared_context(self):
        return tuple({name for child in self.children for name in getattr(child, "shared_context", ())})

    def result_dtype(self, dtype):
        for child in self.children:
            dtype = child.result_dtype(dtype) if hasattr(child, "result_dtype") else dtype
        return dtype

    @property
    def has_transition(self):
        return any(getattr(child, "has_transition", False) for child in self.children)

    def transition(self, parameter, state, configs, context, training, path="recipe"):
        index, child = next((i, child) for i, child in enumerate(self.children)
                            if getattr(child, "has_transition", False))
        return transition_recipe(child, parameter, state, configs, context, training, f"{path}/{index}")

    @property
    def parameter_policy(self):
        policies = [getattr(child, "parameter_policy", None) for child in self.children]
        policies = [policy for policy in policies if policy is not None]
        if any(policy is not policies[0] for policy in policies):
            raise ValueError("composition has conflicting parameter policies")
        return policies[0] if policies else None

    @property
    def shard_local(self):
        return all(getattr(child, "shard_local", False) is True for child in self.children)

    def bind(self, parameter):
        if sum(getattr(child, "has_transition", False) for child in self.children) > 1:
            raise ValueError("a domain cannot have conflicting persistent-mode writers")
        if isinstance(self, (WeightedSum, Graft)) and self.has_transition:
            raise ValueError("direction-only branches cannot carry persistent-mode iterates")
        return replace(self, children=tuple(child.bind(parameter) for child in self.children))

    def schema(self, path="recipe"):
        return {key: value for i, child in enumerate(self.children)
                for key, value in child.schema(f"{path}/{i}").items()}

    def configurations(self, path="recipe"):
        return {key: value for i, child in enumerate(self.children)
                for key, value in child.configurations(f"{path}/{i}").items()}

    def parameter_configurations(self, path="recipe"):
        return tuple(key for i, child in enumerate(self.children)
                     for key in (child.parameter_configurations(f"{path}/{i}")
                                 if hasattr(child, "parameter_configurations") else ()))

    def configurations_for(self, name, path="recipe"):
        return {key: value for i, child in enumerate(self.children)
                for key, value in (child.configurations_for(name, f"{path}/{i}")
                                   if hasattr(child, "configurations_for") else child.configurations(f"{path}/{i}")).items()}

    def _children(self, direction, state, configs, context, path, *, feed):
        """Run each child once. feed=True passes each output on; otherwise every child sees `direction`."""
        prototype = tree_leaves(direction)[0]
        outputs, ready, retained, value = [], prototype.new_ones((), dtype=torch.bool), dict(state), direction
        is_iterate = False
        member_ready = None
        valid = True
        for i, child in enumerate(self.children):
            if feed:
                if isinstance(is_iterate, bool):
                    if is_iterate:
                        raise ValueError("an explicit iterate must be the final chain output")
                else:
                    torch._assert_async(~is_iterate, "an explicit iterate must be the final chain output")
            result = apply_recipe(child, value if feed else direction, state, configs, context, f"{path}/{i}")
            value, state, is_iterate = result.value, result.state, result.is_iterate
            if not feed:
                if isinstance(is_iterate, bool):
                    if is_iterate:
                        raise ValueError("direction-only branches cannot return explicit iterates")
                else:
                    torch._assert_async(~is_iterate, "direction-only branches cannot return explicit iterates")
            retained.update({key: result.retained[key] for key in child.schema(f"{path}/{i}")})
            ready = ready & result.ready
            valid = valid & result.valid
            if result.member_ready is not None:
                member_ready = (result.member_ready if member_ready is None else
                                {name: member_ready[name] & flag for name, flag in result.member_ready.items()})
            outputs.append(value)
        return outputs, state, ready, retained, is_iterate, member_ready, valid

    def apply(self, direction, state, configs, context, path="recipe"):
        outputs, state, ready, retained, is_iterate, member_ready, valid = self._children(direction, state, configs, context, path, feed=True)
        return _Result(outputs[-1] if outputs else direction, state, ready, retained, is_iterate, member_ready, valid)

    @property
    def needs_observations(self):
        return any(child.needs_observations for child in self.children)

    def describe(self):
        return {"chain": [child.describe() for child in self.children]}


def chain(*children):
    return Chain(tuple(_recipe(child) for child in children))


@dataclass(frozen=True)
class WeightedSum(Chain):
    weights: tuple

    def result_dtype(self, dtype):
        for child in self.children:
            dtype = torch.promote_types(dtype, child.result_dtype(dtype) if hasattr(child, "result_dtype") else dtype)
        return dtype

    def configurations(self, path="recipe"):
        return {**super().configurations(path), f"{path}/weights": {"values": self.weights}}

    def configurations_for(self, name, path="recipe"):
        return {**super().configurations_for(name, path), f"{path}/weights": {"values": self.weights}}

    def apply(self, direction, state, configs, context, path="recipe"):
        outputs, state, ready, retained, is_iterate, member_ready, valid = self._children(direction, state, configs, context, path, feed=False)
        weights = configs[f"{path}/weights"]["values"]
        output = tree_map(torch.zeros_like, direction)
        for weight, value in zip(weights, outputs):
            output = tree_map(lambda a, b: a + numerics.scale(b, weight), output, value)
        return _Result(output, state, ready, retained, is_iterate, member_ready, valid)

    def describe(self):
        return {"weighted_sum": [child.describe() for child in self.children], "weights": self.weights}


def weighted_sum(*children, weights):
    if len(children) != len(weights) or not children:
        raise ValueError("weighted_sum needs one weight per nonempty branch")
    return WeightedSum(tuple(_recipe(child) for child in children), tuple(weights))


@dataclass(frozen=True)
class Graft(Chain):
    shard_local = False
    result_dtype = WeightedSum.result_dtype

    def apply(self, direction, state, configs, context, path="recipe"):
        (oriented, magnitude), state, ready, retained, is_iterate, member_ready, valid = self._children(
            direction, state, configs, context, path, feed=False)
        oriented_leaves, structure = tree_flatten(oriented)
        unit, _, _ = numerics.unit_and_scale(torch.cat([value.reshape(-1) for value in oriented_leaves]))
        _, scale, root = numerics.unit_and_scale(torch.cat([value.reshape(-1) for value in tree_leaves(magnitude)]))
        pieces = ((unit * root) * scale).split([value.numel() for value in oriented_leaves])
        output = tree_unflatten([piece.reshape_as(value) for piece, value in zip(pieces, oriented_leaves)], structure)
        return _Result(output, state, ready, retained, is_iterate, member_ready, valid)

    def describe(self):
        return {"graft": [child.describe() for child in self.children], "domain": "parameter"}


def graft(direction, magnitude):
    return Graft((_recipe(direction), _recipe(magnitude)))


def _ema_config(config, parameter):
    for beta in config.get("betas", (config.get("beta", 0.),)):
        if not isinstance(beta, torch.Tensor) and (not math.isfinite(beta) or not 0 <= beta < 1):
            raise ValueError("beta must be finite and lie in [0, 1)")
    eps = config.get("eps", 1.)
    if not isinstance(eps, torch.Tensor):
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("epsilon must be finite and positive")
        if parameter is not None:
            dtype = functools.reduce(torch.promote_types, (numerics.compute_dtype(p.dtype) for p in tree_leaves(parameter)))
            if eps > torch.finfo(dtype).max or eps < torch.finfo(dtype).tiny * torch.finfo(dtype).eps / 2:
                raise ValueError("epsilon must be finite and positive in the declared compute dtype")


@transform(state={"m": Vector()}, shard_local=True, validate=_ema_config)
def momentum(direction, state, *, beta=0.9):
    m = numerics.ema(state["m"], direction, beta)
    return m, {"m": m}


@transform(state={"m": Vector()}, shard_local=True, validate=_ema_config)
def sgd(direction, state, *, beta=0.9):
    """Heavy-ball momentum, distinct from the normalized EMA transform."""
    m = numerics.add_scaled(state["m"], beta, direction)
    return m, {"m": m}


@transform(version=2, state={"m": Vector(), "mass": Scalar()}, shard_local=True, validate=_ema_config)
def debiased_momentum(direction, state, *, beta=0.9):
    m, mass = numerics.normalized_mean(state["m"], direction, state["mass"], beta)
    return m, {"m": m, "mass": mass}


@transform(version=2, state={"r": RMS(), "mass": Scalar()}, shard_local=True, validate=_ema_config)
def rms(direction, state, *, beta=0.999, eps=1e-8):
    root, mass = numerics.normalized_rms(state["r"], direction, state["mass"], beta)
    return numerics.divide_by_sum(direction, root, eps.to(root.dtype)), {"r": root, "mass": mass}


_ADAM_STATE = {"m": Vector(), "r": RMS(), "mass1": Scalar(), "mass2": Scalar()}


def _adam(direction, state, root, betas, eps):
    beta1, beta2 = betas
    m, mass1 = numerics.normalized_mean(state["m"], direction, state["mass1"], beta1)
    r, mass2 = numerics.normalized_rms(state["r"], root, state["mass2"], beta2)
    return numerics.divide_by_sum(m, r, eps.to(r.dtype)), {
        "m": m, "r": r, "mass1": mass1, "mass2": mass2}


@transform(version=2, state=_ADAM_STATE, shard_local=True, validate=_ema_config)
def adamw(direction, state, *, betas=(0.9, 0.999), eps=1e-8):
    """Adam direction; the shared terminal applies decoupled parameter decay."""
    return _adam(direction, state, direction, betas, eps)


@transform(version=2, state=_ADAM_STATE, validate=_ema_config)
def truegrad(direction, state, *, observation, betas=(0.9, 0.999), eps=1e-8):
    return _adam(direction, state, observation.root_square_sum(), betas, eps)


@transform(version=2, state=_ADAM_STATE, shard_local=True, validate=_ema_config)
def laprop(direction, state, *, betas=(0.9, 0.999), eps=1e-8):
    scaled, variance = rms.__wrapped__(direction, {"r": state["r"], "mass": state["mass2"]}, beta=betas[1], eps=eps)
    update, mean = debiased_momentum.__wrapped__(scaled, {"m": state["m"], "mass": state["mass1"]}, beta=betas[0])
    return update, {"m": mean["m"], "r": variance["r"], "mass1": mean["mass"], "mass2": variance["mass"]}


def _initial_iterate(parameter):
    return parameter


def _schedule_free_mode(parameter, state, *, training, **config):
    value = (numerics.blend(state["x"], state["z"], state["beta1"])
             if training else state["x"])
    return Proposal(iterate=value, state=state)


def _schedule_free_config(config, parameter):
    _ema_config(config, parameter)
    for name in ("r", "weight_lr_power"):
        if not isinstance(config[name], torch.Tensor) and not math.isfinite(config[name]):
            raise ValueError("averaging exponents must be finite")
    steps = config["warmup_steps"]
    if not isinstance(steps, torch.Tensor) and (not math.isfinite(steps) or steps < 0 or steps != math.floor(steps)):
        raise ValueError("warmup_steps must be a nonnegative integer")


@transform(version=2, state={"x": Vector(initial=_initial_iterate), "z": Vector(initial=_initial_iterate),
                  "r": RMS(), "mass2": Scalar(), "weight_log_sum": Scalar(),
                  "has_weight": Scalar(dtype=torch.bool), "beta1": Scalar()},
           shard_local=True, transition=_schedule_free_mode, validate=_schedule_free_config)
def sfadamw(direction, state, *, parameter, update_clock, lr, weight_decay,
            betas=(0.9, 0.99), eps=1e-6, warmup_steps=0, r=0., weight_lr_power=2.):
    """Explicit averaged and fast iterates; mode changes use the same committer."""
    beta1, beta2 = betas
    eps = eps.to(direction.dtype)
    root, mass = numerics.normalized_rms(state["r"], direction, state["mass2"], beta2)
    scaled = direction / root.clamp_min(eps)
    step = update_clock.to(lr.dtype) + 1
    eta = lr * (step / torch.maximum(step, warmup_steps + 1))
    weighted = (eta > 0) | (weight_lr_power == 0)
    # Log weights preserve the averaging fraction when lr**power underflows.
    log_weight = weight_lr_power * torch.where(eta > 0, eta, torch.ones_like(eta)).log() + r * step.log()
    total = torch.where(state["has_weight"], torch.logaddexp(state["weight_log_sum"], log_weight), log_weight)
    c = torch.where(weighted, (log_weight - total).exp(), torch.zeros_like(total))
    update = scaled + numerics.scale(parameter, weight_decay)
    z = state["z"] - numerics.scale(update, eta)
    x = numerics.blend(state["x"], z, 1 - c, new_weight=c)
    return Proposal(iterate=numerics.blend(x, z, beta1),
                    state={"x": x, "z": z, "r": root, "mass2": mass,
                           "weight_log_sum": torch.where(weighted, total, state["weight_log_sum"]),
                           "has_weight": state["has_weight"] | weighted, "beta1": beta1})


def _snat_config(config, parameter):
    if not isinstance(config["damping"], (Relative, Absolute)):
        raise TypeError("SNAT damping must be Relative or Absolute")
    if config["dtype"] not in (torch.float32, torch.float64):
        raise ValueError("SNAT arithmetic requires float32 or float64")
    if config["solver"] not in ("direct", "cg"):
        raise ValueError("SNAT solver must be direct or cg")
    steps = config["max_iterations"]
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("SNAT max_iterations must be a positive integer")
    for name in ("rtol", "atol"):
        value = config[name]
        if not isinstance(value, torch.Tensor) and (not math.isfinite(value) or value < 0):
            raise ValueError("SNAT residual tolerances must be finite and nonnegative")


@transform(static=("dtype", "solver", "max_iterations"), validate=_snat_config)
def _snat(direction, *, observation, damping=Relative(), dtype=torch.float64,
          solver="direct", max_iterations=128, rtol=1e-10, atol=0.):
    value, valid, _, _ = snat_direction(observation, damping, damping_value=damping.value, dtype=dtype,
                                       solver=solver, max_iterations=max_iterations, rtol=rtol, atol=atol, return_info=True)
    return Proposal(direction=value, valid=valid)


def snat(*, damping=Relative(), dtype=torch.float64, solver="direct", max_iterations=128, rtol=None, atol=0.):
    rtol = (1e-5 if dtype == torch.float32 else 1e-10) if rtol is None else rtol
    return replace(_snat(damping=damping, dtype=dtype, solver=solver, max_iterations=max_iterations,
                         rtol=rtol, atol=atol), output_dtype=dtype)


@transform
def caution(direction, *, gradient, reference="gradient", domain="parameter"):
    if reference != "gradient" or domain != "parameter":
        raise ValueError("caution currently supports gradient reference over each logical parameter")
    keep = (direction.sign() == gradient.sign()) & (gradient != 0)
    count = keep.sum().clamp_min(1)
    return torch.where(keep, direction, torch.zeros_like(direction)) * (direction.numel() / count)


def _clip_config(config, parameter):
    maximum = config["maximum"]
    if not isinstance(maximum, torch.Tensor) and (not math.isfinite(maximum) or maximum <= 0):
        raise ValueError("maximum norm must be finite and positive")


@transform(validate=_clip_config, collection=True, shard_local=True)
def clip_norm(direction, *, reduce, maximum=1.0):
    leaves = tree_leaves(direction)
    dtype = functools.reduce(torch.promote_types, (value.dtype for value in leaves))
    values = tree_map(lambda value: value.to(dtype), direction)
    scale = reduce(tree_map(lambda value: value.abs().amax() if value.numel() else value.new_zeros(()), values), "max")
    divisor = torch.where(scale > 0, scale, torch.ones_like(scale))
    scaled = tree_map(lambda value: value / divisor, values)
    root = reduce(tree_map(lambda value: value.square().sum(), scaled), "sum").sqrt()
    safe_root = torch.where(root > 0, root, torch.ones_like(root))
    return tree_map(lambda value, part: torch.where(root > maximum / divisor, part / safe_root * maximum, value),
                    values, scaled)


@transform(shard_local=True)
def trust_region(direction):
    """HB3's smooth elementwise outgoing clip, with its fixed defaults."""
    value = direction / 1.5
    return (1.5 * (.1 * value.sign() * value.abs().log1p() + .9 * value.tanh())).clamp(-2, 2)
