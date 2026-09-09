"""Moving orthonormal frames around interchangeable tensor recipes."""

import math
from dataclasses import dataclass, replace

import torch

from . import numerics
from .adaptive import ademamix, floor_laprop, nadam_moments
from .compiler import functional_call
from .state import RMS, Scalar, StateSpec, Vector, prepare_operation
from .transforms import _ema_config, _recipe, _Result, adamw, apply_recipe, transform


@dataclass(frozen=True)
class Every:
    period: int
    clock: str = "observation"

    def __post_init__(self):
        if isinstance(self.period, bool) or not isinstance(self.period, int) or self.period < 1:
            raise ValueError("refresh period must be a positive integer")
        if self.clock not in ("observation", "parameter_update"):
            raise ValueError("frame refresh uses the observation or parameter_update clock")


@dataclass(frozen=True)
class DiagonalTransport:
    """Squared-overlap approximation for retained diagonal second moments."""


def axis_action(value, matrix, axis):
    return (value.movedim(axis, -1) @ matrix.to(value.dtype).T).movedim(-1, axis)


def project(value, bases, axes):
    for axis, basis in zip(axes, bases):
        value = axis_action(value, basis.transpose(-1, -2), axis)
    return value


def lift(value, bases, axes):
    for axis, basis in zip(axes, bases):
        value = axis_action(value, basis, axis)
    return value


def transport_rms(value, overlaps, axes):
    for axis, overlap in zip(axes, overlaps):
        if value.numel() == 0:
            continue
        value = numerics.diagonal_transport(value.movedim(axis, -1), overlap.to(value.dtype)).movedim(-1, axis)
    return value


@dataclass(frozen=True)
class PermutationTransport:
    """Upstream SOAP permutes diagonal history by the pre-QR eigenvalue order."""


@dataclass(frozen=True)
class FrameUpdate:
    state: dict
    ready: object
    valid: object = True


@dataclass(frozen=True)
class Frame:
    """Public coordinate lifecycle around a fitting transform.

    Fitting state follows accepted observations; its readiness controls inner
    application. Actions receive relative field names. Transport receives
    (value, StateSpec, old_frame, new_frame). ``order`` selects which frame is
    applied; both application candidates and observation fallbacks are transported.
    """

    fit: object
    project_action: object
    lift_action: object
    transport_action: object = None
    observation_action: object = None
    order: str = "before"

    def __post_init__(self):
        if self.order not in ("before", "after"):
            raise ValueError("frame order must be before or after application")

    def bind(self, parameter):
        return replace(self, fit=_recipe(self.fit).bind(parameter))

    @property
    def needs_observations(self):
        return _recipe(self.fit).needs_observations

    def schema(self, path):
        return self.fit.schema(path)

    def configurations(self, path):
        return self.fit.configurations(path)

    def describe(self):
        def name(action):
            return None if action is None else f"{action.__module__}.{action.__qualname__}"
        return {"frame": "functional", "fit": _recipe(self.fit).describe(), "order": self.order,
                "project": name(self.project_action), "lift": name(self.lift_action),
                "transport": name(self.transport_action), "observations": name(self.observation_action)}

    def validate(self, schema, parameter, policy):
        if self.transport_action is None and any(spec.kind != "invariant" for spec in schema.values()):
            raise ValueError("moving coordinate-dependent history requires a frame transport action")

    def advance(self, gradient, state, configs, context, path):
        result = apply_recipe(self.fit, gradient, state, configs, context, path)
        return FrameUpdate(result.state, result.ready, result.valid)

    def local(self, state, path):
        return {key[len(path) + 1:]: value for key, value in state.items()}

    def project(self, value, state, path):
        return functional_call(self.project_action, value, self.local(state, path))

    def lift(self, value, state, path):
        return functional_call(self.lift_action, value, self.local(state, path))

    def observation(self, value, state, path):
        if self.observation_action is None:
            raise ValueError("this frame needs an explicit observation coordinate action")
        return self.observation_action(value, self.local(state, path))

    def transport(self, value, spec, old, new, path, policy):
        if spec.kind == "invariant":
            return value.clone(memory_format=torch.contiguous_format)
        return functional_call(self.transport_action, value, spec, self.local(old, path), self.local(new, path))


@dataclass(frozen=True)
class InFrame:
    frame: object
    inner: object
    transport: object = None
    parameter_policy: object = None

    def bind(self, parameter):
        frame, inner = self.frame.bind(parameter), self.inner.bind(parameter)
        frame.validate(inner.schema(), parameter, self.transport)
        return replace(self, frame=frame, inner=inner)

    @property
    def needs_observations(self):
        return self.inner.needs_observations or getattr(self.frame, "needs_observations", False)

    shard_local = False

    def schema(self, path="recipe"):
        return {**self.inner.schema(f"{path}/inner"), **self.frame.schema(f"{path}/frame")}

    def configurations(self, path="recipe"):
        return {**self.inner.configurations(f"{path}/inner"), **self.frame.configurations(f"{path}/frame")}

    def result_dtype(self, dtype):
        return self.inner.result_dtype(dtype) if hasattr(self.inner, "result_dtype") else dtype

    def describe(self):
        policy = self.parameter_policy
        return {"in_frame": self.frame.describe(), "inner": self.inner.describe(),
                "transport": type(self.transport).__name__ if self.transport is not None else None,
                "parameter_policy": None if policy is None else f"{policy.__module__}.{policy.__qualname__}"}

    def apply(self, direction, state, configs, context, path="recipe"):
        inner_path, frame_path = f"{path}/inner", f"{path}/frame"
        schema = self.inner.schema(inner_path)
        state = prepare_operation(self.frame.schema(frame_path), context["gradient"], state, context)
        previous = {key: state[key].clone(memory_format=torch.contiguous_format) for key in self.frame.schema(frame_path)}
        fitted = self.frame.advance(context["gradient"], previous, configs, context, frame_path)
        if set(fitted.state) != set(previous):
            raise ValueError("a frame must return exactly its declared history fields")
        for key, value in fitted.state.items():
            if value.shape != previous[key].shape:
                raise ValueError("a frame changed a declared state shape")
        valid = torch.as_tensor(fitted.valid, dtype=torch.bool, device=direction.device)
        # Rejected fits cannot supply coordinates to projections or transports.
        fitted = FrameUpdate({key: torch.where(valid, value, previous[key]) for key, value in fitted.state.items()},
                             fitted.ready, valid)

        def transport(history):
            return {key: self.frame.transport(value, schema[key], previous, fitted.state, frame_path,
                                              self.transport).clone(memory_format=torch.contiguous_format)
                    for key, value in history.items()}

        state = prepare_operation(schema, direction, state, context)
        history = {key: (state[key].to(torch.promote_types(state[key].dtype, direction.dtype))
                         if state[key].is_floating_point() else state[key]) for key in schema}
        applied_frame = previous
        if self.frame.order == "before":
            history, applied_frame = transport(history), fitted.state
        projected = self.frame.project(direction, applied_frame, frame_path)
        projected_context = {**context,
                             "gradient": self.frame.project(context["gradient"], applied_frame, frame_path),
                             "parameter": self.frame.project(context["parameter"], applied_frame, frame_path)}
        paths = tuple(schema)
        output_dtype = self.result_dtype(projected.dtype)
        def evaluate(value, *history):
            inputs = dict(projected_context)
            if self.inner.needs_observations and context["observation"] is not None:
                inputs["observation"] = self.frame.observation(context["observation"], applied_frame, frame_path)
            result = apply_recipe(self.inner, value, dict(zip(paths, history)), configs, inputs, inner_path)
            if result.value.dtype != output_dtype or any(
                    result.state[key].dtype != source.dtype or result.retained[key].dtype != source.dtype
                    for key, source in zip(paths, history)):
                raise ValueError("a conditional frame requires declared result precision; use output_dtype and explicit state dtypes")
            return (result.value.clone(memory_format=torch.contiguous_format),
                    *(result.state[key].clone(memory_format=torch.contiguous_format) for key in paths),
                    *(result.retained[key].clone(memory_format=torch.contiguous_format) for key in paths),
                    result.ready.clone(), torch.as_tensor(result.is_iterate, dtype=torch.bool,
                                                         device=value.device).clone(),
                    torch.as_tensor(result.valid, dtype=torch.bool, device=value.device).clone())

        def run(value, *history):
            return functional_call(evaluate, value, *history)

        def skip(value, *history):
            return (torch.zeros_like(value, dtype=output_dtype, memory_format=torch.contiguous_format),
                    *(item.clone(memory_format=torch.contiguous_format) for item in history),
                    *(item.clone(memory_format=torch.contiguous_format) for item in history),
                    value.new_zeros((), dtype=torch.bool), value.new_zeros((), dtype=torch.bool),
                    value.new_ones((), dtype=torch.bool))

        outputs = torch.cond(context["active"] & fitted.ready & fitted.valid, run, skip,
                             (projected, *(history[key] for key in paths)))
        count = len(paths)
        result = _Result(outputs[0], dict(zip(paths, outputs[1:1 + count])), outputs[-3],
                         dict(zip(paths, outputs[1 + count:-3])), outputs[-2], valid=outputs[-1])
        proposed, retained = result.state, result.retained
        if self.frame.order == "after":
            proposed, retained = transport(proposed), transport(retained)
        return _Result(self.frame.lift(result.value, applied_frame, frame_path),
                       {**state, **proposed, **fitted.state}, result.ready,
                       {**state, **retained, **fitted.state}, result.is_iterate, valid=result.valid & fitted.valid)


def in_frame(frame, *, inner, transport=None):
    inner = _recipe(inner)
    if getattr(inner, "has_transition", False):
        raise ValueError("persistent mode iterates require an explicit frame coordinate policy")
    return InFrame(frame, inner, transport)


@dataclass(frozen=True)
class SOAPFrame:
    refresh: Every = Every(10)
    beta: float = 0.95
    axes: object = None
    precondition_1d: bool = False
    method: str = "qr"
    iterations: int = 1
    max_precond_dim: int = 2048
    heavy: bool = False
    order = "after"

    def __post_init__(self):
        if not isinstance(self.refresh, Every):
            raise TypeError("SOAP frame refresh requires an Every policy")
        if not math.isfinite(self.beta) or not 0 <= self.beta < 1:
            raise ValueError("frame beta must lie in [0, 1)")
        if self.method not in ("qr", "eigh", "qr_stable"):
            raise ValueError("frame method must be qr, qr_stable or eigh")
        if isinstance(self.iterations, bool) or not isinstance(self.iterations, int) or self.iterations < 1:
            raise ValueError("QR iteration count must be a positive integer")
        if isinstance(self.max_precond_dim, bool) or not isinstance(self.max_precond_dim, int) or self.max_precond_dim < 1:
            raise ValueError("maximum preconditioned dimension must be a positive integer")

    def describe(self):
        return {"frame": "HeavySOAP" if self.heavy else "SOAP", "version": 2, "refresh": self.refresh,
                "beta": self.beta, "axes": self.axes, "precondition_1d": self.precondition_1d,
                "method": self.method, "iterations": self.iterations, "max_precond_dim": self.max_precond_dim,
                "order": "apply_then_fit_then_refresh", "factor_encoding": "common_root_scale_and_normalized_grams"}

    def bind(self, parameter):
        axes = self.axes
        if axes is None:
            axes = tuple(range(parameter.ndim)) if parameter.ndim >= 2 or self.precondition_1d else ()
            axes = tuple(axis for axis in axes if parameter.shape[axis] <= self.max_precond_dim)
        if any(not isinstance(axis, int) or axis < -parameter.ndim or axis >= parameter.ndim for axis in axes):
            raise ValueError("frame axes must refer to logical parameter axes")
        axes = tuple(axis % parameter.ndim for axis in axes)
        if len(set(axes)) != len(axes):
            raise ValueError("frame axes must be distinct")
        if self.method == "qr_stable":
            axes = tuple(axis for axis in axes if parameter.shape[axis] > 1) if parameter.numel() > 1 else ()
        return _SOAPGeometry(self, axes, tuple(parameter.shape))


@dataclass(frozen=True)
class _SOAPGeometry:
    frame: SOAPFrame
    axes: tuple
    shape: tuple
    order = "after"

    def describe(self):
        return {**self.frame.describe(), "logical_axes": self.axes}

    def validate(self, schema, parameter, policy):
        for path, spec in schema.items():
            if not self.axes or spec.kind == "invariant":
                continue
            if spec.shape_for(parameter) != tuple(parameter.shape):
                raise ValueError(f"state {path} needs a transport rule for its logical domain")
            if spec.kind == "diagonal_rms" and isinstance(policy, (DiagonalTransport, PermutationTransport)):
                continue
            if spec.kind != "vector":
                raise ValueError(f"state {path} needs an explicit frame transport policy")

    def schema(self, path):
        schema = {}
        for axis in self.axes:
            size = self.shape[axis]
            def eye(parameter, size=size):
                return torch.eye(size, dtype=numerics.compute_dtype(parameter.dtype), device=parameter.device)
            def order(parameter, size=size):
                return torch.arange(size, device=parameter.device)
            schema[f"{path}/gram/{axis}"] = StateSpec("positive_factor", shape=(size, size))
            schema[f"{path}/basis/{axis}"] = StateSpec("frame", shape=(size, size), initial=eye)
            schema[f"{path}/permutation/{axis}"] = StateSpec("invariant", shape=(size,), initial=order, dtype=torch.int64)
        schema[f"{path}/scale"] = Scalar()
        schema[f"{path}/mass"] = Scalar()
        schema[f"{path}/observations"] = Scalar(dtype=torch.int64)
        schema[f"{path}/refreshes"] = Scalar(dtype=torch.int64)
        schema[f"{path}/seeded"] = Scalar(dtype=torch.bool)
        return schema

    def configurations(self, path):
        return {path: {"beta": self.frame.beta, "refresh": self.frame.refresh}}

    def bases(self, state, path):
        return tuple(state[f"{path}/basis/{axis}"] for axis in self.axes)

    def project(self, value, state, path):
        return project(value, self.bases(state, path), self.axes)

    def lift(self, value, state, path):
        return lift(value, self.bases(state, path), self.axes)

    def observation(self, value, state, path):
        return value.in_frame(*self.bases(state, path), axes=self.axes)

    def transport(self, value, spec, old, new, path, policy):
        if not self.axes or spec.kind == "invariant":
            return value.clone(memory_format=torch.contiguous_format)
        def change(value):
            if spec.kind == "diagonal_rms" and isinstance(policy, PermutationTransport):
                for axis in self.axes:
                    value = value.index_select(axis, new[f"{path}/permutation/{axis}"])
                return value.clone(memory_format=torch.contiguous_format)
            overlaps = tuple(b.T @ a for a, b in zip(self.bases(old, path), self.bases(new, path)))
            if spec.kind == "diagonal_rms":
                return transport_rms(value, overlaps, self.axes).clone(memory_format=torch.contiguous_format)
            for axis, overlap in zip(self.axes, overlaps):
                value = axis_action(value, overlap, axis)
            return value.clone(memory_format=torch.contiguous_format)
        return torch.cond(old[f"{path}/refreshes"] != new[f"{path}/refreshes"], change,
                          lambda value: value.clone(memory_format=torch.contiguous_format), (value,))

    def _fit(self, gradient, grams, scale, beta, **inputs):
        amplitude = gradient.abs().amax() if gradient.numel() else gradient.new_zeros(())
        divisor = torch.where(amplitude > 0, amplitude, torch.ones_like(amplitude))
        scaled = gradient / divisor
        prior_size, current_size = beta.sqrt() * scale, (1 - beta).sqrt() * amplitude
        new_scale = torch.maximum(prior_size, current_size)
        safe_scale = torch.where(new_scale > 0, new_scale, torch.ones_like(new_scale))
        prior_weight, current_weight = (prior_size / safe_scale).square(), (current_size / safe_scale).square()
        updated = []
        for axis, gram in zip(self.axes, grams):
            matrix = scaled.movedim(axis, 0).reshape(
                gradient.shape[axis], math.prod(gradient.shape[:axis] + gradient.shape[axis + 1:]))
            updated.append(prior_weight * gram + current_weight * (matrix @ matrix.T))
        return (*updated, new_scale, gradient.new_ones((), dtype=torch.bool))

    def advance(self, gradient, state, configs, context, path):
        beta, schedule = configs[path]["beta"], configs[path]["refresh"]
        period = schedule.period
        active, seeded = context["active"], state[f"{path}/seeded"]
        grams = tuple(state[f"{path}/gram/{axis}"] for axis in self.axes)
        bases = self.bases(state, path)
        mass = numerics.mass(state[f"{path}/mass"], beta)
        fit_beta = beta * state[f"{path}/mass"] / mass if self.frame.heavy else beta
        def fit(gradient, *values):
            return self._fit(gradient, values[:-1], values[-1], fit_beta, bases=bases, seeded=seeded,
                             config=configs[path], context=context, clock=state[f"{path}/observations"], path=path)
        fitted = torch.cond(active, fit, lambda gradient, *values:
                            (*tuple(value.clone() for value in values), gradient.new_ones((), dtype=torch.bool)),
                            (gradient, *grams, state[f"{path}/scale"]))
        valid, fitted = fitted[-1], fitted[:-1]
        age = state[f"{path}/observations"] + active.to(torch.int64)
        clock = (age if self.frame.heavy else age - 1) if schedule.clock == "observation" else context["update_clock"] + 1
        refresh = active & valid & ((~seeded) | (clock.remainder(period.to(torch.int64)) == 0))
        new = {**state, f"{path}/scale": fitted[-1], f"{path}/mass": mass,
               f"{path}/observations": age, f"{path}/seeded": seeded | active,
               f"{path}/refreshes": state[f"{path}/refreshes"] + refresh.to(torch.int64)}
        for axis, gram, basis in zip(self.axes, fitted[:-1], bases):
            size = self.shape[axis]
            identity_order = torch.arange(size, device=basis.device)
            def eigen(gram, basis):
                _, result = torch.linalg.eigh(gram + 1e-30 * torch.eye(size, dtype=gram.dtype, device=gram.device))
                return result.flip(-1).contiguous(), identity_order.clone()
            def qr(gram, basis):
                result = basis
                if self.frame.method == "qr_stable":
                    for _ in range(self.frame.iterations):
                        work = gram @ result
                        rayleigh = (result * work).sum(0)
                        magnitude = rayleigh.abs().amax().clamp_min(torch.finfo(gram.dtype).tiny)
                        ridge = max(1e-8, min(64 * size * torch.finfo(gram.dtype).eps, .125))
                        if "eps" in configs[path]:
                            ridge = configs[path]["eps"].clamp_min(min(64 * size * torch.finfo(gram.dtype).eps, .125))
                        work = work + ridge * magnitude * result
                        order = torch.argsort(rayleigh, descending=True)
                        orthogonal, triangular = torch.linalg.qr(work[:, order])
                        signs = triangular.diagonal().sign()
                        orthogonal = orthogonal * torch.where(signs != 0, signs, 1.)
                        # Sorting stabilizes QR; the source restores the original coordinate slots.
                        result = torch.empty_like(orthogonal).scatter(1, order.expand_as(orthogonal), orthogonal)
                    return result.contiguous(), identity_order.clone()
                if self.frame.heavy:
                    for _ in range(self.frame.iterations):
                        result, _ = torch.linalg.qr(gram @ result)
                    order = torch.argsort((result * (gram @ result)).sum(0), descending=True)
                    return result[:, order].contiguous(), order
                order = torch.argsort((basis * (gram @ basis)).sum(0), descending=True)
                result = basis[:, order]
                for _ in range(self.frame.iterations):
                    result, _ = torch.linalg.qr(gram @ result)
                return result.contiguous(), order
            def change(gram, basis):
                return torch.cond(~seeded, eigen, qr, (gram, basis)) if self.frame.method != "eigh" else eigen(gram, basis)
            result, order = torch.cond(refresh, change,
                                       lambda gram, basis: (basis.clone(), identity_order.clone()), (gram, basis))
            new[f"{path}/gram/{axis}"] = gram
            new[f"{path}/basis/{axis}"] = result
            new[f"{path}/permutation/{axis}"] = order
        return FrameUpdate(new, active & seeded, valid)


def soap_frame(*, refresh=Every(10), beta=0.95, axes=None, precondition_1d=False,
               method="qr", iterations=1, max_precond_dim=2048):
    return SOAPFrame(refresh, beta, None if axes is None else tuple(axes), precondition_1d,
                     method, iterations, max_precond_dim)


@transform(version=2, state={"m": Vector(), "r": RMS(), "mass1": Scalar(), "mass2": Scalar()}, validate=_ema_config)
def _soap_moments(direction, state, *, betas=(0.9, 0.95), eps=1e-8):
    beta1, beta2 = betas
    eps = eps.to(direction.dtype)
    m, mass1 = numerics.normalized_mean(state["m"], direction, state["mass1"], beta1)
    r, mass2 = numerics.normalized_rms(state["r"], direction, state["mass2"], beta2)
    # The upstream raw-epsilon equation is m_hat/(r_hat + eps/sqrt(mass2)).
    mantissa, exponent = torch.frexp(m)
    root, root_power = torch.frexp(r)
    epsilon, epsilon_power = torch.frexp(eps)
    correction, correction_power = torch.frexp(mass2.sqrt())
    epsilon_power = epsilon_power - correction_power
    largest = torch.maximum(torch.where(root != 0, root_power, epsilon_power), epsilon_power)
    denominator = (numerics.ldexp(root, root_power - largest)
                   + numerics.ldexp((epsilon / correction).to(r.dtype), epsilon_power - largest))
    direction = numerics.ldexp(mantissa / denominator, exponent - largest)
    return direction, {"m": m, "r": r, "mass1": mass1, "mass2": mass2}


def decay_after_update(parameter, direction, *, lr, weight_decay):
    return numerics.scale(parameter - numerics.scale(direction, lr), 1 - lr * weight_decay)


decay_after_update.shard_local = True


def soap(*, inner=None, betas=(0.9, 0.95), eps=1e-8, refresh=Every(10), beta=0.95,
         axes=None, precondition_1d=False, method="qr", iterations=1, max_precond_dim=2048):
    frame = soap_frame(refresh=refresh, beta=beta, axes=axes, precondition_1d=precondition_1d,
                       method=method, iterations=iterations, max_precond_dim=max_precond_dim)
    result = in_frame(frame, inner=_soap_moments(betas=betas, eps=eps) if inner is None else inner,
                      transport=PermutationTransport())
    return replace(result, parameter_policy=decay_after_update)


def heavysoap(*, inner=None, betas=(0.9, 0.95), eps=1e-8, refresh=Every(10), beta=0.95,
              axes=None, precondition_1d=False, method="qr", iterations=1, max_precond_dim=2048):
    frame = SOAPFrame(refresh, beta, None if axes is None else tuple(axes), precondition_1d,
                      method, iterations, max_precond_dim, heavy=True)
    return in_frame(frame, inner=adamw(betas=betas, eps=eps) if inner is None else inner,
                    transport=DiagonalTransport())


def _geometry_variant(inner, heavy, refresh, beta, axes, precondition_1d, max_precond_dim):
    frame = SOAPFrame(refresh, beta, None if axes is None else tuple(axes), precondition_1d,
                      "qr_stable", 1, max_precond_dim, heavy=True)
    return in_frame(frame, inner=inner, transport=DiagonalTransport() if heavy else PermutationTransport())


def solp(*, betas=(.9, .95), eps=1e-8, refresh=Every(2), beta=.95,
         axes=None, precondition_1d=False, max_precond_dim=2048):
    return _geometry_variant(floor_laprop(betas=betas, eps=eps), False, refresh, beta,
                             axes, precondition_1d, max_precond_dim)


def heavy_solp(*, betas=(.9, .95), eps=1e-8, refresh=Every(2), beta=.95,
               axes=None, precondition_1d=False, max_precond_dim=2048):
    return _geometry_variant(floor_laprop(betas=betas, eps=eps), True, refresh, beta,
                             axes, precondition_1d, max_precond_dim)


def soap_nadam(*, betas=(.9, .999), eps=1e-8, momentum_decay=.004, refresh=Every(2), beta=.95,
               axes=None, precondition_1d=False, max_precond_dim=2048):
    inner = nadam_moments(betas=betas, eps=eps, momentum_decay=momentum_decay, decoupled_weight_decay=True)
    return _geometry_variant(inner, False, refresh, beta, axes, precondition_1d, max_precond_dim)


def heavy_soap_nadam(*, betas=(.9, .999), eps=1e-8, momentum_decay=.004, refresh=Every(2), beta=.95,
                     axes=None, precondition_1d=False, max_precond_dim=2048):
    inner = nadam_moments(betas=betas, eps=eps, momentum_decay=momentum_decay, decoupled_weight_decay=True)
    return _geometry_variant(inner, True, refresh, beta, axes, precondition_1d, max_precond_dim)


def soap_ademamix(*, betas=(.9, .95, .999), eps=1e-8, alpha=2., beta3_warmup=None, alpha_warmup=None,
                  refresh=Every(2), beta=.95, axes=None, precondition_1d=False, max_precond_dim=2048):
    inner = ademamix(betas=betas, eps=eps, alpha=alpha, beta3_warmup=beta3_warmup, alpha_warmup=alpha_warmup)
    return _geometry_variant(inner, False, refresh, beta, axes, precondition_1d, max_precond_dim)


def heavy_soap_ademamix(*, betas=(.9, .95, .999), eps=1e-8, alpha=2., beta3_warmup=None, alpha_warmup=None,
                        refresh=Every(2), beta=.95, axes=None, precondition_1d=False, max_precond_dim=2048):
    inner = ademamix(betas=betas, eps=eps, alpha=alpha, beta3_warmup=beta3_warmup, alpha_warmup=alpha_warmup)
    return _geometry_variant(inner, True, refresh, beta, axes, precondition_1d, max_precond_dim)
