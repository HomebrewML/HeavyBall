"""Implicit weighted contribution operators for HeavyBall 4.

Rows are weighted example gradients, including all sites and tied uses of that
example. Adjoint inputs already contain the differentiated loss weighting.
The operators do tensor work only when consumed inside a numerical phase.
"""

import math
from copy import copy
from dataclasses import dataclass
from types import MappingProxyType

import torch
from torch.utils._pytree import tree_map

from . import numerics


@dataclass(frozen=True)
class Producer:
    """Model-local exact contribution binding for direct module parameters.

    capture(module, args, kwargs, output) returns (observed_tensor, saved).
    saved is a tensor/metadata pytree. bind(saved, adjoint) returns contributions
    keyed by direct parameter names. Capture immutable forward metadata in saved;
    bind only descriptors, leaving contractions inside the numerical phase.
    Increment version when the rule's mathematical interpretation changes,
    including semantic changes in captured or bound callback configuration.
    """

    capture: object
    bind: object
    version: int = 1

    def __post_init__(self):
        if not callable(self.capture) or not callable(self.bind):
            raise TypeError("producer capture and bind must be callable")
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            raise ValueError("producer version must be a positive integer")

    def describe(self):
        from .state import initializer_identity

        return {"capture": initializer_identity(self.capture), "bind": initializer_identity(self.bind),
                "version": self.version}


@dataclass(frozen=True)
class Examples:
    """Weighted examples, with optional module-to-Producer overrides."""

    producers: object = None

    def __post_init__(self):
        producers = {} if self.producers is None else dict(self.producers)
        if any(not isinstance(rule, Producer) for rule in producers.values()):
            raise TypeError("example producer overrides must be Producer rules")
        object.__setattr__(self, "producers", MappingProxyType(producers))


@dataclass(frozen=True)
class Relative:
    value: float = 1e-3

    def __post_init__(self):
        if not isinstance(self.value, torch.Tensor) and (not math.isfinite(self.value) or self.value <= 0):
            raise ValueError("relative damping must be finite and positive")


@dataclass(frozen=True)
class Absolute:
    value: float

    def __post_init__(self):
        if not isinstance(self.value, torch.Tensor) and (not math.isfinite(self.value) or self.value <= 0):
            raise ValueError("absolute damping must be finite and positive")


class Contributions:
    """Weighted-example operator, with no gradient-row synthesis.

    Producers provide shape, capacity, prototype, valid and the contractions
    their recipe consumes. Scaling, masking and frame changes must preserve
    whole example identities. Unsupported actions fail explicitly.
    """

    def _native(self):
        from .factor_ops import prepare

        source = prepare(self)
        if source is self:
            raise NotImplementedError(f"{type(self).__name__} must implement this contribution action")
        return source

    def sum(self):
        return self._native().sum()

    def root_square_sum(self):
        return self._native().root_square_sum()

    def matvec(self, vector):
        return self._native().matvec(vector)

    def rmatvec(self, coefficients):
        return self._native().rmatvec(coefficients)

    def gram(self):
        return self._native().gram()

    def in_precision(self, dtype):
        from .factor_ops import prepare

        return prepare(self, dtype)

    def max_abs(self):
        return self._native().max_abs()

    def normalization_scale(self):
        return self.max_abs()

    def in_frame(self, *bases, axes=None):
        return FramedContributions(self, bases, axes)

    def scaled(self, scale):
        return _ScaledContributions(self, scale)

    def masked(self, active):
        from .registration import MaskedContributions

        return MaskedContributions(self, active)


def bind_observations(observations):
    """Read-only phase inputs, retaining ordinary storage aliases.

    AOT rejects mixed autograd bases on mutated aliases and can lose lazy
    negative input flags. Detach views; materialize only lazy negation.
    """
    from .registration import AdjointContributions, IdentifiedContributions, MaskedContributions

    native = (DenseContributions, _DenseValues, LinearContributions, _EmbeddingFactors,
              FramedContributions, _ScaledContributions, AdjointContributions,
              IdentifiedContributions, MaskedContributions)
    bound = {}

    def bind(value):
        if not isinstance(value, torch.Tensor) and type(value) not in native:
            return value
        key = id(value)
        if key not in bound:
            if isinstance(value, torch.Tensor):
                bound[key] = value.detach().resolve_neg()
            else:
                result = bound[key] = copy(value)
                result.__dict__ = tree_map(bind, vars(value))
        return bound[key]

    return tree_map(bind, observations)


def _valid_mask(valid, capacity, prototype):
    if valid is None:
        return torch.ones(capacity, dtype=torch.bool, device=prototype.device)
    if valid.shape != (capacity,) or valid.dtype != torch.bool or valid.device != prototype.device:
        raise ValueError("valid must be a boolean sample-capacity vector on the observation device")
    return valid


class DenseContributions(Contributions):
    def __init__(self, rows, valid=None):
        if rows.ndim < 1 or not rows.is_floating_point():
            raise ValueError("contributions require floating weighted rows with a leading sample axis")
        self.rows = rows
        self.capacity, self.shape = rows.shape[0], tuple(rows.shape[1:])
        self.prototype = rows
        self.valid = _valid_mask(valid, self.capacity, rows)

    def _rows(self):
        rows = self.rows.to(numerics.compute_dtype(self.rows.dtype))
        mask = self.valid.reshape((-1,) + (1,) * len(self.shape))
        return torch.where(mask, rows, torch.zeros_like(rows))

    def in_precision(self, dtype):
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("contribution arithmetic requires float32 or float64")
        return _DenseValues(self._rows().to(dtype), self.valid)

    def sum(self):
        return self._rows().sum(0)

    def root_square_sum(self):
        rows = self._rows()
        root = numerics.norm(rows, dim=0)
        return torch.where(torch.isinf(rows).any(0), torch.full_like(root, float("inf")), root)

    def matvec(self, vector):
        rows = self._rows()
        dtype = torch.promote_types(rows.dtype, vector.dtype)
        return rows.reshape(self.capacity, math.prod(self.shape)).to(dtype) @ vector.to(dtype).reshape(-1)

    def rmatvec(self, coefficients):
        rows = self._rows()
        dtype = torch.promote_types(rows.dtype, coefficients.dtype)
        return (coefficients.to(dtype) @ rows.reshape(self.capacity, math.prod(self.shape)).to(dtype)).reshape(self.shape)

    def gram(self):
        rows = self._rows().reshape(self.capacity, math.prod(self.shape))
        return rows @ rows.T

    def max_abs(self):
        rows = self._rows()
        return rows.abs().amax() if rows.numel() else rows.new_zeros(())


class _DenseValues(DenseContributions):
    """Phase values: padding was already applied before subsequent operations."""

    def _rows(self):
        return self.rows


class LinearContributions(Contributions):
    def __init__(self, uses, valid=None, *, activation_dtype=None):
        self.uses = tuple(uses)
        if not self.uses:
            raise ValueError("at least one linear use is required")
        x, d = self.uses[0]
        if x.ndim < 2 or d.ndim < 2:
            raise ValueError("linear observations require an explicit leading example axis")
        self.capacity, self.shape = x.shape[0], (d.shape[-1], x.shape[-1])
        self.input_dtype = x.dtype
        self.activation_dtype = activation_dtype or x.dtype
        self.prototype = d
        self.valid = _valid_mask(valid, self.capacity, d)
        for x, d in self.uses:
            if (x.ndim < 2 or x.shape[:-1] != d.shape[:-1] or x.shape[0] != self.capacity
                    or (d.shape[-1], x.shape[-1]) != self.shape):
                raise ValueError("linear uses must share example, site, and parameter domains")
            if (not x.is_floating_point() or not d.is_floating_point() or self.activation_dtype != d.dtype
                    or x.dtype != self.input_dtype or d.dtype != self.prototype.dtype):
                raise ValueError("linear activations and adjoints must share a floating dtype")
            if x.device != self.prototype.device or d.device != x.device:
                raise ValueError("linear uses must share a device")


class _EmbeddingFactors(Contributions):
    """Internal factors for indices already consumed by native embedding forward.

    ModelObservations retains the input and checks its version before binding.
    External producers use Contributions, not this unchecked indexed storage.
    """

    def __init__(self, uses, vocabulary_size, padding_idx=None, valid=None):
        self.uses = tuple(uses)
        if not self.uses:
            raise ValueError("at least one embedding use is required")
        indices, adjoint = self.uses[0]
        if indices.ndim < 1 or vocabulary_size <= 0:
            raise ValueError("embedding observations require examples and a positive vocabulary size")
        self.capacity, self.shape = indices.shape[0], (vocabulary_size, adjoint.shape[-1])
        self.prototype, self.padding_idx = adjoint, padding_idx
        self.valid = _valid_mask(valid, self.capacity, adjoint)
        for indices, adjoint in self.uses:
            if (indices.shape != adjoint.shape[:-1] or indices.shape[0] != self.capacity
                    or adjoint.shape[-1] != self.shape[-1]):
                raise ValueError("embedding uses must share example and parameter domains")
            if (indices.dtype not in (torch.int32, torch.int64) or not adjoint.is_floating_point()
                    or adjoint.dtype != self.prototype.dtype):
                raise ValueError("embedding indices must be integers and adjoints floating point")
            if indices.device != self.prototype.device or adjoint.device != self.prototype.device:
                raise ValueError("embedding uses must share a device")


class FramedContributions(Contributions):
    def __init__(self, source, bases, axes=None):
        self.axes = tuple(range(len(source.shape))) if axes is None else tuple(axes)
        if len(bases) != len(self.axes) or len(set(self.axes)) != len(self.axes):
            raise ValueError("one basis is required per distinct selected logical parameter axis")
        for axis, basis in zip(self.axes, bases):
            size = source.shape[axis]
            if basis.shape != (size, size) or basis.device != source.prototype.device:
                raise ValueError("frame bases must match the logical axes and device")
        self.source, self.bases = source, tuple(bases)
        self.capacity, self.shape = source.capacity, source.shape
        self.prototype, self.valid = source.prototype, source.valid


class _ScaledContributions(Contributions):
    def __init__(self, source, scale):
        self.source, self.scale = source, scale
        self.capacity, self.shape = source.capacity, source.shape
        self.prototype, self.valid = source.prototype, source.valid



def _quotient(value, numerators, denominators):
    mantissa, exponent = torch.frexp(value)
    for coefficient in numerators:
        part, power = torch.frexp(coefficient)
        mantissa, exponent = mantissa * part, exponent + power
    for coefficient in denominators:
        part, power = torch.frexp(coefficient)
        mantissa, exponent = mantissa / part, exponent - power
    return numerics.ldexp(mantissa, exponent)


def _cg(action, rhs, max_iterations, rtol, atol):
    """Bounded SPD iteration; only a fresh residual can qualify success."""
    zero = torch.zeros_like(rhs)
    threshold = atol + rtol * numerics.norm(rhs)
    initial_norm = numerics.norm(rhs)
    iteration = torch.zeros((), dtype=torch.int64, device=rhs.device)
    good = torch.isfinite(initial_norm)
    def condition(i, x, r, p, rn, good):
        return (i < max_iterations) & (rn > threshold) & good
    def body(i, x, r, p, rn, good):
        z = action(p)
        pn, zn = numerics.norm(p), numerics.norm(z)
        divisor_p = torch.where(pn > 0, pn, torch.ones_like(pn))
        divisor_z = torch.where(zn > 0, zn, torch.ones_like(zn))
        cosine = ((p / divisor_p) * (z / divisor_z)).sum()
        good = good & (cosine > 0) & torch.isfinite(cosine) & torch.isfinite(pn) & torch.isfinite(zn)
        denominator = (divisor_p, divisor_z, torch.where(cosine > 0, cosine, torch.ones_like(cosine)))
        x = x + _quotient(p, (rn, rn), denominator)
        r = r - _quotient(z, (rn, rn), denominator)
        next_norm = numerics.norm(r)
        p = r + _quotient(p, (next_norm, next_norm), (rn, rn))
        def qualify():
            # Restart within the same budget if the recursive residual was optimistic.
            true = rhs - action(x)
            return true, true.clone(), numerics.norm(true)
        def recur():
            return r.clone(), p.clone(), next_norm.clone()
        r, p, next_norm = torch.cond(next_norm <= threshold, qualify, recur)
        good = good & torch.isfinite(x).all() & torch.isfinite(p).all() & torch.isfinite(next_norm)
        return i + 1, x, r, p, next_norm, good
    count, solution, _, _, _, good = torch.while_loop(condition, body, (iteration, zero, rhs.clone(), rhs.clone(), initial_norm, good))
    residual = numerics.norm(rhs - action(solution))
    success = good & torch.isfinite(residual) & (residual <= threshold)
    return solution, success, residual, count


def snat_direction(observation, damping=Relative(), *, damping_value=None, dtype=torch.float64,
                   solver="direct", max_iterations=128, rtol=None, atol=0., return_info=False):
    """Uncentered sample solve; info returns direction, validity, residual and iterations.

    Tensor damping/tolerances must satisfy their constructor preconditions.
    A failed solve returns a zero direction with false validity in info mode;
    the tensor-only interface returns NaNs. No failed direction may be applied.
    """
    from .factor_ops import prepare

    if solver not in ("direct", "cg"):
        raise ValueError("SNAT solver must be direct or cg")
    if not isinstance(damping, (Relative, Absolute)):
        raise TypeError("SNAT damping must be Relative or Absolute")
    if damping_value is not None and (damping_value.ndim != 0 or damping_value.device != observation.prototype.device
                                      or not damping_value.is_floating_point()):
        raise ValueError("runtime damping must be a floating scalar on the observation device")
    source = prepare(observation, dtype)
    value = torch.as_tensor(damping.value, dtype=dtype, device=source.prototype.device) if damping_value is None else damping_value.to(dtype)
    rtol = (1e-5 if dtype == torch.float32 else 1e-10) if rtol is None else rtol
    amplitude = source.normalization_scale()
    nonzero_scale = amplitude > 0
    if isinstance(damping, Absolute):
        amplitude = torch.maximum(amplitude, value.sqrt())
    scale = torch.where(amplitude > 0, amplitude, torch.ones_like(amplitude))
    normalized = prepare(source.scaled(scale), dtype)
    if solver == "direct":
        gram = normalized.gram()
        energy = gram.diagonal().sum()
    else:
        energy = numerics.norm(normalized.root_square_sum())
    energy_ok = torch.isfinite(energy) & (energy >= 0)
    rhs = source.valid.to(dtype)
    count = torch.zeros((), dtype=torch.int64, device=value.device)

    def zero():
        peak = torch.cond(energy_ok & (energy == 0) & nonzero_scale,
                          lambda: source.max_abs().clone(), lambda: torch.zeros_like(value))
        valid = energy_ok & (peak == 0)
        return (source.prototype.new_zeros(source.shape, dtype=dtype), valid,
                torch.where(valid, torch.zeros_like(value), torch.full_like(value, float("inf"))), count.clone())

    def solve():
        mean = system_scale = torch.ones_like(value)
        if isinstance(damping, Relative):
            population = source.valid.sum().clamp_min(1).to(dtype)
            mean = energy / (population if solver == "direct" else population.sqrt())
            system_scale = value.clamp_min(1)
            shift = value / system_scale
        else:
            shift = (value.sqrt() / scale).square()
        if solver == "direct":
            diagonal = torch.where(source.valid, shift, torch.ones_like(shift))
            matrix = (gram / mean) / system_scale + torch.diag(diagonal)
            matrix = .5 * matrix + .5 * matrix.T
            factor, info = torch.linalg.cholesky_ex(matrix, check_errors=False)
            solution = torch.cholesky_solve(rhs[:, None], factor).squeeze(1)
            residual = numerics.norm(rhs - matrix @ solution)
            success = (info == 0) & torch.isfinite(solution).all() & torch.isfinite(residual)
            success = success & (residual <= atol + rtol * numerics.norm(rhs))
            lift = _quotient(normalized.rmatvec(solution), (), (scale, mean, system_scale))
            iterations = count.clone()
        else:
            operator = prepare(normalized.scaled(mean), dtype)
            def action(vector):
                masked = torch.where(source.valid, vector, 0.)
                product = operator.matvec(operator.rmatvec(masked)) / system_scale
                return torch.where(source.valid, product + shift * vector, vector)
            solution, success, residual, iterations = _cg(action, rhs, max_iterations, rtol, atol)
            lift = _quotient(operator.rmatvec(solution), (), (scale, mean, system_scale))
        success = (success & (shift > 0) & torch.isfinite(shift) & (mean > 0) & torch.isfinite(mean)
                   & torch.isfinite(lift).all())
        return torch.where(success, lift, torch.zeros_like(lift)).contiguous(), success, residual, iterations

    result = torch.cond(energy_ok & (energy > 0), solve, zero)
    if return_info:
        return result
    direction, valid, _, _ = result
    return torch.where(valid, direction, torch.full_like(direction, float("nan")))
