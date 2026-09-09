"""KL factor fitting and inverse-root actions on the shared frame lifecycle."""
import math
from dataclasses import dataclass

import torch

from . import numerics
from .adaptive import floor_adam
from .geometry import DiagonalTransport, Every, PermutationTransport, SOAPFrame, _SOAPGeometry, in_frame
from .random import domain_seed, normal
from .transforms import _Result, chain, momentum


def normalize(value, exponent=0):
    mantissa, power = torch.frexp(value)
    power = power.to(torch.int64) + exponent
    largest = torch.where(mantissa != 0, power, -100000).amax() if value.numel() else power.new_zeros(())
    largest = torch.where(largest == -100000, 0, largest)
    return numerics.ldexp(mantissa, power - largest), largest


def _above_floor(mantissa, exponent, root, root_power, floor, floor_power):
    """Compare the encoded physical eigenvalue with epsilon without rounding it."""
    bits, mask = 27, (1 << 27) - 1
    value = (mantissa.to(torch.float64) * 2. ** 53).to(torch.int64)
    scalar = (root.to(torch.float64) * 2. ** 53).to(torch.int64)
    threshold = (floor.to(torch.float64) * 2. ** 53).to(torch.int64)
    low, high = scalar & mask, scalar >> bits
    first = low * low
    second = 2 * low * high + (first >> bits)
    third = high * high + (second >> bits)
    squared = (first & mask, second & mask, third & mask, third >> bits)
    low, high = value & mask, value >> bits
    digits, carry, previous = [], 0, 0
    # Six base-2**27 limbs hold the 159-bit product; each sum stays below 2**55.
    for part in (*squared, 0):
        product = low * part + high * previous + carry
        digits.append(product & mask)
        carry, previous = product >> bits, part
    digits.append(carry)
    difference = floor_power.to(torch.int64) - exponent.to(torch.int64) - 2 * root_power.to(torch.int64)
    # Only exponent differences -2, -1 and 0 overlap; epsilon starts in limb 3.
    shift = 25 + difference.clamp(-2, 0)
    target3 = ((threshold & mask) << shift) & mask
    target4 = (threshold >> (bits - shift)) & mask
    target5 = threshold >> (2 * bits - shift)
    greater = ((digits[5] > target5) | ((digits[5] == target5) &
               ((digits[4] > target4) | ((digits[4] == target4) &
                ((digits[3] > target3) | ((digits[3] == target3) &
                 ((digits[0] | digits[1] | digits[2]) != 0)))))))
    return (value > 0) & (scalar > 0) & ((difference < -2) | ((difference <= 0) & greater))


def inverse_roots(gram, basis, scale, eps, heavy):
    eigenvalue = (basis * (gram @ basis)).sum(0).clamp_min(0)
    mantissa, exponent = torch.frexp(eigenvalue)
    root, root_power = torch.frexp(scale)
    floor, floor_power = torch.frexp(eps.to(torch.float64))
    if heavy:
        above = _above_floor(mantissa, exponent, root, root_power, floor, floor_power)
    mantissa, shift = torch.frexp(mantissa.to(torch.float64) * root.to(torch.float64).square())
    exponent = exponent.to(torch.int64) + 2 * root_power.to(torch.int64) + shift
    if not heavy:
        above = (mantissa > 0) & ((exponent > floor_power) | ((exponent == floor_power) & (mantissa > floor)))
    mantissa = torch.where(above, mantissa, floor)
    exponent = torch.where(above, exponent, floor_power)
    half = torch.div(exponent, 2, rounding_mode='floor')
    inverse = numerics.ldexp(mantissa, exponent - 2 * half).rsqrt().to(gram.dtype)
    return torch.where(above, inverse, 0.) if heavy else inverse, -half


def weighted(value, weight, exponent, axis):
    mantissa, power = torch.frexp(value)
    shape = [1] * value.ndim
    shape[axis] = -1
    return normalize(mantissa * weight.reshape(shape), power.to(torch.int64) + exponent.reshape(shape))


def mix(gram, scale, beta, work, power):
    peak = gram.abs().amax() if gram.numel() else gram.new_zeros(())
    gram = gram / torch.where(peak > 0, peak, 1.)
    old, old_power = torch.frexp(scale)
    weight, weight_power = torch.frexp(beta.sqrt())
    root, root_power = torch.frexp(peak.sqrt())
    old, shift = torch.frexp(old * weight * root)
    old_power = old_power.to(torch.int64) + weight_power + root_power + shift
    work, power = normalize(work, power)
    has_work = (work != 0).any()
    largest = torch.maximum(torch.where(old > 0, old_power, power),
                            torch.where(has_work, power, old_power))
    old_weight = numerics.ldexp(old, old_power.to(torch.int64) - largest).square()
    matrix = numerics.ldexp(work, power - largest)
    fitted = old_weight * gram + matrix @ matrix.T
    peak = fitted.abs().amax() if fitted.numel() else fitted.new_zeros(())
    divisor = torch.where(peak > 0, peak, 1.)
    root, shift = torch.frexp(peak.sqrt())
    return fitted / divisor, root, largest + shift


def retain(candidates, balanced, dtype=None):
    matrices, roots, powers = zip(*candidates)
    roots, powers = torch.stack(roots), torch.stack(powers)
    roots = roots.to(dtype or roots.dtype)
    all_zero, mixed_zero = (roots == 0).all(), (roots == 0).any() & (roots != 0).any()
    if balanced:
        total = powers.sum()
        power = torch.div(total, len(candidates), rounding_mode="floor")
        fraction = (total - power * len(candidates)).to(roots.dtype) / len(candidates)
        root = torch.where(roots > 0, roots, 1.).log().mean().exp() * torch.exp2(fraction)
        values = matrices
        valid = ~mixed_zero
    else:
        power = torch.where(roots > 0, powers, -100000).amax()
        power = torch.where(all_zero, 0, power)
        root = numerics.ldexp(roots, powers - power).amax()
        denominator = torch.where(root > 0, root, 1.)
        weights = numerics.ldexp(roots / denominator, powers - power).square()
        values = tuple(matrix * weight for matrix, weight in zip(matrices, weights.unbind()))
        valid = ((weights > 0) | (roots == 0)).all()
    scale = torch.where(all_zero, 0., numerics.ldexp(root, power))
    valid = valid & torch.isfinite(scale) & ((scale > 0) | all_zero)
    return (*values, torch.where(valid, scale, float('nan')))


def fit(gradient, grams, scale, beta, bases, axes, eps, heavy, balanced):
    if not axes:
        return (scale.clone(),)
    # Both right-hand sides use the same old factors and bases.
    spectra = {axis: inverse_roots(gram, basis, scale, eps, heavy)
               for axis, gram, basis in zip(axes, grams, bases)}
    candidates = []
    for axis, gram in zip(axes, grams):
        opposite = 1 - axis if gradient.ndim == 2 else None
        matrix = gradient.movedim(axis, 0).reshape(gradient.shape[axis], -1)
        coefficient = (1 - beta).sqrt()
        if opposite in spectra:
            basis = bases[axes.index(opposite)]
            root, power = spectra[opposite]
            matrix, exponent = weighted(matrix @ basis, root * (coefficient / math.sqrt(gradient.shape[opposite])), power, 1)
        else:
            matrix, exponent = weighted(matrix, coefficient.expand(matrix.shape[1]),
                                        torch.zeros(matrix.shape[1], dtype=torch.int64, device=matrix.device), 1)
        candidates.append(mix(gram, scale, beta, matrix, exponent))
    return retain(candidates, balanced, scale.dtype)


def apply(value, grams, bases, scale, axes, eps):
    from .geometry import lift, project
    if not axes:
        return value.clone()
    work, power = torch.frexp(project(value, bases, axes))
    power = power.to(torch.int64)
    for axis, gram, basis in zip(axes, grams, bases):
        weight, exponent = inverse_roots(gram, basis, scale, eps, False)
        shape = [1] * value.ndim
        shape[axis] = -1
        work = work * weight.reshape(shape)
        power = power + exponent.reshape(shape)
    work, power = normalize(work, power)
    return numerics.ldexp(lift(work, bases, axes), power)


@dataclass(frozen=True)
class _KLFrame(SOAPFrame):
    eps: float = 1e-8
    pseudoinverse: bool = False
    balanced: bool = False
    init_factor: float = 0.
    dampening: float = 0.
    seed: int = 0

    def __post_init__(self):
        super().__post_init__()
        if not math.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("KL epsilon must be finite and positive")
        if any(not math.isfinite(value) or value < 0 for value in (self.init_factor, self.dampening)):
            raise ValueError("KL initialization and dampening must be finite and nonnegative")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed < 2 ** 64:
            raise ValueError("KL noise seed must be an unsigned 64-bit integer")

    def bind(self, parameter):
        bound = super().bind(parameter)
        return _KLGeometry(self, bound.axes, bound.shape)

    def describe(self):
        return {**super().describe(), "frame": "KL", "version": 1, "eps": self.eps,
                "pseudoinverse": self.pseudoinverse, "balanced": self.balanced,
                "init_factor": self.init_factor, "dampening": self.dampening, "seed": self.seed,
                "noise": "logical_name_occurrence_coordinate_observation_philox_v1",
                "zero_balance": "all_zero_preserved_mixed_zero_rejected"}


@dataclass(frozen=True)
class _KLGeometry(_SOAPGeometry):
    def configurations(self, path):
        return {path: {**super().configurations(path)[path], "eps": self.frame.eps,
                       "init_factor": self.frame.init_factor, "dampening": self.frame.dampening}}

    def _fit(self, gradient, grams, scale, beta, *, bases, seeded, config, context, clock, path):
        if not self.axes:
            return scale.clone(), gradient.new_ones((), dtype=torch.bool)

        def seed(gradient, *grams):
            def identity(gradient, *grams):
                return (*(torch.eye(len(gram), dtype=gram.dtype, device=gram.device) for gram in grams),
                        config["init_factor"].sqrt().to(scale.dtype), gradient.new_ones((), dtype=torch.bool))

            return torch.cond(config["init_factor"] > 0, identity,
                              lambda gradient, *grams: super(_KLGeometry, self)._fit(gradient, grams, scale, beta),
                              (gradient, *grams))

        def update(gradient, *grams):
            def noisy(value):
                coordinates = torch.arange(value.numel(), device=value.device, dtype=torch.int64)
                key = domain_seed((*context["logical_names"], path), self.frame.seed)
                noise = normal(coordinates, clock, key, dtype=value.dtype).reshape(value.shape)
                return value + (config["dampening"] + torch.finfo(torch.float32).eps * value.abs()) * noise

            if self.frame.balanced:
                gradient = torch.cond(config["dampening"] > 0, noisy, lambda value: value.clone(), (gradient,))
            values = fit(gradient, grams, scale, beta, bases, self.axes, config["eps"],
                         self.frame.pseudoinverse, self.frame.balanced)
            valid = torch.stack([torch.isfinite(value).all() for value in values]).all()
            return (*values, valid)

        return torch.cond(seeded, update, seed, (gradient, *grams))


@dataclass(frozen=True)
class _KroneckerRoot:
    frame: object
    needs_observations = False
    shard_local = False

    def bind(self, parameter):
        return _KroneckerRoot(self.frame.bind(parameter))

    def schema(self, path="recipe"):
        return self.frame.schema(f"{path}/frame")

    def configurations(self, path="recipe"):
        return self.frame.configurations(f"{path}/frame")

    def describe(self):
        return {"kronecker_inverse_root": self.frame.describe(), "application": "old_factors", "version": 1}

    def apply(self, direction, state, configs, context, path="recipe"):
        frame_path = f"{path}/frame"
        previous = {key: state[key] for key in self.frame.schema(frame_path)}
        fitted = self.frame.advance(context["gradient"], previous, configs, context, frame_path)

        def action(value):
            return apply(value, tuple(previous[f"{frame_path}/gram/{axis}"] for axis in self.frame.axes),
                         self.frame.bases(previous, frame_path), previous[f"{frame_path}/scale"], self.frame.axes,
                         configs[frame_path]["eps"])

        value = torch.cond(fitted.ready & fitted.valid, action, lambda value: torch.zeros_like(value), (direction,))
        updated = {**state, **fitted.state}
        return _Result(value, updated, fitted.ready, updated, False,
                       valid=fitted.valid & torch.isfinite(value).all())


def klsoap(*, betas=(.9, .95), eps=1e-8, refresh=Every(2), beta=.95,
           axes=None, precondition_1d=False, max_precond_dim=2048):
    frame = _KLFrame(refresh, beta, None if axes is None else tuple(axes), precondition_1d,
                     "qr_stable", 1, max_precond_dim, heavy=True, eps=eps)
    return in_frame(frame, inner=floor_adam(betas=betas, eps=eps), transport=PermutationTransport())


def heavy_klsoap(*, betas=(.9, .95), eps=1e-8, refresh=Every(2), beta=.95,
                 axes=None, precondition_1d=False, max_precond_dim=2048):
    frame = _KLFrame(refresh, beta, None if axes is None else tuple(axes), precondition_1d,
                     "qr_stable", 1, max_precond_dim, heavy=True, eps=eps, pseudoinverse=True)
    return in_frame(frame, inner=floor_adam(betas=betas, eps=eps), transport=DiagonalTransport())


def klshampoo(*, betas=(.9, .95), eps=1e-8, refresh=Every(2), beta=.95,
              axes=None, precondition_1d=False, max_precond_dim=2048, init_factor=.1, dampening=1e-9, seed=0):
    frame = _KLFrame(refresh, beta, None if axes is None else tuple(axes), precondition_1d,
                     "qr_stable", 1, max_precond_dim, heavy=True, eps=eps, balanced=True,
                     init_factor=init_factor, dampening=dampening, seed=seed)
    return chain(momentum(beta=betas[0]), _KroneckerRoot(frame))


def heavy_klshampoo(*, betas=(.9, .95), eps=1e-8, refresh=Every(2), beta=.95,
                    axes=None, precondition_1d=False, max_precond_dim=2048, init_factor=.1, dampening=1e-9, seed=0):
    frame = _KLFrame(refresh, beta, None if axes is None else tuple(axes), precondition_1d,
                     "qr_stable", 1, max_precond_dim, heavy=True, eps=eps, pseudoinverse=True, balanced=True,
                     init_factor=init_factor, dampening=dampening, seed=seed)
    return chain(momentum(beta=betas[0]), _KroneckerRoot(frame))
