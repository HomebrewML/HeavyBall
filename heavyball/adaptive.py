"""Adaptive migration recipes; each named optimizer composes these definitions."""

import math

import torch

from . import numerics
from .state import RMS, Scalar, Vector
from .transforms import (
    _ADAM_STATE,
    Proposal,
    _ema_config,
    chain,
    debiased_momentum,
    decoupled_update,
    graft,
    transform,
)


def _config(config, parameter):
    _ema_config(config, parameter)
    for name in ("alpha", "momentum_decay", "alpha_warmup", "beta3_warmup", "scale"):
        value = config.get(name)
        if value is not None and not isinstance(value, torch.Tensor) and (not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be finite and nonnegative")
    maximum = config.get("max_lr")
    if maximum is not None and not isinstance(maximum, torch.Tensor) and (not math.isfinite(maximum) or maximum <= 0):
        raise ValueError("max_lr must be finite and positive")
    if "decoupled_weight_decay" in config and not isinstance(config["decoupled_weight_decay"], bool):
        raise TypeError("decoupled_weight_decay must be a static boolean")
    if "betas" in config and len(config["betas"]) != (3 if "alpha" in config else 2):
        raise ValueError("incorrect number of beta coefficients")


def _variance(direction, state, beta, eps):
    root, mass = numerics.normalized_rms(state["r"], direction, state["mass2"], beta)
    return root.clamp_min(eps.to(direction.dtype)), root, mass


@transform(version=2, state={"r": RMS(), "mass2": Scalar()}, shard_local=True, validate=_config)
def rmsprop(direction, state, *, beta=.99, eps=1e-6):
    denominator, root, mass = _variance(direction, state, beta, eps)
    return direction / denominator, {"r": root, "mass2": mass}


@transform(version=2, state=_ADAM_STATE, shard_local=True, validate=_config)
def floor_adam(direction, state, *, betas=(.9, .99), eps=1e-8):
    denominator, root, mass2 = _variance(direction, state, betas[1], eps)
    mean, mass1 = numerics.normalized_mean(state["m"], direction, state["mass1"], betas[0])
    return mean / denominator, {"m": mean, "r": root, "mass1": mass1, "mass2": mass2}


@transform(version=2, state=_ADAM_STATE, shard_local=True, validate=_config)
def floor_laprop(direction, state, *, betas=(.9, .99), eps=1e-8):
    denominator, root, mass2 = _variance(direction, state, betas[1], eps)
    mean, mass1 = numerics.normalized_mean(state["m"], direction / denominator, state["mass1"], betas[0])
    return mean, {"m": mean, "r": root, "mass1": mass1, "mass2": mass2}


@transform(version=2, state=_ADAM_STATE, shard_local=True, validate=_config)
def unscaled_adamw(direction, state, *, betas=(.9, .99), eps=1e-8):
    denominator, root, mass2 = _variance(direction, state, betas[1], eps)
    mean, mass1 = numerics.normalized_mean(state["m"], direction / denominator, state["mass1"], betas[0])
    return mean * denominator, {"m": mean, "r": root, "mass1": mass1, "mass2": mass2}


def _sign(direction):
    return direction.sign()


def _identity(direction):
    return direction


def sign_laprop(*, betas=(.9, .99), eps=1e-8):
    return chain(floor_laprop(betas=betas, eps=eps), graft(_sign, _identity))


@transform(version=2, state={**_ADAM_STATE, "seen": Scalar(dtype=torch.bool)}, shard_local=True, validate=_config)
def adopt(direction, state, *, betas=(.9, .99), eps=1e-8):
    _, root, mass2 = _variance(direction, state, betas[1], eps)
    previous = state["r"]
    scaled = direction / previous.clamp_min(eps.to(direction.dtype))
    mean, mass1 = numerics.normalized_mean(state["m"], scaled, state["mass1"], betas[0])
    updated = {"m": mean, "r": root, "mass1": mass1, "mass2": mass2, "seen": torch.ones_like(state["seen"])}
    return Proposal(direction=mean, state=updated, ready=state["seen"],
                    retained={"r": root, "mass2": mass2, "seen": updated["seen"]})


@transform(version=2, state={**_ADAM_STATE, "slow": Vector(), "steps": Scalar(dtype=torch.int64)},
           shard_local=True, validate=_config)
def ademamix(direction, state, *, betas=(.9, .999, .9999), eps=1e-8,
             alpha=2., beta3_warmup=None, alpha_warmup=None):
    step = state["steps"] + 1
    beta1, beta2, beta3 = betas
    if beta3_warmup is not None:
        fraction = (step / beta3_warmup.clamp_min(1)).clamp_max(1)
        # 1 / -log(0) is zero: the exact zero-half-life endpoint needs no epsilon.
        lifetime = -(1 - fraction) / beta1.log() - fraction / beta3.log()
        scheduled = torch.exp(-1 / lifetime)
        beta3 = torch.where((beta3_warmup > 0) & (step < beta3_warmup), scheduled, beta3)
    if alpha_warmup is not None:
        alpha = alpha * torch.where(alpha_warmup > 0, (step / alpha_warmup.clamp_min(1)).clamp_max(1), 1.)
    denominator, root, mass2 = _variance(direction, state, beta2, eps)
    mean, mass1 = numerics.normalized_mean(state["m"], direction, state["mass1"], beta1)
    slow = numerics.ema(state["slow"], direction, beta3)
    value = mean / denominator + numerics.scale(slow / denominator, alpha)
    return value, {"m": mean, "r": root, "mass1": mass1, "mass2": mass2, "slow": slow, "steps": step}


@transform(version=2, state={"m": Vector(), "r": RMS(), "mass2": Scalar(),
                  "product": Scalar(initial=1), "steps": Scalar(dtype=torch.int64)},
           shard_local=True, static=("decoupled_weight_decay",), validate=_config)
def nadam_moments(direction, state, *, parameter, weight_decay, betas=(.9, .999), eps=1e-8,
                  momentum_decay=.004, decoupled_weight_decay=False):
    value = direction if decoupled_weight_decay else direction + numerics.scale(parameter, weight_decay)
    beta1, beta2 = betas
    step = state["steps"] + 1
    mu = beta1 * (1 - .5 * .96 ** (step * momentum_decay))
    next_mu = beta1 * (1 - .5 * .96 ** ((step + 1) * momentum_decay))
    product = state["product"] * mu
    mean = numerics.ema(state["m"], value, beta1)
    denominator, root, mass2 = _variance(value, state, beta2, eps)
    result = (numerics.scale(value / denominator, (1 - mu) / (1 - product))
              + numerics.scale(mean / denominator, next_mu / (1 - product * next_mu)))
    return result, {"m": mean, "r": root, "mass2": mass2, "product": product, "steps": step}


@transform(shard_local=True, static=("decoupled_weight_decay",), validate=_config)
def nadam_update(direction, *, parameter, lr, weight_decay, decoupled_weight_decay=False):
    return Proposal(iterate=decoupled_update(parameter, direction, lr=lr,
                                           weight_decay=weight_decay if decoupled_weight_decay else 0.))


def nadam(*, betas=(.9, .999), eps=1e-8, momentum_decay=.004, decoupled_weight_decay=False):
    return chain(nadam_moments(betas=betas, eps=eps, momentum_decay=momentum_decay,
                              decoupled_weight_decay=decoupled_weight_decay),
                 nadam_update(decoupled_weight_decay=decoupled_weight_decay))


@transform(shard_local=True, validate=_config)
def adamc_update(direction, *, parameter, lr, weight_decay, max_lr=.0025):
    return Proposal(iterate=decoupled_update(parameter, direction, lr=lr, weight_decay=lr / max_lr * weight_decay))


def adamc(*, lr=.0025, betas=(.9, .99), eps=1e-8, max_lr=None, inner=None):
    if max_lr is None:
        max_lr = lr.detach().clone() if isinstance(lr, torch.Tensor) else lr
    return chain(floor_adam(betas=betas, eps=eps) if inner is None else inner,
                 adamc_update(max_lr=max_lr))


_POLAR_COEFFICIENTS = ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377),
                       (3.7418, -5.5913, 2.3037), (2.8769, -3.1427, 1.2046), (2.8366, -3.0525, 1.2012))


@transform
def polar(direction):
    """Five origin Newton–Schulz polynomials in declared compute precision."""
    if direction.ndim != 2:
        raise ValueError("polar requires a logical matrix")
    unit, scale, root = numerics.unit_and_scale(direction)
    value = unit * ((scale / 1e-7) * root).clamp_max(1)
    value = value.T if direction.shape[0] > direction.shape[1] else value
    for a, b, c in _POLAR_COEFFICIENTS:
        gram = value @ value.T
        value = a * value + (b * gram + c * (gram @ gram)) @ value
    return value.T if direction.shape[0] > direction.shape[1] else value


@transform(validate=_config)
def scion_direction(direction, *, scale=1.):
    if not direction.numel():
        return direction.clone()
    if direction.ndim == 0:
        value = direction / direction.abs().clamp_min(1e-8)
    elif direction.ndim == 1 or direction.ndim >= 5:
        axis = 0
        magnitude = direction.abs().amax(dim=axis, keepdim=True)
        normalized = direction / torch.where(magnitude > 0, magnitude, 1.)
        root = normalized.square().mean(dim=axis, keepdim=True).sqrt()
        divisor = torch.where(root > 0, root, 1.)
        value = torch.where(magnitude >= 1e-8 / divisor, normalized / divisor, direction / 1e-8)
    else:
        spatial = math.prod(direction.shape[2:])
        value = polar.__wrapped__(direction.reshape(direction.shape[0], -1)).reshape_as(direction)
        value = value * (math.sqrt(direction.shape[0] / direction.shape[1]) / spatial)
    return numerics.scale(value, scale)


def scion(*, beta=.9, scale=1.):
    return chain(debiased_momentum(beta=beta), scion_direction(scale=scale))
