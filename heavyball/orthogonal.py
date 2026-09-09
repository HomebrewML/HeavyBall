"""Logical-parameter polynomial and radial optimizer recipes."""

import math
from dataclasses import dataclass

import torch

from . import numerics
from .adaptive import _config, floor_adam, floor_laprop, nadam_update, polar, rmsprop
from .state import Scalar, StateSpec, Vector
from .transforms import Chain, Proposal, chain, debiased_momentum, momentum, sgd, transform


@dataclass(frozen=True)
class _MatrixRecipe(Chain):
    def bind(self, parameter):
        return self.children[parameter.ndim >= 2].bind(parameter)

    def describe(self):
        return {"logical_rank": {"below_two": self.children[0].describe(),
                                 "matrix": self.children[1].describe()}}


def _momentum_update(direction, state, beta, nesterov, heavyball):
    function = sgd if heavyball else momentum if nesterov else debiased_momentum
    mean, updated = function.__wrapped__(direction, state, beta=beta)
    value = direction + numerics.scale(mean, beta if heavyball else 1.) if nesterov else mean
    return value, updated


def _muon_beta(direction, state, *, beta, nesterov, heavyball_momentum):
    return _momentum_update(direction, state, beta, nesterov, heavyball_momentum)


def _muon_betas(direction, state, *, betas, nesterov):
    return _momentum_update(direction, state, betas[0], nesterov, False)


def _momentum_recipe(function, **config):
    flags = tuple(name for name in ("nesterov", "heavyball_momentum") if name in config)
    if any(not isinstance(config[name], bool) for name in flags):
        raise TypeError("momentum choices must be static booleans")
    state = {"m": Vector()}
    if not config["nesterov"] and not config.get("heavyball_momentum", False):
        state["mass"] = Scalar()
    return transform(function, state=state, version=2 if "mass" in state else 1, shard_local=True, static=flags, validate=_config)(**config)


@transform
def muon_direction(direction):
    if direction.ndim < 2 or not direction.numel():
        return direction.clone()
    rows = direction.shape[0]
    columns = direction.numel() // rows
    value = polar.__wrapped__(direction.reshape(rows, columns))
    return value.reshape_as(direction) * math.sqrt(max(1., rows / columns))


def muon(*, beta=.9, nesterov=True, heavyball_momentum=False):
    return chain(_momentum_recipe(_muon_beta, beta=beta, nesterov=nesterov,
                                  heavyball_momentum=heavyball_momentum), muon_direction())


def muon_adamw(*, betas=(.9, .99), eps=1e-8, nesterov=True):
    return _MatrixRecipe((floor_adam(betas=betas, eps=eps),
                          chain(_momentum_recipe(_muon_betas, betas=betas, nesterov=nesterov), muon_direction())))


def muon_laprop(*, betas=(.9, .99), eps=1e-8):
    return chain(floor_laprop(betas=betas, eps=eps), muon_direction())


@transform(validate=_config)
def ortho_grad(direction, *, parameter, eps=1e-8):
    unit_p, scale_p, root_p = numerics.unit_and_scale(parameter)
    _, scale_g, root_g = numerics.unit_and_scale(direction)
    g = direction / torch.where(scale_g > 0, scale_g, 1.)
    complement = torch.sigmoid(eps.double().log() - 2 * (scale_p.double().log() + root_p.double().log()))
    projection = unit_p * (unit_p * g).sum()
    z = (g - projection) + numerics.scale(projection, complement)
    unit_z, scale_z, root_z = numerics.unit_and_scale(z)
    # The origin graft floor attenuates tiny residuals; removing it changes the method.
    attenuation = (scale_g.double().log() + scale_z.double().log() + root_z.double().log()
                   - math.log(1e-6)).clamp_max(0).exp()
    return numerics.scale(unit_z * root_g, attenuation) * scale_g


def ortho_laprop(*, betas=(.9, .99), eps=1e-8):
    return chain(ortho_grad(eps=eps), floor_laprop(betas=betas, eps=eps))


def laprop_ortho(*, betas=(.9, .99), eps=1e-8):
    return chain(floor_laprop(betas=betas, eps=eps), ortho_grad(eps=eps))


def _radius(parameter):
    _, scale, root = numerics.unit_and_scale(parameter.to(numerics.compute_dtype(parameter.dtype)))
    return torch.stack((scale, root))


@transform(state={"radius": StateSpec("radius", shape=(2,), initial=_radius)})
def hyperball_update(direction, state, *, parameter, lr, weight_decay):
    pu, ps, pr = numerics.unit_and_scale(parameter)
    gu, gs, gr = numerics.unit_and_scale(direction)
    logp, logg = ps.double().log() + pr.double().log(), gs.double().log() + gr.double().log()
    hu, logh = _sum_units(gu, logg, pu, weight_decay.double().log() + logp)
    radius_scale, radius_root = state["radius"].unbind()
    logn = radius_scale.double().log() + radius_root.double().log()
    step = lr.double().log() + logn + (logh - math.log(1e-12)).clamp_max(0)
    qu, logq = _sum_units(pu, logp, -hu, step)
    attenuation = (logq - math.log(1e-12)).clamp_max(0).exp()
    return Proposal(iterate=numerics.scale(qu * radius_root, attenuation) * radius_scale, state=state)


def _sum_units(a, loga, b, logb):
    maximum = torch.maximum(loga, logb)
    maximum = torch.where(torch.isfinite(maximum), maximum, 0.)
    combined = numerics.scale(a, (loga - maximum).exp()) + numerics.scale(b, (logb - maximum).exp())
    unit, scale, root = numerics.unit_and_scale(combined)
    return unit, maximum + scale.double().log() + root.double().log()


def hyperball_adamw(*, beta=.99, eps=1e-8):
    return chain(rmsprop(beta=beta, eps=eps), _MatrixRecipe((nadam_update(decoupled_weight_decay=True), hyperball_update())))
