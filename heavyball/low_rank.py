"""Collection PSGD with Q = (I + U V.T) diag(d)."""

import math
from functools import partial

import torch

from . import numerics
from .random import domain_seed, normal
from .state import Scalar, StateSpec
from .transforms import Proposal, _ema_config, transform


def _shape(parameters, rank):
    size = sum(p.numel() for p in parameters.values())
    rank = max(1, round(math.log2(max(size, 1)))) if rank is None else rank
    return size, rank


def _initialize(parameters, *, rank, seed, stream):
    shape = _shape(parameters, rank)
    prototype = next(iter(parameters.values()))
    dtype = numerics.compute_dtype(prototype.dtype)
    for parameter in parameters.values():
        dtype = torch.promote_types(dtype, numerics.compute_dtype(parameter.dtype))
    coordinates = torch.arange(math.prod(shape), device=prototype.device, dtype=torch.int64)
    key = domain_seed(tuple(parameters), seed)
    values = normal(coordinates, coordinates.new_tensor(stream), key, dtype=dtype)
    return values.reshape(shape) / math.sqrt(max(shape[0], 1) * (shape[1] + 10))


def _diagonal_shape(parameters):
    return (sum(p.numel() for p in parameters.values()),)


def _action(u, v, d, gradient):
    value = d * gradient
    value = value + u @ (v.T @ value)
    return d * (value + v @ (u.T @ value))


def _pack(value, exponent=0.):
    # ponytail: one scale per contraction; per-product scaling if projection range requires it.
    scale = value.abs().amax() if value.numel() else value.new_zeros(())
    return value / torch.where(scale > 0, scale, 1.), scale.double().log() + exponent


def _add(left, right, sign=1.):
    scale = torch.maximum(left[1], right[1])
    scale = torch.where(torch.isfinite(scale), scale, 0.)
    value = ((left[1] - scale).exp().to(left[0].dtype) * left[0]
             + sign * (right[1] - scale).exp().to(right[0].dtype) * right[0])
    return _pack(value, scale)


def _mm(left, right):
    return _pack(left[0] @ right[0], left[1] + right[1])


def _transpose(value):
    return value[0].T, value[1]


def _outer(left, right):
    return _pack(left[0][:, None] * right[0], left[1] + right[1])


def _logabs(value):
    return value[0].abs().double().log() + value[1]


def _diagonal(value, diagonal, inverse=False):
    magnitude = _logabs(value) + (-1 if inverse else 1) * diagonal.abs().double().log()
    scale = magnitude.amax() if magnitude.numel() else magnitude.new_zeros(())
    scale = torch.where(torch.isfinite(scale), scale, 0.)
    return (value[0].sign() * diagonal.sign() * (magnitude - scale).exp().to(value[0].dtype), scale)


def _norm_log(value):
    return numerics.norm(value[0]).double().log() + value[1]


def _materialize(value):
    return value[0].sign() * _logabs(value).exp().to(value[0].dtype)


def _fit(u, v, d, probe, h, step, eps, update_u):
    if not d.numel():
        return u.clone(), v.clone(), d.clone(), u.new_ones((), dtype=torch.bool)
    ur, vr = _pack(u), _pack(v)
    unorm, vnorm = numerics.norm(ur[0]), numerics.norm(vr[0])
    balance = (unorm > 0) & (vnorm > 0)
    mean = (_norm_log(ur) + _norm_log(vr)) / 2
    ur = (torch.where(balance, ur[0] / torch.where(unorm > 0, unorm, 1.), ur[0]),
          torch.where(balance, mean, ur[1]))
    vr = (torch.where(balance, vr[0] / torch.where(vnorm > 0, vnorm, 1.), vr[0]),
          torch.where(balance, mean, vr[1]))
    identity = _pack(torch.eye(u.shape[1], dtype=u.dtype, device=u.device))
    system = _add(identity, _mm(_transpose(vr), ur))
    lu, pivots, info = torch.linalg.lu_factor_ex(system[0], check_errors=False)
    valid = info == 0
    # An invalid fit is rejected by the proposal; its solves must still be defined.
    lu = torch.where(valid, lu, torch.eye(u.shape[1], dtype=u.dtype, device=u.device))
    pivots = torch.where(valid, pivots, torch.arange(1, u.shape[1] + 1, dtype=pivots.dtype, device=u.device))

    def action(value, left, right):
        return _add(value, _mm(left, _mm(_transpose(right), value)))

    def inverse(value, left, right, adjoint=False):
        rhs = _mm(_transpose(right), value)
        solved = torch.linalg.lu_solve(lu, pivots, torch.where(valid, rhs[0], 0)[:, None],
                                      adjoint=adjoint).squeeze(1)
        correction = _mm(left, _pack(solved, rhs[1] - system[1]))
        return _add(value, correction, -1.)

    a = action(_diagonal((h, 0.), d), ur, vr)
    b = inverse(_diagonal((probe, 0.), d, inverse=True), vr, ur, adjoint=True)
    z, c = action(a, vr, ur), inverse(b, ur, vr)
    diagonal_log = d.abs().double().log()
    lf, lk = _logabs(z) + diagonal_log, _logabs(c) - diagonal_log
    sf, sk = z[0].sign() * d.sign(), c[0].sign() * d.sign()
    lp, lh = probe.abs().double().log(), h.abs().double().log()
    local = (torch.logaddexp(2 * lf, 2 * lp) + torch.logaddexp(2 * lk, 2 * lh)) / 2
    normalizer = torch.maximum(local.amax(), eps.double().log()) if d.numel() else eps.double().log()
    relative = (sf * h.sign() * (lf + lh - normalizer).exp()
                - probe.sign() * sk * (lp + lk - normalizer).exp())
    new_d = d * (1 - step * relative).to(d.dtype)
    w = (torch.where(update_u, vr[0], ur[0]), torch.where(update_u, vr[1], ur[1]))

    def rank(value):
        projected = _mm(_transpose(w), value)
        denominator = _norm_log(value) + _norm_log(_mm(w, projected))
        du = _mm(_outer(value, projected), system)
        dv = _outer(_add(value, _mm(vr, projected)), projected)
        return (torch.where(update_u, du[0], dv[0]), torch.where(update_u, du[1], dv[1])), denominator

    da, la = rank(a)
    db, lb = rank(b)
    normalizer = torch.maximum(torch.logaddexp(la, lb), eps.double().log())
    change = _add(db, da, -1.)
    change = change[0], change[1] + step.double().log() - normalizer
    new_u, new_v = _materialize(_add(ur, change)), _materialize(_add(vr, change))
    return (torch.where(update_u, new_u, _materialize(ur)),
            torch.where(update_u, _materialize(vr), new_v), new_d, valid)


def _validate(config, parameter):
    _ema_config(config, parameter)
    rank = config["rank"]
    if rank is not None and (not isinstance(rank, int) or isinstance(rank, bool) or rank < 1):
        raise ValueError("LRA rank must be a positive integer or None")
    seed = config["seed"]
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2 ** 64:
        raise ValueError("LRA seed must be an unsigned 64-bit integer")
    if any(not isinstance(config[key], bool) for key in ("delayed", "momentum_into_precond_update")):
        raise TypeError("LRA application and fitting-input choices must be static booleans")
    for name in ("eps", "precond_lr", "precond_init_scale"):
        value = config[name]
        if value is not None and not isinstance(value, torch.Tensor) and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be finite and positive")
    probability = config["preconditioner_update_probability"]
    if probability is not None and not isinstance(probability, torch.Tensor) and not 0 <= probability <= 1:
        raise ValueError("preconditioner_update_probability must lie in [0, 1]")
    if parameter is not None and not isinstance(parameter, dict):
        raise ValueError("PSGDLRA requires a named tensor collection")
    scale = config["precond_init_scale"]
    if parameter is not None and scale is not None:
        _ema_config({"eps": scale}, parameter)


def _update(direction, state, *, gradient, update_clock, rank, seed, delayed,
            momentum_into_precond_update, precond_lr, preconditioner_update_probability, precond_init_scale, eps):
    shapes = [value.shape for value in direction.values()]
    sizes = [value.numel() for value in direction.values()]
    g = torch.cat([value.reshape(-1) for value in direction.values()])
    raw = torch.cat([value.reshape(-1) for value in gradient.values()])
    if precond_init_scale is None:
        pieces = []
        for value in gradient.values():
            magnitude = value.abs().clamp_min(1e-12)
            scale = magnitude.amax() if magnitude.numel() else magnitude.new_ones(())
            moment = (magnitude / scale).pow(4).mean() if magnitude.numel() else scale.new_ones(())
            pieces.append(torch.ones_like(value).reshape(-1) * scale.pow(-.25) * moment.pow(-.0625))
        initial = torch.cat(pieces)
    else:
        initial = torch.ones_like(g) * precond_init_scale
    u, v = state["u"], state["v"]
    d = torch.where(state["seen"], state["d"], initial)
    probability = preconditioner_update_probability
    if probability is None:
        probability = (.999 ** (update_clock.to(torch.float64) + 1 - 1000).clamp_min(0)).clamp_min(.03)
    mass = state["fit_mass"] + probability
    due = mass >= 1

    def fit(u, v, d, g, raw):
        coordinates = torch.arange(g.numel(), device=g.device, dtype=torch.int64)
        probe = normal(coordinates, state["fits"] + 2, domain_seed(tuple(direction), seed), dtype=g.dtype)
        h = g if momentum_into_precond_update else raw
        h = h + (1e-9 + torch.finfo(torch.float32).eps * h.abs()) * probe
        return _fit(u, v, d, probe, h, precond_lr, eps, state["fits"] % 2 == 1)

    updated = torch.cond(due, fit, lambda u, v, d, g, raw:
                         (u.clone(), v.clone(), d.clone(), u.new_ones((), dtype=torch.bool)), (u, v, d, g, raw))
    value = _action(*((u, v, d) if delayed else updated[:3]), g)
    values = dict(zip(direction, (piece.reshape(shape) for piece, shape in zip(value.split(sizes), shapes))))
    return Proposal(direction=values, state={"u": updated[0], "v": updated[1], "d": updated[2],
                    "fit_mass": mass - due.to(mass.dtype), "fits": state["fits"] + due.to(torch.int64),
                    "seen": torch.ones_like(state["seen"])}, valid=updated[3])


def psgd_lra(*, rank=None, precond_lr=.1, preconditioner_update_probability=None, precond_init_scale=None,
             momentum_into_precond_update=True, delayed=False, seed=0, eps=1e-8):
    """Whitening PSGD over a stable collection, with one resumable low-rank history."""
    state = {name: StateSpec("low_rank_factor", shape=partial(_shape, rank=rank),
                            initial=partial(_initialize, rank=rank, seed=seed, stream=stream))
             for name, stream in (("u", 0), ("v", 1))}
    state.update(d=StateSpec("diagonal_factor", shape=_diagonal_shape, initial=1),
                 fits=Scalar(dtype=torch.int64), fit_mass=Scalar(), seen=Scalar(dtype=torch.bool))
    return transform(_update, state=state, collection=True, validate=_validate,
                     static=("rank", "seed", "delayed", "momentum_into_precond_update"))(
        rank=rank, seed=seed, delayed=delayed, momentum_into_precond_update=momentum_into_precond_update,
        precond_lr=precond_lr, preconditioner_update_probability=preconditioner_update_probability,
        precond_init_scale=precond_init_scale, eps=eps)
