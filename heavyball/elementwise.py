"""Elementwise transforms and the optimizers made of them. A transform reads its state promoted to the
compute dtype and writes it back through `store`. Diagonal second moments are stored as RMS values and
advanced with `torch.hypot` so extreme finite scales never overflow. Leaf-wide reductions go through
`leaf_sum`, `leaf_max`, and `leaf_norm`, which reduce across the ranks holding a sharded leaf."""

import gc
import math
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor

from .optimizer import (
    Optimizer,
    StatKey,
    _called_by_dcp_init_optim_state,
    _contiguous_stride,
    _rounding_scope,
    _serialize_stat_key,
    _whole_split,
    arguments,
    batch_view,
    checked,
    constants_of,
    count,
    debias_cell,
    decay_cells,
    decay_from_omb,
    decay_scale,
    is_step_dependent,
    keys_of,
    leaf_max,
    leaf_norm,
    leaf_norms,
    leaf_sum,
    leaf_sums,
    local,
    param_target,
    parameter_of,
    promote,
    reads_of,
    resolve_stat_key,
    safe_scale,
    scalar,
    state_target,
    store,
    transform,
    transport_of,
    wide_of,
    write_modal,
)
from .sharding import reduce_shards


def beta(group, index, count_vals=2):
    if "betas" in group:
        values = tuple(group["betas"])
    elif "beta" in group:
        values = (group["beta"], 0.0)
    else:
        raise ValueError("transform requires 'betas' or 'beta' in parameter group")
    allowed = (count_vals,) if isinstance(count_vals, int) else count_vals
    if len(values) not in allowed:
        raise ValueError(f"invalid betas={group['betas']!r}")
    return checked("betas", values[index], 0.0, 1.0, high_open=True)


def eps(group):
    return checked("eps", group["eps"], 0.0, low_open=True)


def half_life(b):
    return math.log(0.5) / math.log(b + 1e-8) - 1


def h_beta1(group, count_vals=2):
    b1 = beta(group, 0, count_vals)
    return {"beta1": b1, **decay_cells("omb1", b1)}


def h_beta2(group, count_vals=2):
    if group.get("palm"):
        scale = checked("beta2_scale", group["beta2_scale"], 0.0, 1.0, low_open=True)
        omb2 = max(group.get("step", 0), 1) ** -scale
    else:
        omb2 = 1.0 - beta(group, 1, count_vals)
    return {**decay_from_omb("omb2", omb2), "eps": eps(group)}


def h_adam(group):
    return {**h_beta1(group), **h_beta2(group)}


def _sm_key(group):
    return resolve_stat_key(group.get("second_moment"))


def _sm_reads(group):
    sk = _sm_key(group)
    return (sk,) if sk is not None else ()


def _sm_consts(group):
    return {"_sm": _sm_key(group), "_graft": bool(group.get("graft", True))}


def _sm_graft(group):
    return _sm_key(group) is not None and bool(group.get("graft", True))


def _sm_keys(*base, extra=("true_rms",)):
    return lambda group: base + (extra if _sm_graft(group) else ())


def _sm_transport(base, extra):
    return lambda group: {**base, **(extra if _sm_graft(group) else {})}


def _is_palm(group):
    return bool(group.get("palm"))


def rms_update(rms, g, weight):
    """rms <- root of the debiased EMA of g * g, kept as a root so the state never squares."""
    return torch.hypot(rms * (1 - weight).clamp(0.0, 1.0).sqrt(), g * weight.clamp(0.0, 1.0).sqrt())


def graft(magnitude, direction, leaf, floor=1e-6):
    """The direction rescaled to the magnitude's leaf-wide L2 norm."""
    mag_n, dir_n = leaf_norms((magnitude, direction), leaf)
    return direction * (mag_n / dir_n.clamp_min(floor))


def _as_chain(spec):
    return (spec,) if callable(spec) else tuple(spec)


def grafted(
    magnitude: Callable[..., Any] | Sequence[Callable[..., Any]],
    direction: Callable[..., Any] | Sequence[Callable[..., Any]],
    *,
    floor: float = 1e-6,
) -> Callable[..., Any]:
    """Compose two transforms (or transform sequences) into one grafted update: direction scaled to
    magnitude's leaf-wide L2 norm. State keys are namespaced as `mag.<idx>.<k>` and `dir.<idx>.<k>`."""
    mag_chain = _as_chain(magnitude)
    dir_chain = _as_chain(direction)
    if not mag_chain or not dir_chain:
        raise ValueError("grafted requires non-empty magnitude and direction transforms")
    all_fns = mag_chain + dir_chain
    if any(fn.applies for fn in all_fns):
        raise ValueError("grafted transforms must return directions, not applies=True")
    checked("floor", floor, 0.0)

    def _keys(group, param=None):
        return tuple(f"mag.{i}.{k}" for i, fn in enumerate(mag_chain) for k in keys_of(fn, group, param)) + tuple(
            f"dir.{i}.{k}" for i, fn in enumerate(dir_chain) for k in keys_of(fn, group, param)
        )

    def _wide(group, param=None):
        return tuple(f"mag.{i}.{k}" for i, fn in enumerate(mag_chain) for k in wide_of(fn, group, param)) + tuple(
            f"dir.{i}.{k}" for i, fn in enumerate(dir_chain) for k in wide_of(fn, group, param)
        )

    def _transport(group):
        out = {}
        for prefix, sub in (("mag.", mag_chain), ("dir.", dir_chain)):
            for i, fn in enumerate(sub):
                for k, kind in transport_of(fn, group).items():
                    out[f"{prefix}{i}.{k}"] = kind
        return out

    def _hyper(group):
        cells = {}
        for fn in all_fns:
            for name, value in fn.hyper(group).items():
                if name in cells and cells[name] != value:
                    raise ValueError(f"grafted transforms disagree on {name}")
                cells[name] = value
        return cells

    def _constants(group):
        consts = {}
        for fn in all_fns:
            for name, value in constants_of(fn, group).items():
                if name in consts and consts[name] != value:
                    raise ValueError(f"grafted transforms disagree on constant {name!r}")
                consts[name] = value
        return consts

    def _init(param, grad, group, dtype):
        made = {}
        for prefix, sub in (("mag.", mag_chain), ("dir.", dir_chain)):
            for i, fn in enumerate(sub):
                sub_made = fn.init(param, grad, group, dtype) if fn.init else {}
                for k in keys_of(fn, group, param):
                    made[f"{prefix}{i}.{k}"] = sub_made[k] if k in sub_made else torch.zeros_like(param, dtype=dtype)
        return made

    def _reads(group):
        seen = []
        for fn in all_fns:
            for sk in reads_of(fn, group):
                if sk not in seen:
                    seen.append(sk)
        return tuple(seen)

    def _run_sub(sub, prefix, u_in, leaf, state, cells):
        cur = u_in
        for i, fn in enumerate(sub):
            tag = f"{prefix}{i}."
            sub_st = {k[len(tag) :]: v for k, v in state.items() if k.startswith(tag)}
            cur = fn(cur, leaf, sub_st, cells)
        return cur

    @transform(
        _keys,
        hyper=_hyper,
        constants=_constants,
        init=_init,
        wide=_wide,
        transport=_transport,
        whole=any(fn.whole for fn in all_fns),
        seeds=any(fn.seeds for fn in all_fns),
        parameter=lambda g: any(parameter_of(fn, g) for fn in all_fns),
        batchable=all(fn.batchable for fn in all_fns),
        step_dependent=lambda g: any(is_step_dependent(fn, g) for fn in all_fns),
        reads=_reads,
    )
    def combined(u, leaf, state, cells):
        mag_u = _run_sub(mag_chain, "mag.", u, leaf, state, cells)
        dir_u = _run_sub(dir_chain, "dir.", u, leaf, state, cells)
        return graft(mag_u, dir_u, leaf, floor=floor)

    return combined


@transform("momentum", hyper=h_beta1, transport={"momentum": "linear"})
def momentum(u, leaf, state, cells):
    v = promote(state["momentum"]) * scalar(cells, "beta1", u.dtype) + u
    store(state["momentum"], v)
    return v


@transform("momentum", hyper=h_beta1, transport={"momentum": "linear"})
def nesterov_momentum(u, leaf, state, cells):
    beta1 = scalar(cells, "beta1", u.dtype)
    v = promote(state["momentum"]) * beta1 + u
    store(state["momentum"], v)
    return u + v * beta1


@transform("exp_avg", hyper=h_beta1, transport={"exp_avg": "linear"})
def exp_avg(u, leaf, state, cells):
    m = promote(state["exp_avg"]).lerp(u, scalar(cells, "omb1", u.dtype))
    store(state["exp_avg"], m)
    return m


@transform("exp_avg", hyper=h_beta1, transport={"exp_avg": "linear"})
def nesterov_ema(u, leaf, state, cells):
    m = promote(state["exp_avg"]).lerp(u, scalar(cells, "omb1", u.dtype))
    store(state["exp_avg"], m)
    return u + m


def _graft_norm(out, direction, leaf, eps_val, mass=None):
    out_n, dir_n = leaf_norms((out, direction), leaf)
    if mass is not None:
        return direction * (mass * out_n / (mass * dir_n + eps_val))
    return direction * (out_n / (dir_n + eps_val))


def _sm_rms_step(u, leaf, state, cells, w2, eps_val, make_dir, *, mass=None):
    """Shared second-moment / TrueGrad RMS step for transforms whose numerator is independent of `rms`."""
    sm_key = cells.get("_sm")
    if sm_key is None or sm_key not in leaf.stats:
        rms = rms_update(promote(state["rms"]), u, w2)
        store(state["rms"], rms)
        return make_dir(rms)
    sm_rms = promote(leaf.stats[sm_key]).clamp_min(0).sqrt()
    if not cells.get("_graft", True):
        rms = rms_update(promote(state["rms"]), sm_rms, w2)
        store(state["rms"], rms)
        return make_dir(rms)
    rms = rms_update(promote(state["rms"]), u, w2)
    true = rms_update(promote(state["true_rms"]), sm_rms, w2)
    store(state["rms"], rms)
    store(state["true_rms"], true)
    return _graft_norm(make_dir(rms), make_dir(true), leaf, eps_val, mass)


def _sm_norm_ema_step(u, leaf, state, cells, w1, w2, eps_val, *, lagged=False, rescale=False):
    """Shared second-moment / TrueGrad step for transforms that average RMS-normalized gradients
    (`laprop`, `unscaled_adam`, and `adopt`)."""

    def one(src, rms_key, ema_key):
        rms = promote(state[rms_key])
        if not lagged:
            rms = rms_update(rms, src, w2)
            store(state[rms_key], rms)
        denom = rms.clamp_min(eps_val)
        m = promote(state[ema_key]).lerp(u / denom, w1)
        store(state[ema_key], m)
        if lagged:
            store(state[rms_key], rms_update(rms, src, w2))
        return m * denom if rescale else m

    sm_key = cells.get("_sm")
    if sm_key is None or sm_key not in leaf.stats:
        return one(u, "rms", "exp_avg")
    sm_rms = promote(leaf.stats[sm_key]).clamp_min(0).sqrt()
    if not cells.get("_graft", True):
        return one(sm_rms, "rms", "exp_avg")
    out = one(u, "rms", "exp_avg")
    direction = one(sm_rms, "true_rms", "true_exp_avg")
    mass = scalar(cells, "omb1", u.dtype) / w1
    return _graft_norm(out, direction, leaf, eps_val, mass)


def _adamc_scale_wd(cells, group):
    """Scale decoupled weight decay by `lr / max_lr` (AdamC / OnlineKLShampoo)."""
    cells["weight_decay"] = cells["weight_decay"] * cells["lr"] / checked("max_lr", group["max_lr"], 0.0, low_open=True)
    return cells


def _cautious_mask(u, p):
    return ((u.signbit() == p.signbit()) | (u == 0) | (p == 0)).to(p.dtype)


@transform(
    _sm_keys("exp_avg", "rms"),
    hyper=h_adam,
    constants=_sm_consts,
    transport=_sm_transport({"exp_avg": "linear", "rms": "rms"}, {"true_rms": "rms"}),
    step_dependent=_is_palm,
    reads=_sm_reads,
)
def adam(u, leaf, state, cells):
    """Debiased moments; with a `second_moment` stat plugin, grafts the stat-driven direction onto
    the ordinary norm by default (`graft=True`) or replaces the second moment directly (`graft=False`)."""
    dtype = u.dtype
    eps_val = scalar(cells, "eps", dtype)
    w1 = batch_view(debias_cell(leaf.clock, "omb1", cells, dtype), u)
    w2 = batch_view(debias_cell(leaf.clock, "omb2", cells, dtype), u)
    m = promote(state["exp_avg"]).lerp(u, w1)
    store(state["exp_avg"], m)
    return _sm_rms_step(
        u, leaf, state, cells, w2, eps_val, lambda r: m / r.clamp_min(eps_val), mass=scalar(cells, "omb1", dtype) / w1
    )


@transform(
    _sm_keys("rms"),
    hyper=h_beta2,
    constants=_sm_consts,
    transport=_sm_transport({"rms": "rms"}, {"true_rms": "rms"}),
    step_dependent=_is_palm,
    reads=_sm_reads,
)
def rmsprop(u, leaf, state, cells):
    dtype = u.dtype
    eps_val = scalar(cells, "eps", dtype)
    w2 = batch_view(debias_cell(leaf.clock, "omb2", cells, dtype), u)
    return _sm_rms_step(u, leaf, state, cells, w2, eps_val, lambda r: u / r.clamp_min(eps_val))


@transform(
    _sm_keys("exp_avg", "rms", extra=("true_exp_avg", "true_rms")),
    hyper=h_adam,
    constants=_sm_consts,
    transport=_sm_transport({"exp_avg": "linear", "rms": "rms"}, {"true_exp_avg": "linear", "true_rms": "rms"}),
    step_dependent=_is_palm,
    reads=_sm_reads,
)
def laprop(u, leaf, state, cells):
    dtype = u.dtype
    w1 = batch_view(debias_cell(leaf.clock, "omb1", cells, dtype), u)
    w2 = batch_view(debias_cell(leaf.clock, "omb2", cells, dtype), u)
    return _sm_norm_ema_step(u, leaf, state, cells, w1, w2, scalar(cells, "eps", dtype))


@transform(
    _sm_keys("exp_avg", "rms", extra=("true_exp_avg", "true_rms")),
    hyper=h_adam,
    constants=_sm_consts,
    transport=_sm_transport({"exp_avg": "linear", "rms": "rms"}, {"true_exp_avg": "linear", "true_rms": "rms"}),
    step_dependent=_is_palm,
    reads=_sm_reads,
)
def unscaled_adam(u, leaf, state, cells):
    """Adam's normalized EMA direction rescaled by the root second moment."""
    dtype = u.dtype
    w1 = batch_view(debias_cell(leaf.clock, "omb1", cells, dtype), u)
    w2 = batch_view(debias_cell(leaf.clock, "omb2", cells, dtype), u)
    return _sm_norm_ema_step(u, leaf, state, cells, w1, w2, scalar(cells, "eps", dtype), rescale=True)


def _adopt_init(param, grad, group, dtype):
    g_abs = grad.to(dtype).abs()
    sm_key = _sm_key(group)
    if sm_key is not None and not param.is_meta:
        sm_val = getattr(param, sm_key.name, None)
        if sm_val is not None:
            sm_rms = sm_val.to(dtype).clamp_min(0).sqrt()
            return {"rms": g_abs, "true_rms": sm_rms} if _sm_graft(group) else {"rms": sm_rms}
    if _sm_graft(group):
        return {"rms": g_abs, "true_rms": g_abs.clone()}
    return {"rms": g_abs}


@transform(
    _sm_keys("exp_avg", "rms", extra=("true_exp_avg", "true_rms")),
    hyper=h_adam,
    constants=_sm_consts,
    init=_adopt_init,
    transport=_sm_transport({"exp_avg": "linear", "rms": "rms"}, {"true_exp_avg": "linear", "true_rms": "rms"}),
    seeds=True,
    step_dependent=_is_palm,
    reads=_sm_reads,
)
def adopt(u, leaf, state, cells):
    """The first gradient seeds the RMS second moment and writes nothing; then the momentum of the
    gradient normalized by the previous second moment."""
    dtype = u.dtype
    w1 = batch_view(debias_cell(leaf.clock - 1, "omb1", cells, dtype), u)
    w2 = batch_view(debias_cell(leaf.clock, "omb2", cells, dtype), u)
    return _sm_norm_ema_step(u, leaf, state, cells, w1, w2, scalar(cells, "eps", dtype), lagged=True)


def h_nadam(group):
    return {**h_adam(group), "momentum_decay": checked("momentum_decay", group["momentum_decay"])}


def _mu_init(param, grad, group, dtype):
    return {"mu_product": torch.ones((), dtype=dtype, device=param.device)}


@transform(
    _sm_keys("exp_avg", "rms", "mu_product"),
    hyper=h_nadam,
    constants=_sm_consts,
    init=_mu_init,
    transport=_sm_transport({"exp_avg": "linear", "rms": "rms"}, {"true_rms": "rms"}),
    parameter=lambda g: not g.get("decoupled_weight_decay", True),
    step_dependent=_is_palm,
    reads=_sm_reads,
)
def nadam(u, leaf, state, cells):
    """PyTorch's NAdam momentum schedule with a raw first moment and the debiased root second moment.
    `decoupled_weight_decay=False` adds wd * p to the gradient first."""
    dtype = u.dtype
    eps_val = scalar(cells, "eps", dtype)
    if "coupled_decay" in cells:
        u = u + promote(leaf.param) * scalar(cells, "coupled_decay", dtype)
    beta1, step = scalar(cells, "beta1", dtype), leaf.clock.to(dtype)
    memo = cells.get("_memo")
    if memo is not None:
        base = memo.get(("96", dtype))
        if base is None:
            base = memo[("96", dtype)] = torch.full_like(beta1, 0.96)
    else:
        base = torch.full_like(beta1, 0.96)
    md = scalar(cells, "momentum_decay", dtype)
    mu = beta1 * (1 - 0.5 * torch.pow(base, step * md))
    mu_next = beta1 * (1 - 0.5 * torch.pow(base, (step + 1) * md))
    w2 = batch_view(debias_cell(leaf.clock, "omb2", cells, dtype), u)
    m = promote(state["exp_avg"]).lerp(u, scalar(cells, "omb1", dtype))
    product = promote(state["mu_product"]) * mu
    store(state["exp_avg"], m)
    store(state["mu_product"], product)
    mu_v, mu_next_v, prod_v = batch_view(mu, u), batch_view(mu_next, u), batch_view(product, u)
    c1 = (1 - mu_v) / (1 - prod_v)
    c2 = mu_next_v / (1 - prod_v * mu_next_v)
    return _sm_rms_step(
        u,
        leaf,
        state,
        cells,
        w2,
        eps_val,
        lambda r: (lambda d: u / d * c1 + m / d * c2)(r.clamp_min(eps_val)),
    )


def h_ademamix(group):
    b1, b2, b3 = (beta(group, i, 3) for i in range(3))
    step = group.get("step", 0)
    warm_beta = group.get("beta3_warmup")
    warm_alpha = group.get("alpha_warmup")
    if warm_beta is not None:
        warm_beta = count("beta3_warmup", warm_beta)
    if warm_alpha is not None:
        warm_alpha = count("alpha_warmup", warm_alpha)
    alpha = checked("alpha", group["alpha"], -math.inf, math.inf)
    if warm_alpha and step < warm_alpha:
        alpha = alpha * step / warm_alpha
    if warm_beta and step < warm_beta:
        target = (1 - step / warm_beta) * half_life(b1) + step / warm_beta * half_life(b3)
        b3 = min(max(0.5 ** (1 / (target + 1)), 0.0), 1 - 1e-8)
    b2_cells = h_beta2(group, 3)
    return {**decay_cells("omb1", b1), **b2_cells, **decay_cells("omb3", b3), "alpha": alpha}


def _ademamix_step_dependent(group):
    return bool(group.get("palm") or group.get("alpha_warmup") or group.get("beta3_warmup"))


@transform(
    _sm_keys("exp_avg_fast", "exp_avg_slow", "rms"),
    hyper=h_ademamix,
    constants=_sm_consts,
    transport=_sm_transport({"exp_avg_fast": "linear", "exp_avg_slow": "linear", "rms": "rms"}, {"true_rms": "rms"}),
    step_dependent=_ademamix_step_dependent,
    reads=_sm_reads,
)
def ademamix(u, leaf, state, cells):
    """Debiased fast EMA, raw slow EMA, and debiased root second moment."""
    dtype = u.dtype
    eps_val = scalar(cells, "eps", dtype)
    fast = promote(state["exp_avg_fast"]).lerp(u, batch_view(debias_cell(leaf.clock, "omb1", cells, dtype), u))
    slow = promote(state["exp_avg_slow"]).lerp(u, scalar(cells, "omb3", dtype))
    w2 = batch_view(debias_cell(leaf.clock, "omb2", cells, dtype), u)
    store(state["exp_avg_fast"], fast)
    store(state["exp_avg_slow"], slow)
    num = fast + slow * scalar(cells, "alpha", dtype)
    return _sm_rms_step(u, leaf, state, cells, w2, eps_val, lambda r: num / r.clamp_min(eps_val))


@transform()
def sign(u, leaf, state, cells):
    return graft(u, u.sign(), leaf)


@transform(hyper=lambda group: {"eps": eps(group)}, parameter=True)
def orthograd(u, leaf, state, cells):
    """OrthoGrad (arXiv:2501.04697): remove the component along the parameter, keep the norm.
    Packs `(||w||^2, ||u||^2, <w, u>)` into one reduction (2 collectives total instead of 8)."""
    w = promote(leaf.param)
    dtype = u.dtype
    if dtype is not torch.float64:
        wd, ud = w.to(torch.float64), u.to(torch.float64)
        ww, uu, wu = leaf_sums((wd * wd, ud * ud, wd * ud), leaf)
        coeff = (wu / (ww + cells["eps"])).to(dtype)
        out = u - w * coeff
        return out * (uu.sqrt().to(dtype) / leaf_norm(out, leaf).clamp_min(1e-6))
    sw_safe = safe_scale(leaf_max(w.abs(), leaf).clamp_min(0.0))
    su_safe = safe_scale(leaf_max(u.abs(), leaf).clamp_min(0.0))
    ws, us = w / sw_safe, u / su_safe
    # eps / sw_safe^2 keeps the exact eps denominator floor in unscaled units when sw is small.
    eps_scaled = scalar(cells, "eps", dtype) / sw_safe / sw_safe
    coeff = leaf_sum(ws * us, leaf) / (leaf_sum(ws * ws, leaf) + eps_scaled)
    out = us - ws * coeff
    return graft(u, out, leaf)


def _norm_init(param, grad, group, dtype):
    if param.is_meta:
        return {"init_norm": torch.empty((), dtype=dtype, device=param.device)}
    raw = local(param).detach().to(dtype)
    local_max = raw.abs().amax() if raw.numel() else raw.new_zeros(())
    top = reduce_shards(local_max, param, "max")
    local_sq = (raw / safe_scale(top)).square().sum() if raw.numel() else raw.new_zeros(())
    scaled_sq = reduce_shards(local_sq, param, "sum")
    return {"init_norm": (top * scaled_sq.sqrt()).reshape(())}


@transform("init_norm", init=_norm_init, applies=True, parameter=True)
def hyperball(u, leaf, state, cells):
    """A unit step of the initial norm, then the parameter rescaled back onto its initial-norm sphere."""
    p, dtype = promote(leaf.param), u.dtype
    u = u + p * scalar(cells, "weight_decay", dtype)
    n = batch_view(promote(state["init_norm"]), u)
    p = p - scalar(cells, "lr", dtype) * n * (u / leaf_norm(u, leaf).clamp_min(1e-12))
    return p * (n / leaf_norm(p, leaf).clamp_min(1e-12))


@transform(parameter=True)
def relative_update(u, leaf, state, cells):
    """Scale the update Frobenius norm to the current weight Frobenius norm without projecting the weight."""
    wn, un = leaf_norms((promote(leaf.param), u), leaf)
    scale = torch.where((wn < 1e-12) | (un < 1e-12), torch.zeros_like(un), wn / un.clamp_min(1e-12))
    return u * scale


def frob_ball(max_norm: float | None = None, eps: float = 1e-12) -> Callable[..., Any]:
    """Post-commit projection onto the Frobenius ball `||W||_F <= max_norm`
    (the leaf's initial Frobenius norm when `max_norm` is `None`)."""
    eps_f = checked("eps", eps, low=0.0, low_open=True)
    cap_f = None if max_norm is None else checked("max_norm", max_norm)
    keys = ("init_norm",) if cap_f is None else ()
    init = _norm_init if cap_f is None else None

    @transform(*keys, init=init, retract=True)
    def frob_ball(p, leaf, state, cells):
        cap = batch_view(promote(state["init_norm"]), p) if cap_f is None else cap_f
        return p * (cap / leaf_norm(p, leaf).clamp_min(eps_f)).clamp_max(1.0)

    return frob_ball


def _z_init(param, grad, group, dtype):
    return {"z": param.detach().to(dtype).clone()}


@transform("z", init=_z_init, applies=True, parameter=True, hyper=h_beta1)
def schedule_free(u, leaf, state, cells):
    """Schedule-free update with the group's averaging weight ckp1 (see SFAdamW)."""
    p, z, dtype = promote(leaf.param), promote(state["z"]), u.dtype
    lr, c = scalar(cells, "lr", dtype), scalar(cells, "ckp1", dtype)
    u = u + p * scalar(cells, "weight_decay", dtype)
    p = p.lerp(z, c) + u * (lr * (scalar(cells, "beta1", dtype) * (1 - c)) - lr)
    store(state["z"], z - lr * u)
    return p


@transform(
    "z",
    "exp_avg",
    init=_z_init,
    applies=True,
    hyper=lambda group: {**h_beta1(group), "ball": checked("sam_step_size", group["sam_step_size"])},
    transport={"exp_avg": "linear"},
)
def msam(u, leaf, state, cells):
    """Momentum-SAM: z is the iterate, the parameter sits `sam_step_size` ahead along the momentum."""
    dtype = u.dtype
    m = promote(state["exp_avg"]).lerp(u, batch_view(debias_cell(leaf.clock, "omb1", cells, dtype), u))
    z = promote(state["z"]) * decay_scale(cells, dtype) - scalar(cells, "lr", dtype) * m
    store(state["exp_avg"], m)
    store(state["z"], z)
    return z - m / leaf_norm(m, leaf).clamp_min(1e-8) * scalar(cells, "ball", dtype)


@transform()
def caution(u, leaf, state, cells):
    """Cautious optimizers (arXiv:2411.16085): drop entries whose sign disagrees with the gradient, rescale the rest."""
    g = promote(leaf.grad)
    keep = ((g > 0) & (u > 0)) | ((g < 0) & (u < 0))
    kept = leaf_sum(keep.to(torch.int64), leaf)
    return u.masked_fill(~keep, 0) * (leaf.size / kept.clamp_min(1).to(torch.float64)).to(u.dtype)


@transform(
    "mars_old_grad",
    hyper=lambda group: {**h_beta1(group, (2, 3)), "mars_gamma": checked("mars_gamma", group["mars_gamma"])},
    transport={"mars_old_grad": "linear"},
)
def mars(u, leaf, state, cells):
    """MARS (arXiv:2411.10438): the gradient plus gamma * beta1 / (1 - beta1) times its change from
    the previous step's, clipped to unit norm above it."""
    dtype = u.dtype
    old = promote(state["mars_old_grad"])
    c = u.lerp(old, -scalar(cells, "mars_gamma", dtype) * scalar(cells, "beta1", dtype) / scalar(cells, "omb1", dtype))
    store(state["mars_old_grad"], u)
    return c * (1.0 / leaf_norm(c, leaf).clamp_min(1.0))


@transform(
    "exp_avg",
    hyper=lambda group: {**h_beta1(group), "beta2": beta(group, 1), "omb2": 1 - beta(group, 1)},
    transport={"exp_avg": "linear"},
)
def lion(u, leaf, state, cells):
    """Lion (arXiv:2302.06675): the sign of the interpolated momentum, the momentum then its own EMA
    from its previous value. No eps; 1 - beta comes from the cells so beta within 2**-30 of 1 stays exact."""
    dtype = u.dtype
    old = promote(state["exp_avg"])
    interpolated = old * scalar(cells, "beta1", dtype) + u * scalar(cells, "omb1", dtype)
    store(state["exp_avg"], old * scalar(cells, "beta2", dtype) + u * scalar(cells, "omb2", dtype))
    return interpolated.sign()


@transform()
def signum(u, leaf, state, cells):
    """SignSGD (arXiv:1802.04434): the sign of the gradient."""
    return u.sign()


def clip(policy):
    """Gradient and update clipping / magnitude compression policies by name or custom `@transform`."""
    if callable(policy):
        if not hasattr(policy, "keys") or not hasattr(policy, "hyper"):
            raise ValueError(f"custom clipping callable must be decorated with @transform, got {policy!r}")
        return policy
    if policy not in (
        "l2_clip",
        "rmsnorm_clip",
        "trust_region_clip",
        "a_law_compress",
        "mu_law_compress",
        "softsign_compress",
    ):
        raise ValueError(f"unknown clipping {policy!r}")

    @transform()
    def clipped(u, leaf, state, cells):
        if policy in ("l2_clip", "rmsnorm_clip"):
            norm = leaf_norm(u, leaf) if policy == "l2_clip" else leaf_norm(u, leaf) / math.sqrt(leaf.size)
            return u * (1.0 / norm.clamp_min(1.0))
        if policy == "trust_region_clip":
            x = u / 1.5
            tanh = x.tanh()
            x = x.abs().log1p().copysign(tanh) * 0.1 + tanh * 0.9
            return (x * 1.5).clamp(-2, 2)
        if policy == "a_law_compress":
            xa = u.abs() * 87.6
            # Operand-guarded log so xa < 1 never evaluates log of a value below 1.
            return torch.where(xa < 1, xa, 1 + xa.clamp_min(1.0).log()).copysign(u) * (1 / (1 + math.log(87.6)))
        if policy == "mu_law_compress":
            return ((u.abs() * 127.0).log1p() / math.log1p(127.0)).copysign(u)
        return 2.0 * u / (1.0 + u.abs())

    return clipped


@transform(applies=True, parameter=True)
def cautious_wd(u, leaf, state, cells):
    """Cautious Weight Decay (arXiv:2510.12402): apply decoupled weight decay only where u * p >= 0."""
    p = promote(leaf.param)
    ut = u.to(p.dtype)
    lr = scalar(cells, "lr", p.dtype)
    wd = scalar(cells, "weight_decay", p.dtype)
    return p - lr * (ut + wd * _cautious_mask(ut, p) * p)


def _split_stages(fns, *, label):
    """Partition `fns` into `(directions, commit, retracts)` enforcing `direction -> commit -> retract` order."""
    dirs, commit, retracts = [], None, []
    for fn in fns:
        if fn.retract:
            retracts.append(fn)
        elif fn.applies:
            if commit is not None or retracts:
                prev = retracts[-1] if retracts else commit
                raise ValueError(f"{prev.__name__} cannot precede {fn.__name__} in {label}")
            commit = fn
        else:
            if commit is not None or retracts:
                prev = retracts[-1] if retracts else commit
                raise ValueError(f"{prev.__name__} applies updates and cannot precede {fn.__name__}")
            dirs.append(fn)
    return tuple(dirs), commit, tuple(retracts)


def _as_tuple(items):
    return (items,) if callable(items) else tuple(items)


def _chain(
    body,
    *,
    gradient_clipping=None,
    update_clipping=None,
    mars_on=False,
    caution_on=False,
    cautious_wd_on=False,
    pre=(),
    post=(),
):
    head = _as_tuple(pre) + ((clip(gradient_clipping),) if gradient_clipping else ())
    if mars_on:
        head = head + (mars,)
    body_dirs, body_commit, body_retracts = _split_stages(tuple(body), label="body")
    post_dirs, post_commit, post_retracts = _split_stages(_as_tuple(post), label="post")
    mid_tail = ((caution,) if caution_on else ()) + ((clip(update_clipping),) if update_clipping else ()) + post_dirs
    if body_commit is not None and post_commit is not None:
        if not getattr(body_commit, "_wd_commit", False):
            raise ValueError(f"{body_commit.__name__} applies updates and cannot precede {post_commit.__name__}")
        commit = post_commit
    else:
        commit = post_commit if post_commit is not None else body_commit
    if cautious_wd_on:
        if commit is None:
            commit = cautious_wd
        elif commit is not cautious_wd and not getattr(commit, "_wd_commit", False):
            raise ValueError(f"cautious_weight_decay is not supported when {commit.__name__} applies updates")
    return head + body_dirs + mid_tail + ((commit,) if commit is not None else ()) + body_retracts + post_retracts


class Elementwise(Optimizer):
    """An optimizer whose chains are its `bodies` inside optional wrappers:
    `pre`, `gradient_clipping`, `mars`, `caution`, `update_clipping`, `post`, `cautious_weight_decay`,
    plus `second_moment` (`StatKey` or `StatProducer`), `graft`, and `palm`."""

    body = ()
    stat_options = ("gradient", "second_moment")
    options = Optimizer.options + ("second_moment", "graft", "palm")

    def __init__(
        self,
        params: Any,
        defaults: dict[str, Any],
        *,
        gradient_clipping: str | Callable[..., Any] | None = None,
        update_clipping: str | Callable[..., Any] | None = None,
        mars: bool = False,
        caution: bool = False,
        cautious_weight_decay: bool = False,
        mars_gamma: float = 0.0025,
        pre: Sequence[Callable[..., Any]] | Callable[..., Any] = (),
        post: Sequence[Callable[..., Any]] | Callable[..., Any] = (),
        second_moment: StatKey | Any = None,
        graft: bool = True,
        palm: bool = False,
        beta2_scale: float = 0.8,
        **options: Any,
    ) -> None:
        merged = dict(
            defaults,
            mars_gamma=mars_gamma,
            cautious_weight_decay=bool(cautious_weight_decay),
            second_moment=_serialize_stat_key(second_moment),
            graft=bool(graft),
            palm=bool(palm),
            beta2_scale=float(beta2_scale),
        )
        self.chains = {
            name: _chain(
                body,
                gradient_clipping=gradient_clipping,
                update_clipping=update_clipping,
                mars_on=mars,
                caution_on=caution,
                cautious_wd_on=cautious_weight_decay,
                pre=pre,
                post=post,
            )
            for name, body in self.bodies(merged).items()
        }
        super().__init__(params, merged, **options)

    def bodies(self, defaults: Mapping[str, Any]) -> dict[str, tuple[Callable[..., Any], ...]]:
        return {"all": self.body}

    def _active(self, group: Mapping[str, Any]) -> list[Tensor]:
        active = super()._active(group)
        sm = resolve_stat_key(group.get("second_moment"))
        if sm is not None:
            for param in active:
                name = self.route(param, group)
                if sm not in self._chain_reads(self.chains[name], group):
                    raise ValueError(f"{type(self).__name__} chain {name!r} does not consume second_moment={sm.name!r}")
        return active


class SGD(Elementwise):
    """Heavy-ball momentum SGD."""

    body = (momentum,)

    def __init__(
        self, params: Any, lr: float = 0.0025, beta: float = 0.9, weight_decay: float = 0.0, **options: Any
    ) -> None:
        super().__init__(params, arguments(locals()), **options)


class AdamW(Elementwise):
    """AdamW with decoupled weight decay and optional `second_moment` stat plugin."""

    body = (adam,)

    def __init__(
        self,
        params: Any,
        lr: float = 0.0025,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)


class AdamC(Elementwise):
    """AdamC (arXiv:2506.02285): weight decay scaled by lr / max_lr so the effective decay is constant."""

    body = (adam,)

    def __init__(
        self,
        params: Any,
        lr: float = 0.0025,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        max_lr: float | None = None,
        **options: Any,
    ) -> None:
        defaults = arguments(locals())
        defaults["max_lr"] = float(lr if max_lr is None else max_lr)
        super().__init__(params, defaults, **options)

    def hyper(self, group: Mapping[str, Any], dtype: torch.dtype = torch.float64) -> dict[str, float]:
        return _adamc_scale_wd(super().hyper(group, dtype), group)


class UnscaledAdamW(Elementwise):
    """AdamW whose normalized EMA direction is rescaled by the root second moment."""

    body = (unscaled_adam,)

    def __init__(
        self,
        params: Any,
        lr: float = 0.0025,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)


class ADOPT(Elementwise):
    """ADOPT (arXiv:2411.02853): first gradient seeds RMS, then momentum normalized by the previous second moment."""

    body = (adopt,)

    def __init__(
        self,
        params: Any,
        lr: float = 0.0025,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)


class NAdam(Elementwise):
    """NAdam with PyTorch's momentum decay schedule and optional decoupled weight decay."""

    body = (nadam,)

    def __init__(
        self,
        params: Any,
        lr: float = 0.002,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum_decay: float = 4e-3,
        decoupled_weight_decay: bool = False,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)

    def hyper(self, group: Mapping[str, Any], dtype: torch.dtype = torch.float64) -> dict[str, float]:
        cells = super().hyper(group, dtype)
        if not group["decoupled_weight_decay"]:
            cells["coupled_decay"], cells["weight_decay"] = cells["weight_decay"], 0.0
        return cells


class AdEMAMix(Elementwise):
    """AdEMAMix (arXiv:2409.03137): fast and slow gradient EMAs combined before RMS normalization."""

    body = (ademamix,)

    def __init__(
        self,
        params: Any,
        lr: float = 0.001,
        betas: tuple[float, float, float] = (0.9, 0.999, 0.9999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        alpha: float = 2.0,
        beta3_warmup: int | None = None,
        alpha_warmup: int | None = None,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)


class RMSprop(Elementwise):
    """RMSprop with the debiased second moment of `betas[1]`; optional `second_moment` stat plugin."""

    body = (rmsprop,)

    def __init__(
        self,
        params: Any,
        lr: float = 0.0025,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-6,
        weight_decay: float = 0.0,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)


class LaProp(Elementwise):
    """LaProp (arXiv:2002.04839): EMA over RMS-normalized gradients, with optional `second_moment` plugin."""

    body = (laprop,)

    def __init__(
        self,
        params: Any,
        lr: float = 0.0025,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)


class SignLaProp(LaProp):
    """LaProp followed by leaf-norm-preserving coordinatewise sign projection."""

    body = (laprop, sign)


class OrthoLaProp(LaProp):
    """LaProp with OrthoGrad applied before moment updates."""

    body = (orthograd, laprop)


class LaPropOrtho(LaProp):
    """LaProp with OrthoGrad applied after moment updates."""

    body = (laprop, orthograd)


class Lion(Elementwise):
    """Lion (arXiv:2302.06675), as its authors' lion_pytorch.py."""

    body = (lion,)

    def __init__(
        self,
        params: Any,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.0,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)


class SignSGD(Elementwise):
    """SignSGD (arXiv:1802.04434): the signed gradient, decoupled weight decay."""

    body = (signum,)

    def __init__(self, params: Any, lr: float = 0.0025, weight_decay: float = 0.0, **options: Any) -> None:
        super().__init__(params, arguments(locals()), **options)


class HyperBallAdamW(Elementwise):
    """Leaves of two or more dimensions keep their initial norm; the rest take the RMSprop-normalized step."""

    def __init__(
        self,
        params: Any,
        lr: float = 0.0025,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)

    def bodies(self, defaults: Mapping[str, Any]) -> dict[str, tuple[Callable[..., Any], ...]]:
        return {"ball": (rmsprop, hyperball), "vector": (rmsprop,)}

    def route(self, param: Tensor, group: Mapping[str, Any]) -> str:
        return "ball" if param.ndim >= 2 else "vector"


def _discover_fsdp2_groups(params: Iterable[Tensor]) -> list[weakref.ref[Any]]:
    """Find the `FSDPParamGroup`s owning FSDP2 `DTensor` parameters so mode swaps can reshard stale
    unsharded buffers left behind by `torch.no_grad()` forwards (root module or `reshard_after_forward=False`)."""
    dtensors = [p for p in params if isinstance(p, DTensor)]
    if not dtensors:
        return []
    try:
        from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam
        from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
    except ImportError:
        return []
    found: list[weakref.ref[Any]] = []
    seen: set[int] = set()
    for p in dtensors:
        for ref in gc.get_referrers(p):
            if not (isinstance(ref, dict) and ref.get("sharded_param") is p):
                continue
            for owner in gc.get_referrers(ref):
                if not isinstance(owner, FSDPParam):
                    continue
                for lst in gc.get_referrers(owner):
                    if not isinstance(lst, list):
                        continue
                    for d in gc.get_referrers(lst):
                        if not (isinstance(d, dict) and d.get("fsdp_params") is lst):
                            continue
                        for pg in gc.get_referrers(d):
                            if isinstance(pg, FSDPParamGroup) and id(pg) not in seen:
                                seen.add(id(pg))
                                found.append(weakref.ref(pg))
    return found


class Modal(Elementwise):
    """An optimizer whose parameters sit somewhere other than its iterate `z` while training; `eval()`
    moves them onto the iterate and `train()` back. The mode is checkpointed with the group. Its
    transforms debias with the group's step count."""

    def _normalize_group(self, group: dict[str, Any]) -> None:
        super()._normalize_group(group)
        group.setdefault("train_mode", True)

    def hyper(self, group: Mapping[str, Any], dtype: torch.dtype = torch.float64) -> dict[str, float]:
        return {**super().hyper(group, dtype), "count": float(group.get("step", 0))}

    def clock(self, param: Tensor, group: Mapping[str, Any], step: Tensor, cells: Mapping[str, Any]) -> Tensor:
        return cells["count"]

    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        if closure is None and not self.state and _called_by_dcp_init_optim_state():
            self.init_state()
            return None
        if any(group.get("train_mode", True) is False for group in self.param_groups):
            raise RuntimeError("optimizer is in eval mode; call train() before step()")
        return super().step(closure)

    def eval(self) -> "Modal":
        return self.train(False)

    modal_key: str = "z"

    @torch.no_grad()
    def _swap_group(self, group, mode):
        key = self.modal_key
        owner_params = []
        for param in group["params"]:
            saved = self.state[param]
            if not saved:
                continue
            chain = self.chains[self.route(param, group)]
            split = _whole_split(chain)
            whole_keys = {k for fn in chain[:split] for k in keys_of(fn, group, param)}
            if key in whole_keys:
                owner_params.append(param)
            elif key in saved:
                self.switch(param_target(param, saved), state_target(saved, key), group, mode, saved=saved)
                if (
                    not mode
                    and isinstance(param, DTensor)
                    and "param_buffer" in saved
                    and not isinstance(saved["param_buffer"], DTensor)
                ):
                    buf = saved["param_buffer"]
                    saved["param_buffer"] = DTensor.from_local(
                        buf,
                        param.device_mesh,
                        param.placements,
                        run_check=False,
                        shape=param.shape,
                        stride=_contiguous_stride(tuple(param.shape)),
                    )
        if not owner_params:
            return
        ex = self._exchange(group, owner_params)
        locals_p = [local(p) for p in owner_params]
        dtypes = [p.dtype for p in owner_params]
        fulls = ex.gather(locals_p, dtypes)
        ecc_idxs = [i for i, p in enumerate(owner_params) if "param.ecc" in self.state[p]]
        full_eccs: dict[int, torch.Tensor] = {}
        if ecc_idxs:
            _, ecc_ex = self._exchange_entry_for(
                group,
                [owner_params[i] for i in ecc_idxs],
                [self.state[owner_params[i]]["param.ecc"] for i in ecc_idxs],
            )
            ecc_locals = [local(self.state[owner_params[i]]["param.ecc"]) for i in ecc_idxs]
            ecc_dtypes = [f.dtype for f in ecc_locals]
            for i, fe in zip(ecc_idxs, ecc_ex.gather(ecc_locals, ecc_dtypes)):
                if fe is not None:
                    full_eccs[i] = fe
        updated: list[torch.Tensor | None] = []
        scatter_dtypes = [
            torch.float32 if i in full_eccs or "param.ecc" in self.state[p] else p.dtype
            for i, p in enumerate(owner_params)
        ]
        for i, (p, full) in enumerate(zip(owner_params, fulls)):
            if full is None:
                updated.append(None)
                continue
            saved = self.state[p]
            target = param_target(full, {"param.ecc": full_eccs[i]}) if i in full_eccs else full
            if key in saved:
                self.switch(target, state_target(saved, key), group, mode, saved=saved)
            out_t = promote(target) if i in full_eccs else full
            updated.append(out_t)
        for p, shard in zip(owner_params, ex.scatter(updated, locals_p, scatter_dtypes)):
            saved = self.state[p]
            write_modal(param_target(p, saved), shard)

    @torch.no_grad()
    def _reshard_fsdp2_group(self, group: Mapping[str, Any]) -> None:
        cache: dict[tuple[int, tuple[int, ...]], list[weakref.ref[Any]]] = self.__dict__.setdefault("_fsdp2_groups", {})
        gkey = (id(group), tuple(id(p) for p in group["params"]))
        refs = cache.get(gkey)
        if refs is None:
            refs = cache[gkey] = _discover_fsdp2_groups(group["params"])
        for ref in refs:
            pg = ref()
            if pg is not None and pg.is_unsharded:
                pg.reshard()

    @torch.no_grad()
    def train(self, mode: bool = True) -> "Modal":
        for group in self.param_groups:
            if group.get("train_mode", True) == mode:
                continue
            group["train_mode"] = mode
            self._swap_group(group, mode)
            self._reshard_fsdp2_group(group)
        return self


class SFAdamW(Modal):
    """Schedule-free AdamW. The group keeps its step and weight sum so a leaf whose gradient is None still ages."""

    body = (rmsprop, schedule_free)

    def __init__(
        self,
        params: Any,
        lr: float = 0.0025,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-6,
        weight_decay: float = 0.0,
        r: float = 0.0,
        weight_lr_power: float = 2.0,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)

    def prepare(self, group):
        super().prepare(group)
        group.setdefault("weight_sum", 0.0)
        group.setdefault("ckp1", 0.0)

    def advance(self, group):
        weight = abs(checked("lr", group["lr"])) ** group["weight_lr_power"] * max(group["step"], 1) ** group["r"]
        group["weight_sum"] = group.get("weight_sum", 0.0) + weight
        group["ckp1"] = weight / group["weight_sum"] if group["weight_sum"] else 0.0

    def hyper(self, group, dtype=torch.float64):
        checked("weight_lr_power", group["weight_lr_power"], -math.inf, math.inf)
        checked("r", group["r"], -math.inf, math.inf)
        return {**super().hyper(group, dtype), "ckp1": float(group.get("ckp1", 0.0))}

    @staticmethod
    def switch(param, z_target, group, mode, *, saved=None):
        beta1 = group["betas"][0]
        if not mode and beta1 == 0.0:
            raise ValueError("SFAdamW cannot switch to eval() when betas[0] == 0")
        weight = 1 - beta1 if mode else 1 - 1 / beta1
        z = promote(z_target)
        p = promote(param)
        write_modal(param, p.lerp(z, weight))


class MSAMLaProp(Modal):
    """LaProp momentum on the RMSprop-normalized gradient with the parameters kept `sam_step_size` ahead
    of the iterate along the momentum (Momentum-SAM without a second backward)."""

    body = (rmsprop, msam)

    def __init__(
        self,
        params: Any,
        lr: float = 0.0025,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-6,
        weight_decay: float = 0.0,
        sam_step_size: float = 0.1,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)

    @staticmethod
    def switch(param, z_target, group, mode, *, saved=None):
        held = promote(param).clone()
        write_modal(param, promote(z_target))
        write_modal(z_target, held)


class MSAM(Modal):
    """Momentum-SAM (arXiv:2401.12033) on SGD's momentum: the same commit as MSAMLaProp on the raw gradient."""

    body = (msam,)
    switch = staticmethod(MSAMLaProp.switch)

    def __init__(
        self,
        params: Any,
        lr: float = 0.0025,
        beta: float = 0.9,
        weight_decay: float = 0.0,
        sam_step_size: float = 0.1,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)


@transform("exp_avg", hyper=h_beta1, transport={"exp_avg": "linear"})
def nesterov_convex(u, leaf, state, cells):
    """Nesterov momentum as KellerJordan/Muon has it: the EMA, then (1 - beta1) g + beta1 m."""
    dtype = u.dtype
    m = promote(state["exp_avg"]).lerp(u, scalar(cells, "omb1", dtype))
    store(state["exp_avg"], m)
    return u.lerp(m, scalar(cells, "beta1", dtype))


def online_ema(nesterov: bool = True) -> Callable[..., Any]:
    """Online-debiased momentum: beta_t = min((t - 1) / t, beta1) computed in fp64, with optional Nesterov blend."""

    @transform("exp_avg", hyper=h_beta1, transport={"exp_avg": "linear"})
    def transformed(u, leaf, state, cells):
        dtype = u.dtype
        t = (leaf.clock - 1).to(torch.float64).clamp_min(0)
        b_t = torch.minimum(t / (t + 1.0), cells["beta1"]).to(dtype)
        b_v = batch_view(b_t, u)
        m = promote(state["exp_avg"]).lerp(u, 1.0 - b_v)
        store(state["exp_avg"], m)
        return u.lerp(m, b_v) if nesterov else m

    return transformed


def amp_clip(max_avg_amp: float = 1.0, max_element_amp: float = 2.5) -> Callable[..., Any]:
    """Per-leaf amplitude clip: bound RMS to `max_avg_amp`, then clamp coordinates to `[-max_element_amp, max_element_amp]`."""
    checked("max_avg_amp", max_avg_amp, 0.0, low_open=True)
    checked("max_element_amp", max_element_amp, max_avg_amp)

    @transform()
    def clipped(u, leaf, state, cells):
        tiny = torch.finfo(u.dtype).tiny
        avg_amp = leaf_norm(u, leaf) * (leaf.size**-0.5)
        scaled = u * (float(max_avg_amp) / avg_amp.clamp_min(tiny)).clamp(max=1.0)
        return scaled.clamp(-float(max_element_amp), float(max_element_amp))

    return clipped


HESSIAN = StatKey("hessian")


def _sophia_key(group):
    return resolve_stat_key(group.get("hessian"))


def _sophia_reads(group):
    hk = _sophia_key(group)
    return (hk,) if hk is not None else ()


def _h_sophia(group):
    if group.get("hessian_update_every") is not None:
        count("hessian_update_every", group["hessian_update_every"])
    return {
        **h_adam(group),
        "rho": checked("rho", group["rho"], 0.0, low_open=True),
        "bs": checked("bs", group["bs"], 0.0, low_open=True),
    }


def _sophia_consts(group):
    every = group.get("hessian_update_every")
    if every is None:
        hess_tick = False
    else:
        k = count("hessian_update_every", every)
        hess_tick = group.get("step", 0) % k == 1 % k
    return {"_hk": _sophia_key(group), "_hess_tick": hess_tick}


@transform(
    "exp_avg",
    "hessian",
    hyper=_h_sophia,
    constants=_sophia_consts,
    transport={"exp_avg": "linear"},
    step_dependent=lambda g: g.get("hessian_update_every") is not None,
    reads=_sophia_reads,
)
def sophia(u, leaf, state, cells):
    """SophiaG (arXiv:2305.14342): raw momentum EMA clipped elementwise by `rho * bs * h + eps`.
    Updates `h` from `leaf.stats[hk]` when provided, `u^2` on `hessian_update_every` ticks, or `update_hessian()`."""
    dtype = u.dtype
    m = promote(state["exp_avg"]).lerp(u, scalar(cells, "omb1", dtype))
    store(state["exp_avg"], m)
    h = promote(state["hessian"])
    hk = cells.get("_hk")
    if hk is not None and hk in leaf.stats:
        h = h.lerp(promote(leaf.stats[hk]).clamp_min(0), scalar(cells, "omb2", dtype))
        store(state["hessian"], h)
    elif cells["_hess_tick"]:
        h = h.lerp(u.square(), scalar(cells, "omb2", dtype))
        store(state["hessian"], h)
    denom = scalar(cells, "rho", dtype) * scalar(cells, "bs", dtype) * h + scalar(cells, "eps", dtype)
    return m.sign() * (m.abs() / denom).clamp(max=1.0)


class SophiaG(Elementwise):
    """SophiaG (arXiv:2305.14342): clipped momentum scaled by a diagonal Gauss-Newton-Bartlett Hessian EMA."""

    body = (sophia,)
    stat_options = ("gradient", "second_moment", "hessian")
    options = Elementwise.options + ("hessian",)

    def __init__(
        self,
        params: Any,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.965, 0.99),
        rho: float = 0.04,
        eps: float = 1e-15,
        weight_decay: float = 0.1,
        bs: float = 1.0,
        hessian: StatKey | Any = None,
        hessian_update_every: int | None = None,
        **options: Any,
    ) -> None:
        defaults = arguments(locals())
        defaults["hessian"] = _serialize_stat_key(hessian)
        super().__init__(params, defaults, **options)

    def _normalize_group(self, group: dict[str, Any]) -> None:
        super()._normalize_group(group)
        group.setdefault("_hessian_updates", 0)

    @torch.no_grad()
    def update_hessian(self) -> None:
        """Update diagonal Hessian EMA from current `p.grad ** 2` without stepping parameters."""
        self.init_state()
        for g_idx, group in enumerate(self.param_groups):
            omb2 = 1.0 - beta(group, 1)
            h_step = int(group.get("_hessian_updates", 0)) + 1
            group["_hessian_updates"] = h_step
            for p_pos, p in enumerate(group["params"]):
                if p.grad is None or "hessian" not in self.state[p]:
                    continue
                h_dst = state_target(self.state[p], "hessian")
                g = promote(local(p.grad))
                _, _, offset, box_spec = self._shard_info(p)
                counter = torch.tensor(h_step, dtype=torch.int64, device=p.device)
                salt = g_idx * 1_000_003 + p_pos + 1
                with _rounding_scope(counter, offset, p.numel(), salt, box_spec):
                    store(h_dst, promote(h_dst).lerp(g.square(), omb2))


# ---- ADana / Dana-MK4 / Dana-Star-MK4 (arXiv:2602.05298 / 2609.04577)


def _h_adana(group):
    clipsnr = group.get("clipsnr")
    if clipsnr is not None:
        checked("clipsnr", clipsnr, 0.0, low_open=True)
    return {
        "delta": checked("delta", group["delta"], 0.0, low_open=True),
        "kappa": checked("kappa", group["kappa"], 0.0),
        "eps": eps(group),
        "clipsnr": -1.0 if clipsnr is None else float(clipsnr),
        "gamma_3_factor": checked("gamma_3_factor", group["gamma_3_factor"], 0.0),
    }


def _h_adana_wd(group):
    return {
        "wd_ts": checked("wd_ts", group["wd_ts"], 0.0, low_open=True),
        "max_lr": checked("max_lr", group["max_lr"], 0.0, low_open=True),
    }


def _adana_consts(group):
    return {
        "wd_decaying": bool(group.get("wd_decaying", False)),
        "cautious_weight_decay": bool(group.get("cautious_weight_decay", False)),
    }


@transform(hyper=_h_adana_wd, constants=_adana_consts, applies=True, parameter=True)
def adana_commit(u, leaf, state, cells):
    """Apply update then independent weight decay `wd * (lr / max_lr) [/ (1 + t / wd_ts)]`."""
    p = promote(leaf.param)
    dtype = p.dtype
    lr = scalar(cells, "lr", dtype)
    wd_eff = scalar(cells, "weight_decay", dtype) * (lr / scalar(cells, "max_lr", dtype))
    if cells["wd_decaying"]:
        wd_eff = wd_eff / (1.0 + leaf.clock.to(dtype) / scalar(cells, "wd_ts", dtype))
    wd_t = batch_view(wd_eff, p)
    upd = u.to(dtype)
    p_new = p - lr * upd
    if cells["cautious_weight_decay"]:
        return p_new * (1.0 - wd_t * _cautious_mask(upd, p_new))
    return p_new * (1.0 - wd_t)


adana_commit._wd_commit = True


def _adana_body(u, leaf, state, cells, *, use_tau):
    """Shared ADana / Dana-Star-MK4 direction with `rms_update` (uses `u.dtype`, promoted fp32/fp64)."""
    dtype = u.dtype
    t = batch_view(leaf.clock.to(dtype), u)
    delta = scalar(cells, "delta", dtype)
    alpha = delta / (delta + t)
    m = promote(state["exp_avg"]).lerp(u, alpha)
    rms = rms_update(promote(state["rms"]), u, alpha)
    store(state["exp_avg"], m)
    store(state["rms"], rms)
    sqrt_v_eps = rms + scalar(cells, "eps", dtype)
    clipsnr = scalar(cells, "clipsnr", dtype)
    g3_fac = scalar(cells, "gamma_3_factor", dtype)
    if not use_tau:
        norm_term = 1.0 / sqrt_v_eps
        m_norm_term = m.abs() * norm_term
        raw_alpha = (1.0 + t).pow(1.0 - scalar(cells, "kappa", dtype)) * m_norm_term
        alpha_factor = torch.where(clipsnr > 0, torch.minimum(raw_alpha, clipsnr.clamp_min(0.0)), raw_alpha)
        return u * norm_term + g3_fac * (m.sign() * alpha_factor + m * norm_term)
    tiny = torch.finfo(dtype).tiny
    abs_g = u.abs()
    tau = promote(state["tau"]).lerp(abs_g / (abs_g + sqrt_v_eps).clamp_min(tiny), alpha)
    store(state["tau"], tau)
    clipped_tau = tau.clamp(max=0.5)
    tau_reg = torch.maximum(clipped_tau / (1.0 - clipped_tau), 1.0 / (1.0 + t))
    effective_time = (tau * t).clamp_min(1.0)
    norm_term = tau_reg.sqrt() / sqrt_v_eps
    m_norm_term = m.abs() * norm_term
    raw_alpha = effective_time.pow(1.0 - scalar(cells, "kappa", dtype)) * (m_norm_term / tau_reg)
    alpha_factor = torch.where(clipsnr > 0, torch.minimum(raw_alpha, clipsnr.clamp_min(0.0)), raw_alpha)
    return u * norm_term + g3_fac * m.sign() * (tau_reg * alpha_factor + m_norm_term)


@transform("exp_avg", "rms", hyper=_h_adana, transport={"exp_avg": "linear", "rms": "rms"})
def adana(u, leaf, state, cells):
    """ADana / Dana-MK4 (arXiv:2602.05298): log-time momentum window alpha = delta / (delta + t)
    with damped Nesterov factor (1 + t)^(1 - kappa) and optional SNR clipping (`clipsnr`)."""
    return _adana_body(u, leaf, state, cells, use_tau=False)


@transform("exp_avg", "rms", "tau", hyper=_h_adana, transport={"exp_avg": "linear", "rms": "rms"})
def dana_star_mk4(u, leaf, state, cells):
    """Dana-Star / Dana-Star-MK4 (arXiv:2602.05298 / 2609.04577): ADana with per-coordinate sparsity
    probability estimator `tau` and optional SNR clipping (`clipsnr`)."""
    return _adana_body(u, leaf, state, cells, use_tau=True)


class ADana(Elementwise):
    """ADana / Dana-MK4 (arXiv:2602.05298): log-time adaptive Nesterov momentum with optional SNR
    clipping (`clipsnr`) and independent or decaying weight decay (`wd_decaying`, `wd_ts`, `max_lr`)."""

    body = (adana, adana_commit)

    def __init__(
        self,
        params: Any,
        lr: float = 1e-3,
        delta: float = 8.0,
        kappa: float = 1.0,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        clipsnr: float | None = None,
        wd_decaying: bool = False,
        wd_ts: float = 1.0,
        gamma_3_factor: float = 1.0,
        max_lr: float | None = None,
        **options: Any,
    ) -> None:
        defaults = arguments(locals())
        defaults["max_lr"] = float(lr if max_lr is None else max_lr)
        super().__init__(params, defaults, **options)


class DanaStarMK4(ADana):
    """Dana-Star / Dana-Star-MK4 (arXiv:2602.05298 / 2609.04577): ADana with a per-coordinate
    sparsity/probability estimator `tau` and SNR clipping (`clipsnr=None` gives Dana-Star)."""

    body = (dana_star_mk4, adana_commit)

    def __init__(
        self,
        params: Any,
        lr: float = 1e-3,
        delta: float = 8.0,
        kappa: float = 1.0,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        clipsnr: float | None = 1.0,
        wd_decaying: bool = False,
        wd_ts: float = 1.0,
        gamma_3_factor: float = 1.0,
        max_lr: float | None = None,
        **options: Any,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            delta=delta,
            kappa=kappa,
            eps=eps,
            weight_decay=weight_decay,
            clipsnr=clipsnr,
            wd_decaying=wd_decaying,
            wd_ts=wd_ts,
            gamma_3_factor=gamma_3_factor,
            max_lr=max_lr,
            **options,
        )


# ---- Adan (arXiv:2208.06677): adaptive Nesterov momentum with gradient differences


def _h_adan(group):
    b1, b2, b3 = group["betas"]
    return {
        "beta1": checked("betas[0]", b1, 0.0, 1.0, high_open=True),
        **decay_cells("omb1", b1),
        "beta2": checked("betas[1]", b2, 0.0, 1.0, high_open=True),
        **decay_cells("omb2", b2),
        "beta3": checked("betas[2]", b3, 0.0, 1.0, high_open=True),
        **decay_cells("omb3", b3),
        "eps": eps(group),
    }


def _adan_consts(group):
    return {
        "no_prox": bool(group.get("no_prox", False)),
        "cautious_weight_decay": bool(group.get("cautious_weight_decay", False)),
    }


@transform(
    "exp_avg",
    "exp_avg_diff",
    "rms",
    "prev_grad",
    hyper=_h_adan,
    transport={"exp_avg": "linear", "exp_avg_diff": "linear", "rms": "rms", "prev_grad": "linear"},
)
def adan(u, leaf, state, cells):
    """Adan (arXiv:2208.06677): adaptive Nesterov momentum using gradient differences
    and second-moment normalization over `g + beta2 * (g - g_prev)`."""
    dtype = u.dtype
    first = batch_view(leaf.clock == 1, u)
    diff = torch.where(first, torch.zeros_like(u), u - promote(state["prev_grad"]))
    b2 = scalar(cells, "beta2", dtype)
    m = promote(state["exp_avg"]).lerp(u, scalar(cells, "omb1", dtype))
    v = promote(state["exp_avg_diff"]).lerp(diff, scalar(cells, "omb2", dtype))
    rms = rms_update(promote(state["rms"]), u + b2 * diff, scalar(cells, "omb3", dtype))
    store(state["exp_avg"], m)
    store(state["exp_avg_diff"], v)
    store(state["rms"], rms)
    store(state["prev_grad"], u)
    t = leaf.clock.to(torch.float64)
    bc1 = batch_view((-torch.expm1(t * cells["log_omb1"])).to(dtype), u)
    bc2 = batch_view((-torch.expm1(t * cells["log_omb2"])).to(dtype), u)
    bc3_sqrt = batch_view((-torch.expm1(t * cells["log_omb3"])).sqrt().to(dtype), u)
    return (m / bc1 + b2 * v / bc2) / (rms / bc3_sqrt + scalar(cells, "eps", dtype))


@transform(constants=_adan_consts, applies=True, parameter=True)
def adan_commit(u, leaf, state, cells):
    """Adan decoupled (`no_prox=True`), proximal (`no_prox=False`), or cautious weight-decay commit."""
    p = promote(leaf.param)
    lr = scalar(cells, "lr", p.dtype)
    wd = scalar(cells, "weight_decay", p.dtype)
    ut = u.to(p.dtype)
    if cells["cautious_weight_decay"]:
        return p - lr * (ut + wd * _cautious_mask(ut, p) * p)
    if cells["no_prox"]:
        return p * (1.0 - lr * wd) - lr * ut
    return (p - lr * ut) / (1.0 + lr * wd)


adan_commit._wd_commit = True


class Adan(Elementwise):
    """Adan (arXiv:2208.06677): adaptive Nesterov momentum with gradient-difference first and second
    moments and decoupled (`no_prox=True`) or proximal (`no_prox=False`) weight decay."""

    body = (adan, adan_commit)

    def __init__(
        self,
        params: Any,
        lr: float = 1e-3,
        betas: tuple[float, float, float] = (0.98, 0.92, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        no_prox: bool = False,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)
