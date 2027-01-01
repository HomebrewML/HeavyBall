"""Elementwise transforms and the optimizers made of them. A transform reads its state promoted to the
compute dtype and writes it back through `store`. Diagonal second moments are stored as RMS values and
advanced with `torch.hypot` so extreme finite scales never overflow. Leaf-wide reductions go through
`leaf_sum`, `leaf_max`, and `leaf_norm`, which reduce across the ranks holding a sharded leaf."""

import gc
import math
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Literal

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor

from .optimizer import (
    CompileMode,
    MasterWeightsSpec,
    Optimizer,
    StateSlot,
    StatKey,
    StorageDtype,
    _dcp_or_eval_guard,
    _rounding_scope,
    _serialize_stat_key,
    _validate_grad,
    _validate_stat,
    _whole_split,
    apply_value,
    arguments,
    batch_view,
    checked,
    constants_of,
    count,
    debias_cell,
    decay_cells,
    decay_from_omb,
    decay_scale,
    leaf_max,
    leaf_norm,
    leaf_norms,
    leaf_sum,
    leaf_sums,
    local,
    param_target,
    promote,
    reads_of,
    reads_param_of,
    resolve_slots,
    resolve_stat_key,
    safe_scale,
    scalar,
    state_target,
    store,
    transform,
    write_modal,
)
from .sharding import reduce_shards

_UNSET: Any = object()
_PROBE_SM = StatKey("__sm_probe__")


def beta(group: Mapping[str, Any], index: int, count_vals: int | tuple[int, ...] = 2) -> float:
    if "betas" in group:
        key, values = "betas", tuple(group["betas"])
    elif "beta" in group:
        raw = group["beta"]
        if isinstance(raw, bool) or not isinstance(raw, (int, float, Tensor)):
            raise ValueError(f"invalid beta={raw!r}: expected scalar float")
        key, values = "beta", (raw, 0.0)
    else:
        raise ValueError("transform requires 'betas' or 'beta' in parameter group")
    allowed = (count_vals,) if isinstance(count_vals, int) else count_vals
    if len(values) not in allowed:
        raise ValueError(f"invalid {key}={values!r}")
    return checked(key, values[index], 0.0, 1.0, high_open=True)


def eps(group: Mapping[str, Any]) -> float:
    return checked("eps", group["eps"], 0.0, low_open=True)


def half_life(b: float) -> float:
    return math.log(0.5) / math.log(min(b + 1e-8, 1.0 - 1e-15)) - 1


def _is_palm(group: Mapping[str, Any]) -> bool:
    return bool(group.get("palm"))


def h_beta1(group: Mapping[str, Any], count_vals: int | tuple[int, ...] = 2) -> dict[str, float]:
    b1 = beta(group, 0, count_vals)
    return {"beta1": b1, **decay_cells("omb1", b1)}


def h_beta2_raw(group: Mapping[str, Any], count_vals: int | tuple[int, ...] = 2) -> dict[str, float]:
    beta(group, 0, count_vals)
    return {**decay_from_omb("omb2", 1.0 - beta(group, 1, count_vals)), "eps": eps(group)}


def h_beta2(group: Mapping[str, Any], count_vals: int | tuple[int, ...] = 2) -> dict[str, float]:
    cells = h_beta2_raw(group, count_vals)
    if _is_palm(group):
        cells["beta2_scale"] = checked("beta2_scale", group.get("beta2_scale", 0.8), 0.0, 1.0, low_open=True)
    return cells


def h_adam_raw(group: Mapping[str, Any]) -> dict[str, float]:
    return {**h_beta1(group), **h_beta2_raw(group)}


def h_adam(group: Mapping[str, Any]) -> dict[str, float]:
    return {**h_beta1(group), **h_beta2(group)}


def _palm_omb2(step: Tensor, cells: Mapping[str, Any]) -> Tensor:
    return step.to(torch.float64).clamp_min(1.0).pow(-cells["beta2_scale"])


def _debias_beta2(step: Tensor, cells: Mapping[str, Any], dtype: torch.dtype) -> Tensor:
    """In-graph second-moment debiasing using `leaf.clock` (non-cumulative PaLM schedule when `palm=True`)."""
    if "beta2_scale" not in cells:
        return debias_cell(step, "omb2", cells, dtype)
    t = step.to(torch.float64).clamp_min(1.0)
    omb2 = _palm_omb2(t, cells)
    in_range = omb2 < 1.0
    # Operand-guard log1p at t == 1 where omb2 == 1.0 (beta2 == 0).
    safe_omb2 = torch.where(in_range, omb2, 0.5)
    denom = -torch.expm1(t * torch.log1p(-safe_omb2))
    return torch.where(in_range, omb2 / torch.where(in_range, denom, 1.0), 1.0).to(dtype)


def _sm_key(group: Mapping[str, Any]) -> StatKey | None:
    return resolve_stat_key(group.get("second_moment"))


def _sm_reads(group: Mapping[str, Any]) -> tuple[StatKey, ...]:
    sk = _sm_key(group)
    return (sk,) if sk is not None else ()


def _sm_consts(group: Mapping[str, Any]) -> dict[str, Any]:
    return {"_sm": _sm_key(group), "_graft": bool(group.get("graft", False))}


def _sm_graft(group: Mapping[str, Any]) -> bool:
    return _sm_key(group) is not None and bool(group.get("graft", False))


def _sm_slots(
    base: tuple[StateSlot, ...], extra: tuple[StateSlot, ...]
) -> Callable[[Mapping[str, Any]], tuple[StateSlot, ...]]:
    return lambda group: base + (extra if _sm_graft(group) else ())


def _validate_snat_second_moment(group: Mapping[str, Any]) -> None:
    grad_key = resolve_stat_key(group.get("gradient"))
    sm_key = _sm_key(group)
    if grad_key is not None and grad_key.name == "snat" and sm_key is not None and not bool(group.get("graft", False)):
        raise ValueError(
            f"gradient={grad_key.name!r} with second_moment={sm_key.name!r} and graft=False has a c^-2 unit mismatch "
            "(SNAT outputs inverse-gradient units while diagonal second moments are in gradient units); "
            "pass graft=True or route second_moment=None onto SNAT param groups"
        )


def _adamc_scale_wd(cells: dict[str, float], group: Mapping[str, Any]) -> dict[str, float]:
    """Scale decoupled weight decay by `lr / max_lr` (AdamC / OnlineKLShampoo)."""
    max_lr = checked("max_lr", group["max_lr"], 0.0)
    if max_lr == 0.0:
        if cells["weight_decay"] != 0.0:
            checked("max_lr", max_lr, 0.0, low_open=True)
        cells["weight_decay"] = 0.0
        return cells
    cells["weight_decay"] = cells["weight_decay"] * cells["lr"] / max_lr
    return cells


def _cautious_mask(u: Tensor, p: Tensor) -> Tensor:
    return ((u.signbit() == p.signbit()) | (u == 0) | (p == 0)).to(p.dtype)


def rms_update(rms: Tensor, g: Tensor, weight: Tensor) -> Tensor:
    """rms <- root of the debiased EMA of g * g, kept as a root so the state never squares."""
    return torch.hypot(rms * (1 - weight).clamp(0.0, 1.0).sqrt(), g * weight.clamp(0.0, 1.0).sqrt())


def graft_direction(
    magnitude: Tensor,
    direction: Tensor,
    leaf: Any,
    *,
    eps: Tensor | None = None,
    floor: float = 1e-6,
    mass: Tensor | None = None,
) -> Tensor:
    """Rescale `direction` to `magnitude`'s leaf-wide L2 norm (additive `eps` when given, else clamped `floor`)."""
    mag_n, dir_n = leaf_norms((magnitude, direction), leaf)
    if eps is not None:
        if mass is not None:
            return direction * (mass * mag_n / (mass * dir_n + eps))
        return direction * (mag_n / (dir_n + eps))
    return direction * (mag_n / dir_n.clamp_min(floor))


def _as_tuple(items: Callable[..., Any] | Sequence[Callable[..., Any]]) -> tuple[Callable[..., Any], ...]:
    return (items,) if callable(items) else tuple(items)


def grafted(
    magnitude: Callable[..., Any] | Sequence[Callable[..., Any]],
    direction: Callable[..., Any] | Sequence[Callable[..., Any]],
    *,
    floor: float = 1e-6,
) -> Callable[..., Any]:
    """Compose two direction transforms (or sequences) into one grafted update: `direction` scaled to
    `magnitude`'s leaf-wide L2 norm. State keys are namespaced as `mag.<idx>.<k>` and `dir.<idx>.<k>`."""
    mag_chain = _as_tuple(magnitude)
    dir_chain = _as_tuple(direction)
    if not mag_chain or not dir_chain:
        raise ValueError("grafted requires non-empty magnitude and direction transforms")
    all_fns = mag_chain + dir_chain
    if any(fn.stage != "direction" for fn in all_fns):
        raise ValueError("grafted transforms must have stage='direction'")
    checked("floor", floor, 0.0)

    def _slots(group: Mapping[str, Any], sample: Tensor | None = None) -> tuple[StateSlot, ...]:
        return tuple(
            StateSlot(f"{prefix}{i}.{slot.name}", init=slot.init, wide=slot.wide, transport=slot.transport)
            for prefix, sub in (("mag.", mag_chain), ("dir.", dir_chain))
            for i, fn in enumerate(sub)
            for slot in resolve_slots(fn, group, sample)
        )

    def _merge(getter: Callable[[Callable[..., Any], Mapping[str, Any]], Mapping[str, Any]], label: str):
        def _merged(group: Mapping[str, Any]) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for fn in all_fns:
                for name, value in getter(fn, group).items():
                    if name in out and out[name] != value:
                        raise ValueError(f"grafted transforms disagree on {label}{name!r}")
                    out[name] = value
            return out

        return _merged

    def _reads(group: Mapping[str, Any]) -> tuple[StatKey, ...]:
        return tuple(dict.fromkeys(sk for fn in all_fns for sk in reads_of(fn, group)))

    costs = [fn.cost for fn in all_fns if fn.cost is not None]
    cost_fn = (lambda param, group: max(c(param, group) for c in costs)) if costs else None

    def _run_sub(sub, prefix, u_in, leaf, state, cells):
        cur = u_in
        for i, fn in enumerate(sub):
            tag = f"{prefix}{i}."
            cur = fn(cur, leaf, {k[len(tag) :]: v for k, v in state.items() if k.startswith(tag)}, cells)
        return cur

    @transform(
        _slots,
        hyper=_merge(lambda fn, g: fn.hyper(g), ""),
        constants=_merge(constants_of, "constant "),
        stage="direction",
        whole=any(fn.whole for fn in all_fns),
        seeds=any(fn.seeds for fn in all_fns),
        reads_param=lambda g: any(reads_param_of(fn, g) for fn in all_fns),
        reads=_reads,
        cost=cost_fn,
        tags=tuple(sorted(set().union(*(getattr(fn, "tags", ()) for fn in all_fns)))),
    )
    def combined(u, leaf, state, cells):
        mag_u = _run_sub(mag_chain, "mag.", u, leaf, state, cells)
        dir_u = _run_sub(dir_chain, "dir.", u, leaf, state, cells)
        return graft_direction(mag_u, dir_u, leaf, floor=floor)

    return combined


def _norm_init(param: Tensor, grad: Tensor, group: Mapping[str, Any], dtype: torch.dtype) -> Tensor:
    if param.is_meta:
        return torch.empty((), dtype=dtype, device=param.device)
    raw = local(param).detach().to(dtype)
    local_max = raw.abs().amax() if raw.numel() else raw.new_zeros(())
    top = reduce_shards(local_max, param, "max")
    local_sq = (raw / safe_scale(top)).square().sum() if raw.numel() else raw.new_zeros(())
    return (top * reduce_shards(local_sq, param, "sum").sqrt()).reshape(())


def _z_init(param: Tensor, grad: Tensor, group: Mapping[str, Any], dtype: torch.dtype) -> Tensor:
    return param.detach().to(dtype).clone()


def _mu_init(param: Tensor, grad: Tensor, group: Mapping[str, Any], dtype: torch.dtype) -> Tensor:
    return torch.ones((), dtype=dtype, device=param.device)


def _read_sm_rms_init(param: Tensor, group: Mapping[str, Any], dtype: torch.dtype) -> Tensor | None:
    sm_key = _sm_key(group)
    if sm_key is None or param.is_meta or getattr(param, sm_key.name, None) is None:
        return None
    _validate_stat(param, sm_key)
    return getattr(param, sm_key.name).to(dtype).clamp_min(0).sqrt()


def _adopt_rms_init(param: Tensor, grad: Tensor, group: Mapping[str, Any], dtype: torch.dtype) -> Tensor:
    if not _sm_graft(group):
        sm_rms = _read_sm_rms_init(param, group, dtype)
        if sm_rms is not None:
            return sm_rms
    return grad.to(dtype).abs()


def _adopt_true_rms_init(param: Tensor, grad: Tensor, group: Mapping[str, Any], dtype: torch.dtype) -> Tensor:
    sm_rms = _read_sm_rms_init(param, group, dtype)
    return sm_rms if sm_rms is not None else grad.to(dtype).abs()


_MOMENTUM_SLOT = StateSlot("momentum", transport="linear")
_EXP_AVG_SLOT = StateSlot("exp_avg", transport="linear")
_RMS_SLOT = StateSlot("rms", transport="rms")
_TRUE_RMS_SLOT = StateSlot("true_rms", transport="rms")
_TRUE_EXP_AVG_SLOT = StateSlot("true_exp_avg", transport="linear")
_INIT_NORM_SLOT = StateSlot("init_norm", init=_norm_init, wide=True)
_Z_SLOT = StateSlot("z", init=_z_init)


@transform((_MOMENTUM_SLOT,), hyper=h_beta1)
def momentum(u, leaf, state, cells):
    v = promote(state["momentum"]) * scalar(cells, "beta1", u.dtype) + u
    store(state["momentum"], v)
    return v


@transform((_MOMENTUM_SLOT,), hyper=h_beta1)
def nesterov_momentum(u, leaf, state, cells):
    beta1 = scalar(cells, "beta1", u.dtype)
    v = promote(state["momentum"]) * beta1 + u
    store(state["momentum"], v)
    return u + v * beta1


@transform((_EXP_AVG_SLOT,), hyper=h_beta1)
def exp_avg(u, leaf, state, cells):
    m = promote(state["exp_avg"]).lerp(u, scalar(cells, "omb1", u.dtype))
    store(state["exp_avg"], m)
    return m


@transform((_EXP_AVG_SLOT,), hyper=h_beta1)
def nesterov_ema(u, leaf, state, cells):
    m = promote(state["exp_avg"]).lerp(u, scalar(cells, "omb1", u.dtype))
    store(state["exp_avg"], m)
    return u + m


def _sm_rms_step(u, leaf, state, cells, w2, eps_val, make_dir, *, mass=None):
    """Shared second-moment / TrueGrad RMS step for transforms whose numerator is independent of `rms`."""
    sm_key = cells.get("_sm")
    if sm_key is None or sm_key not in leaf.stats:
        rms = rms_update(promote(state["rms"]), u, w2)
        store(state["rms"], rms)
        return make_dir(rms)
    sm_rms = promote(leaf.stats[sm_key]).clamp_min(0).sqrt()
    if not cells.get("_graft", False):
        rms = rms_update(promote(state["rms"]), sm_rms, w2)
        store(state["rms"], rms)
        return make_dir(rms)
    rms = rms_update(promote(state["rms"]), u, w2)
    true = rms_update(promote(state["true_rms"]), sm_rms, w2)
    store(state["rms"], rms)
    store(state["true_rms"], true)
    return graft_direction(make_dir(rms), make_dir(true), leaf, eps=eps_val, mass=mass)


def _sm_norm_ema_step(u, leaf, state, cells, w1, w2, eps_val, *, lagged=False, rescale=False):
    """Shared second-moment / TrueGrad step for transforms averaging RMS-normalized gradients."""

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
    if not cells.get("_graft", False):
        return one(sm_rms, "rms", "exp_avg")
    out = one(u, "rms", "exp_avg")
    direction = one(sm_rms, "true_rms", "true_exp_avg")
    mass = scalar(cells, "omb1", u.dtype) / w1
    return graft_direction(out, direction, leaf, eps=eps_val, mass=mass)


@transform(
    _sm_slots((_EXP_AVG_SLOT, _RMS_SLOT), (_TRUE_RMS_SLOT,)),
    hyper=h_adam,
    constants=_sm_consts,
    reads=_sm_reads,
    tags=("palm",),
)
def adam(u, leaf, state, cells):
    """Debiased moments; with a `second_moment` stat plugin, replaces the second moment directly
    (`graft=False`) or grafts the stat-driven direction onto the ordinary norm (`graft=True`)."""
    dtype = u.dtype
    eps_val = scalar(cells, "eps", dtype)
    w1 = batch_view(debias_cell(leaf.clock, "omb1", cells, dtype), u)
    w2 = batch_view(_debias_beta2(leaf.clock, cells, dtype), u)
    m = promote(state["exp_avg"]).lerp(u, w1)
    store(state["exp_avg"], m)
    return _sm_rms_step(
        u, leaf, state, cells, w2, eps_val, lambda r: m / r.clamp_min(eps_val), mass=scalar(cells, "omb1", dtype) / w1
    )


@transform(
    _sm_slots((_RMS_SLOT,), (_TRUE_RMS_SLOT,)),
    hyper=h_beta2,
    constants=_sm_consts,
    reads=_sm_reads,
    tags=("palm",),
)
def rmsprop(u, leaf, state, cells):
    dtype = u.dtype
    eps_val = scalar(cells, "eps", dtype)
    w2 = batch_view(_debias_beta2(leaf.clock, cells, dtype), u)
    return _sm_rms_step(u, leaf, state, cells, w2, eps_val, lambda r: u / r.clamp_min(eps_val))


@transform(
    _sm_slots((_EXP_AVG_SLOT, _RMS_SLOT), (_TRUE_EXP_AVG_SLOT, _TRUE_RMS_SLOT)),
    hyper=h_adam,
    constants=_sm_consts,
    reads=_sm_reads,
    tags=("palm",),
)
def laprop(u, leaf, state, cells):
    dtype = u.dtype
    w1 = batch_view(debias_cell(leaf.clock, "omb1", cells, dtype), u)
    w2 = batch_view(_debias_beta2(leaf.clock, cells, dtype), u)
    return _sm_norm_ema_step(u, leaf, state, cells, w1, w2, scalar(cells, "eps", dtype))


@transform(
    _sm_slots((_EXP_AVG_SLOT, _RMS_SLOT), (_TRUE_EXP_AVG_SLOT, _TRUE_RMS_SLOT)),
    hyper=h_adam,
    constants=_sm_consts,
    reads=_sm_reads,
    tags=("palm",),
)
def unscaled_adam(u, leaf, state, cells):
    """Adam's normalized EMA direction rescaled by the root second moment."""
    dtype = u.dtype
    w1 = batch_view(debias_cell(leaf.clock, "omb1", cells, dtype), u)
    w2 = batch_view(_debias_beta2(leaf.clock, cells, dtype), u)
    return _sm_norm_ema_step(u, leaf, state, cells, w1, w2, scalar(cells, "eps", dtype), rescale=True)


@transform(
    _sm_slots(
        (_EXP_AVG_SLOT, StateSlot("rms", init=_adopt_rms_init, transport="rms")),
        (_TRUE_EXP_AVG_SLOT, StateSlot("true_rms", init=_adopt_true_rms_init, transport="rms")),
    ),
    hyper=h_adam,
    constants=_sm_consts,
    seeds=True,
    reads=_sm_reads,
    tags=("palm",),
)
def adopt(u, leaf, state, cells):
    """First gradient seeds the RMS second moment and writes nothing; then momentum of the gradient
    normalized by the previous second moment."""
    dtype = u.dtype
    w1 = batch_view(debias_cell(leaf.clock - 1, "omb1", cells, dtype), u)
    w2 = batch_view(_debias_beta2(leaf.clock, cells, dtype), u)
    return _sm_norm_ema_step(u, leaf, state, cells, w1, w2, scalar(cells, "eps", dtype), lagged=True)


def h_nadam(group: Mapping[str, Any]) -> dict[str, float]:
    return {**h_adam(group), "momentum_decay": checked("momentum_decay", group["momentum_decay"])}


@transform(
    _sm_slots((_EXP_AVG_SLOT, _RMS_SLOT, StateSlot("mu_product", init=_mu_init)), (_TRUE_RMS_SLOT,)),
    hyper=h_nadam,
    constants=_sm_consts,
    reads_param=lambda g: not g.get("decoupled_weight_decay", True),
    reads=_sm_reads,
    tags=("palm",),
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
    w2 = batch_view(_debias_beta2(leaf.clock, cells, dtype), u)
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


def h_ademamix(group: Mapping[str, Any]) -> dict[str, float]:
    b1, _, b3 = (beta(group, i, 3) for i in range(3))
    out = {
        **decay_cells("omb1", b1),
        **h_beta2(group, 3),
        **decay_cells("omb3", b3),
        "alpha": checked("alpha", group["alpha"], -math.inf, math.inf),
    }
    warm_alpha = group.get("alpha_warmup")
    warm_beta = group.get("beta3_warmup")
    if warm_alpha is not None:
        out["alpha_warmup"] = float(count("alpha_warmup", warm_alpha))
    if warm_beta is not None:
        out["beta3_warmup"] = float(count("beta3_warmup", warm_beta))
        out["hl_b1"] = half_life(b1)
        out["hl_b3"] = half_life(b3)
    return out


@transform(
    _sm_slots(
        (StateSlot("exp_avg_fast", transport="linear"), StateSlot("exp_avg_slow", transport="linear"), _RMS_SLOT),
        (_TRUE_RMS_SLOT,),
    ),
    hyper=h_ademamix,
    constants=_sm_consts,
    reads=_sm_reads,
    tags=("palm",),
)
def ademamix(u, leaf, state, cells):
    """Debiased fast EMA, raw slow EMA (in-graph `alpha_warmup`/`beta3_warmup`), and debiased root second moment."""
    dtype = u.dtype
    eps_val = scalar(cells, "eps", dtype)
    t = leaf.clock.to(torch.float64)
    if "alpha_warmup" in cells:
        wa = cells["alpha_warmup"]
        alpha_t = batch_view(torch.where(t < wa, cells["alpha"] * (t / wa), cells["alpha"]).to(dtype), u)
    else:
        alpha_t = scalar(cells, "alpha", dtype)
    if "beta3_warmup" in cells:
        wb = cells["beta3_warmup"]
        frac = t / wb
        tp1 = (1.0 - frac) * cells["hl_b1"] + frac * cells["hl_b3"] + 1.0
        pos = tp1 > 0.0
        safe_tp1 = torch.where(pos, tp1, 1.0)
        b3_warm = torch.where(pos, torch.exp2(-1.0 / safe_tp1).clamp(0.0, 1.0 - 1e-8), 0.0)
        omb3_t = batch_view(torch.where(t < wb, 1.0 - b3_warm, cells["omb3"]).to(dtype), u)
    else:
        omb3_t = scalar(cells, "omb3", dtype)
    fast = promote(state["exp_avg_fast"]).lerp(u, batch_view(debias_cell(leaf.clock, "omb1", cells, dtype), u))
    slow = promote(state["exp_avg_slow"]).lerp(u, omb3_t)
    w2 = batch_view(_debias_beta2(leaf.clock, cells, dtype), u)
    store(state["exp_avg_fast"], fast)
    store(state["exp_avg_slow"], slow)
    num = fast + slow * alpha_t
    return _sm_rms_step(u, leaf, state, cells, w2, eps_val, lambda r: num / r.clamp_min(eps_val))


@transform()
def sign(u, leaf, state, cells):
    return graft_direction(u, u.sign(), leaf)


@transform(hyper=lambda group: {"eps": eps(group)}, reads_param=True)
def orthograd(u, leaf, state, cells):
    """OrthoGrad (arXiv:2501.04697): remove the component along the parameter, keep the norm."""
    w = promote(leaf.param)
    dtype = u.dtype
    if dtype is not torch.float64:
        wd, ud = w.to(torch.float64), u.to(torch.float64)
        ww, uu, wu = leaf_sums((wd * wd, ud * ud, wd * ud), leaf)
        coeff = wu / (ww + cells["eps"])
        out_d = ud - wd * coeff
        out_sq = (uu - coeff * (2.0 * wu - coeff * ww)).clamp_min(0.0)
        return (out_d * (uu.sqrt() / out_sq.sqrt().clamp_min(1e-6))).to(dtype)
    sw_safe = safe_scale(leaf_max(w.abs(), leaf).clamp_min(0.0))
    su_safe = safe_scale(leaf_max(u.abs(), leaf).clamp_min(0.0))
    ws, us = w / sw_safe, u / su_safe
    # eps / sw_safe^2 keeps the exact eps denominator floor in unscaled units when sw is small.
    eps_scaled = scalar(cells, "eps", dtype) / sw_safe / sw_safe
    coeff = leaf_sum(ws * us, leaf) / (leaf_sum(ws * ws, leaf) + eps_scaled)
    return graft_direction(u, us - ws * coeff, leaf)


@transform((_INIT_NORM_SLOT,), stage="commit")
def hyperball(u, leaf, state, cells):
    """A unit step of the initial norm, then the parameter rescaled back onto its initial-norm sphere."""
    p, dtype = promote(leaf.param), u.dtype
    u = u + p * scalar(cells, "weight_decay", dtype)
    n = batch_view(promote(state["init_norm"]), u)
    p = p - scalar(cells, "lr", dtype) * n * (u / leaf_norm(u, leaf).clamp_min(1e-12))
    return p * (n / leaf_norm(p, leaf).clamp_min(1e-12))


@transform(reads_param=True)
def relative_update(u, leaf, state, cells):
    """Scale the update Frobenius norm to the current weight Frobenius norm without projecting the weight."""
    wn, un = leaf_norms((promote(leaf.param), u), leaf)
    return u * torch.where((wn < 1e-12) | (un < 1e-12), torch.zeros_like(un), wn / un.clamp_min(1e-12))


def frob_ball(max_norm: float | None = None, eps: float = 1e-12) -> Callable[..., Any]:
    """Post-commit projection onto the Frobenius ball `||W||_F <= max_norm`
    (the leaf's initial Frobenius norm when `max_norm` is `None`)."""
    eps_f = checked("eps", eps, low=0.0, low_open=True)
    cap_f = None if max_norm is None else checked("max_norm", max_norm)
    slots = (_INIT_NORM_SLOT,) if cap_f is None else ()

    @transform(slots, stage="retract")
    def frob_ball(p, leaf, state, cells):
        cap = batch_view(promote(state["init_norm"]), p) if cap_f is None else cap_f
        return p * (cap / leaf_norm(p, leaf).clamp_min(eps_f)).clamp_max(1.0)

    return frob_ball


@transform((_Z_SLOT,), hyper=h_beta1, stage="commit")
def schedule_free(u, leaf, state, cells):
    """Schedule-free update with the group's averaging weight ckp1 (see SFAdamW)."""
    p, z, dtype = promote(leaf.param), promote(state["z"]), u.dtype
    lr, c = scalar(cells, "lr", dtype), scalar(cells, "ckp1", dtype)
    u = u + p * scalar(cells, "weight_decay", dtype)
    p = p.lerp(z, c) + u * (lr * (scalar(cells, "beta1", dtype) * (1 - c)) - lr)
    store(state["z"], z - lr * u)
    return p


@transform(
    (_Z_SLOT, _EXP_AVG_SLOT),
    hyper=lambda group: {**h_beta1(group), "ball": checked("sam_step_size", group["sam_step_size"])},
    stage="commit",
    reads_param=False,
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


@transform()
def l2_clip(u, leaf, state, cells):
    """Clip `u` to unit leaf-wide L2 norm."""
    return u * (1.0 / leaf_norm(u, leaf).clamp_min(1.0))


def _scale_rms(u: Tensor, leaf: Any, max_rms: float) -> Tensor:
    rms = leaf_norm(u, leaf) * (leaf.size**-0.5)
    return u * (max_rms / rms.clamp_min(max_rms))


@transform()
def rmsnorm_clip(u, leaf, state, cells):
    """Scale `u` so its leaf-wide RMS norm is at most 1.0."""
    return _scale_rms(u, leaf, 1.0)


@transform()
def trust_region_clip(u, leaf, state, cells):
    """Smooth trust-region compression mapping updates into `[-2, 2]`."""
    x = u / 1.5
    tanh = x.tanh()
    return ((x.abs().log1p().copysign(tanh) * 0.1 + tanh * 0.9) * 1.5).clamp(-2, 2)


@transform()
def a_law_compress(u, leaf, state, cells):
    """A-law magnitude compression (`A = 87.6`)."""
    xa = u.abs() * 87.6
    # Operand-guarded log so xa < 1 never evaluates log of a value below 1.
    return torch.where(xa < 1, xa, 1 + xa.clamp_min(1.0).log()).copysign(u) * (1 / (1 + math.log(87.6)))


@transform()
def mu_law_compress(u, leaf, state, cells):
    """Mu-law magnitude compression (`mu = 127.0`)."""
    return ((u.abs() * 127.0).log1p() / math.log1p(127.0)).copysign(u)


@transform()
def softsign_compress(u, leaf, state, cells):
    """Softsign magnitude compression mapping updates into `(-2, 2)`."""
    return 2.0 * u / (1.0 + u.abs())


_CLIP_POLICIES: dict[str, Callable[..., Any]] = {
    "l2_clip": l2_clip,
    "rmsnorm_clip": rmsnorm_clip,
    "trust_region_clip": trust_region_clip,
    "a_law_compress": a_law_compress,
    "mu_law_compress": mu_law_compress,
    "softsign_compress": softsign_compress,
}


def clip(policy: str | Callable[..., Any]) -> Callable[..., Any]:
    """Resolve a clipping/compression policy by name or validate a custom direction `@transform`."""
    if callable(policy):
        if not hasattr(policy, "state_slots") or not hasattr(policy, "hyper"):
            raise ValueError(f"custom clipping callable must be decorated with @transform, got {policy!r}")
        if getattr(policy, "stage", None) != "direction":
            raise ValueError(f"custom clipping callable {policy!r} must have stage='direction'")
        return policy
    if policy not in _CLIP_POLICIES:
        raise ValueError(f"unknown clipping {policy!r}")
    return _CLIP_POLICIES[policy]


def amp_clip(max_avg_amp: float = 1.0, max_element_amp: float = 2.5) -> Callable[..., Any]:
    """Per-leaf amplitude clip: bound RMS to `max_avg_amp`, then clamp coordinates to `[-max_element_amp, max_element_amp]`."""
    max_avg = float(checked("max_avg_amp", max_avg_amp, 0.0, low_open=True))
    max_elem = float(checked("max_element_amp", max_element_amp, max_avg))

    @transform()
    def clipped(u, leaf, state, cells):
        return _scale_rms(u, leaf, max_avg).clamp(-max_elem, max_elem)

    return clipped


@transform(
    (StateSlot("mars_old_grad", transport="linear"),),
    hyper=lambda group: {**h_beta1(group, (2, 3)), "mars_gamma": checked("mars_gamma", group["mars_gamma"])},
)
def mars(u, leaf, state, cells):
    """MARS (arXiv:2411.10438): gradient plus gamma * beta1 / (1 - beta1) times its step change, L2-clipped to 1."""
    dtype = u.dtype
    old = promote(state["mars_old_grad"])
    c = u.lerp(old, -scalar(cells, "mars_gamma", dtype) * scalar(cells, "beta1", dtype) / scalar(cells, "omb1", dtype))
    store(state["mars_old_grad"], u)
    return l2_clip(c, leaf, state, cells)


@transform(
    (_EXP_AVG_SLOT,),
    hyper=lambda group: {**h_beta1(group), "beta2": beta(group, 1), "omb2": 1 - beta(group, 1)},
)
def lion(u, leaf, state, cells):
    """Lion (arXiv:2302.06675): sign of the interpolated momentum; `1 - beta` comes from cells for near-1 precision."""
    dtype = u.dtype
    old = promote(state["exp_avg"])
    interpolated = old * scalar(cells, "beta1", dtype) + u * scalar(cells, "omb1", dtype)
    store(state["exp_avg"], old * scalar(cells, "beta2", dtype) + u * scalar(cells, "omb2", dtype))
    return interpolated.sign()


@transform()
def signum(u, leaf, state, cells):
    """SignSGD (arXiv:1802.04434): the sign of the gradient."""
    return u.sign()


@transform(stage="commit")
def cautious_wd(u, leaf, state, cells):
    """Cautious Weight Decay (arXiv:2510.12402): apply decoupled weight decay only where u * p >= 0."""
    p = promote(leaf.param)
    ut = u.to(p.dtype)
    lr = scalar(cells, "lr", p.dtype)
    wd = scalar(cells, "weight_decay", p.dtype)
    return p - lr * (ut + wd * _cautious_mask(ut, p) * p)


def _split_stages(
    fns: Sequence[Callable[..., Any]], *, label: str
) -> tuple[tuple[Callable[..., Any], ...], Callable[..., Any] | None, tuple[Callable[..., Any], ...]]:
    """Partition `fns` into `(directions, commit, retracts)` enforcing `direction -> commit -> retract` order."""
    dirs, commit, retracts = [], None, []
    for fn in fns:
        stage = getattr(fn, "stage", None)
        if stage not in ("direction", "commit", "retract"):
            raise ValueError(f"{fn!r} in {label} must be decorated with @transform")
        if stage == "retract":
            retracts.append(fn)
        elif stage == "commit":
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


def _desugar_wrappers(
    *,
    gradient_clipping: str | Callable[..., Any] | None = None,
    update_clipping: str | Callable[..., Any] | None = None,
    mars_on: bool = False,
    caution_on: bool = False,
    pre: Callable[..., Any] | Sequence[Callable[..., Any]] = (),
    post: Callable[..., Any] | Sequence[Callable[..., Any]] = (),
) -> tuple[tuple[Callable[..., Any], ...], tuple[Callable[..., Any], ...]]:
    pre_fns = _as_tuple(pre) + ((clip(gradient_clipping),) if gradient_clipping is not None else ())
    if mars_on:
        pre_fns = pre_fns + (mars,)
    post_fns = (
        ((caution,) if caution_on else ())
        + ((clip(update_clipping),) if update_clipping is not None else ())
        + _as_tuple(post)
    )
    return pre_fns, post_fns


def _chain(
    body: Sequence[Callable[..., Any]],
    pre_fns: tuple[Callable[..., Any], ...],
    post_parts: tuple[tuple[Callable[..., Any], ...], Callable[..., Any] | None, tuple[Callable[..., Any], ...]],
    *,
    cautious_wd_on: bool = False,
) -> tuple[tuple[Callable[..., Any], ...], tuple[str, str] | None]:
    for fn in pre_fns:
        if getattr(fn, "stage", None) != "direction":
            raise ValueError(f"{getattr(fn, '__name__', fn)} cannot be used in pre (must have stage='direction')")
    body_dirs, body_commit, body_retracts = _split_stages(tuple(body), label="body")
    post_dirs, post_commit, post_retracts = post_parts
    replaced: tuple[str, str] | None = None
    if body_commit is not None and post_commit is not None:
        if body_commit.wd_commit == "none":
            raise ValueError(f"{body_commit.__name__} applies updates and cannot precede {post_commit.__name__}")
        replaced = (body_commit.__name__, post_commit.__name__)
        commit = post_commit
    else:
        commit = post_commit if post_commit is not None else body_commit
    if cautious_wd_on:
        if commit is None:
            commit = cautious_wd
        elif commit is not cautious_wd and commit.wd_commit != "cautious":
            raise ValueError(f"cautious_weight_decay is not supported when {commit.__name__} applies updates")
    return pre_fns + body_dirs + post_dirs + (
        (commit,) if commit is not None else ()
    ) + body_retracts + post_retracts, replaced


def _chain_supports_sm(chain: Sequence[Callable[..., Any]], base_group: Mapping[str, Any]) -> bool:
    probe = {**base_group, "second_moment": _PROBE_SM}
    return any(_PROBE_SM in reads_of(fn, probe) for fn in chain)


class Elementwise(Optimizer):
    """An optimizer whose chains are its `bodies` inside optional wrappers:
    `pre`, `gradient_clipping`, `mars`, `caution`, `update_clipping`, `post`, `cautious_weight_decay`,
    plus `second_moment` (`StatKey` or `StatProducer`), `graft`, and `palm`."""

    body = ()
    stat_options = ("gradient", "second_moment")
    options = Optimizer.options + ("cautious_weight_decay", "second_moment", "graft", "palm")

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
        mars_gamma: float | None = None,
        pre: Sequence[Callable[..., Any]] | Callable[..., Any] = (),
        post: Sequence[Callable[..., Any]] | Callable[..., Any] = (),
        second_moment: StatKey | Any = None,
        graft: bool = False,
        palm: bool = False,
        beta2_scale: float | None = None,
        gradient: StatKey | Any = None,
        storage_dtype: StorageDtype = "float32",
        master_weights: MasterWeightsSpec = False,
        cross_layer_sharding: Literal["shard", "world", False] = "shard",
        compile_mode: CompileMode | None = None,
    ) -> None:
        merged = dict(defaults)
        if cautious_weight_decay:
            merged["cautious_weight_decay"] = True
        pre_fns, post_fns = _desugar_wrappers(
            gradient_clipping=gradient_clipping,
            update_clipping=update_clipping,
            mars_on=mars,
            caution_on=caution,
            pre=pre,
            post=post,
        )
        post_parts = _split_stages(post_fns, label="post")
        self._cautious_weight_decay = bool(cautious_weight_decay)
        self._replaced_wd_chains: dict[str, tuple[str, str]] = {}
        self.chains = {}
        for name, body in self.bodies(merged).items():
            chain, replaced = _chain(body, pre_fns, post_parts, cautious_wd_on=self._cautious_weight_decay)
            self.chains[name] = chain
            if replaced is not None:
                self._replaced_wd_chains[name] = replaced
        self._has_sm = any(_chain_supports_sm(ch, merged) for ch in self.chains.values())
        self._has_palm = any("palm" in getattr(fn, "tags", ()) for ch in self.chains.values() for fn in ch)
        mars_tf = globals()["mars"]
        has_mars = any(fn is mars_tf for ch in self.chains.values() for fn in ch)
        if mars_gamma is not None and not has_mars:
            raise ValueError(f"{type(self).__name__} does not accept mars_gamma without mars=True")
        if has_mars:
            merged["mars_gamma"] = 0.0025 if mars_gamma is None else float(mars_gamma)
        if second_moment is not None:
            if not self._has_sm:
                raise ValueError(f"{type(self).__name__} does not support second_moment")
            merged["second_moment"] = _serialize_stat_key(second_moment)
        if graft:
            if not self._has_sm:
                raise ValueError(f"{type(self).__name__} does not support graft=True")
            merged["graft"] = True
        if palm:
            if not self._has_palm:
                raise ValueError(f"{type(self).__name__} does not support palm=True")
            merged["palm"] = True
        if beta2_scale is not None:
            if not self._has_palm:
                raise ValueError(f"{type(self).__name__} does not support beta2_scale")
            if not palm:
                raise ValueError("beta2_scale requires palm=True")
            merged["beta2_scale"] = float(beta2_scale)
        elif palm:
            merged["beta2_scale"] = 0.8
        super().__init__(
            params,
            merged,
            gradient=gradient,
            storage_dtype=storage_dtype,
            master_weights=master_weights,
            cross_layer_sharding=cross_layer_sharding,
            compile_mode=compile_mode,
        )

    def _validate_replaced_wd_group(self, group: Mapping[str, Any], body_name: str, post_name: str) -> None:
        if group.get("weight_decay", 0.0) != 0.0:
            raise ValueError(f"{post_name} cannot replace {body_name} when weight_decay != 0.0")

    def _validate_group(self, group: Mapping[str, Any]) -> None:
        if bool(group.get("cautious_weight_decay", False)) != self._cautious_weight_decay:
            raise ValueError(f"cautious_weight_decay cannot differ from __init__ value {self._cautious_weight_decay!r}")
        if self._replaced_wd_chains:
            params = group.get("params")
            matched = (
                dict.fromkeys(self.route(p, group) for p in params if self.route(p, group) in self._replaced_wd_chains)
                if params
                else self._replaced_wd_chains
            )
            for name in matched:
                body_name, post_name = self._replaced_wd_chains[name]
                self._validate_replaced_wd_group(group, body_name, post_name)
        if group.get("graft", False) and not self._has_sm:
            raise ValueError(f"{type(self).__name__} does not support graft=True")
        if group.get("beta2_scale") is not None and not self._has_palm:
            raise ValueError(f"{type(self).__name__} does not support beta2_scale")
        if self._has_sm:
            _validate_snat_second_moment(group)
        if group.get("palm"):
            params = group.get("params")
            if params:
                routed = sorted({self.route(p, group) for p in params})
                bad = [
                    name for name in routed if not any("palm" in getattr(fn, "tags", ()) for fn in self.chains[name])
                ]
            else:
                bad = [] if self._has_palm else sorted(self.chains)
            if bad:
                raise ValueError(f"{type(self).__name__} does not support palm=True on chain(s) {bad!r}")

    def hyper(self, group: Mapping[str, Any], dtype: torch.dtype = torch.float64) -> dict[str, float]:
        self._validate_group(group)
        return super().hyper(group, dtype)

    def constants(self, group: Mapping[str, Any]) -> dict[str, Any]:
        self._validate_group(group)
        return super().constants(group)

    def bodies(self, defaults: Mapping[str, Any]) -> dict[str, tuple[Callable[..., Any], ...]]:
        return {"all": self.body}

    def _active(self, group: Mapping[str, Any]) -> list[Tensor]:
        self._validate_group(group)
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
            if group.get("cautious_weight_decay", False):
                raise ValueError("NAdam does not support cautious_weight_decay=True with decoupled_weight_decay=False")
            if any(fn.stage == "commit" for ch in self.chains.values() for fn in ch) and cells["weight_decay"] != 0.0:
                raise ValueError(
                    "NAdam with decoupled_weight_decay=False cannot combine non-zero weight_decay with a post commit transform"
                )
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
    """Find `FSDPParamGroup`s owning FSDP2 `DTensor`s so mode swaps reshard stale unsharded buffers."""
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
    moves them onto the iterate and `train()` back. The mode is checkpointed with the group."""

    modal_key: str = "z"

    def _normalize_group(self, group: dict[str, Any]) -> None:
        super()._normalize_group(group)
        group.setdefault("train_mode", True)

    def hyper(self, group: Mapping[str, Any], dtype: torch.dtype = torch.float64) -> dict[str, float]:
        return {**super().hyper(group, dtype), "count": float(group.get("step", 0))}

    def clock(self, param: Tensor, group: Mapping[str, Any], step: Tensor, cells: Mapping[str, Any]) -> Tensor:
        return cells["count"]

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        if self.param_groups:
            active_mode = bool(self.param_groups[0].get("train_mode", True))
            if "train_mode" in param_group and bool(param_group["train_mode"]) != active_mode:
                raise ValueError(
                    f"cannot add param group with train_mode={param_group['train_mode']!r} "
                    f"while optimizer train_mode={active_mode!r}"
                )
            param_group = {**param_group, "train_mode": active_mode}
        super().add_param_group(param_group)

    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        if _dcp_or_eval_guard(self, closure, check_eval=True):
            return None
        return super().step(closure)

    def eval(self) -> "Modal":
        return self.train(False)

    def _validate_switch(self, group: Mapping[str, Any], mode: bool) -> None:
        pass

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
            whole_keys = {slot.name for fn in chain[:split] for slot in resolve_slots(fn, group, param)}
            if key in whole_keys:
                owner_params.append(param)
            elif key in saved:
                self.switch(param_target(param, saved), state_target(saved, key), group, mode, saved=saved)
        if not owner_params:
            return
        ex = self._exchange(group, owner_params)
        locals_p = [local(p) for p in owner_params]
        fulls = ex.gather(locals_p, [p.dtype for p in owner_params])
        ecc_idxs = [i for i, p in enumerate(owner_params) if "param.ecc" in self.state[p]]
        full_eccs: dict[int, Tensor] = {}
        if ecc_idxs:
            _, ecc_ex = self._exchange_entry_for(
                group,
                [owner_params[i] for i in ecc_idxs],
                [self.state[owner_params[i]]["param.ecc"] for i in ecc_idxs],
            )
            ecc_locals = [local(self.state[owner_params[i]]["param.ecc"]) for i in ecc_idxs]
            for i, fe in zip(ecc_idxs, ecc_ex.gather(ecc_locals, [f.dtype for f in ecc_locals])):
                if fe is not None:
                    full_eccs[i] = fe
        updated: list[Tensor | None] = []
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
            updated.append(promote(target) if i in full_eccs else full)
        for p, shard in zip(owner_params, ex.scatter(updated, locals_p, scatter_dtypes)):
            write_modal(param_target(p, self.state[p]), shard)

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
        mode = bool(mode)
        pending = [group for group in self.param_groups if group.get("train_mode", True) != mode]
        for group in pending:
            self._validate_switch(group, mode)
        swapped: list[dict[str, Any]] = []
        try:
            for group in pending:
                self._swap_group(group, mode)
                swapped.append(group)
        except BaseException:
            for group in reversed(swapped):
                self._swap_group(group, not mode)
            raise
        for group in swapped:
            group["train_mode"] = mode
            self._reshard_fsdp2_group(group)
        return self


class SFAdamW(Modal):
    """Schedule-free AdamW. Keeps group step and weight sum so a leaf whose gradient is None still ages."""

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

    def prepare(self, group: dict[str, Any]) -> None:
        super().prepare(group)
        group.setdefault("weight_sum", 0.0)
        group.setdefault("ckp1", 0.0)

    def advance(self, group: dict[str, Any]) -> None:
        weight = abs(checked("lr", group["lr"])) ** group["weight_lr_power"] * max(group["step"], 1) ** group["r"]
        group["weight_sum"] = group.get("weight_sum", 0.0) + weight
        group["ckp1"] = weight / group["weight_sum"] if group["weight_sum"] else 0.0

    def hyper(self, group: Mapping[str, Any], dtype: torch.dtype = torch.float64) -> dict[str, float]:
        checked("weight_lr_power", group["weight_lr_power"], -math.inf, math.inf)
        checked("r", group["r"], -math.inf, math.inf)
        return {
            **super().hyper(group, dtype),
            "ckp1": float(group.get("ckp1", 0.0)),
        }

    def _validate_switch(self, group: Mapping[str, Any], mode: bool) -> None:
        if not mode and beta(group, 0) == 0.0:
            raise ValueError("SFAdamW cannot switch to eval() when betas[0] == 0")

    @staticmethod
    def switch(param, z_target, group, mode, *, saved=None):
        beta1 = group["betas"][0]
        if not mode and beta1 == 0.0:
            raise ValueError("SFAdamW cannot switch to eval() when betas[0] == 0")
        weight = 1 - beta1 if mode else 1 - 1 / beta1
        write_modal(param, promote(param).lerp(promote(z_target), weight))


class MSAMLaProp(Modal):
    """LaProp momentum on the RMSprop-normalized gradient with parameters kept `sam_step_size` ahead of the iterate."""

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


@transform((_EXP_AVG_SLOT,), hyper=h_beta1)
def nesterov_convex(u, leaf, state, cells):
    """Nesterov momentum as KellerJordan/Muon has it: the EMA, then (1 - beta1) g + beta1 m."""
    dtype = u.dtype
    m = promote(state["exp_avg"]).lerp(u, scalar(cells, "omb1", dtype))
    store(state["exp_avg"], m)
    return u.lerp(m, scalar(cells, "beta1", dtype))


def online_ema(nesterov: bool = True) -> Callable[..., Any]:
    """Online-debiased momentum: beta_t = min((t - 1) / t, beta1) computed in fp64, with optional Nesterov blend."""

    @transform((_EXP_AVG_SLOT,), hyper=h_beta1)
    def transformed(u, leaf, state, cells):
        dtype = u.dtype
        t = (leaf.clock - 1).to(torch.float64).clamp_min(0)
        b_v = batch_view(torch.minimum(t / (t + 1.0), cells["beta1"]).to(dtype), u)
        m = promote(state["exp_avg"]).lerp(u, 1.0 - b_v)
        store(state["exp_avg"], m)
        return u.lerp(m, b_v) if nesterov else m

    return transformed


HESSIAN = StatKey("hessian")


def _sophia_key(group: Mapping[str, Any]) -> StatKey | None:
    return resolve_stat_key(group.get("hessian"))


def _sophia_reads(group: Mapping[str, Any]) -> tuple[StatKey, ...]:
    hk = _sophia_key(group)
    return (hk,) if hk is not None else ()


def _h_sophia(group: Mapping[str, Any]) -> dict[str, float]:
    if group.get("hessian_update_every") is not None:
        count("hessian_update_every", group["hessian_update_every"])
    return {
        **h_adam_raw(group),
        "rho": checked("rho", group["rho"], 0.0, low_open=True),
        "bs": checked("bs", group["bs"], 0.0, low_open=True),
    }


def _sophia_consts(group: Mapping[str, Any]) -> dict[str, Any]:
    hk = _sophia_key(group)
    every = group.get("hessian_update_every")
    if hk is not None and every is not None:
        raise ValueError("SophiaG cannot set both hessian and hessian_update_every")
    return {"_hk": hk, "_hess_every": None if every is None else count("hessian_update_every", every)}


@transform(
    (_EXP_AVG_SLOT, StateSlot("hessian", wide=True)),
    hyper=_h_sophia,
    constants=_sophia_consts,
    reads=_sophia_reads,
)
def sophia(u, leaf, state, cells):
    """SophiaG (arXiv:2305.14342): raw momentum EMA clipped elementwise by `rho * bs * h + eps`.
    Updates `h` from `leaf.stats[hk]` when provided, `u^2` on in-graph `hessian_update_every` ticks,
    or `update_hessian()`."""
    dtype = u.dtype
    m = promote(state["exp_avg"]).lerp(u, scalar(cells, "omb1", dtype))
    store(state["exp_avg"], m)
    h = promote(state["hessian"])
    hk = cells.get("_hk")
    if hk is not None and hk in leaf.stats:
        h = h.lerp(promote(leaf.stats[hk]).clamp_min(0), scalar(cells, "omb2", dtype))
        store(state["hessian"], h)
    elif cells["_hess_every"] is not None:
        is_tick = batch_view(((leaf.clock - 1) % cells["_hess_every"]) == 0, u)
        h = torch.where(is_tick, h.lerp(u.square(), scalar(cells, "omb2", dtype)), h)
        store(state["hessian"], h)
    denom = scalar(cells, "rho", dtype) * scalar(cells, "bs", dtype) * h + scalar(cells, "eps", dtype)
    return m.sign() * (m.abs() / denom).clamp(max=1.0)


class SophiaG(Elementwise):
    """SophiaG (arXiv:2305.14342): clipped momentum scaled by a diagonal Hessian EMA."""

    body = (sophia,)
    stat_options = ("gradient", "hessian")
    options = Optimizer.options + ("cautious_weight_decay", "hessian")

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
        if hessian is not None and hessian_update_every is not None:
            raise ValueError("SophiaG cannot set both hessian and hessian_update_every")
        defaults = arguments(locals())
        defaults["hessian"] = _serialize_stat_key(hessian)
        super().__init__(params, defaults, **options)

    @torch.no_grad()
    def update_hessian(self) -> None:
        """Update diagonal Hessian EMA from current gradient squared without stepping parameters."""
        for group in self.param_groups:
            if resolve_stat_key(group.get("hessian")) is not None or group.get("hessian_update_every") is not None:
                raise ValueError(
                    "SophiaG.update_hessian() cannot be called when hessian or hessian_update_every is configured"
                )
            grad_key = resolve_stat_key(group.get("gradient"))
            for p in group["params"]:
                if p.grad is None:
                    continue
                _validate_grad(p)
                if grad_key is not None:
                    _validate_stat(p, grad_key, kind="gradient stat")
        self.init_state()
        counters: dict[torch.device, Tensor] = self.__dict__.setdefault("_hess_counters", {})
        for g_idx, group in enumerate(self.param_groups):
            omb2 = 1.0 - beta(group, 1)
            h_step = int(group.get("_hessian_updates", 0)) + 1
            group["_hessian_updates"] = h_step
            filled: set[torch.device] = set()
            for p_pos, p in enumerate(group["params"]):
                if p.grad is None or "hessian" not in self.state[p]:
                    continue
                counter = counters.get(p.device)
                if counter is None:
                    counter = counters[p.device] = torch.zeros((), dtype=torch.int64, device=p.device)
                if p.device not in filled:
                    counter.fill_(h_step)
                    filled.add(p.device)
                h_dst = state_target(self.state[p], "hessian")
                g = promote(self.gradient(p, group))
                _, _, offset, box_spec = self._shard_info(p)
                salt = g_idx * 1_000_003 + p_pos + 1
                with _rounding_scope(counter, offset, p.numel(), salt, box_spec, local_shape=tuple(local(p).shape)):
                    store(h_dst, promote(h_dst).lerp(g.square(), omb2))


# ---- ADana / Dana-MK4 / Dana-Star-MK4 (arXiv:2602.05298 / 2609.04577)


def _h_adana(group: Mapping[str, Any]) -> dict[str, float]:
    out = {
        "delta": checked("delta", group["delta"], 0.0, low_open=True),
        "kappa": checked("kappa", group["kappa"], 0.0),
        "eps": eps(group),
        "gamma_3_factor": checked("gamma_3_factor", group["gamma_3_factor"], 0.0),
    }
    clipsnr = group.get("clipsnr")
    if clipsnr is not None:
        out["clipsnr"] = checked("clipsnr", clipsnr, 0.0, low_open=True)
    return out


def _adana_dir_consts(group: Mapping[str, Any]) -> dict[str, Any]:
    return {"has_clipsnr": group.get("clipsnr") is not None}


def _h_adana_wd(group: Mapping[str, Any]) -> dict[str, float]:
    max_lr = checked("max_lr", group["max_lr"], 0.0)
    if max_lr == 0.0 and checked("weight_decay", group.get("weight_decay", 0.0)) != 0.0:
        checked("max_lr", max_lr, 0.0, low_open=True)
    return {"wd_ts": checked("wd_ts", group["wd_ts"], 0.0, low_open=True), "max_lr": max_lr}


def _adana_consts(group: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "wd_decaying": bool(group.get("wd_decaying", False)),
        "cautious_weight_decay": bool(group.get("cautious_weight_decay", False)),
        "wd_active": checked("weight_decay", group.get("weight_decay", 0.0)) != 0.0,
    }


@transform(hyper=_h_adana_wd, constants=_adana_consts, stage="commit", wd_commit="cautious")
def adana_commit(u, leaf, state, cells):
    """Apply update then independent weight decay `wd * (lr / max_lr) [/ (1 + t / wd_ts)]`."""
    p = promote(leaf.param)
    dtype = p.dtype
    lr = scalar(cells, "lr", dtype)
    upd = u.to(dtype)
    p_new = p - lr * upd
    if not cells["wd_active"]:
        return p_new
    # _h_adana_wd guarantees max_lr > 0 whenever weight_decay != 0.
    wd_eff = scalar(cells, "weight_decay", dtype) * (lr / scalar(cells, "max_lr", dtype))
    if cells["wd_decaying"]:
        wd_eff = wd_eff / (1.0 + leaf.clock.to(dtype) / scalar(cells, "wd_ts", dtype))
    wd_t = batch_view(wd_eff, p)
    return p_new * (1.0 - wd_t * _cautious_mask(upd, p_new)) if cells["cautious_weight_decay"] else p_new * (1.0 - wd_t)


def _adana_body(u, leaf, state, cells, *, use_tau: bool):
    """Shared ADana / Dana-Star-MK4 direction with `rms_update` (promoted fp32/fp64)."""
    dtype = u.dtype
    t = batch_view(leaf.clock.to(dtype), u)
    delta = scalar(cells, "delta", dtype)
    alpha = delta / (delta + t)
    m = promote(state["exp_avg"]).lerp(u, alpha)
    rms = rms_update(promote(state["rms"]), u, alpha)
    store(state["exp_avg"], m)
    store(state["rms"], rms)
    sqrt_v_eps = rms + scalar(cells, "eps", dtype)
    g3_fac = scalar(cells, "gamma_3_factor", dtype)
    if not use_tau:
        norm_term = 1.0 / sqrt_v_eps
        m_norm_term = m.abs() * norm_term
        raw_alpha = (1.0 + t).pow(1.0 - scalar(cells, "kappa", dtype)) * m_norm_term
        alpha_factor = torch.minimum(raw_alpha, scalar(cells, "clipsnr", dtype)) if cells["has_clipsnr"] else raw_alpha
        return u * norm_term + g3_fac * (m.sign() * alpha_factor + m * norm_term)
    abs_g = u.abs()
    tau = promote(state["tau"]).lerp(abs_g / (abs_g + sqrt_v_eps).clamp_min(torch.finfo(dtype).tiny), alpha)
    store(state["tau"], tau)
    clipped_tau = tau.clamp(max=0.5)
    tau_reg = torch.maximum(clipped_tau / (1.0 - clipped_tau), 1.0 / (1.0 + t))
    effective_time = (tau * t).clamp_min(1.0)
    norm_term = tau_reg.sqrt() / sqrt_v_eps
    m_norm_term = m.abs() * norm_term
    raw_alpha = effective_time.pow(1.0 - scalar(cells, "kappa", dtype)) * (m_norm_term / tau_reg)
    alpha_factor = torch.minimum(raw_alpha, scalar(cells, "clipsnr", dtype)) if cells["has_clipsnr"] else raw_alpha
    return u * norm_term + g3_fac * m.sign() * (tau_reg * alpha_factor + m_norm_term)


@transform((_EXP_AVG_SLOT, _RMS_SLOT), hyper=_h_adana, constants=_adana_dir_consts)
def adana(u, leaf, state, cells):
    """ADana / Dana-MK4 (arXiv:2602.05298): log-time momentum window alpha = delta / (delta + t)
    with damped Nesterov factor (1 + t)^(1 - kappa) and optional SNR clipping (`clipsnr`)."""
    return _adana_body(u, leaf, state, cells, use_tau=False)


@transform((_EXP_AVG_SLOT, _RMS_SLOT, StateSlot("tau", wide=True)), hyper=_h_adana, constants=_adana_dir_consts)
def dana_star_mk4(u, leaf, state, cells):
    """Dana-Star / Dana-Star-MK4 (arXiv:2602.05298 / 2609.04577): ADana with per-coordinate sparsity
    probability estimator `tau` and optional SNR clipping (`clipsnr`)."""
    return _adana_body(u, leaf, state, cells, use_tau=True)


class ADana(Elementwise):
    """ADana / Dana-MK4 (arXiv:2602.05298): log-time adaptive Nesterov momentum with optional SNR
    clipping (`clipsnr`) and independent or decaying weight decay (`wd_decaying`, `wd_ts`, `max_lr`)."""

    body = (adana, adana_commit)
    _default_clipsnr: float | None = None

    def __init__(
        self,
        params: Any,
        lr: float = 1e-3,
        delta: float = 8.0,
        kappa: float = 1.0,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        clipsnr: Any = _UNSET,
        wd_decaying: bool = False,
        wd_ts: float = 1.0,
        gamma_3_factor: float = 1.0,
        max_lr: float | None = None,
        **options: Any,
    ) -> None:
        defaults = arguments(locals())
        defaults["clipsnr"] = self._default_clipsnr if clipsnr is _UNSET else clipsnr
        defaults["max_lr"] = float(lr if max_lr is None else max_lr)
        super().__init__(params, defaults, **options)

    def _validate_replaced_wd_group(self, group: Mapping[str, Any], body_name: str, post_name: str) -> None:
        super()._validate_replaced_wd_group(group, body_name, post_name)
        if group.get("wd_decaying", False):
            raise ValueError(f"{post_name} cannot replace {body_name} when wd_decaying=True")


class DanaStarMK4(ADana):
    """Dana-Star / Dana-Star-MK4 (arXiv:2602.05298 / 2609.04577): ADana with a per-coordinate
    sparsity/probability estimator `tau` and SNR clipping (`clipsnr=None` gives Dana-Star)."""

    body = (dana_star_mk4, adana_commit)
    _default_clipsnr: float | None = 1.0


# ---- Adan (arXiv:2208.06677): adaptive Nesterov momentum with gradient differences


def _h_adan(group: Mapping[str, Any]) -> dict[str, float]:
    b1, b2, b3 = (beta(group, i, 3) for i in range(3))
    return {
        "beta1": b1,
        **decay_cells("omb1", b1),
        "beta2": b2,
        **decay_cells("omb2", b2),
        "beta3": b3,
        **decay_cells("omb3", b3),
        "eps": eps(group),
    }


def _adan_consts(group: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "no_prox": bool(group.get("no_prox", False)),
        "cautious_weight_decay": bool(group.get("cautious_weight_decay", False)),
    }


@transform(
    (
        _EXP_AVG_SLOT,
        StateSlot("exp_avg_diff", transport="linear"),
        _RMS_SLOT,
        StateSlot("prev_grad", transport="linear"),
    ),
    hyper=_h_adan,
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
    d1 = batch_view((debias_cell(leaf.clock, "omb1", cells, torch.float64) / cells["omb1"]).to(dtype), u)
    d2 = batch_view((debias_cell(leaf.clock, "omb2", cells, torch.float64) / cells["omb2"]).to(dtype), u)
    d3_sqrt = batch_view((debias_cell(leaf.clock, "omb3", cells, torch.float64) / cells["omb3"]).sqrt().to(dtype), u)
    return (m * d1 + b2 * v * d2) / (rms * d3_sqrt + scalar(cells, "eps", dtype))


@transform(constants=_adan_consts, stage="commit", wd_commit="cautious")
def adan_commit(u, leaf, state, cells):
    """Adan decoupled (`no_prox=True`), proximal (`no_prox=False`), or cautious weight-decay commit."""
    if cells["cautious_weight_decay"]:
        return cautious_wd(u, leaf, state, cells)
    if cells["no_prox"]:
        return apply_value(leaf, u, cells)
    p = promote(leaf.param)
    lr = scalar(cells, "lr", p.dtype)
    return (p - lr * u.to(p.dtype)) / (1.0 + lr * scalar(cells, "weight_decay", p.dtype))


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

    def _validate_replaced_wd_group(self, group: Mapping[str, Any], body_name: str, post_name: str) -> None:
        super()._validate_replaced_wd_group(group, body_name, post_name)
        if group.get("no_prox", False):
            raise ValueError(f"{post_name} cannot replace {body_name} when no_prox=True")
