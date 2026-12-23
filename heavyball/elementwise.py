"""Elementwise transforms and the optimizers made of them. A transform reads its state promoted to the
compute dtype and writes it back through `store`. Diagonal second moments are stored as RMS values and
advanced with `torch.hypot` so extreme finite scales never overflow. Leaf-wide reductions go through
`leaf_sum`, `leaf_max`, and `leaf_norm`, which reduce across the ranks holding a sharded leaf."""

import math

import torch
from torch.distributed.tensor import DTensor

from .optimizer import (
    TRUEGRAD,
    Optimizer,
    Stored,
    arguments,
    batch_view,
    checked,
    debias_cell,
    decay_scale,
    leaf_max,
    leaf_norm,
    leaf_sum,
    local,
    promote,
    safe_scale,
    scalar,
    store,
    transform,
)


def beta(group, index, count=2):
    values = tuple(group["betas"]) if "betas" in group else (group["beta"], 0.0)
    if len(values) != count:
        raise ValueError(f"invalid betas={group['betas']!r}")
    return checked("betas", values[index], 0.0, 1.0, high_open=True)


def eps(group):
    return checked("eps", group["eps"], 0.0, low_open=True)


def half_life(b):
    return math.log(0.5) / math.log(b + 1e-8) - 1


def h_beta1(group):
    return {"beta1": beta(group, 0), "omb1": 1 - beta(group, 0)}


def h_beta2(group):
    return {"omb2": 1 - beta(group, 1), "eps": eps(group)}


def h_adam(group):
    return {**h_beta1(group), **h_beta2(group)}


def truegrad(*base, true="true_rms"):
    return lambda group: base + ((true,) if group.get("second_moment") == "truegrad" else ())


def rms_update(rms, g, weight):
    """rms <- root of the debiased EMA of g * g, kept as a root so the state never squares."""
    return torch.hypot(rms * (1 - weight).clamp(0.0, 1.0).sqrt(), g * weight.clamp(0.0, 1.0).sqrt())


def graft(magnitude, direction, leaf, floor=1e-6):
    """The direction rescaled to the magnitude's leaf-wide L2 norm."""
    return direction * (leaf_norm(magnitude, leaf) / leaf_norm(direction, leaf).clamp_min(floor))


@transform("momentum", hyper=h_beta1)
def momentum(u, leaf, state, cells):
    v = promote(state["momentum"]) * scalar(cells, "beta1", u.dtype) + u
    store(state["momentum"], v)
    return v


@transform("momentum", hyper=h_beta1)
def nesterov_momentum(u, leaf, state, cells):
    beta1 = scalar(cells, "beta1", u.dtype)
    v = promote(state["momentum"]) * beta1 + u
    store(state["momentum"], v)
    return u + v * beta1


@transform("exp_avg", hyper=h_beta1)
def exp_avg(u, leaf, state, cells):
    m = promote(state["exp_avg"]).lerp(u, scalar(cells, "omb1", u.dtype))
    store(state["exp_avg"], m)
    return m


@transform("exp_avg", hyper=h_beta1)
def nesterov_ema(u, leaf, state, cells):
    m = promote(state["exp_avg"]).lerp(u, scalar(cells, "omb1", u.dtype))
    store(state["exp_avg"], m)
    return u + m


@transform(truegrad("exp_avg", "rms"), hyper=h_adam, reads=(TRUEGRAD,))
def adam(u, leaf, state, cells):
    """Debiased moments; with a TrueGrad statistic the direction comes from the true second moment and
    the norm from the ordinary one, as truegrad.optim.TGAdamW grafts by default."""
    dtype = u.dtype
    eps_val = scalar(cells, "eps", dtype)
    w1_raw = debias_cell(leaf.clock, "omb1", cells, dtype)
    w2_raw = debias_cell(leaf.clock, "omb2", cells, dtype)
    w1 = batch_view(w1_raw, u)
    w2 = batch_view(w2_raw, u)
    m = promote(state["exp_avg"]).lerp(u, w1)
    rms = rms_update(promote(state["rms"]), u, w2)
    store(state["exp_avg"], m)
    store(state["rms"], rms)
    out = m / rms.clamp_min(eps_val)
    if leaf.stat is None:
        return out
    true = rms_update(promote(state["true_rms"]), promote(leaf.stat).clamp_min(0).sqrt(), w2)
    store(state["true_rms"], true)
    direction = m / true.clamp_min(eps_val)
    mass = scalar(cells, "omb1", dtype) / w1
    return direction * (mass * leaf_norm(out, leaf) / (mass * leaf_norm(direction, leaf) + eps_val))


@transform(truegrad("rms"), hyper=h_beta2, reads=(TRUEGRAD,))
def rmsprop(u, leaf, state, cells):
    dtype = u.dtype
    eps_val = scalar(cells, "eps", dtype)
    w2 = batch_view(debias_cell(leaf.clock, "omb2", cells, dtype), u)
    rms = rms_update(promote(state["rms"]), u, w2)
    store(state["rms"], rms)
    out = u / rms.clamp_min(eps_val)
    if leaf.stat is None:
        return out
    true = rms_update(promote(state["true_rms"]), promote(leaf.stat).clamp_min(0).sqrt(), w2)
    store(state["true_rms"], true)
    direction = u / true.clamp_min(eps_val)
    return direction * (leaf_norm(out, leaf) / (leaf_norm(direction, leaf) + eps_val))


def _laprop_keys(group):
    return ("exp_avg", "rms") + (("true_exp_avg", "true_rms") if group.get("second_moment") == "truegrad" else ())


@transform(_laprop_keys, hyper=h_adam, reads=(TRUEGRAD,))
def laprop(u, leaf, state, cells):
    dtype = u.dtype
    eps_val = scalar(cells, "eps", dtype)
    w1 = batch_view(debias_cell(leaf.clock, "omb1", cells, dtype), u)
    w2 = batch_view(debias_cell(leaf.clock, "omb2", cells, dtype), u)
    rms = rms_update(promote(state["rms"]), u, w2)
    m = promote(state["exp_avg"]).lerp(u / rms.clamp_min(eps_val), w1)
    store(state["rms"], rms)
    store(state["exp_avg"], m)
    if leaf.stat is None:
        return m
    true = rms_update(promote(state["true_rms"]), promote(leaf.stat).clamp_min(0).sqrt(), w2)
    tm = promote(state["true_exp_avg"]).lerp(u / true.clamp_min(eps_val), w1)
    store(state["true_rms"], true)
    store(state["true_exp_avg"], tm)
    mass = scalar(cells, "omb1", dtype) / w1
    return tm * (mass * leaf_norm(m, leaf) / (mass * leaf_norm(tm, leaf) + eps_val))


@transform("exp_avg", "rms", hyper=h_adam)
def unscaled_adam(u, leaf, state, cells):
    """Adam's normalized EMA direction rescaled by the root second moment."""
    dtype = u.dtype
    w1 = batch_view(debias_cell(leaf.clock, "omb1", cells, dtype), u)
    w2 = batch_view(debias_cell(leaf.clock, "omb2", cells, dtype), u)
    rms = rms_update(promote(state["rms"]), u, w2)
    denom = rms.clamp_min(scalar(cells, "eps", dtype))
    m = promote(state["exp_avg"]).lerp(u / denom, w1)
    store(state["rms"], rms)
    store(state["exp_avg"], m)
    return m * denom


def _adopt_init(param, grad, group, dtype):
    return {"rms": grad.to(dtype).abs()}


@transform("exp_avg", "rms", hyper=h_adam, init=_adopt_init, seeds=True)
def adopt(u, leaf, state, cells):
    """The first gradient seeds the RMS second moment and writes nothing; then the momentum of the
    gradient normalized by the previous second moment."""
    dtype = u.dtype
    rms = promote(state["rms"])
    w1 = batch_view(debias_cell(leaf.clock - 1, "omb1", cells, dtype), u)
    w2 = batch_view(debias_cell(leaf.clock, "omb2", cells, dtype), u)
    m = promote(state["exp_avg"]).lerp(u / rms.clamp_min(scalar(cells, "eps", dtype)), w1)
    store(state["exp_avg"], m)
    store(state["rms"], rms_update(rms, u, w2))
    return m


def h_nadam(group):
    return {**h_adam(group), "momentum_decay": checked("momentum_decay", group["momentum_decay"])}


def _mu_init(param, grad, group, dtype):
    return {"mu_product": torch.ones((), dtype=dtype, device=param.device)}


@transform("exp_avg", "rms", "mu_product", hyper=h_nadam, init=_mu_init)
def nadam(u, leaf, state, cells):
    """PyTorch's NAdam momentum schedule with a raw first moment and the debiased root second moment.
    `decoupled_weight_decay=False` adds wd * p to the gradient first."""
    dtype = u.dtype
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
    m = promote(state["exp_avg"]).lerp(u, scalar(cells, "omb1", dtype))
    rms = rms_update(promote(state["rms"]), u, batch_view(debias_cell(leaf.clock, "omb2", cells, dtype), u))
    product = promote(state["mu_product"]) * mu
    store(state["exp_avg"], m)
    store(state["rms"], rms)
    store(state["mu_product"], product)
    denom = rms.clamp_min(scalar(cells, "eps", dtype))
    mu_v, mu_next_v, prod_v = batch_view(mu, u), batch_view(mu_next, u), batch_view(product, u)
    return u / denom * ((1 - mu_v) / (1 - prod_v)) + m / denom * (mu_next_v / (1 - prod_v * mu_next_v))


def h_ademamix(group):
    b1, b2, b3 = (beta(group, i, 3) for i in range(3))
    step, warm_beta, warm_alpha = group.get("step", 0), group.get("beta3_warmup"), group.get("alpha_warmup")
    alpha = checked("alpha", group["alpha"], -math.inf, math.inf)
    if warm_alpha and step < warm_alpha:
        alpha = alpha * step / warm_alpha
    if warm_beta and step < warm_beta:
        target = (1 - step / warm_beta) * half_life(b1) + step / warm_beta * half_life(b3)
        b3 = min(max(0.5 ** (1 / (target + 1)), 0.0), 1 - 1e-8)
    return {"omb1": 1 - b1, "omb2": 1 - b2, "eps": eps(group), "omb3": 1 - b3, "alpha": alpha}


@transform("exp_avg_fast", "exp_avg_slow", "rms", hyper=h_ademamix)
def ademamix(u, leaf, state, cells):
    """Debiased fast EMA, raw slow EMA, and debiased root second moment."""
    dtype = u.dtype
    fast = promote(state["exp_avg_fast"]).lerp(u, batch_view(debias_cell(leaf.clock, "omb1", cells, dtype), u))
    slow = promote(state["exp_avg_slow"]).lerp(u, scalar(cells, "omb3", dtype))
    rms = rms_update(promote(state["rms"]), u, batch_view(debias_cell(leaf.clock, "omb2", cells, dtype), u))
    store(state["exp_avg_fast"], fast)
    store(state["exp_avg_slow"], slow)
    store(state["rms"], rms)
    return (fast + slow * scalar(cells, "alpha", dtype)) / rms.clamp_min(scalar(cells, "eps", dtype))


@transform()
def sign(u, leaf, state, cells):
    return graft(u, u.sign(), leaf)


@transform(hyper=lambda group: {"eps": eps(group)})
def orthograd(u, leaf, state, cells):
    """OrthoGrad (arXiv:2501.04697): remove the component along the parameter, keep the norm.
    Max-scaled so extreme finite weights or gradients never overflow the dot products."""
    w = promote(leaf.param)
    dtype = u.dtype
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
    p = param.detach().to(dtype)
    if isinstance(p, DTensor):
        from torch.distributed.tensor import Partial, Shard

        raw = p.to_local()
        local_max = raw.abs().amax() if raw.numel() else raw.new_zeros(())
        partial_max = [Partial("max") if isinstance(pl, Shard) else pl for pl in p.placements]
        top = (
            DTensor.from_local(local_max.reshape(1), p.device_mesh, partial_max, run_check=False)
            .full_tensor()
            .reshape(())
        )
        s_safe = safe_scale(top)
        local_sq = (raw / s_safe).square().sum()
        partial_sum = [Partial("sum") if isinstance(pl, Shard) else pl for pl in p.placements]
        scaled_sq = (
            DTensor.from_local(local_sq.reshape(1), p.device_mesh, partial_sum, run_check=False)
            .full_tensor()
            .reshape(())
        )
        return {"init_norm": (top * scaled_sq.sqrt()).reshape(())}
    top = p.abs().amax() if p.numel() else p.new_zeros(())
    return {"init_norm": (top * (p / safe_scale(top)).square().sum().sqrt()).reshape(())}


@transform("init_norm", init=_norm_init, applies=True)
def hyperball(u, leaf, state, cells):
    """A unit step of the initial norm, then the parameter rescaled back onto its initial-norm sphere."""
    p, dtype = promote(leaf.param), u.dtype
    u = u + p * scalar(cells, "weight_decay", dtype)
    n = promote(state["init_norm"])
    p = p - scalar(cells, "lr", dtype) * n * (u / leaf_norm(u, leaf).clamp_min(1e-12))
    store(leaf.param, p * (n / leaf_norm(p, leaf).clamp_min(1e-12)))
    return None


def _z_init(param, grad, group, dtype):
    return {"z": param.detach().to(dtype).clone()}


@transform("z", init=_z_init, applies=True, hyper=h_beta1)
def schedule_free(u, leaf, state, cells):
    """Schedule-free update with the group's averaging weight ckp1 (see SFAdamW)."""
    p, z, dtype = promote(leaf.param), promote(state["z"]), u.dtype
    lr, c = scalar(cells, "lr", dtype), scalar(cells, "ckp1", dtype)
    u = u + p * scalar(cells, "weight_decay", dtype)
    p = p.lerp(z, c) + u * (lr * (scalar(cells, "beta1", dtype) * (1 - c)) - lr)
    store(state["z"], z - lr * u)
    store(leaf.param, p)
    return None


@transform(
    "z",
    "exp_avg",
    init=_z_init,
    applies=True,
    hyper=lambda group: {**h_beta1(group), "ball": checked("sam_step_size", group["sam_step_size"])},
)
def msam(u, leaf, state, cells):
    """Momentum-SAM: z is the iterate, the parameter sits `sam_step_size` ahead along the momentum."""
    dtype = u.dtype
    m = promote(state["exp_avg"]).lerp(u, batch_view(debias_cell(leaf.clock, "omb1", cells, dtype), u))
    z = promote(state["z"]) * decay_scale(cells, dtype) - scalar(cells, "lr", dtype) * m
    store(state["exp_avg"], m)
    store(state["z"], z)
    store(leaf.param, z - m / leaf_norm(m, leaf).clamp_min(1e-8) * scalar(cells, "ball", dtype))
    return None


@transform()
def caution(u, leaf, state, cells):
    """Cautious optimizers (arXiv:2411.16085): drop entries whose sign disagrees with the gradient, rescale the rest."""
    mask = promote(leaf.grad).signbit() ^ u.signbit()
    kept = leaf_sum((~mask).to(torch.int64), leaf)
    return u.masked_fill(mask, 0) * (leaf.size / kept.clamp_min(1).to(torch.float64)).to(u.dtype)


@transform(
    "mars_old_grad", hyper=lambda group: {**h_beta1(group), "mars_gamma": checked("mars_gamma", group["mars_gamma"])}
)
def mars(u, leaf, state, cells):
    """MARS (arXiv:2411.10438): the gradient plus gamma * beta1 / (1 - beta1) times its change from
    the previous step's, clipped to unit norm above it."""
    dtype = u.dtype
    old = promote(state["mars_old_grad"])
    c = u.lerp(old, -scalar(cells, "mars_gamma", dtype) * scalar(cells, "beta1", dtype) / scalar(cells, "omb1", dtype))
    store(state["mars_old_grad"], u)
    return c * (1.0 / leaf_norm(c, leaf).clamp_min(1.0))


@transform("exp_avg", hyper=lambda group: {**h_beta1(group), "beta2": beta(group, 1), "omb2": 1 - beta(group, 1)})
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


def clip(name):
    """Gradient and update clipping / magnitude compression policies by name."""
    if name not in (
        "l2_clip",
        "rmsnorm_clip",
        "trust_region_clip",
        "a_law_compress",
        "mu_law_compress",
        "softsign_compress",
    ):
        raise ValueError(f"unknown clipping {name!r}")

    @transform()
    def clipped(u, leaf, state, cells):
        if name in ("l2_clip", "rmsnorm_clip"):
            norm = leaf_norm(u, leaf) if name == "l2_clip" else leaf_norm(u, leaf) / math.sqrt(leaf.size)
            return u * (1.0 / norm.clamp_min(1.0))
        if name == "trust_region_clip":
            x = u / 1.5
            tanh = x.tanh()
            x = x.abs().log1p().copysign(tanh) * 0.1 + tanh * 0.9
            return (x * 1.5).clamp(-2, 2)
        if name == "a_law_compress":
            xa = u.abs() * 87.6
            # Operand-guarded log so xa < 1 never evaluates log of a value below 1.
            return torch.where(xa < 1, xa, 1 + xa.clamp_min(1.0).log()).copysign(u) * (1 / (1 + math.log(87.6)))
        if name == "mu_law_compress":
            return ((u.abs() * 127.0).log1p() / math.log1p(127.0)).copysign(u)
        return 2.0 * u / (1.0 + u.abs())

    return clipped


def _chain(body, *, gradient_clipping=None, update_clipping=None, mars_on=False, caution_on=False):
    head = (clip(gradient_clipping),) if gradient_clipping else ()
    if mars_on:
        head = head + (mars,)
    tail = (caution,) if caution_on else ()
    if update_clipping:
        tail = tail + (clip(update_clipping),)
    return head + tuple(body) + tail


class Elementwise(Optimizer):
    """An optimizer whose chains are its `bodies` inside optional wrappers:
    `gradient_clipping`, `update_clipping` (names from `clip`), `mars`, `caution`."""

    body = ()

    def __init__(
        self,
        params,
        defaults,
        *,
        gradient_clipping=None,
        update_clipping=None,
        mars=False,
        caution=False,
        mars_gamma=0.0025,
        **options,
    ):
        self.chains = {
            name: _chain(
                body,
                gradient_clipping=gradient_clipping,
                update_clipping=update_clipping,
                mars_on=mars,
                caution_on=caution,
            )
            for name, body in self.bodies(defaults).items()
        }
        super().__init__(params, dict(defaults, mars_gamma=mars_gamma), **options)

    def bodies(self, defaults):
        return {"all": self.body}


class SGD(Elementwise):
    """Heavy-ball momentum SGD."""

    body = (momentum,)

    def __init__(self, params, lr=0.0025, beta=0.9, weight_decay=0.0, **options):
        super().__init__(params, arguments(locals()), **options)


class AdamW(Elementwise):
    """AdamW with decoupled weight decay and optional TrueGrad second-moment grafting."""

    body = (adam,)

    def __init__(self, params, lr=0.0025, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, **options):
        super().__init__(params, arguments(locals()), **options)


class AdamC(Elementwise):
    """AdamC (arXiv:2506.02285): weight decay scaled by lr / max_lr so the effective decay is constant."""

    body = (adam,)

    def __init__(self, params, lr=0.0025, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, max_lr=None, **options):
        defaults = arguments(locals())
        defaults["max_lr"] = float(lr if max_lr is None else max_lr)
        super().__init__(params, defaults, **options)

    def hyper(self, group, dtype=torch.float64):
        cells = super().hyper(group, dtype)
        cells["weight_decay"] = (
            cells["weight_decay"] * cells["lr"] / checked("max_lr", group["max_lr"], 0.0, low_open=True)
        )
        return cells


class UnscaledAdamW(Elementwise):
    """AdamW whose normalized EMA direction is rescaled by the root second moment."""

    body = (unscaled_adam,)

    def __init__(self, params, lr=0.0025, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, **options):
        super().__init__(params, arguments(locals()), **options)


class ADOPT(Elementwise):
    """ADOPT (arXiv:2411.02853): first gradient seeds RMS, then momentum normalized by the previous second moment."""

    body = (adopt,)

    def __init__(self, params, lr=0.0025, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, **options):
        super().__init__(params, arguments(locals()), **options)


class NAdam(Elementwise):
    """NAdam with PyTorch's momentum decay schedule and optional decoupled weight decay."""

    body = (nadam,)

    def __init__(
        self,
        params,
        lr=0.002,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        momentum_decay=4e-3,
        decoupled_weight_decay=False,
        **options,
    ):
        super().__init__(params, arguments(locals()), **options)

    def hyper(self, group, dtype=torch.float64):
        cells = super().hyper(group, dtype)
        if not group["decoupled_weight_decay"]:
            cells["coupled_decay"], cells["weight_decay"] = cells["weight_decay"], 0.0
        return cells


class AdEMAMix(Elementwise):
    """AdEMAMix (arXiv:2409.03137): fast and slow gradient EMAs combined before RMS normalization."""

    body = (ademamix,)

    def __init__(
        self,
        params,
        lr=0.001,
        betas=(0.9, 0.999, 0.9999),
        eps=1e-8,
        weight_decay=0.0,
        alpha=2.0,
        beta3_warmup=None,
        alpha_warmup=None,
        **options,
    ):
        super().__init__(params, arguments(locals()), **options)


class RMSprop(Elementwise):
    """RMSprop with the debiased second moment of `betas[1]`; both second moments share it."""

    body = (rmsprop,)

    def __init__(self, params, lr=0.0025, betas=(0.9, 0.99), eps=1e-6, weight_decay=0.0, **options):
        super().__init__(params, arguments(locals()), **options)


class LaProp(Elementwise):
    """LaProp (arXiv:2002.04839): EMA over RMS-normalized gradients, with optional TrueGrad grafting."""

    body = (laprop,)

    def __init__(self, params, lr=0.0025, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, **options):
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

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0, **options):
        super().__init__(params, arguments(locals()), **options)


class SignSGD(Elementwise):
    """SignSGD (arXiv:1802.04434): the signed gradient, decoupled weight decay."""

    body = (signum,)

    def __init__(self, params, lr=0.0025, weight_decay=0.0, **options):
        super().__init__(params, arguments(locals()), **options)


class HyperBallAdamW(Elementwise):
    """Leaves of two or more dimensions keep their initial norm; the rest take the RMSprop-normalized step."""

    def __init__(self, params, lr=0.0025, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, **options):
        super().__init__(params, arguments(locals()), **options)

    def bodies(self, defaults):
        return {"ball": (rmsprop, hyperball), "vector": (rmsprop,)}

    def route(self, param, group):
        return "ball" if param.ndim >= 2 else "vector"


class Modal(Elementwise):
    """An optimizer whose parameters sit somewhere other than its iterate `z` while training; `eval()`
    moves them onto the iterate and `train()` back. The mode is checkpointed with the group. Its
    transforms debias with the group's step count."""

    def hyper(self, group, dtype=torch.float64):
        return {**super().hyper(group, dtype), "count": float(group.get("step", 0))}

    def clock(self, param, group, step, cells):
        return cells["count"]

    def step(self, closure=None):
        if any(
            group.get("train_mode", True) is False and any(p.grad is not None for p in group["params"])
            for group in self.param_groups
        ):
            raise RuntimeError("optimizer is in eval mode; call train() before step()")
        return super().step(closure)

    def eval(self):
        return self.train(False)

    @torch.no_grad()
    def train(self, mode=True):
        for group in self.param_groups:
            if group.get("train_mode", True) == mode:
                continue
            group["train_mode"] = mode
            for param in group["params"]:
                saved = self.state[param]
                if "z" in saved:
                    z_target = (
                        Stored(local(saved["z"]), local(saved["z.ecc"])) if "z.ecc" in saved else local(saved["z"])
                    )
                    self.switch(local(param), z_target, group, mode)
        return self


class SFAdamW(Modal):
    """Schedule-free AdamW. The group keeps its step and weight sum so a leaf whose gradient is None still ages."""

    body = (rmsprop, schedule_free)

    def __init__(
        self, params, lr=0.0025, betas=(0.9, 0.99), eps=1e-6, weight_decay=0.0, r=0.0, weight_lr_power=2.0, **options
    ):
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
        return {**super().hyper(group, dtype), "ckp1": float(group.get("ckp1", 0.0))}

    @staticmethod
    def switch(param, z_target, group, mode):
        beta1 = group["betas"][0]
        weight = 1 - beta1 if mode else 1 - 1 / beta1
        z = promote(z_target)
        p = promote(param)
        param.copy_(p.lerp(z, weight).to(param.dtype))


class MSAMLaProp(Modal):
    """LaProp momentum on the RMSprop-normalized gradient with the parameters kept `sam_step_size` ahead
    of the iterate along the momentum (Momentum-SAM without a second backward)."""

    body = (rmsprop, msam)

    def __init__(self, params, lr=0.0025, betas=(0.9, 0.99), eps=1e-6, weight_decay=0.0, sam_step_size=0.1, **options):
        super().__init__(params, arguments(locals()), **options)

    @staticmethod
    def switch(param, z_target, group, mode):
        held = promote(param).clone()
        param.copy_(promote(z_target).to(param.dtype))
        store(z_target, held)


class MSAM(Modal):
    """Momentum-SAM (arXiv:2401.12033) on SGD's momentum: the same commit as MSAMLaProp on the raw gradient."""

    body = (msam,)
    switch = staticmethod(MSAMLaProp.switch)

    def __init__(self, params, lr=0.0025, beta=0.9, weight_decay=0.0, sam_step_size=0.1, **options):
        super().__init__(params, arguments(locals()), **options)


@transform("exp_avg", hyper=h_beta1)
def nesterov_convex(u, leaf, state, cells):
    """Nesterov momentum as KellerJordan/Muon has it: the EMA, then (1 - beta1) g + beta1 m."""
    dtype = u.dtype
    m = promote(state["exp_avg"]).lerp(u, scalar(cells, "omb1", dtype))
    store(state["exp_avg"], m)
    return u.lerp(m, scalar(cells, "beta1", dtype))
