"""Whole-leaf transforms and the optimizers made of them. A chain holding one of these runs on the
leaf's owner rank over the full leaf (heavyball.optimizer, heavyball.sharding); leaves of fewer than two
dimensions take the elementwise chain of the same optimizer."""

import itertools
import math

import torch
from torch.distributed.tensor import DTensor, Partial, Shard, distribute_tensor

from .elementwise import (
    Elementwise,
    _is_palm,
    adam,
    ademamix,
    eps,
    exp_avg,
    h_beta1,
    h_beta2,
    laprop,
    momentum,
    nadam,
    nesterov_convex,
    nesterov_ema,
    nesterov_momentum,
    rms_update,
)
from .optimizer import (
    _EMPTY_STATS,
    arguments,
    batch_view,
    checked,
    constants_of,
    count,
    debias_cell,
    decay_cells,
    decay_scale,
    hash_normal,
    is_step_dependent,
    keys_of,
    leaf_col_norm,
    leaf_max,
    leaf_max_dim0,
    leaf_norm,
    leaf_sum_dim0,
    promote,
    reads_of,
    safe_scale,
    scalar,
    store,
    transform,
    transport_of,
    wide,
    wide_of,
)

# Five-iteration Newton-Schulz coefficients for zeropower_via_newtonschulz5.
NEWTON_SCHULZ = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)


def _scaled_norm(x, dim=None, keepdim=False):
    s = x.abs().amax(dim=dim, keepdim=keepdim)
    return s * (x / safe_scale(s)).norm(dim=dim, keepdim=keepdim)


def _gram_left(x):
    return x @ x.mT


def _gram_right(x):
    return x.mT @ x


def _ns_dtype(leaf, u):
    return torch.bfloat16 if leaf.param.dtype is torch.bfloat16 else u.dtype


def _inner_group(group):
    """Strip parameter-basis stat keys when passing a group into a rotated-frame inner transform."""
    return {k: v for k, v in group.items() if k != "second_moment"} if "second_moment" in group else group


def _factor_workspace(full_shape, state, group, keys=("left", "right", "qleft", "qright")):
    ws = 0
    for k in keys:
        t = state.get(k)
        if t is not None:
            ws = max(ws, t.numel() * t.element_size() * 4)
    return ws


def _soap_cost(param, group):
    r, c = factor_sizes(tuple(param.shape), int(group["max_precond_dim"]))
    freq = max(int(group["precondition_frequency"]), 1)
    rc = (r or 0) + (c or 0)
    cubed = ((r or 0) ** 3 + (c or 0) ** 3) // freq
    return max(param.numel(), param.numel() * rc + cubed)


def newton_schulz(g, eps=1e-7, dtype=None):
    norm = _scaled_norm(g, dim=(-2, -1), keepdim=True)
    scale = torch.where(norm > eps, norm, torch.full_like(norm, eps))
    x = g / scale
    if dtype is not None and dtype != g.dtype:
        x = x.to(dtype)
    tall = x.shape[-2] > x.shape[-1]
    if tall:
        x = x.mT
    # Avoid in-place diagonal mutation so Inductor fuses the polynomial update cleanly.
    diag = torch.eye(x.shape[-2], dtype=torch.bool, device=x.device)
    mm = torch.baddbmm if x.ndim == 3 else torch.addmm
    for a, b, c in NEWTON_SCHULZ:
        s = _gram_left(x)
        y = mm(s, s, s, beta=b, alpha=c)
        y = torch.where(diag, y + a, y)
        x = y @ x
    return (x.mT if tall else x).to(g.dtype)


@transform(whole=True)
def orthogonalize(u, leaf, state, cells):
    """Orthogonalized matrix direction with `sqrt(max(1, rows / cols))` scaling."""
    flat = u.flatten(2 if leaf.batched else 1)
    return (newton_schulz(flat, dtype=_ns_dtype(leaf, u)) * max(1.0, flat.shape[-2] / flat.shape[-1]) ** 0.5).view_as(u)


def basis(gg):
    """Eigenvectors of scaled `gg + 1e-30 I`, descending, safe for tiny, huge, and meta Grams."""
    if gg.is_meta:
        return torch.empty_like(gg, dtype=promote(gg).dtype)
    gg = promote(gg)  # CUDA has no eigh for bf16
    s_safe = safe_scale(gg.abs().amax(dim=(-2, -1), keepdim=True))
    eye = torch.eye(gg.shape[-1], dtype=gg.dtype, device=gg.device)
    return torch.linalg.eigh(gg / s_safe + 1e-30 * eye).eigenvectors.flip(-1).contiguous()


def refine(gg, q, floor):
    """One QR power iteration: the columns sorted by Rayleigh quotient, re-orthogonalized by QR with the
    signs of R's diagonal, written back to their positions. A rank-deficient Gram leaves QR's
    completion to rounding noise, so the iteration runs on gg lifted by `floor`, or by the wide
    dtype's representation noise when that is larger, times the largest quotient: the new basis is
    then a function of the old one."""
    power = gg @ q
    quotient = (q * power).sum(-2)
    noise = min(64 * q.shape[-1] * torch.finfo(gg.dtype).eps, 0.125)
    lift = floor.clamp(min=noise) * quotient.abs().amax(dim=-1, keepdim=True).clamp_min(torch.finfo(gg.dtype).tiny)
    work = power + lift.unsqueeze(-2) * q
    order = torch.argsort(quotient, dim=-1, descending=True)
    index = order.unsqueeze(-2).expand_as(work)
    basis_q, triangular = torch.linalg.qr(work.gather(-1, index))
    signs = triangular.diagonal(dim1=-2, dim2=-1).sign()
    orth = basis_q * torch.where(signs != 0, signs, torch.ones_like(signs)).unsqueeze(-2)
    return work.scatter(-1, index, orth).contiguous()


def factor_sizes(shape, limit):
    rows, cols = shape[0], math.prod(shape[1:])
    return (rows if 1 < rows <= limit else None), (cols if 1 < cols <= limit else None)


def h_soap(group):
    count("precondition_frequency", group["precondition_frequency"])
    count("max_precond_dim", group["max_precond_dim"])
    return {
        **decay_cells("ombs", checked("shampoo_beta", group["shampoo_beta"], 0.0, 1.0, high_open=True)),
        "eps": checked("eps", group["eps"], 0.0, low_open=True),
    }


def seed_factors(param, grad, group, dtype):
    """Factors and bases seeded from the first gradient; a side beyond `max_precond_dim` stays absent."""
    g = grad.to(dtype).flatten(1)
    rows, cols = factor_sizes(tuple(param.shape), group["max_precond_dim"])
    made = {"left": None, "qleft": None, "right": None, "qright": None}
    if rows:
        left = g @ g.T
        made["left"], made["qleft"] = left, basis(left)
    if cols:
        right = g.T @ g
        made["right"], made["qright"] = right, basis(right)
    return g, made


def eigenvalues(q, gg):
    """The diagonal of Q^T M Q using one GEMM."""
    return (q * (gg @ q)).sum(-2)


def outer_products(g, state, cells, kl, heavy, eigs=None):
    """The gradient's outer products per side (only for sides present in `state`); with `kl`,
    KL-Shampoo's corrected products: each side sees the gradient whitened by the other side."""
    ql, qr = state.get("qleft"), state.get("qright")
    want_l, want_r = "left" in state, "right" in state
    if not kl or (ql is None and qr is None):
        return (_gram_left(g) if want_l else None), (_gram_right(g) if want_r else None)
    eps_val = scalar(cells, "eps", g.dtype)
    eig_l, eig_r = eigs if eigs is not None else (None, None)

    def weights(q, gg, n, eig):
        if eig is None:
            eig = eigenvalues(promote(q), promote(gg))
        if heavy:
            safe_eig = torch.where(eig > eps_val, eig, torch.ones_like(eig))
            inv = torch.where(eig > eps_val, safe_eig.reciprocal(), torch.zeros_like(eig))
        else:
            inv = eig.clamp_min(eps_val).reciprocal()
        return inv / n

    if not want_l:
        left = None
    elif qr is None:
        left = _gram_left(g)
    else:
        gqr = g @ promote(qr)
        left = gqr @ (weights(qr, state["right"], g.shape[-1], eig_r).unsqueeze(-1) * gqr.mT)
    if not want_r:
        right = None
    elif ql is None:
        right = _gram_right(g)
    else:
        qltg = promote(ql).mT @ g
        right = qltg.mT @ (weights(ql, state["left"], g.shape[-2], eig_l).unsqueeze(-1) * qltg)
    return left, right


def project(x, state, back=False):
    ql, qr = state.get("qleft"), state.get("qright")
    if back:
        x = x if ql is None else promote(ql) @ x
        return x if qr is None else x @ promote(qr).mT
    x = x if ql is None else promote(ql).mT @ x
    return x if qr is None else x @ promote(qr)


def accumulate(g, leaf, state, cells, kl, heavy, eigs=None):
    ws = batch_view(debias_cell(leaf.clock, "ombs", cells, g.dtype), g)
    left, right = outer_products(g, state, cells, kl, heavy, eigs=eigs)
    if left is not None:
        store(state["left"], promote(state["left"]).lerp(left, ws))
    if right is not None:
        store(state["right"], promote(state["right"]).lerp(right, ws))


def rotate(state, heavy, floor, transport=()):
    """On a tick: refine both eigenbases and transport inner state declared in `transport`
    (`"linear"` linearly, and `"rms"` via max-scaled squared overlaps when `heavy` is True)."""
    items = tuple(transport.items()) if isinstance(transport, dict) else tuple(transport)
    for name, side in (("qleft", "left"), ("qright", "right")):
        if name not in state:
            continue
        old = promote(state[name])
        new = refine(promote(state[side]), old, floor.to(old.dtype))
        turn = old.mT @ new
        for key, kind in items:
            if key not in state:
                continue
            if kind == "linear":
                m = promote(state[key])
                store(state[key], turn.mT @ m if name == "qleft" else m @ turn)
            elif heavy and kind == "rms":
                r = promote(state[key])
                s = r.abs().amax(dim=(-2, -1), keepdim=True)
                v = (r / safe_scale(s)).square()
                v = (turn.mT.square() @ v if name == "qleft" else v @ turn.square()).clamp_min(0)
                store(state[key], v.sqrt() * s)
        store(state[name], new)


def soap(inner, kl=False, heavy=False):
    """SOAP and its KL and Heavy variants around an inner elementwise transform: the first gradient
    seeds the factors and writes nothing; then `inner` runs in the eigenbasis with its step counted
    from the first update, the factors take the debiased EMA of the gradient's outer products, and on
    a tick one QR power iteration refines the bases and transports state declared by `inner.transport`."""

    def init(param, grad, group, dtype):
        ig = _inner_group(group)
        g, made = seed_factors(param, grad, group, dtype)
        made.update({key: torch.zeros_like(g) for key in keys_of(inner, ig, g)})
        made.update(inner.init(g, g, ig, dtype) if inner.init else {})
        return made

    def _keys(group, param=None):
        return ("left", "right", "qleft", "qright") + tuple(keys_of(inner, _inner_group(group), param))

    def _wide(group, param=None):
        return ("left", "right", "qleft", "qright") + tuple(wide_of(inner, _inner_group(group), param))

    def _hyper(group):
        return {**inner.hyper(_inner_group(group)), **h_soap(group)}

    def _constants(group):
        ig = _inner_group(group)
        freq = count("precondition_frequency", group["precondition_frequency"])
        tr = tuple(sorted(transport_of(inner, ig).items()))
        return {**constants_of(inner, ig), "tick": group["step"] % freq == 0, "_soap_transport": tr}

    @transform(
        _keys,
        hyper=_hyper,
        constants=_constants,
        init=init,
        wide=_wide,
        workspace=_factor_workspace,
        cost=_soap_cost,
        whole=True,
        seeds=True,
        step_dependent=lambda g: is_step_dependent(inner, _inner_group(g)),
    )
    def transformed(u, leaf, state, cells):
        g = u.flatten(2 if leaf.batched else 1)
        projected = project(g, state)
        inner_state = {key: state[key] for key in state if key not in ("left", "right", "qleft", "qright")}
        update = inner(
            projected,
            leaf._replace(grad=projected, clock=leaf.clock - 1, stats=_EMPTY_STATS),
            inner_state,
            cells,
        )
        update = project(update, state, back=True)
        accumulate(g, leaf, state, cells, kl, heavy)
        if cells["tick"]:
            rotate(state, heavy, scalar(cells, "eps", g.dtype), cells["_soap_transport"])
        return update.view_as(u)

    return transformed


def kl_shampoo(heavy=False):
    """KL-Shampoo (arXiv:2509.03378): a raw first moment preconditioned by the KL-Shampoo Kronecker
    factors, whose eigenbases are refined on a tick and whose scales are balanced."""

    def init(param, grad, group, dtype):
        g, made = seed_factors(param, grad, group, dtype)
        made["exp_avg"] = torch.zeros_like(g)
        return made

    @transform(
        "left",
        "right",
        "qleft",
        "qright",
        "exp_avg",
        hyper=lambda group: {**h_beta1(group), **h_soap(group)},
        constants=lambda group: {
            "tick": group["step"] % count("precondition_frequency", group["precondition_frequency"]) == 0
        },
        init=init,
        wide=("left", "right", "qleft", "qright"),
        workspace=_factor_workspace,
        cost=_soap_cost,
        whole=True,
        seeds=True,
    )
    def transformed(u, leaf, state, cells):
        g = u.flatten(2 if leaf.batched else 1)
        eps_val = scalar(cells, "eps", g.dtype)
        m = promote(state["exp_avg"]).lerp(g, scalar(cells, "omb1", g.dtype))
        store(state["exp_avg"], m)
        out = project(m, state)
        eig_l = eigenvalues(promote(state["qleft"]), promote(state["left"])) if "qleft" in state else None
        eig_r = eigenvalues(promote(state["qright"]), promote(state["right"])) if "qright" in state else None
        if eig_l is not None:
            out = eig_l.clamp_min(eps_val).rsqrt().unsqueeze(-1) * out
        if eig_r is not None:
            out = out * eig_r.clamp_min(eps_val).rsqrt().unsqueeze(-2)
        out = project(out, state, back=True)
        accumulate(g, leaf, state, cells, True, heavy, eigs=(eig_l, eig_r))
        if cells["tick"]:
            rotate(state, False, eps_val, transport=())
        if "left" in state and "right" in state:
            left_m, right_m = promote(state["left"]), promote(state["right"])
            lmax = left_m.abs().amax(dim=(-2, -1), keepdim=True)
            rmax = right_m.abs().amax(dim=(-2, -1), keepdim=True)
            both_pos = (lmax > 0) & (rmax > 0) & torch.isfinite(lmax) & torch.isfinite(rmax)
            l_safe = torch.where(both_pos, lmax, torch.ones_like(lmax))
            r_safe = torch.where(both_pos, rmax, torch.ones_like(rmax))
            log_l, log_r = l_safe.log(), r_safe.log()
            mid = (log_l + log_r) * 0.5
            store(state["left"], left_m * (mid - log_l).exp())
            store(state["right"], right_m * (mid - log_r).exp())
        return out.view_as(u)

    return transformed


@transform(whole=True, hyper=lambda group: {"scale": checked("scale", group["scale"], -math.inf, math.inf)})
def scion_spectral(u, leaf, state, cells):
    """Scion spectral direction: orthogonalized leaf scaled by sqrt(out / in) (over spatial size for convs)."""
    flat_dim = 2 if leaf.batched else 1
    flat = u.flatten(flat_dim)
    direction = newton_schulz(flat, dtype=_ns_dtype(leaf, u)).view_as(u)
    leaf_ndim = u.ndim - (1 if leaf.batched else 0)
    out_dim = u.shape[1 if leaf.batched else 0]
    in_dim = u.shape[2 if leaf.batched else 1]
    if leaf_ndim in (3, 4):
        factor = math.sqrt(out_dim / max(in_dim, 1)) / max(math.prod(u.shape[flat_dim + 1 :]), 1)
    else:
        factor = math.sqrt(out_dim / max(flat.shape[-1], 1))
    return direction * (factor * scalar(cells, "scale", u.dtype))


@transform(hyper=lambda group: {"scale": checked("scale", group["scale"], -math.inf, math.inf)})
def scion_rms(u, leaf, state, cells):
    """Scion RMS direction: the leaf divided by its root mean square, floored at 1e-8."""
    rms = leaf_norm(u, leaf) / math.sqrt(leaf.size) if u.ndim else u.abs()
    return u / rms.clamp_min(1e-8) * scalar(cells, "scale", u.dtype)


def scion_init(param, scale, seed):
    """Orthogonal columns scaled by sqrt(fan_out / fan_in) over spatial size for ndim >= 2, zeros for the rest."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    init = torch.zeros(tuple(param.shape), dtype=torch.float64)
    if param.ndim >= 2:
        for index in itertools.product(*(range(n) for n in param.shape[2:])):
            torch.nn.init.orthogonal_(init[(slice(None), slice(None), *index)], generator=generator)
        init *= math.sqrt(param.shape[0] / max(param.shape[1], 1)) / max(math.prod(param.shape[2:]), 1)
    init *= scale
    with torch.no_grad():
        if isinstance(param, DTensor):
            param.copy_(distribute_tensor(init.to(param.dtype), param.device_mesh, param.placements))
        else:
            param.copy_(init.to(dtype=param.dtype, device=param.device))


class Matrix(Elementwise):
    """An optimizer with one body for leaves of two or more dimensions and one for the rest."""

    matrix = ()
    vector = ()

    def bodies(self, defaults):
        return {"matrix": self.matrix, "vector": self.vector}

    def route(self, param, group):
        return "matrix" if param.ndim >= 2 else "vector"


class Muon(Matrix):
    """Muon: an EMA (nesterov by default, heavy-ball with `heavyball_momentum`) orthogonalized
    for leaves of two or more dimensions; the rest take the EMA alone."""

    def __init__(
        self,
        params,
        lr=0.0025,
        betas=(0.9, 0.99),
        eps=1e-8,
        weight_decay=0.0,
        nesterov=True,
        heavyball_momentum=False,
        **options,
    ):
        super().__init__(params, arguments(locals()), **options)

    def bodies(self, defaults):
        nesterov, heavy = defaults["nesterov"], defaults["heavyball_momentum"]
        ema = (nesterov_momentum if nesterov else momentum) if heavy else (nesterov_ema if nesterov else exp_avg)
        return {"matrix": (ema, orthogonalize), "vector": (ema,)}


class MuonAdamW(Matrix):
    """MuonAdamW: the orthogonalized nesterov EMA for leaves of two or more dimensions, AdamW for the rest."""

    def __init__(self, params, lr=0.0025, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, nesterov=True, **options):
        super().__init__(params, arguments(locals()), **options)

    def bodies(self, defaults):
        return {"matrix": (nesterov_ema if defaults["nesterov"] else exp_avg, orthogonalize), "vector": (adam,)}


class MuonLaProp(Matrix):
    """MuonLaProp: LaProp, orthogonalized for leaves of two or more dimensions."""

    matrix, vector = (laprop, orthogonalize), (laprop,)

    def __init__(self, params, lr=0.0025, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, **options):
        super().__init__(params, arguments(locals()), **options)


class SOAPBase(Matrix):
    """SOAP around the inner elementwise transform: `kl` for the KL-Shampoo factors (arXiv:2509.03378),
    `heavy` for the Heavy rotation of the second moment; the group ticks every `precondition_frequency` steps."""

    inner = staticmethod(adam)
    kl = False
    heavy = False

    def bodies(self, defaults):
        inner = getattr(self, "_inner", self.inner)
        return {"matrix": (soap(inner, self.kl, self.heavy),), "vector": (inner,)}


class SOAP(SOAPBase):
    """SOAP (arXiv:2409.11321) with Adam inside the eigenbasis; leaves of fewer than two dimensions
    take AdamW from their first step. A leaf of three or more dimensions is flattened to (rows, rest);
    each side of at most `max_precond_dim` is preconditioned."""

    def __init__(
        self,
        params,
        lr=3e-3,
        betas=(0.9, 0.95),
        shampoo_beta=0.95,
        eps=1e-8,
        weight_decay=0.01,
        precondition_frequency=2,
        max_precond_dim=2048,
        inner=None,
        **options,
    ):
        self._inner = self.inner if inner is None else inner
        super().__init__(params, arguments(locals(), "inner"), **options)


class KLSOAP(SOAP):
    """SOAP using KL-Shampoo coupled whitened Kronecker factors."""

    kl = True


class HeavySOAP(SOAP):
    """SOAP that transports the diagonal RMS second moment through squared basis overlaps on refresh."""

    heavy = True


class HeavyKLSOAP(SOAP):
    """KLSOAP with squared-overlap second-moment transport on basis refresh."""

    kl = heavy = True


class SOAPNAdam(SOAPBase):
    """SOAP with NAdam inside the eigenbasis."""

    inner = staticmethod(nadam)

    def __init__(
        self,
        params,
        lr=3e-3,
        betas=(0.9, 0.999),
        shampoo_beta=0.95,
        eps=1e-8,
        weight_decay=0.01,
        precondition_frequency=2,
        max_precond_dim=2048,
        momentum_decay=4e-3,
        inner=None,
        **options,
    ):
        self._inner = self.inner if inner is None else inner
        super().__init__(params, arguments(locals(), "inner"), **options)


class HeavySOAPNAdam(SOAPNAdam):
    """SOAPNAdam with squared-overlap second-moment transport on basis refresh."""

    heavy = True


class SOAPAdEMAMix(SOAPBase):
    """SOAP with AdEMAMix inside the eigenbasis."""

    inner = staticmethod(ademamix)

    def __init__(
        self,
        params,
        lr=3e-3,
        betas=(0.9, 0.999, 0.9999),
        shampoo_beta=0.95,
        eps=1e-8,
        weight_decay=0.01,
        precondition_frequency=2,
        max_precond_dim=2048,
        alpha=2.0,
        beta3_warmup=None,
        alpha_warmup=None,
        inner=None,
        **options,
    ):
        self._inner = self.inner if inner is None else inner
        super().__init__(params, arguments(locals(), "inner"), **options)


class HeavySOAPAdEMAMix(SOAPAdEMAMix):
    """SOAPAdEMAMix with squared-overlap second-moment transport on basis refresh."""

    heavy = True


class SOLP(SOAP):
    """SOAP with LaProp inside the eigenbasis."""

    inner = staticmethod(laprop)


class HeavySOLP(SOLP):
    """SOLP with squared-overlap second-moment transport on basis refresh."""

    heavy = True


class KLShampoo(SOAP):
    """KL-Shampoo: Kronecker preconditioner on a raw first moment, no Adam."""

    def bodies(self, defaults):
        return {"matrix": (kl_shampoo(self.heavy),), "vector": (exp_avg,)}


class HeavyKLShampoo(KLShampoo):
    """KL-Shampoo with heavy-mode zeroing of sub-epsilon eigenvalues in factor updates."""

    heavy = True


class Scion(Matrix):
    """Scion (arXiv:2502.07529): the EMA's norm-constrained LMO direction, spectral for leaves of
    two or more dimensions and RMS for the rest, times `scale`. A leaf's first step re-initializes it
    to orthogonal columns (matrices) or zeros (the rest), times `scale`; a loaded checkpoint keeps its weights."""

    matrix, vector = (exp_avg, scion_spectral), (exp_avg, scion_rms)

    def __init__(self, params, lr=0.0025, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, scale=1.0, **options):
        super().__init__(params, arguments(locals()), **options)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            active = [p for p in group["params"] if p.grad is not None]
            if active:
                narrow_wide = min((wide(p.dtype) for p in active), key=lambda d: torch.finfo(d).max)
                self.hyper(group, narrow_wide)
        for group in self.param_groups:
            for index, param in enumerate(group["params"]):
                if param.grad is not None and not self.state[param]:
                    scion_init(param, group["scale"], index)
        super().step()
        return loss


# ---- PSGD Kron (arXiv:1512.04202, kron_torch and psgd_torch lineage)


def kron_diag(shape, group):
    """Which dimensions take a diagonal factor."""
    mode, k = group["memory_save_mode"], len(shape)
    flags = [size == 1 or size > group["max_size_triangular"] or k < group["min_ndim_triangular"] for size in shape]
    largest = max(range(k), key=lambda i: shape[i])
    if mode == "one_diag" or (mode == "smart_one_diag" and k >= 2 and sorted(shape)[-1] > sorted(shape)[-2]):
        flags[largest] = True
    elif mode == "one_triu":
        smallest = min(range(k), key=lambda i: shape[i])
        flags = [i != smallest for i in range(k)]
    elif mode == "all_diag":
        flags = [True] * k
    elif mode not in (None, "one_diag", "smart_one_diag"):
        raise ValueError(f"invalid memory_save_mode={mode!r}")
    return flags


def kron_scale(g):
    """mean(|g|^4) ** (-1/16) in log space, safe for tiny finite scales (e.g. 1e-20), empty shards, and meta tensors."""
    if g.is_meta or g.numel() == 0:
        return 1.0
    if isinstance(g, DTensor):
        ag = g.detach().to_local().double().abs()
        local_max = ag.amax() if ag.numel() else ag.new_zeros(())
        partial_max = [Partial("max") if isinstance(pl, Shard) else pl for pl in g.placements]
        top = float(
            DTensor.from_local(local_max.reshape(1), g.device_mesh, partial_max, run_check=False).full_tensor().item()
        )
        if not (math.isfinite(top) and top > 0.0):
            return 1.0
        local_sum4 = (ag / top).pow(4).sum() if ag.numel() else ag.new_zeros(())
        partial_sum = [Partial("sum") if isinstance(pl, Shard) else pl for pl in g.placements]
        total_sum4 = float(
            DTensor.from_local(local_sum4.reshape(1), g.device_mesh, partial_sum, run_check=False).full_tensor().item()
        )
        return math.exp(-(4.0 * math.log(top) + math.log(total_sum4) - math.log(g.numel())) / 16.0)
    ag = g.detach().double().abs()
    top = float(ag.amax().item())
    if not (math.isfinite(top) and top > 0.0):
        return 1.0
    total_sum4 = float((ag / top).pow(4).sum().item())
    return math.exp(-(4.0 * math.log(top) + math.log(total_sum4) - math.log(g.numel())) / 16.0)


def kron_init(param, grad, group, dtype):
    g = grad.to(dtype)
    shape = tuple(g.shape) or (1,)
    scale = kron_scale(g) ** (1 / len(shape))
    made = {}
    for i, (size, diag) in enumerate(zip(shape, kron_diag(shape, group))):
        made[f"q{i}"] = scale * (
            torch.ones(size, dtype=dtype, device=g.device) if diag else torch.eye(size, dtype=dtype, device=g.device)
        )
        made[f"lb{i}"] = torch.zeros((), dtype=torch.float64, device=g.device)
        if group["cached"]:
            made[f"c{i}"] = made[f"q{i}"].square() if diag else made[f"q{i}"].T @ made[f"q{i}"]
    return made


def h_kron(group):
    return {
        "precond_lr": checked("precond_lr", group["precond_lr"], 0.0, low_open=True),
        "lower_bound_beta": checked("lower_bound_beta", group["lower_bound_beta"], 0.0, 1.0, high_open=True),
        "dampening": checked("dampening", group["dampening"]),
    }


def _kron_constants(group):
    return {
        "tick": bool(group.get("tick", True)),
        "use_cache": bool(group.get("use_cache", False)),
        "momentum_into_precond_update": bool(group.get("momentum_into_precond_update", True)),
        "power_iterations": int(group.get("precond_update_power_iterations", 2)),
    }


def _kron_cost(param, group):
    shape = tuple(param.shape) or (1,)
    diags = kron_diag(shape, group)
    prob = max(float(group.get("max_prob", 1.0)), 1e-3)
    numel = param.numel()
    total = numel
    for dim, is_diag in zip(shape, diags):
        total += numel if is_diag else int((numel * dim + dim**3) * prob)
    return total


def along(x, i, q, transpose=False, batch=0):
    """Apply the matrix q (or q^T) along leaf dimension i of x (supporting a leading batch axis)."""
    moved = x.movedim(i + batch, -1)
    mat = q if transpose else q.mT
    if batch and moved.ndim > 3:
        out = (moved.reshape(moved.shape[0], -1, mat.shape[-2]) @ mat).view(moved.shape)
    else:
        out = moved @ mat
    return out.movedim(-1, i + batch)


def _balance_factors(qs, batch=0):
    ndim = len(qs)
    maxes = [q.abs().amax(dim=tuple(range(batch, q.ndim))) for q in qs]
    all_pos = maxes[0] > 0
    for m in maxes[1:]:
        all_pos = all_pos & (m > 0)
    all_pos = all_pos & torch.stack([torch.isfinite(m) for m in maxes]).all(0)
    safe_logs = [torch.where(all_pos, m, torch.ones_like(m)).log() for m in maxes]
    mean = sum(safe_logs) / ndim
    return [
        q * batch_view(torch.where(all_pos, (mean - log).exp(), torch.ones_like(log)), q)
        for q, log in zip(qs, safe_logs)
    ]


def _power_init(m):
    top = m.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    scaled = m / top
    norms = scaled.norm(dim=-1)
    tiny = torch.finfo(torch.float32).tiny
    if m.ndim == 2:
        x = scaled.index_select(0, norms.argmax().view(1)).squeeze(0) / norms.max().clamp_min(tiny)
    else:
        idx = norms.argmax(dim=-1).view(-1, 1, 1).expand(-1, 1, m.shape[-1])
        x = scaled.gather(1, idx).squeeze(1) / norms.amax(dim=-1, keepdim=True).clamp_min(tiny)
    return scaled, x, top.squeeze(-1).squeeze(-1)


def max_eigenvalue(m, iterations):
    """Power iteration from the row of largest norm (max-scaled to avoid squaring overflow)."""
    scaled, x, top = _power_init(m)
    mt = scaled.mT
    for _ in range(iterations):
        v = (x.unsqueeze(-2) @ mt).squeeze(-2)
        x = torch.nn.functional.normalize((v.unsqueeze(-2) @ mt).squeeze(-2), dim=-1)
    return (x.unsqueeze(-2) @ mt).squeeze(-2).norm(dim=-1) * top


def lower_bound(ell, lb, beta):
    """The Lipschitz lower bound relaxes slowly."""
    lb_t = promote(lb)
    ell = torch.maximum(ell.to(lb_t.dtype), lb_t + (ell.to(lb_t.dtype) - lb_t) * (1 - beta.to(lb_t.dtype)))
    store(lb, ell)
    return ell


def probe(g, leaf, cells, sharded=False):
    """Probe pair: V standard normal from counter-hash, H = g + (dampening + eps * |g|) * V."""
    v = hash_normal(g, leaf.step, leaf.offset, leaf.size) if sharded else hash_normal(g, leaf.step)
    return v, g + (scalar(cells, "dampening", g.dtype) + torch.finfo(torch.float32).eps * g.abs()) * v


def _kron_flatten(tensor, i, batch):
    """Move leaf axis `i` to the trailing dimension and flatten all remaining non-batch axes."""
    moved = tensor.movedim(i + batch, -1)
    return moved.reshape(moved.shape[0], -1, moved.shape[-1]) if batch else moved.reshape(-1, moved.shape[-1])


def kron_update(g, leaf, state, cells, ndim):
    """One whitening step of every Kronecker factor from the probe pair (V, H)."""
    dtype = g.dtype
    tiny = torch.finfo(dtype).tiny
    batch = 1 if leaf.batched else 0
    V, H = probe(g, leaf, cells)
    qs = _balance_factors([promote(state[f"q{i}"]) for i in range(ndim)], batch=batch)
    A, B = H, V
    for i, q in enumerate(qs):
        if q.ndim == 1 + batch:
            view_shape = ([q.shape[0]] if batch else []) + [1] * ndim
            view_shape[i + batch] = -1
            A, B = A * q.view(view_shape), B / q.view(view_shape)
        else:
            A = along(A, i, q, batch=batch)
            moved = B.movedim(i + batch, -1)
            rhs = moved.reshape(moved.shape[0], -1, q.shape[-1]) if batch else moved.reshape(-1, q.shape[-1])
            B = torch.linalg.solve_triangular(q, rhs, upper=True, left=False).view(moved.shape).movedim(-1, i + batch)
    for i, q in enumerate(qs):
        Ai, Bi = _kron_flatten(A, i, batch), _kron_flatten(B, i, batch)
        lb = state[f"lb{i}"]
        if q.ndim == 1 + batch:
            sum_dim = 1 if batch else 0
            term1, term2 = Ai.square().sum(sum_dim), Bi.square().sum(sum_dim)
            ell = lower_bound((term1 + term2).amax(-1), lb, cells["lower_bound_beta"])
            ell_s = batch_view(ell.to(dtype).clamp_min(tiny), q)
            q = q - q * (term1 - term2) / ell_s * scalar(cells, "precond_lr", dtype)
        else:
            term1, term2 = _gram_right(Ai), _gram_right(Bi)
            ell = lower_bound(max_eigenvalue(term1 + term2, cells["power_iterations"]), lb, cells["lower_bound_beta"])
            ell_s = batch_view(ell.to(dtype).clamp_min(tiny), q)
            q = q - (term1 - term2).triu() @ q / ell_s * scalar(cells, "precond_lr", dtype)
        store(state[f"q{i}"], q)
        if f"c{i}" in state:
            store(state[f"c{i}"], q.square() if q.ndim == 1 + batch else _gram_right(q))


def kron_precondition(u, state, ndim, use_cache, sqrt=False):
    batch = u.ndim - ndim
    for i in range(ndim):
        q = promote(state[f"c{i}"] if (use_cache and not sqrt) else state[f"q{i}"])
        if q.ndim == 1 + batch:
            view_shape = ([q.shape[0]] if batch else []) + [1] * ndim
            view_shape[i + batch] = -1
            factor = q if (sqrt or use_cache) else q.square()
            u = u * factor.view(view_shape)
        elif sqrt:
            u = along(u, i, q, transpose=False, batch=batch)
        else:
            u = along(u, i, q if use_cache else _gram_right(q), transpose=True, batch=batch)
    return u


def kron_keys(group, param=None):
    if param is None:
        return ()
    ndim = max(param.ndim, 1)
    return (
        tuple(f"q{i}" for i in range(ndim))
        + tuple(f"lb{i}" for i in range(ndim))
        + (tuple(f"c{i}" for i in range(ndim)) if group.get("cached") else ())
    )


def kronecker(update, delayed=False, sqrt=False):
    """Precondition by the Kronecker product of factors' squares (or factors once when `sqrt=True`)."""

    @transform(
        kron_keys,
        hyper=h_kron,
        constants=_kron_constants,
        init=kron_init,
        cost=_kron_cost,
        whole=True,
    )
    def transformed(u, leaf, state, cells):
        ndim = u.ndim - (1 if leaf.batched else 0)
        source = u if cells["momentum_into_precond_update"] else promote(leaf.grad)
        if cells["tick"] and not delayed:
            update(source, leaf, state, cells, ndim)
        out = kron_precondition(u, state, ndim, cells["use_cache"], sqrt=sqrt)
        if cells["tick"] and delayed:
            update(source, leaf, state, cells, ndim)
        return out

    return transformed


def diag_keys(group):
    return ("q0", "lb0") + (("c0",) if group.get("cached") else ())


def diag_init(param, grad, group, dtype):
    g = grad.to(dtype)
    made = {
        "q0": torch.full_like(g, kron_scale(g), dtype=dtype),
        "lb0": torch.zeros((), dtype=torch.float64, device=g.device),
    }
    if group["cached"]:
        made["c0"] = made["q0"].square()
    return made


def diagonal(update, delayed=False, sqrt=False):
    """One-dimensional case of `kronecker` on a shard."""

    def whiten(u, leaf, state, cells):
        g = u if cells["momentum_into_precond_update"] else promote(leaf.grad)
        q = update(promote(state["q0"]), *probe(g, leaf, cells, sharded=True), leaf, state, cells)
        store(state["q0"], q)
        if "c0" in state:
            store(state["c0"], q.square())

    @transform(diag_keys, hyper=h_kron, constants=_kron_constants, init=diag_init)
    def transformed(u, leaf, state, cells):
        if cells["tick"] and not delayed:
            whiten(u, leaf, state, cells)
        if sqrt:
            factor = promote(state["q0"])
        else:
            factor = promote(state["c0"]) if cells["use_cache"] else promote(state["q0"]).square()
        out = u * factor
        if cells["tick"] and delayed:
            whiten(u, leaf, state, cells)
        return out

    return transformed


def kron_update_diag(q, V, H, leaf, state, cells):
    tiny = torch.finfo(q.dtype).tiny
    term1, term2 = (q * H).square(), (V / q).square()
    ell = lower_bound(leaf_max(term1 + term2, leaf), state["lb0"], cells["lower_bound_beta"])
    return q - q * (term1 - term2) / ell.to(q.dtype).clamp_min(tiny) * scalar(cells, "precond_lr", q.dtype)


class PSGDBase(Matrix):
    """The annealed preconditioner-update schedule of the PSGD family: the group ticks when the
    cumulative update probability crosses an integer, and reads its cache while the probability is low."""

    def prepare(self, group):
        super().prepare(group)
        group.setdefault("cumulative_prob", 0.0)
        group.setdefault("tick", False)
        group.setdefault("use_cache", False)

    def advance(self, group):
        prob = max(group["min_prob"], group["max_prob"] * group["decay"] ** max(group["step"] - group["flat_start"], 0))
        before = group.get("cumulative_prob", 0.0)
        group["cumulative_prob"] = before + prob
        group["tick"] = int(group["cumulative_prob"]) > int(before)
        group["use_cache"] = bool(group["cached"] and prob < 0.5)


class PSGDKron(PSGDBase):
    """PSGDKron (arXiv:1512.04202, kron_torch lineage): an EMA of the gradient preconditioned by a
    Kronecker-factored whitening preconditioner, factors triangular up to `max_size_triangular` and
    diagonal beyond, updated with the annealed probability schedule, clipped by `trust_region_clip`."""

    def __init__(
        self,
        params,
        lr=0.001,
        betas=(0.9, 0.999),
        weight_decay=0.0,
        max_size_triangular=2048,
        min_ndim_triangular=2,
        memory_save_mode=None,
        momentum_into_precond_update=True,
        delayed=False,
        cached=False,
        exp_avg_input=True,
        lower_bound_beta=0.9,
        dampening=1e-9,
        precond_update_power_iterations=2,
        precond_lr=0.1,
        max_prob=1.0,
        min_prob=0.03,
        decay=0.999,
        flat_start=1000,
        update_clipping="trust_region_clip",
        **options,
    ):
        super().__init__(params, arguments(locals(), "update_clipping"), update_clipping=update_clipping, **options)

    def bodies(self, defaults):
        head = (exp_avg,) if defaults["exp_avg_input"] else ()
        delayed = defaults["delayed"]
        return {
            "matrix": head + (kronecker(kron_update, delayed),),
            "vector": head + (diagonal(kron_update_diag, delayed),),
        }


# ---- PSGD PRO and QSGD


def max_singular_value(a, iterations):
    """Power iteration for the largest singular value of `a` (max-scaled to avoid squaring overflow)."""
    scaled, x, top = _power_init(a)
    for _ in range(iterations):
        y = (scaled @ x.unsqueeze(-1)).squeeze(-1)
        x = torch.nn.functional.normalize((scaled.mT @ y.unsqueeze(-1)).squeeze(-1), dim=-1)
    return (scaled @ x.unsqueeze(-1)).squeeze(-1).norm(dim=-1) * top


def pro_update(g, leaf, state, cells, ndim):
    """PSGD PRO factor update: factors move toward unit energy of the preconditioned gradient, with
    a Procrustes step toward symmetry for matrix factors."""
    dtype = g.dtype
    tiny = torch.finfo(dtype).tiny
    batch = 1 if leaf.batched else 0
    qs = _balance_factors([promote(state[f"q{i}"]) for i in range(ndim)], batch=batch)
    pg = probe(g, leaf, cells)[1]
    for i, q in enumerate(qs):
        if q.ndim == 1 + batch:
            view_shape = ([q.shape[0]] if batch else []) + [1] * ndim
            view_shape[i + batch] = -1
            pg = pg * q.square().view(view_shape)
        else:
            pg = along(pg, i, _gram_right(q), transpose=True, batch=batch)
    total = g.numel() // g.shape[0] if batch else g.numel()
    for i, q in enumerate(qs):
        flat = _kron_flatten(pg, i, batch)
        lb = state[f"lb{i}"]
        if q.ndim == 1 + batch:
            cov = flat.square().sum(1 if batch else 0)
            target = total / q.shape[-1]
            ell = lower_bound(cov.amax(-1) + target, lb, cells["lower_bound_beta"])
            ell_s = batch_view(ell.to(dtype).clamp_min(tiny), q)
            q = q - q * (cov - target) / ell_s * scalar(cells, "precond_lr", dtype)
        else:
            cov = _gram_right(flat)
            target = total / q.shape[-1]
            ell = lower_bound(max_eigenvalue(cov, cells["power_iterations"]) + target, lb, cells["lower_bound_beta"])
            ell_s = batch_view(ell.to(dtype).clamp_min(tiny), q)
            q = q - (cov @ q - target * q) / ell_s * scalar(cells, "precond_lr", dtype)
            r = (q.mT - q).contiguous()
            r = r / (
                batch_view(max_singular_value(r, cells["power_iterations"]), r) + torch.finfo(dtype).smallest_normal
            )
            rq = r @ q
            rrq = r @ rq
            c1, c2 = rq.diagonal(dim1=-2, dim2=-1).sum(-1), rrq.diagonal(dim1=-2, dim2=-1).sum(-1)
            c2_safe = torch.where(c2 < 0, c2, -torch.ones_like(c2))
            a = batch_view(torch.where(c2 < 0, (-c1 / c2_safe).clamp(0, 0.5), torch.full_like(c1, 0.5)), q)
            q = q + a * rq + (0.5 * a * a) * rrq
        store(state[f"q{i}"], q)
        if f"c{i}" in state:
            store(state[f"c{i}"], q.square() if q.ndim == 1 + batch else _gram_right(q))


def pro_update_diag(q, V, H, leaf, state, cells):
    tiny = torch.finfo(q.dtype).tiny
    cov = (H * q.square()).square()
    ell = lower_bound(leaf_max(cov, leaf) + 1, state["lb0"], cells["lower_bound_beta"])
    return q - q * (cov - 1) / ell.to(q.dtype).clamp_min(tiny) * scalar(cells, "precond_lr", q.dtype)


class PSGDPRO(PSGDBase):
    """PSGDPRO: PSGD Kron with the Q0.5EQ1.5 (PRO) factor update."""

    sqrt = False

    def __init__(
        self,
        params,
        lr=0.001,
        betas=(0.9, 0.999),
        weight_decay=0.0,
        max_size_triangular=2048,
        min_ndim_triangular=2,
        memory_save_mode=None,
        momentum_into_precond_update=True,
        cached=False,
        exp_avg_input=True,
        lower_bound_beta=0.9,
        dampening=1e-9,
        precond_update_power_iterations=2,
        precond_lr=0.1,
        max_prob=1.0,
        min_prob=0.03,
        decay=0.999,
        flat_start=1000,
        update_clipping="trust_region_clip",
        **options,
    ):
        if self.sqrt:
            cached = False
        super().__init__(params, arguments(locals(), "update_clipping"), update_clipping=update_clipping, **options)

    def bodies(self, defaults):
        head = (exp_avg,) if defaults["exp_avg_input"] else ()
        return {
            "matrix": head + (kronecker(pro_update, sqrt=self.sqrt),),
            "vector": head + (diagonal(pro_update_diag, sqrt=self.sqrt),),
        }


class QSGD(PSGDPRO):
    """QSGD: PSGDPRO applying each symmetric Kronecker factor Q once (Q * u ≈ P^(1/2) * u) instead of P = Q^T Q."""

    sqrt = True


# ---- PSGD LRA (one low-rank plus diagonal preconditioner per leaf)


def lra_init(param, grad, group, dtype):
    g = grad.to(dtype).flatten()
    rank = group["rank"]
    if g.is_meta:
        return {
            "U": torch.empty(g.numel(), rank, dtype=dtype, device=g.device),
            "V": torch.empty(g.numel(), rank, dtype=dtype, device=g.device),
            "d": torch.empty_like(g),
        }
    scale = (group["param_count"] * (rank + 10)) ** -0.5
    return {
        "U": hash_normal(torch.empty(g.numel(), rank, dtype=dtype, device=g.device), torch.tensor(1, device=g.device))
        * scale,
        "V": hash_normal(torch.empty(g.numel(), rank, dtype=dtype, device=g.device), torch.tensor(2, device=g.device))
        * scale,
        "d": torch.full_like(g, kron_scale(g)),
    }


def lra_precondition(U, V, d, g):
    dg = d * g
    new = dg + U @ (V.T @ dg)
    return d * (new + V @ (U.T @ new))


def lra_update(g, leaf, state, cells, precond_u):
    """One low-rank plus diagonal PSGD update step; `d` moves by the step it stores."""
    dtype = g.dtype
    eps_val = scalar(cells, "eps", dtype)
    U, V, d = promote(state["U"]), promote(state["V"]), promote(state["d"])
    u_sq, v_sq = U.square().sum(), V.square().sum()
    valid_uv = (u_sq > 0) & (v_sq > 0) & torch.isfinite(u_sq) & torch.isfinite(v_sq)
    safe_v_sq = torch.where(valid_uv, v_sq, torch.ones_like(v_sq))
    raw_balance = (torch.where(valid_uv, u_sq, torch.ones_like(u_sq)) / safe_v_sq) ** 0.25
    balance = torch.where(
        valid_uv & torch.isfinite(raw_balance) & (raw_balance > 1e-6), raw_balance, torch.ones_like(raw_balance)
    )
    U, V = U / balance, V * balance
    v, h = probe(g, leaf, cells)
    dh = d * h
    qh = dh + U @ (V.T @ dh)
    ph = qh + V @ (U.T @ qh)
    rank = U.shape[1]
    ipvtu = torch.eye(rank, dtype=dtype, device=g.device) + V.T @ U
    lu, pivots = torch.linalg.lu_factor(ipvtu)
    d_safe = torch.where(d.abs() >= eps_val, d, torch.where(d >= 0, eps_val, -eps_val))
    invqtv = v / d_safe
    invqtv = invqtv - V @ torch.linalg.lu_solve(lu, pivots, (U.T @ invqtv).view(-1, 1), adjoint=True).flatten()
    invpv = U @ torch.linalg.lu_solve(lu, pivots, (V.T @ invqtv).view(-1, 1)).flatten()
    inverse = invqtv - invpv
    nabla = d.square() * ph * h - v * inverse
    a0, a1, b0, b1 = d * ph, v, inverse / d_safe, h
    # Compute divisor via fp64 hypot so extreme finite gradients (e.g. 1e20 or 1e150) never overflow.
    da = torch.hypot(a0.double(), a1.double())
    db = torch.hypot(b0.double(), b1.double())
    step = scalar(cells, "precond_lr", dtype) / (da * db).amax().clamp_min(eps_val.double()).to(dtype)
    store(state["d"], d - step * nabla)
    a, b = qh, invqtv
    factor = V if precond_u else U
    atv, btv = factor.T @ a, factor.T @ b
    atvvt, btvvt = factor @ atv, factor @ btv
    precond_step = scalar(cells, "precond_lr", dtype) / (
        _scaled_norm(a) * _scaled_norm(atvvt) + _scaled_norm(b) * _scaled_norm(btvvt)
    ).clamp_min(eps_val)
    if precond_u:
        a, b = a[:, None] * (atv @ ipvtu)[None, :], b[:, None] * (btv @ ipvtu)[None, :]
        store(state["U"], U + precond_step * (b - a))
    else:
        a, b = (a + V @ atv)[:, None] * atv[None, :], (b + V @ btv)[:, None] * btv[None, :]
        store(state["V"], V + precond_step * (b - a))
    store(state["V" if precond_u else "U"], V if precond_u else U)


def _lra_cost(param, group):
    r = group["rank"] if group.get("rank") is not None else max(1, round(math.log2(max(param.numel(), 1))))
    return param.numel() * max(r, 1)


def psgd_lra(delayed):
    @transform(
        "U",
        "V",
        "d",
        hyper=lambda group: {**h_kron(group), "eps": checked("eps", group["eps"], 0.0, low_open=True)},
        constants=lambda group: {**_kron_constants(group), "precond_u": bool(group.get("precond_u", False))},
        init=lra_init,
        cost=_lra_cost,
        whole=True,
        batchable=False,
    )
    def transformed(u, leaf, state, cells):
        g = u.flatten()
        source = g if cells["momentum_into_precond_update"] else promote(leaf.grad).flatten()
        if cells["tick"] and not delayed:
            lra_update(source, leaf, state, cells, cells["precond_u"])
        out = lra_precondition(promote(state["U"]), promote(state["V"]), promote(state["d"]), g)
        if cells["tick"] and delayed:
            lra_update(source, leaf, state, cells, cells["precond_u"])
        return out.view_as(u)

    return transformed


class PSGDLRA(PSGDBase):
    """PSGDLRA: one low-rank plus diagonal preconditioner per leaf, rank log2 of the group's parameter
    count unless given (fixed at the group's first step), factors U and V updated in turn."""

    def __init__(
        self,
        params,
        lr=0.001,
        beta=0.9,
        weight_decay=0.0,
        eps=1e-8,
        rank=None,
        momentum_into_precond_update=True,
        delayed=False,
        exp_avg_input=True,
        dampening=1e-9,
        precond_lr=0.1,
        max_prob=1.0,
        min_prob=0.03,
        decay=0.999,
        flat_start=1000,
        update_clipping="trust_region_clip",
        **options,
    ):
        defaults = arguments(locals(), "update_clipping")
        defaults.update(cached=False, lower_bound_beta=0.9, precond_update_power_iterations=2)
        super().__init__(params, defaults, update_clipping=update_clipping, **options)

    def bodies(self, defaults):
        chain = ((exp_avg,) if defaults["exp_avg_input"] else ()) + (psgd_lra(defaults["delayed"]),)
        return {"matrix": chain, "vector": chain}

    def group_of(self, param):
        return next(i for i, group in enumerate(self.param_groups) if any(p is param for p in group["params"]))

    @staticmethod
    def rank_of(group):
        return (
            group["rank"]
            if group.get("rank") is not None
            else max(1, round(math.log2(sum(p.numel() for p in group["params"]))))
        )

    def route(self, param, group):
        return "matrix"

    def prepare(self, group):
        super().prepare(group)
        group.setdefault("precond_step", -1)
        group.setdefault("precond_u", False)
        if group.get("param_count") is None:
            group["param_count"] = sum(p.numel() for p in group["params"])
        if group.get("rank") is None:
            group["rank"] = self.rank_of(group)

    def advance(self, group):
        super().advance(group)
        if group["tick"]:
            group["precond_step"] = group.get("precond_step", -1) + 1
        group["precond_u"] = bool(group.get("precond_step", 0) % 2)
        self.prepare(group)


# ---- LATHER: Kron whitening factors with an interchangeable inner optimizer in their eigenbases


def lather_init(param, grad, group, dtype, inner=adam):
    ig = _inner_group(group)
    made = kron_init(param, grad, group, dtype)
    ndim = max(param.ndim, 1)
    for i in range(ndim):
        q = made.get(f"q{i}")
        made[f"b{i}"] = basis(q.T @ q) if q is not None and q.ndim == 2 else None
    g = grad.to(dtype)
    made.update({key: torch.zeros_like(g) for key in keys_of(inner, ig, g)})
    made.update(inner.init(g, g, ig, dtype) if inner.init else {})
    return made


def lather_project(x, state, ndim, back, batch=0):
    """Into each factor's eigenbasis (x B along the dimension) or back out of it (x B^T)."""
    for i in range(ndim):
        b = state.get(f"b{i}")
        if b is not None:
            x = along(x, i, promote(b), transpose=not back, batch=batch)
    return x


def lather_rotate(state, ndim, floor, transport=(), batch=0):
    """One lifted QR power iteration on Q^T Q per factor (reusing `refine`), transporting inner
    state declared in `transport` (`"linear"` linearly and `"rms"` via squared overlaps)."""
    items = tuple(transport.items()) if isinstance(transport, dict) else tuple(transport)
    for i in range(ndim):
        old = state.get(f"b{i}")
        if old is None:
            continue
        q, old = promote(state[f"q{i}"]), promote(old)
        new = refine(_gram_right(q), old, floor.to(old.dtype))
        turn = old.mT @ new
        for key, kind in items:
            if key not in state:
                continue
            if kind == "linear":
                m = promote(state[key])
                store(state[key], along(m, i, turn, transpose=True, batch=batch))
            elif kind == "rms":
                r = promote(state[key])
                leaf_dims = tuple(range(batch, r.ndim))
                s = r.abs().amax(dim=leaf_dims, keepdim=True)
                v = (r / safe_scale(s)).square()
                v = along(v, i, turn.square(), transpose=True, batch=batch).clamp_min(0)
                store(state[key], v.sqrt() * s)
        store(state[f"b{i}"], new)


def lather(inner=adam):
    def _keys(group, param=None):
        ndim = max(param.ndim, 1) if param is not None else 0
        ig = _inner_group(group)
        return kron_keys(group, param) + tuple(f"b{i}" for i in range(ndim)) + tuple(keys_of(inner, ig, param))

    def _wide(group, param=None):
        ndim = max(param.ndim, 1) if param is not None else 0
        ig = _inner_group(group)
        return tuple(f"b{i}" for i in range(ndim)) + tuple(wide_of(inner, ig, param))

    def _hyper(group):
        return {**h_kron(group), **inner.hyper(_inner_group(group)), "eps": eps(group)}

    def _constants(group):
        ig = _inner_group(group)
        tr = tuple(sorted(transport_of(inner, ig).items()))
        return {**_kron_constants(group), **constants_of(inner, ig), "_lather_transport": tr}

    def _workspace(full_shape, state, group):
        ndim = len(full_shape) or 1
        return _factor_workspace(full_shape, state, group, keys=tuple(f"b{i}" for i in range(ndim)))

    def _init(param, grad, group, dtype):
        return lather_init(param, grad, group, dtype, inner=inner)

    @transform(
        _keys,
        hyper=_hyper,
        constants=_constants,
        init=_init,
        wide=_wide,
        workspace=_workspace,
        cost=_kron_cost,
        whole=True,
        seeds=True,
        step_dependent=lambda g: is_step_dependent(inner, _inner_group(g)),
    )
    def transformed(u, leaf, state, cells):
        batch = 1 if leaf.batched else 0
        ndim = u.ndim - batch
        transport = cells["_lather_transport"]
        ndim_keys = (
            {f"q{i}" for i in range(ndim)}
            | {f"lb{i}" for i in range(ndim)}
            | {f"c{i}" for i in range(ndim)}
            | {f"b{i}" for i in range(ndim)}
        )
        inner_state = {k: v for k, v in state.items() if k not in ndim_keys}
        projected = lather_project(u, state, ndim, back=False, batch=batch)
        update = inner(
            projected,
            leaf._replace(grad=projected, clock=leaf.clock - 1, stats=_EMPTY_STATS),
            inner_state,
            cells,
        )
        update = lather_project(update, state, ndim, back=True, batch=batch)
        if cells["tick"]:
            if cells["momentum_into_precond_update"]:
                linear_key = next((k for k, kind in transport if kind == "linear" and k in state), None)
                source = (
                    lather_project(promote(state[linear_key]), state, ndim, back=True, batch=batch)
                    if linear_key is not None
                    else u
                )
            else:
                source = promote(leaf.grad)
            kron_update(source, leaf, state, cells, ndim)
            lather_rotate(state, ndim, scalar(cells, "eps", u.dtype), transport=transport, batch=batch)
        return update

    return transformed


def seeded(inner=adam):
    """Wrap an elementwise transform so its first step only seeds (matching LATHER's 1-D leaves)."""

    @transform(
        lambda group, param=None: keys_of(inner, group, param),
        hyper=lambda group: inner.hyper(group),
        constants=lambda group: constants_of(inner, group),
        init=inner.init,
        wide=lambda group, param=None: tuple(wide_of(inner, group, param)),
        transport=lambda group: transport_of(inner, group),
        seeds=True,
        step_dependent=lambda g: is_step_dependent(inner, g),
        reads=lambda group: reads_of(inner, group),
    )
    def wrapped(u, leaf, state, cells):
        return inner(u, leaf._replace(clock=leaf.clock - 1), state, cells)

    return wrapped


seeded_adam = seeded(adam)


class LATHER(PSGDBase):
    """LATHER: PSGD Kron whitening factors whose eigenbases carry an interchangeable inner optimizer
    (Adam by default), as SOAP carries one in Shampoo's; the first gradient seeds the factors."""

    inner = staticmethod(adam)

    def bodies(self, defaults):
        inner = getattr(self, "_inner", self.inner)
        return {"matrix": (lather(inner),), "vector": (seeded(inner),)}

    def __init__(
        self,
        params,
        lr=0.001,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        max_size_triangular=2048,
        min_ndim_triangular=2,
        memory_save_mode=None,
        momentum_into_precond_update=True,
        lower_bound_beta=0.9,
        dampening=1e-9,
        precond_update_power_iterations=2,
        precond_lr=0.1,
        max_prob=1.0,
        min_prob=0.03,
        decay=0.999,
        flat_start=1000,
        update_clipping="trust_region_clip",
        inner=None,
        **options,
    ):
        defaults = arguments(locals(), "update_clipping", "inner")
        defaults["cached"] = False
        self._inner = self.inner if inner is None else inner
        super().__init__(params, defaults, update_clipping=update_clipping, **options)


# ---- SUDS: an inner optimizer in the Householder eigenbasis of a rank-one Fisher estimate


def _unit(v, eps=1e-12):
    norm = _scaled_norm(v, dim=-1, keepdim=True)
    return v / torch.where(norm > eps, norm, torch.full_like(norm, eps))


def suds_init(param, grad, group, dtype, inner=adam):
    ig = _inner_group(group)
    g = grad.to(dtype).flatten()
    made = {"fisher": _unit(g, 1e-8)}
    made.update({key: torch.zeros_like(g) for key in keys_of(inner, ig, g)})
    made.update(inner.init(g, g, ig, dtype) if inner.init else {})
    return made


def householder(v, eps=1e-12):
    """Unit vector w with (I - 2 w w^T) e1 = v."""
    v = _unit(v, eps)
    e1 = torch.zeros_like(v)
    e1[..., 0] = 1.0
    return _unit(e1 - v, eps)


def suds(inner=adam):
    def _keys(group, param=None):
        return ("fisher",) + tuple(keys_of(inner, _inner_group(group), param))

    def _wide(group, param=None):
        return tuple(wide_of(inner, _inner_group(group), param))

    def _hyper(group):
        return {**inner.hyper(_inner_group(group)), "precond_lr": checked("precond_lr", group["precond_lr"])}

    def _constants(group):
        return constants_of(inner, _inner_group(group))

    def _init(param, grad, group, dtype):
        return suds_init(param, grad, group, dtype, inner=inner)

    @transform(
        _keys,
        hyper=_hyper,
        constants=_constants,
        init=_init,
        wide=_wide,
        whole=True,
        seeds=True,
        step_dependent=lambda g: is_step_dependent(inner, _inner_group(g)),
    )
    def transformed(u, leaf, state, cells):
        g = u.flatten(1) if leaf.batched else u.flatten()
        v = promote(state["fisher"])
        w = householder(v)
        rotated = g - 2.0 * (g * w).sum(-1, keepdim=True) * w
        inner_state = {key: state[key] for key in state if key != "fisher"}
        update = inner(
            rotated,
            leaf._replace(grad=rotated, clock=leaf.clock - 1, stats=_EMPTY_STATS),
            inner_state,
            cells,
        )
        update = update - 2.0 * (update * w).sum(-1, keepdim=True) * w
        # Factor out scale^2 before Oja's rule so extreme finite gradients do not overflow g @ v * g.
        scale = g.abs().amax(dim=-1, keepdim=True)
        huge = scale > torch.finfo(g.dtype).max ** 0.5 / max(1.0, g.shape[-1] ** 0.5)
        s_safe = torch.where(huge & torch.isfinite(scale), scale, torch.ones_like(scale))
        gs = g / s_safe
        gsv = (gs * v).sum(-1, keepdim=True)
        oja = gsv * gs - (gsv * gsv) * v
        precond_lr = scalar(cells, "precond_lr", g.dtype)
        v_next = torch.where(
            huge & torch.isfinite(scale),
            v / (s_safe * s_safe) + precond_lr * oja,
            v + precond_lr * oja,
        )
        store(state["fisher"], _unit(v_next, 1e-12))
        return update.view_as(u)

    return transformed


class SUDSAdamW(Matrix):
    """SUDSAdamW: Adam (or an interchangeable `inner` transform) in the Householder eigenbasis of a
    rank-one Fisher direction tracked by Oja's rule; the first gradient seeds the direction."""

    inner = staticmethod(adam)

    def bodies(self, defaults):
        inner = getattr(self, "_inner", self.inner)
        chain = (suds(inner),)
        return {"matrix": chain, "vector": chain}

    def __init__(
        self,
        params,
        lr=0.0025,
        betas=(0.9, 0.99),
        eps=1e-8,
        weight_decay=0.0,
        precond_lr=1e-2,
        inner=None,
        **options,
    ):
        self._inner = self.inner if inner is None else inner
        super().__init__(params, arguments(locals(), "inner"), **options)

    def route(self, param, group):
        return "matrix"


# ---- Polar directions after a momentum: AdaMuon, NorMuon, PolarGrad and Aurora


@transform("rms", hyper=h_beta2, transport={"rms": "rms"}, step_dependent=_is_palm, whole=True)
def adamuon(u, leaf, state, cells):
    """AdaMuon (arXiv:2507.11005) after the momentum: the Newton-Schulz factor of the momentum's sign,
    divided by a raw EMA of its own square at beta2, rescaled to RMS 0.2."""
    dtype = u.dtype
    flat_dim = 2 if leaf.batched else 1
    o = newton_schulz(u.flatten(flat_dim).sign(), dtype=_ns_dtype(leaf, u))
    eps_val = scalar(cells, "eps", dtype)
    rms = rms_update(promote(state["rms"]).flatten(flat_dim), o, scalar(cells, "omb2", dtype))
    store(state["rms"], rms.view_as(u))
    out = o / rms.clamp_min(eps_val)
    leaf_numel = o.shape[-2] * o.shape[-1]
    return (out * (0.2 * leaf_numel**0.5 / _scaled_norm(out, dim=(-2, -1), keepdim=True).clamp_min(eps_val))).view_as(u)


def _row_init(param, grad, group, dtype):
    return {"row_ms": grad.new_zeros((grad.to(dtype).flatten(1).shape[0], 1), dtype=dtype)}


@transform("row_ms", hyper=h_beta2, init=_row_init, step_dependent=_is_palm, whole=True)
def normuon(u, leaf, state, cells):
    """NorMuon after the momentum: the Newton-Schulz factor divided by a raw EMA of its own row mean
    square, then rescaled to the factor's norm and by sqrt(max(1, rows / cols))."""
    dtype = u.dtype
    flat_dim = 2 if leaf.batched else 1
    o = newton_schulz(u.flatten(flat_dim), dtype=_ns_dtype(leaf, u))
    eps_val = scalar(cells, "eps", dtype)
    ms = promote(state["row_ms"]).lerp(o.square().mean(-1, keepdim=True), scalar(cells, "omb2", dtype))
    store(state["row_ms"], ms)
    out = o / ms.sqrt().clamp_min(eps_val)
    o_norm = _scaled_norm(o, dim=(-2, -1), keepdim=True)
    out_norm = _scaled_norm(out, dim=(-2, -1), keepdim=True).clamp_min(eps_val)
    return (out * (o_norm / out_norm) * max(1.0, o.shape[-2] / o.shape[-1]) ** 0.5).view_as(u)


@transform(whole=True)
def polargrad(u, leaf, state, cells):
    """PolarGrad (arXiv:2505.21799) after the momentum: the Newton-Schulz factor scaled by <m, U>."""
    flat = u.flatten(2 if leaf.batched else 1)
    factor = newton_schulz(flat, dtype=_ns_dtype(leaf, u))
    return (factor * (factor * flat).sum(dim=(-2, -1), keepdim=True)).view_as(u)


def _h_aurora(group):
    count("pp_iterations", group["pp_iterations"])
    return {
        "eps": eps(group),
        "pp_beta": checked("pp_beta", group["pp_beta"], 0.0, 1.0, low_open=True),
    }


@transform(
    hyper=_h_aurora,
    constants=lambda group: {"pp_iterations": count("pp_iterations", group["pp_iterations"])},
    whole=True,
)
def aurora(u, leaf, state, cells):
    """Aurora (arXiv:2606.27715) after the momentum: square/wide leaves take Newton-Schulz directly;
    tall leaves run `pp_iterations` rounds of row balancing before Newton-Schulz."""
    flat = u.flatten(2 if leaf.batched else 1)
    rows, cols = flat.shape[-2], flat.shape[-1]
    ns_dtype = _ns_dtype(leaf, u)
    if rows <= cols:
        out = newton_schulz(flat, dtype=ns_dtype)
    else:
        eps_val, b_val, rounds = (
            scalar(cells, "eps", flat.dtype),
            scalar(cells, "pp_beta", flat.dtype),
            cells["pp_iterations"],
        )
        row_norm = _scaled_norm(flat, dim=-1, keepdim=True)
        scale = 1.0 / row_norm.clamp_min(eps_val)
        target = cols / rows
        for k in range(rounds):
            out = newton_schulz(scale * flat, dtype=ns_dtype)
            if k < rounds - 1:
                row_sq = out.square().sum(-1, keepdim=True).clamp_min(eps_val * eps_val)
                scale = scale * (target / row_sq).pow(b_val)
    return (out * max(1.0, rows / cols) ** 0.5).view_as(u)


# ---- Parameters kept on a manifold: Oblique and SpEL


@transform(hyper=lambda group: {"eps": eps(group)}, applies=True)
def oblique(u, leaf, state, cells):
    """ObliqueAdam: make the update tangent to each column's sphere (flattened to `(rows, rest)`),
    apply the decoupled step, and project each column back onto the unit sphere. Exact under `Shard(0)`
    and extreme finite scales via `leaf_max_dim0`, `leaf_sum_dim0`, and `leaf_col_norm`."""
    p, dtype = promote(leaf.param), u.dtype
    w, v, eps_val = p.flatten(1), u.flatten(1), scalar(cells, "eps", dtype)
    sw_safe = safe_scale(leaf_max_dim0(w.abs(), leaf).clamp_min(0.0))
    sv_safe = safe_scale(leaf_max_dim0(v.abs(), leaf).clamp_min(0.0))
    ws, vs = w / sw_safe, v / sv_safe
    eps_scaled = eps_val / sw_safe / sw_safe
    coeff = leaf_sum_dim0(ws * vs, leaf) / torch.maximum(leaf_sum_dim0(ws * ws, leaf), eps_scaled)
    tangent = (vs - ws * coeff) * sv_safe
    lr = scalar(cells, "lr", dtype)
    moved = w * decay_scale(cells, dtype) - lr * tangent
    col_norm = leaf_col_norm(moved, leaf).clamp_min(eps_val)
    store(leaf.param, (moved / col_norm).view_as(leaf.param))
    return None


@transform(whole=True, applies=True, parameter=True)
def spel(u, leaf, state, cells):
    """SpEL (arXiv:2601.21487): the EMA's unscaled Newton-Schulz factor, the decoupled step, and the
    parameter projected back onto the Stiefel manifold by the same iteration."""
    p, dtype = promote(leaf.param), u.dtype
    flat_dim = 2 if leaf.batched else 1
    ns_dtype = _ns_dtype(leaf, u)
    lr = scalar(cells, "lr", dtype)
    moved = p * decay_scale(cells, dtype) - lr * newton_schulz(u.flatten(flat_dim), dtype=ns_dtype).view_as(p)
    store(leaf.param, newton_schulz(moved.flatten(flat_dim), dtype=ns_dtype).view_as(p))
    return None


# ---- Shampoo (arXiv:1802.09568): cumulative Grams, inverse fourth roots


def h_shampoo(group):
    count("precondition_frequency", group["precondition_frequency"])
    count("max_precond_dim", group["max_precond_dim"])
    return {}


def shampoo_init(param, grad, group, dtype):
    g = grad.to(dtype).flatten(1)
    made = {}
    for side, size in zip(
        ("left", "right"), factor_sizes(tuple(param.shape), count("max_precond_dim", group["max_precond_dim"]))
    ):
        if size:
            made[side] = torch.zeros(size, size, dtype=dtype, device=g.device)
            made[side + "vec"] = torch.zeros(size, size, dtype=dtype, device=g.device)
            made[side + "val"] = torch.zeros(size, dtype=dtype, device=g.device)
        else:
            made[side] = made[side + "vec"] = made[side + "val"] = None
    return made


def inverse_root(gg, eps_val):
    """(gg + eps I) ** -1/4 as its eigenvectors and powered eigenvalues, applied separately."""
    s_safe = safe_scale(gg.abs().amax(dim=(-2, -1), keepdim=True))
    values, vectors = torch.linalg.eigh(gg / s_safe)
    scaled_values = values.clamp_min(0) * s_safe.squeeze(-1) + eps_val
    return vectors.contiguous(), scaled_values.pow(-0.25)


def spectral(x, vectors, values, side):
    """Apply an operator held as eigenvectors and eigenvalues, along the rows or the columns."""
    return (
        vectors @ (values.unsqueeze(-1) * (vectors.mT @ x))
        if side == "left"
        else ((x @ vectors) * values.unsqueeze(-2)) @ vectors.mT
    )


def _shampoo_constants(group):
    frequency = count("precondition_frequency", group["precondition_frequency"])
    return {"tick": group["step"] % frequency == 1 % frequency}


@transform(
    "left",
    "leftvec",
    "leftval",
    "right",
    "rightvec",
    "rightval",
    hyper=lambda group: {"eps": eps(group), **h_shampoo(group)},
    constants=_shampoo_constants,
    init=shampoo_init,
    wide=("left", "leftvec", "leftval", "right", "rightvec", "rightval"),
    workspace=lambda fs, st, g: _factor_workspace(
        fs, st, g, keys=("left", "right", "leftvec", "rightvec", "leftval", "rightval")
    ),
    cost=_soap_cost,
    whole=True,
)
def shampoo(u, leaf, state, cells):
    """Shampoo, Algorithm 1 of arXiv:1802.09568: cumulative Grams, inverse fourth roots kept as
    eigenvectors and powered eigenvalues and refreshed every `precondition_frequency` steps."""
    dtype = u.dtype
    flat_dim = 2 if leaf.batched else 1
    g = promote(leaf.grad).flatten(flat_dim)
    out = u.flatten(flat_dim)
    for side, gram_fn in (("left", _gram_left), ("right", _gram_right)):
        gram = state.get(side)
        if gram is None:
            continue
        store(gram, promote(gram) + gram_fn(g))
        if cells["tick"]:
            vectors, values = inverse_root(promote(gram), scalar(cells, "eps", dtype))
            store(state[side + "vec"], vectors)
            store(state[side + "val"], values)
        out = spectral(out, promote(state[side + "vec"]), promote(state[side + "val"]), side)
    return out.view_as(u)


class AdaMuon(Matrix):
    """AdaMuon (arXiv:2507.11005): heavy-ball momentum (Nesterov by default), orthogonalized through
    its sign and rescaled by its own second moment for matrices; AdamW for the rest."""

    def __init__(self, params, lr=0.02, betas=(0.95, 0.95), eps=1e-8, weight_decay=0.01, nesterov=True, **options):
        super().__init__(params, arguments(locals()), **options)

    def bodies(self, defaults):
        ema = nesterov_momentum if defaults["nesterov"] else momentum
        return {"matrix": (ema, adamuon), "vector": (adam,)}


class NorMuon(Matrix):
    """NorMuon: Muon's momentum, orthogonalized, normalized by a raw EMA of its row mean square and
    rescaled to the factor's norm; the rest take the momentum."""

    matrix, vector = (nesterov_convex, normuon), (nesterov_convex,)

    def __init__(self, params, lr=0.02, betas=(0.95, 0.95), eps=1e-10, weight_decay=0.0, **options):
        super().__init__(params, arguments(locals()), **options)


class PolarGrad(Matrix):
    """PolarGrad (arXiv:2505.21799): the EMA's polar direction scaled by its nuclear norm for
    matrices; the rest take the EMA."""

    matrix, vector = (exp_avg, polargrad), (exp_avg,)

    def __init__(self, params, lr=0.02, betas=(0.95, 0.99), weight_decay=0.0, **options):
        super().__init__(params, arguments(locals()), **options)


class Aurora(Matrix):
    """Aurora (arXiv:2606.27715): Muon's momentum, polar for square/wide leaves and row-balanced
    `pp_iterations` times for tall ones, scaled by sqrt(max(1, rows / cols)); the rest take momentum."""

    matrix, vector = (nesterov_convex, aurora), (nesterov_convex,)

    def __init__(
        self,
        params,
        lr=0.05,
        betas=(0.95, 0.99),
        eps=1e-7,
        weight_decay=0.025,
        pp_iterations=2,
        pp_beta=0.5,
        **options,
    ):
        super().__init__(params, arguments(locals()), **options)


class Oblique(Matrix):
    """Oblique: AdamW's update made tangent to each column's sphere of the flattened leaf, then
    retracted back onto the sphere, for leaves of two or more dimensions; the rest take AdamW."""

    matrix, vector = (adam, oblique), (adam,)

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, **options):
        super().__init__(params, arguments(locals()), **options)


class SpEL(Matrix):
    """SpEL (arXiv:2601.21487): an EMA's unscaled Newton-Schulz factor, the decoupled step, and the
    parameter projected back onto the Stiefel manifold for matrices; the rest take AdamW."""

    matrix, vector = (exp_avg, spel), (adam,)

    def __init__(self, params, lr=3e-4, betas=(0.95, 0.999), eps=1e-8, weight_decay=0.1, **options):
        super().__init__(params, arguments(locals()), **options)


class Shampoo(Matrix):
    """Shampoo (arXiv:1802.09568): heavy-ball momentum preconditioned by the inverse fourth roots of
    cumulative Grams for leaves of two or more dimensions; the rest take AdamW."""

    matrix, vector = (momentum, shampoo), (adam,)

    def __init__(
        self,
        params,
        lr=3e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        precondition_frequency=10,
        max_precond_dim=2048,
        **options,
    ):
        super().__init__(params, arguments(locals()), **options)
