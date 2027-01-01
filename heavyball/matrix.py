"""Whole-leaf transforms and the optimizers made of them. A chain holding one of these runs on the
leaf's owner rank over the full leaf (heavyball.optimizer, heavyball.sharding); leaves of fewer than two
dimensions take the elementwise chain of the same optimizer."""

import itertools
import math
import weakref
from collections.abc import Callable, Mapping
from typing import Any, Literal

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor, Replicate

from .elementwise import (
    Elementwise,
    Modal,
    adam,
    ademamix,
    amp_clip,
    eps,
    exp_avg,
    h_adam_raw,
    h_beta1,
    h_beta2,
    hyperball,
    laprop,
    momentum,
    nadam,
    nesterov_convex,
    nesterov_ema,
    nesterov_momentum,
    online_ema,
    rms_update,
)
from .optimizer import (
    _EMPTY_STATS,
    Leaf,
    StateSlot,
    _dcp_or_eval_guard,
    arguments,
    batch_view,
    checked,
    constants_of,
    count,
    debias_cell,
    decay_cells,
    decay_scale,
    hash_normal,
    leaf_col_norm,
    leaf_max,
    leaf_max_dim0,
    leaf_norm,
    leaf_row_norm,
    leaf_sums_dim0,
    local,
    promote,
    raw,
    reads_of,
    reads_param_of,
    resolve_slots,
    safe_scale,
    scalar,
    store,
    transform,
    wide,
    write_modal,
)
from .sharding import is_shard, layout, reduce_shards

# Five-iteration polynomial coefficients for Newton-Schulz (Muon) and Polar Express (Dion2/3).
NEWTON_SCHULZ = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)
POLAR_EXPRESS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def _scaled_norm(x, dim=None, keepdim=False):
    if x.dtype is not torch.float64:
        sq = x.to(torch.float64).square()
        d = tuple(range(x.ndim)) if dim is None else dim
        return sq.sum(dim=d, keepdim=keepdim).sqrt().to(x.dtype)
    s = x.abs().amax(dim=dim, keepdim=True)
    normed = (x / safe_scale(s)).norm(dim=dim, keepdim=keepdim)
    return (s if keepdim else s.reshape(normed.shape)) * normed


def _gram_left(x):
    return x @ x.mT


def _gram_right(x):
    return x.mT @ x


def _ns_dtype(leaf, u):
    return torch.bfloat16 if leaf.param.dtype is torch.bfloat16 else u.dtype


def _inner_group(group):
    """Strip parameter-basis stat keys when passing a group into a rotated-frame inner transform."""
    return {k: v for k, v in group.items() if k != "second_moment"} if "second_moment" in group else group


def _soap_cost(param, group):
    r, c = factor_sizes(tuple(param.shape), int(group["max_precond_dim"]))
    freq = max(int(group["precondition_frequency"]), 1)
    rc = (r or 0) + (c or 0)
    cubed = ((r or 0) ** 3 + (c or 0) ** 3) // freq
    return max(param.numel(), param.numel() * rc + cubed)


def _odd_poly_ortho(g, coeffs, eps, *, scale_mult=1.0, add_eps=False, dtype=None):
    norm = _scaled_norm(g, dim=(-2, -1), keepdim=True)
    scale = (norm * scale_mult + eps) if add_eps else torch.where(norm > eps, norm, torch.full_like(norm, eps))
    x = g / scale
    if dtype is not None and dtype != g.dtype:
        x = x.to(dtype)
    tall = x.shape[-2] > x.shape[-1]
    if tall:
        x = x.mT
    mm = torch.baddbmm if x.ndim == 3 else torch.addmm
    for a, b, c in coeffs:
        s = _gram_left(x)
        y = mm(s, s, s, beta=b, alpha=c)
        x = mm(x, y, x, beta=a, alpha=1.0)
    return (x.mT if tall else x).to(g.dtype)


def newton_schulz(g, eps=1e-7, dtype=None):
    return _odd_poly_ortho(g, NEWTON_SCHULZ, eps, dtype=dtype)


def polar_express(g: Tensor, eps: float = 1e-6, dtype: torch.dtype | None = None) -> Tensor:
    """5-iteration Polar Express matrix sign approximation (arXiv:2505.16932)."""
    return _odd_poly_ortho(g, POLAR_EXPRESS, eps, scale_mult=1.02, add_eps=True, dtype=dtype)


_LR_SCALE_MODES = (None, "muon_aspect", "spectral_norm", "rms_norm", "inv_sqrt_in")


def _check_lr_scale(mode, allowed=_LR_SCALE_MODES):
    if mode not in allowed:
        raise ValueError(f"invalid adjust_lr={mode!r}; expected one of {allowed}")
    return mode


def _lr_scale(rows, cols, mode):
    _check_lr_scale(mode)
    if mode is None:
        return 1.0
    if mode == "muon_aspect":
        return max(1.0, rows / max(cols, 1)) ** 0.5
    if mode == "spectral_norm":
        return math.sqrt(rows / max(cols, 1))
    if mode == "rms_norm":
        return 0.2 * math.sqrt(max(rows, cols))
    return max(cols, 1) ** -0.5


def _group_init(fn):
    """Cache a multi-slot initializer across consecutive `StateSlot.init` calls in `_init`."""
    slot_cache: list[Any] = [None]

    def getter(key):
        def init(param, grad, group, dtype):
            entry = slot_cache[0]
            if (
                entry is not None
                and entry[0]() is param
                and entry[1]() is grad
                and entry[2] == id(group)
                and entry[3] is dtype
                and key in entry[4]
            ):
                val = entry[4].pop(key)
                if not entry[4]:
                    slot_cache[0] = None
                return val
            made = dict(fn(param, grad, group, dtype))
            val = made.pop(key, None)
            slot_cache[0] = (weakref.ref(param), weakref.ref(grad), id(group), dtype, made) if made else None
            return val

        return init

    return getter


def _gram_eigh(gg, *, eps_lift=1e-30, flip=True, return_values=False):
    """Eigendecompose scaled `gg` safely for tiny, huge, bf16, and meta Grams."""
    gg = promote(gg)
    if gg.is_meta:
        vecs = torch.empty_like(gg, dtype=gg.dtype)
        if return_values:
            return (
                vecs,
                torch.empty(gg.shape[:-1], dtype=gg.dtype, device=gg.device),
                torch.ones((*gg.shape[:-2], 1, 1), dtype=gg.dtype, device=gg.device),
            )
        return vecs
    if isinstance(eps_lift, Tensor):
        eps_t = eps_lift.to(gg.dtype)
        s_safe = safe_scale(torch.maximum(gg.abs().amax(dim=(-2, -1), keepdim=True), eps_t))
        work = gg / s_safe + (eps_t / s_safe) * torch.eye(gg.shape[-1], dtype=gg.dtype, device=gg.device)
    else:
        s_safe = safe_scale(gg.abs().amax(dim=(-2, -1), keepdim=True))
        work = gg / s_safe
        if eps_lift:
            work = work + eps_lift * torch.eye(gg.shape[-1], dtype=gg.dtype, device=gg.device)
    eig = torch.linalg.eigh(work)
    vecs = (eig.eigenvectors.flip(-1) if flip else eig.eigenvectors).contiguous()
    if return_values:
        return vecs, (eig.eigenvalues.flip(-1) if flip else eig.eigenvalues), s_safe
    return vecs


@transform(whole=True)
def orthogonalize(u, leaf, state, cells):
    """Orthogonalized matrix direction with `sqrt(max(1, rows / cols))` scaling."""
    flat = u.flatten(2 if leaf.batched else 1)
    return (
        newton_schulz(flat, dtype=_ns_dtype(leaf, u)) * _lr_scale(flat.shape[-2], flat.shape[-1], "muon_aspect")
    ).view_as(u)


def basis(gg):
    """Eigenvectors of scaled `gg + 1e-30 I`, descending, safe for tiny, huge, and meta Grams."""
    return _gram_eigh(gg, eps_lift=1e-30, flip=True)


def refine(gg, q, floor):
    """One QR power iteration: the columns sorted by Rayleigh quotient, re-orthogonalized by QR with the
    signs of R's diagonal, written back to their positions. A rank-deficient Gram leaves QR's
    completion to rounding noise, so the iteration runs on gg lifted by `floor`, or by the wide
    dtype's representation noise when that is larger, times the largest quotient: the new basis is
    then a function of the old one."""
    power = gg @ q
    quotient = (q * power).sum(-2)
    noise = min(64 * q.shape[-1] * torch.finfo(gg.dtype).eps, 0.125)
    max_q = quotient.abs().amax(dim=-1, keepdim=True)
    lift = floor.clamp(min=noise) * max_q.clamp_min(torch.finfo(gg.dtype).tiny)
    work = power + lift.unsqueeze(-2) * q
    # Zero out sub-noise null-space quotients and sort stably so degenerate columns never permute across GPUs.
    sort_key = torch.where(quotient.abs() > lift, quotient, torch.zeros_like(quotient))
    order = torch.argsort(sort_key, dim=-1, descending=True, stable=True)
    index = order.unsqueeze(-2).expand_as(work)
    basis_q, triangular = torch.linalg.qr(work.gather(-1, index))
    signs = triangular.diagonal(dim1=-2, dim2=-1).sign()
    orth = basis_q * torch.where(signs != 0, signs, torch.ones_like(signs)).unsqueeze(-2)
    refined = work.scatter(-1, index, orth)
    # Preserve q directly on exact zero Grams where lift * tiny would underflow to subnormals before QR.
    return torch.where((max_q > 0).unsqueeze(-2), refined, q).contiguous()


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


def seed_factors(param, grad, group, dtype, *, kl=False):
    """Factors and bases seeded from the first gradient; a side beyond `max_precond_dim` stays absent."""
    g = grad.to(dtype).flatten(1)
    rows, cols = factor_sizes(tuple(param.shape), group["max_precond_dim"])
    made = {"left": None, "qleft": None, "right": None, "qright": None}
    if kl:
        made["eigl"] = made["eigr"] = None
    if rows:
        left = g @ g.T
        ql = basis(left)
        made["left"], made["qleft"] = left, ql
        if kl:
            made["eigl"] = (
                torch.empty((rows,), dtype=dtype, device=g.device) if param.is_meta else eigenvalues(ql, left)
            )
    if cols:
        right = g.T @ g
        qr = basis(right)
        made["right"], made["qright"] = right, qr
        if kl:
            made["eigr"] = (
                torch.empty((cols,), dtype=dtype, device=g.device) if param.is_meta else eigenvalues(qr, right)
            )
    return g, made


def eigenvalues(q, gg):
    """The diagonal of Q^T M Q using one GEMM."""
    return (q * (gg @ q)).sum(-2)


def _kl_weights(eig, n, eps_val, kl_pinv):
    if kl_pinv:
        safe_eig = torch.where(eig > eps_val, eig, torch.ones_like(eig))
        inv = torch.where(eig > eps_val, safe_eig.reciprocal(), torch.zeros_like(eig))
    else:
        inv = eig.clamp_min(eps_val).reciprocal()
    return inv / n


def _project_with_half(g, state):
    """Project `g` into the eigenbasis, returning `(projected, qltg, gqr)` and contracting the smaller
    dimension first so `outer_products` reuses the intermediate without repeating the larger GEMM."""
    ql, qr = state.get("qleft"), state.get("qright")
    if ql is None and qr is None:
        return g, None, None
    if ql is None:
        gqr = g @ promote(qr)
        return gqr, None, gqr
    if qr is None:
        qltg = promote(ql).mT @ g
        return qltg, qltg, None
    if g.shape[-2] <= g.shape[-1]:
        qltg = promote(ql).mT @ g
        return qltg @ promote(qr), qltg, None
    gqr = g @ promote(qr)
    return promote(ql).mT @ gqr, None, gqr


def outer_products(g, state, cells, kl, kl_pinv, eigs=None, qltg=None, gqr=None):
    """The gradient's outer products per side (only for sides present in `state`); with `kl`,
    KL-Shampoo's corrected products reusing pre-computed projections and tracked eigenvalues."""
    ql, qr = state.get("qleft"), state.get("qright")
    want_l, want_r = "left" in state, "right" in state
    if not kl or (ql is None and qr is None):
        return (_gram_left(g) if want_l else None), (_gram_right(g) if want_r else None), None, None, qltg, gqr
    eps_val = scalar(cells, "eps", g.dtype)
    eig_l, eig_r = eigs if eigs is not None else (None, None)
    w_l = w_r = None
    if not want_l:
        left = None
    elif qr is None:
        left = _gram_left(g)
    else:
        if eig_r is None:
            eig_r = promote(state["eigr"]) if "eigr" in state else eigenvalues(promote(qr), promote(state["right"]))
        w_r = _kl_weights(eig_r, g.shape[-1], eps_val, kl_pinv)
        if gqr is None:
            gqr = g @ promote(qr)
        left = (gqr * w_r.unsqueeze(-2)) @ gqr.mT
    if not want_r:
        right = None
    elif ql is None:
        right = _gram_right(g)
    else:
        if eig_l is None:
            eig_l = promote(state["eigl"]) if "eigl" in state else eigenvalues(promote(ql), promote(state["left"]))
        w_l = _kl_weights(eig_l, g.shape[-2], eps_val, kl_pinv)
        if qltg is None:
            qltg = promote(ql).mT @ g
        right = qltg.mT @ (w_l.unsqueeze(-1) * qltg)
    return left, right, w_l, w_r, qltg, gqr


def project(x, state, back=False):
    ql, qr = state.get("qleft"), state.get("qright")
    if back:
        x = x if ql is None else promote(ql) @ x
        return x if qr is None else x @ promote(qr).mT
    x = x if ql is None else promote(ql).mT @ x
    return x if qr is None else x @ promote(qr)


def accumulate(
    g, leaf, state, cells, kl, kl_pinv, eigs=None, *, projected=None, qltg=None, gqr=None, update_eigs=False
):
    deb = debias_cell(leaf.clock, "ombs", cells, g.dtype)
    ws = batch_view(deb, g)
    left, right, w_l, w_r, qltg, gqr = outer_products(g, state, cells, kl, kl_pinv, eigs=eigs, qltg=qltg, gqr=gqr)
    if left is not None:
        store(state["left"], promote(state["left"]).lerp(left, ws))
    if right is not None:
        store(state["right"], promote(state["right"]).lerp(right, ws))
    if kl and update_eigs and ("eigl" in state or "eigr" in state):
        # Between basis ticks Q_L, Q_R are fixed, so diag(Q^T L_outer Q) updates in O(m n) instead of O(m^3 + n^3).
        if projected is None:
            ql, qr = state.get("qleft"), state.get("qright")
            if ql is not None and qr is not None:
                projected = (qltg @ promote(qr)) if g.shape[-2] >= g.shape[-1] else (promote(ql).mT @ gqr)
            elif ql is not None:
                projected = qltg if qltg is not None else (promote(ql).mT @ g)
            elif qr is not None:
                projected = gqr if gqr is not None else (g @ promote(qr))
        if projected is not None:
            proj_sq = projected.square()
            if "eigl" in state:
                el = promote(state["eigl"])
                dl = (proj_sq * w_r.unsqueeze(-2)).sum(-1) if w_r is not None else proj_sq.sum(-1)
                store(state["eigl"], el.lerp(dl, batch_view(deb, el)))
            if "eigr" in state:
                er = promote(state["eigr"])
                dr = (proj_sq * w_l.unsqueeze(-1)).sum(-2) if w_l is not None else proj_sq.sum(-2)
                store(state["eigr"], er.lerp(dr, batch_view(deb, er)))


def _transport_axis(state, axis, turn, items, transport_rms, batch=0):
    """Transport inner state tensors along `axis` by orthonormal `turn = old^T @ new`."""
    for key, kind in items:
        if key not in state:
            continue
        if kind == "linear":
            m = promote(state[key])
            store(state[key], along(m, axis, turn, transpose=True, batch=batch))
        elif transport_rms and kind == "rms":
            r = promote(state[key])
            leaf_dims = tuple(range(batch, r.ndim))
            s = r.abs().amax(dim=leaf_dims, keepdim=True)
            v = (r / safe_scale(s)).square()
            v = along(v, axis, turn.square(), transpose=True, batch=batch).clamp_min(0)
            store(state[key], v.sqrt() * s)


def rotate(state, transport_rms, floor, transport=()):
    """On a tick: refine both eigenbases, refresh tracked KL eigenvalues in the new bases, and
    transport inner state declared in `transport`."""
    items = tuple(transport.items()) if isinstance(transport, dict) else tuple(transport)
    for axis, (name, side, eig_key) in enumerate((("qleft", "left", "eigl"), ("qright", "right", "eigr"))):
        if name not in state:
            continue
        old, side_m = promote(state[name]), promote(state[side])
        new = refine(side_m, old, floor.to(old.dtype))
        _transport_axis(state, axis, old.mT @ new, items, transport_rms, batch=old.ndim - 2)
        store(state[name], new)
        if eig_key in state:
            store(state[eig_key], eigenvalues(new, side_m))


def _framed(
    inner,
    *,
    frame_slots,
    frame_hyper,
    frame_constants,
    frame_init,
    step_fn,
    frame_key_names=None,
    cost=None,
):
    """Shared combinator wrapping an interchangeable inner optimizer inside a moving coordinate frame
    (`soap`, `lather`, and `suds`)."""
    if getattr(inner, "seeds", False):
        raise ValueError(f"{inner.__name__} sets seeds=True and cannot be used inside a framed transform")
    static_frame_set = None if callable(frame_slots) else frozenset(s.name for s in frame_slots)
    static_inner_transport = (
        None
        if callable(inner.state_slots)
        else tuple((s.name, s.transport) for s in inner.state_slots if s.transport is not None)
    )
    transport_map: dict[str, str] = {}

    def _check_inner(group):
        ig = _inner_group(group)
        if reads_param_of(inner, ig):
            raise ValueError(
                f"{inner.__name__} requires parameter access (reads_param=True) and cannot be used inside a framed transform"
            )
        return ig

    def _init(param, grad, group, dtype):
        ig = _check_inner(group)
        ref, made = frame_init(param, grad, group, dtype)
        ig_grad = ref if ref.shape != param.shape else grad.to(dtype)
        for slot in resolve_slots(inner, ig, ref):
            made[slot.name] = (
                slot.init(ref, ig_grad, ig, dtype) if slot.init is not None else torch.zeros_like(ref, dtype=dtype)
            )
        return made

    getter = _group_init(_init)

    def _slots(group, param=None):
        ig = _inner_group(group)
        extra = frame_slots(group, param) if callable(frame_slots) else frame_slots
        inner_slots = resolve_slots(inner, ig, param)
        for s in inner_slots:
            if s.transport is not None:
                transport_map[s.name] = s.transport
        return tuple(
            StateSlot(s.name, init=getter(s.name), wide=s.wide, transport=s.transport) for s in (*extra, *inner_slots)
        )

    def _hyper(group):
        ig = _check_inner(group)
        return {**inner.hyper(ig), **frame_hyper(group)}

    def _constants(group):
        ig = _check_inner(group)
        return {**constants_of(inner, ig), **frame_constants(group)}

    @transform(
        _slots,
        hyper=_hyper,
        constants=_constants,
        reads=lambda group: reads_of(inner, _inner_group(group)),
        cost=cost,
        whole=True,
        seeds=True,
        tags=tuple(getattr(inner, "tags", ())),
    )
    def transformed(u, leaf, state, cells):
        if static_frame_set is not None:
            fset = static_frame_set
        else:
            assert frame_key_names is not None
            fset = frame_key_names(max(u.ndim - (1 if leaf.batched else 0), 1))
        inner_state = {k: v for k, v in state.items() if k not in fset}
        if static_inner_transport is not None:
            transport = tuple((k, kind) for k, kind in static_inner_transport if k in inner_state)
        else:
            tmap = transport_map
            if not tmap and inner_state:
                tmap = {s.name: s.transport for s in resolve_slots(inner, {}) if s.transport is not None}
            transport = tuple((k, tmap[k]) for k in inner_state if k in tmap)
        return step_fn(u, leaf, state, cells, inner, inner_state, transport)

    return transformed


def soap(inner, kl=False, transport_rms=False, kl_pinv=False):
    """SOAP around an inner elementwise transform: the first gradient seeds the factors and writes
    nothing; then `inner` runs in the eigenbasis with its step counted from the first update, the
    factors take the debiased EMA of the gradient's outer products (KL-Shampoo when `kl=True`, with
    pseudo-inverse zeroing when `kl_pinv=True`), and on a tick one QR power iteration refines the
    bases and transports state declared by `StateSlot.transport` (including RMS via squared overlaps
    when `transport_rms=True`)."""
    if kl_pinv and not kl:
        raise ValueError("kl_pinv=True requires kl=True")
    frame_keys = ("left", "right", "qleft", "qright", "eigl", "eigr") if kl else ("left", "right", "qleft", "qright")

    def step_fn(u, leaf, state, cells, inner_fn, inner_state, transport):
        g = u.flatten(2 if leaf.batched else 1)
        projected, qltg, gqr = _project_with_half(g, state)
        update = inner_fn(
            projected,
            leaf._replace(grad=projected, clock=leaf.clock - 1, stats=_EMPTY_STATS),
            inner_state,
            cells,
        )
        update = project(update, state, back=True)
        accumulate(
            g,
            leaf,
            state,
            cells,
            kl,
            kl_pinv,
            projected=projected,
            qltg=qltg,
            gqr=gqr,
            update_eigs=not cells["tick"],
        )
        if cells["tick"]:
            rotate(state, transport_rms, scalar(cells, "eps", g.dtype), transport)
        return update.view_as(u)

    return _framed(
        inner,
        frame_slots=tuple(StateSlot(k, wide=True) for k in frame_keys),
        frame_hyper=h_soap,
        frame_constants=lambda g: {
            "tick": g["step"] % count("precondition_frequency", g["precondition_frequency"]) == 0
        },
        frame_init=lambda p, g, grp, dt: seed_factors(p, g, grp, dt, kl=kl),
        step_fn=step_fn,
        cost=_soap_cost,
    )


def kl_shampoo(kl_pinv=False):
    """KL-Shampoo (arXiv:2509.03378): a raw first moment preconditioned by the KL-Shampoo Kronecker
    factors, whose eigenbases are refined on a tick and whose scales are balanced."""

    def init(param, grad, group, dtype):
        g, made = seed_factors(param, grad, group, dtype, kl=True)
        made["exp_avg"] = torch.zeros_like(g)
        return made

    getter = _group_init(init)
    slots = (
        *(StateSlot(k, init=getter(k), wide=True) for k in ("left", "right", "qleft", "qright", "eigl", "eigr")),
        StateSlot("exp_avg", init=getter("exp_avg")),
    )

    @transform(
        slots,
        hyper=lambda group: {**h_beta1(group), **h_soap(group)},
        constants=lambda group: {
            "tick": group["step"] % count("precondition_frequency", group["precondition_frequency"]) == 0
        },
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
        eig_l = promote(state["eigl"]) if "eigl" in state else None
        eig_r = promote(state["eigr"]) if "eigr" in state else None
        if eig_l is not None:
            out = eig_l.clamp_min(eps_val).rsqrt().unsqueeze(-1) * out
        if eig_r is not None:
            out = out * eig_r.clamp_min(eps_val).rsqrt().unsqueeze(-2)
        out = project(out, state, back=True)
        accumulate(g, leaf, state, cells, True, kl_pinv, eigs=(eig_l, eig_r), update_eigs=not cells["tick"])
        if cells["tick"]:
            rotate(state, False, eps_val, transport=())
        if "left" in state and "right" in state:
            l_bal, r_bal, l_fac, r_fac = _balance_factors(
                (promote(state["left"]), promote(state["right"])), batch=int(leaf.batched), return_scales=True
            )
            store(state["left"], l_bal)
            store(state["right"], r_bal)
            store(state["eigl"], promote(state["eigl"]) * l_fac.squeeze(-1))
            store(state["eigr"], promote(state["eigr"]) * r_fac.squeeze(-1))
        return out.view_as(u)

    return transformed


@transform(whole=True, hyper=lambda group: {"scale": checked("scale", group["scale"], -math.inf, math.inf)})
def scion_spectral(u, leaf, state, cells):
    """Scion spectral direction: orthogonalized leaf scaled by sqrt(out / in) (over spatial size for convs)."""
    flat_dim = 2 if leaf.batched else 1
    flat = u.flatten(flat_dim)
    direction = newton_schulz(flat, dtype=_ns_dtype(leaf, u)).view_as(u)
    out_dim = u.shape[1 if leaf.batched else 0]
    in_dim = u.shape[2 if leaf.batched else 1]
    factor = _lr_scale(out_dim, in_dim, "spectral_norm") / max(math.prod(u.shape[flat_dim + 1 :]), 1)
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
            local_p = local(param)
            if local_p.numel():
                local_p.copy_(init[layout(param).local_slice].to(dtype=param.dtype, device=param.device))
        else:
            param.copy_(init.to(dtype=param.dtype, device=param.device))


class Matrix(Elementwise):
    """An optimizer with one body for leaves of two or more dimensions and one for the rest."""

    matrix = ()
    vector = ()

    def bodies(self, defaults: Mapping[str, Any]) -> dict[str, tuple[Callable[..., Any], ...]]:
        return {"matrix": self.matrix, "vector": self.vector}

    def route(self, param: Tensor, group: Mapping[str, Any]) -> str:
        return "matrix" if param.ndim >= 2 else "vector"


class Muon(Matrix):
    """Muon: an EMA (nesterov by default, heavy-ball with `heavyball_momentum`) orthogonalized
    for leaves of two or more dimensions; the rest take the EMA alone."""

    use_hyperball = False

    def __init__(
        self,
        params: Any,
        lr: float = 0.0025,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        nesterov: bool = True,
        heavyball_momentum: bool = False,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)

    def bodies(self, defaults: Mapping[str, Any]) -> dict[str, tuple[Callable[..., Any], ...]]:
        nesterov, heavy = defaults["nesterov"], defaults["heavyball_momentum"]
        ema = (nesterov_momentum if nesterov else momentum) if heavy else (nesterov_ema if nesterov else exp_avg)
        tail = (orthogonalize, hyperball) if self.use_hyperball else (orthogonalize,)
        return {"matrix": (ema, *tail), "vector": (ema,)}


class MuonH(Muon):
    """MuonH (arXiv:2606.16899): Muon with Hyperball Frobenius-sphere updates on matrices."""

    use_hyperball = True

    def __init__(
        self,
        params: Any,
        lr: float = 0.02,
        betas: tuple[float, float] = (0.95, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        nesterov: bool = True,
        heavyball_momentum: bool = False,
        **options: Any,
    ) -> None:
        super().__init__(params, lr, betas, eps, weight_decay, nesterov, heavyball_momentum, **options)


class MuonAdamW(Matrix):
    """MuonAdamW: the orthogonalized nesterov EMA for leaves of two or more dimensions, AdamW for the rest."""

    def __init__(
        self,
        params: Any,
        lr: float = 0.0025,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        nesterov: bool = True,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)

    def bodies(self, defaults: Mapping[str, Any]) -> dict[str, tuple[Callable[..., Any], ...]]:
        return {"matrix": (nesterov_ema if defaults["nesterov"] else exp_avg, orthogonalize), "vector": (adam,)}


class MuonLaProp(Matrix):
    """MuonLaProp: LaProp, orthogonalized for leaves of two or more dimensions."""

    matrix, vector = (laprop, orthogonalize), (laprop,)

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


class SOAPBase(Matrix):
    """SOAP around the inner elementwise transform: `kl` for KL-Shampoo factors (arXiv:2509.03378),
    `transport_rms` for squared-overlap second-moment transport on basis refresh, and `kl_pinv` for
    pseudo-inverse zeroing of sub-epsilon eigenvalues in KL factor updates; flags are stored in
    `param_groups` so checkpoints serialize them."""

    inner = staticmethod(adam)
    kl = False
    transport_rms = False
    kl_pinv = False

    def __init__(
        self,
        params: Any,
        defaults: dict[str, Any],
        *,
        inner: Callable[..., Any] | None = None,
        kl: bool | None = None,
        transport_rms: bool | None = None,
        kl_pinv: bool | None = None,
        **options: Any,
    ) -> None:
        self._inner = self.inner if inner is None else inner
        defaults["kl"] = self.kl if kl is None else bool(kl)
        defaults["transport_rms"] = self.transport_rms if transport_rms is None else bool(transport_rms)
        defaults["kl_pinv"] = self.kl_pinv if kl_pinv is None else bool(kl_pinv)
        if defaults["kl_pinv"] and not defaults["kl"]:
            raise ValueError("kl_pinv=True requires kl=True")
        super().__init__(params, defaults, **options)

    def bodies(self, defaults: Mapping[str, Any]) -> dict[str, tuple[Callable[..., Any], ...]]:
        inner = getattr(self, "_inner", self.inner)
        return {
            "matrix": (
                soap(inner, kl=defaults["kl"], transport_rms=defaults["transport_rms"], kl_pinv=defaults["kl_pinv"]),
            ),
            "vector": (inner,),
        }


class SOAP(SOAPBase):
    """SOAP (arXiv:2409.11321) with Adam (or any `inner` transform) inside the eigenbasis; leaves of
    fewer than two dimensions take `inner` from their first step. Pass `kl=True` for KL-SOAP,
    `transport_rms=True` for squared-overlap second-moment transport, and `kl_pinv=True` (with
    `kl=True`) for pseudo-inverse zeroing of sub-epsilon eigenvalues."""

    def __init__(
        self,
        params: Any,
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        precondition_frequency: int = 2,
        max_precond_dim: int = 2048,
        inner: Callable[..., Any] | None = None,
        kl: bool | None = None,
        transport_rms: bool | None = None,
        kl_pinv: bool | None = None,
        **options: Any,
    ) -> None:
        super().__init__(
            params,
            arguments(locals(), "inner", "kl", "transport_rms", "kl_pinv"),
            inner=inner,
            kl=kl,
            transport_rms=transport_rms,
            kl_pinv=kl_pinv,
            **options,
        )


class SOAPNAdam(SOAPBase):
    """SOAP preset with NAdam inside the eigenbasis."""

    inner = staticmethod(nadam)

    def __init__(
        self,
        params: Any,
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        precondition_frequency: int = 2,
        max_precond_dim: int = 2048,
        momentum_decay: float = 4e-3,
        inner: Callable[..., Any] | None = None,
        kl: bool | None = None,
        transport_rms: bool | None = None,
        kl_pinv: bool | None = None,
        **options: Any,
    ) -> None:
        super().__init__(
            params,
            arguments(locals(), "inner", "kl", "transport_rms", "kl_pinv"),
            inner=inner,
            kl=kl,
            transport_rms=transport_rms,
            kl_pinv=kl_pinv,
            **options,
        )


class SOAPAdEMAMix(SOAPBase):
    """SOAP preset with AdEMAMix inside the eigenbasis."""

    inner = staticmethod(ademamix)

    def __init__(
        self,
        params: Any,
        lr: float = 3e-3,
        betas: tuple[float, float, float] = (0.9, 0.999, 0.9999),
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        precondition_frequency: int = 2,
        max_precond_dim: int = 2048,
        alpha: float = 2.0,
        beta3_warmup: int | None = None,
        alpha_warmup: int | None = None,
        inner: Callable[..., Any] | None = None,
        kl: bool | None = None,
        transport_rms: bool | None = None,
        kl_pinv: bool | None = None,
        **options: Any,
    ) -> None:
        super().__init__(
            params,
            arguments(locals(), "inner", "kl", "transport_rms", "kl_pinv"),
            inner=inner,
            kl=kl,
            transport_rms=transport_rms,
            kl_pinv=kl_pinv,
            **options,
        )


class SOLP(SOAP):
    """SOAP preset with LaProp inside the eigenbasis."""

    inner = staticmethod(laprop)


class KLShampoo(Matrix):
    """KL-Shampoo: Kronecker preconditioner on a raw first moment, no Adam. Pass `kl_pinv=True` for
    pseudo-inverse zeroing of sub-epsilon eigenvalues in factor updates."""

    def __init__(
        self,
        params: Any,
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        shampoo_beta: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        precondition_frequency: int = 2,
        max_precond_dim: int = 2048,
        kl_pinv: bool = False,
        **options: Any,
    ) -> None:
        defaults = arguments(locals(), "kl_pinv")
        defaults["kl_pinv"] = bool(kl_pinv)
        super().__init__(params, defaults, **options)

    def bodies(self, defaults: Mapping[str, Any]) -> dict[str, tuple[Callable[..., Any], ...]]:
        return {"matrix": (kl_shampoo(kl_pinv=defaults["kl_pinv"]),), "vector": (exp_avg,)}


class Scion(Matrix):
    """Scion (arXiv:2502.07529): the EMA's norm-constrained LMO direction, spectral for leaves of
    two or more dimensions and RMS for the rest, times `scale`. A leaf's first step re-initializes it
    to orthogonal columns (matrices) or zeros (the rest), times `scale`; a loaded checkpoint keeps its weights."""

    matrix, vector = (exp_avg, scion_spectral), (exp_avg, scion_rms)

    def __init__(
        self,
        params: Any,
        lr: float = 0.0025,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        scale: float = 1.0,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        if _dcp_or_eval_guard(self, closure, check_eval=False):
            return None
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


# ---- PSGD Kronecker-whitening engine (eq, q0.5eq1.5/PRO, qeq, quad, quad4p, pro4p)

_PSGD_GEOMETRIES = ("eq", "q0.5eq1.5", "qeq", "quad", "quad4p", "pro4p")
_PSGD_DIRECT_P = frozenset(("quad4p", "pro4p"))
_MEMORY_SAVE_MODES = (None, "one_diag", "smart_one_diag", "one_triu", "all_diag")
_F32_EPS = torch.finfo(torch.float32).eps
_PRECOND_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
}
_PRECOND_DTYPE_NAMES: dict[torch.dtype, str] = {v: k for k, v in _PRECOND_DTYPES.items()}


def _normalize_precond_dtype(value: torch.dtype | str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        if value in _PRECOND_DTYPES:
            return value
        raise ValueError(f"invalid precond_dtype={value!r}; expected one of {tuple(_PRECOND_DTYPES)}")
    if isinstance(value, torch.dtype):
        if value in _PRECOND_DTYPE_NAMES:
            return _PRECOND_DTYPE_NAMES[value]
        raise ValueError(f"invalid precond_dtype={value!r}; expected one of {tuple(_PRECOND_DTYPE_NAMES)}")
    raise ValueError(f"invalid precond_dtype={value!r}; expected None, torch.dtype, or dtype name")


def _psgd_precond_dtype(group, fallback):
    if fallback is torch.float64:
        return torch.float64
    chosen = _normalize_precond_dtype(group.get("precond_dtype"))
    return fallback if chosen is None else _PRECOND_DTYPES[chosen]


def _psgd_rel_damping(p_dtype):
    if p_dtype is torch.bfloat16:
        return 2.0**-8
    if p_dtype is torch.float16:
        return 2.0**-10
    if p_dtype is torch.float64:
        return torch.finfo(torch.float64).eps
    return 2.0**-24


def _psgd_subspace_dim(p_dtype, configured):
    if configured is not None:
        return int(configured)
    return 128 if p_dtype is torch.bfloat16 else 32


def _annealed_value(base, minimum, decay, step, flat_start):
    if decay >= 1.0 or minimum >= base:
        return base
    return max(minimum, base * decay ** max(step - flat_start, 0))


def _check_memory_save_mode(mode):
    if mode not in _MEMORY_SAVE_MODES:
        raise ValueError(f"invalid memory_save_mode={mode!r}; expected one of {_MEMORY_SAVE_MODES}")
    return mode


def _default_procrustes_max_step(geo):
    if geo == "pro4p":
        return 1.0 / 3.0
    if geo == "q0.5eq1.5":
        return 0.125
    return 0.5


def _resolve_procrustes_steps(geo, ps_raw):
    ps = (2 if geo == "pro4p" else 1) if ps_raw is None else count("procrustes_steps", ps_raw)
    if geo != "pro4p" and ps != 1:
        raise ValueError(f"procrustes_steps={ps!r} is only supported when geometry='pro4p'")
    return ps


def _max_norm_row(a):
    norms = a.norm(dim=-1)
    if a.ndim == 2:
        return a.index_select(0, norms.argmax().view(1)), norms.max()
    idx = norms.argmax(dim=-1).view(-1, 1, 1).expand(-1, 1, a.shape[-1])
    return a.gather(1, idx), norms.amax(dim=-1, keepdim=True)


def _norm_lower_bound(m, counter, subspace_dim, half_iters, spd, offset=0, size=None):
    """Deterministic subspace spectral-norm lower bound (psgd.py norm_lower_bound_spd / _skh)."""
    dtype = m.dtype
    min_normal = torch.finfo(dtype).smallest_normal
    if spd:
        top = m.diagonal(dim1=-2, dim2=-1).amax(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(0.0) + min_normal
    else:
        top = m.abs().amax(dim=(-2, -1), keepdim=True) + min_normal
    a = m / top
    d = a.shape[-1]
    v = hash_normal(
        torch.empty((*a.shape[:-2], subspace_dim, d), dtype=dtype, device=a.device), counter, offset=offset, size=size
    )
    row, _ = _max_norm_row(a)
    sign = torch.where((row * v).sum(dim=-1, keepdim=True) >= 0, 1.0, -1.0).to(dtype)
    v = row + sign * v
    for _ in range(half_iters):
        v = v @ a
        v = v / (v.norm(dim=-1, keepdim=True) + min_normal)
        v = v @ a
    return top.squeeze(-1).squeeze(-1) * v.norm(dim=-1).amax(dim=-1)


def norm_lower_bound_spd(m, counter, subspace_dim=32, half_iters=2, offset=0, size=None):
    """Subspace lower bound for the spectral norm of real symmetric positive definite `m`."""
    return _norm_lower_bound(m, counter, subspace_dim, half_iters, True, offset=offset, size=size)


def norm_lower_bound_skh(m, counter, subspace_dim=32, half_iters=2, offset=0, size=None):
    """Subspace lower bound for the spectral norm of real skew-symmetric `m`."""
    return _norm_lower_bound(m, counter, subspace_dim, half_iters, False, offset=offset, size=size)


def _procrustes_prep(q, counter, subspace_dim, half_iters, offset, size):
    dtype = q.dtype
    min_normal = torch.finfo(dtype).smallest_normal
    r = (q.mT - q).contiguous()
    bound = (
        norm_lower_bound_skh(r, counter, subspace_dim, half_iters, offset=offset, size=size)
        if subspace_dim > 0 and counter is not None
        else max_singular_value(r, half_iters)
    )
    r = r / (batch_view(bound, r) + min_normal)
    rq = r @ q
    rrq = r @ rq
    acc = torch.float64 if dtype is torch.float64 else torch.float32
    tr_rq = rq.diagonal(dim1=-2, dim2=-1).sum(-1).to(acc)
    tr_rrq = rrq.diagonal(dim1=-2, dim2=-1).sum(-1).to(acc)
    return dtype, r, rq, rrq, tr_rq, tr_rrq


def procrustes_step2(q, max_step_size=0.125, counter=None, subspace_dim=0, half_iters=2, offset=0, size=None):
    """2nd-order online orthogonal Procrustes update."""
    dtype, _, rq, rrq, tr_rq, tr_rrq = _procrustes_prep(q, counter, subspace_dim, half_iters, offset, size)
    c2_safe = torch.where(tr_rrq < 0, tr_rrq, -torch.ones_like(tr_rrq))
    a = batch_view(
        torch.where(tr_rrq < 0, (-tr_rq / c2_safe).clamp(0.0, max_step_size), torch.full_like(tr_rq, max_step_size)).to(
            dtype
        ),
        q,
    )
    return q + a * (rq + 0.5 * a * rrq)


def procrustes_step3(q, max_step_size=1.0 / 3.0, counter=None, subspace_dim=0, half_iters=2, offset=0, size=None):
    """Branchless 3rd-order online orthogonal Procrustes update."""
    dtype, r, rq, rrq, tr_rq, tr_rrq = _procrustes_prep(q, counter, subspace_dim, half_iters, offset, size)
    rrrq = r @ rrq
    acc = torch.float64 if dtype is torch.float64 else torch.float32
    tr_rrrq = rrrq.diagonal(dim1=-2, dim2=-1).sum(-1).to(acc)
    active = (tr_rq > 0) & (tr_rrrq < 0)
    safe_den = torch.where(active, 0.75 * tr_rrrq, -torch.ones_like(tr_rrrq))
    disc = (tr_rrq * tr_rrq - 1.5 * tr_rq * tr_rrrq).clamp_min(0.0)
    a = ((-tr_rrq - disc.sqrt()) / safe_den).clamp(0.0, max_step_size)
    a = batch_view(torch.where(active, a, torch.zeros_like(a)).to(dtype), q)
    return q + a * (rq + 0.5 * a * (rrq + 0.25 * a * rrrq))


def kron_diag(shape, group):
    """Which dimensions take a diagonal factor."""
    mode = _check_memory_save_mode(group["memory_save_mode"])
    k = len(shape)
    max_skew = group.get("max_skew")
    total = math.prod(shape) if shape else 1
    flags = [
        size == 1
        or size > group["max_size_triangular"]
        or k < group["min_ndim_triangular"]
        or (max_skew is not None and size * size > max_skew * total)
        for size in shape
    ]
    largest = max(range(k), key=lambda i: shape[i])
    if mode == "one_diag" or (mode == "smart_one_diag" and k >= 2 and sorted(shape)[-1] > sorted(shape)[-2]):
        flags[largest] = True
    elif mode == "one_triu":
        candidates = [i for i, f in enumerate(flags) if not f]
        if candidates:
            smallest = min(candidates, key=lambda i: shape[i])
            flags = [i != smallest for i in range(k)]
    elif mode == "all_diag":
        flags = [True] * k
    return flags


def kron_scale(g):
    """mean(|g|^4) ** (-1/16) in log space, safe for tiny finite scales (e.g. 1e-20), empty shards, and meta tensors."""
    if g.is_meta or g.numel() == 0:
        return 1.0
    ag = local(g).detach().double().abs()
    local_max = ag.amax() if ag.numel() else ag.new_zeros(())
    top = float(reduce_shards(local_max, g, "max").item())
    if not (math.isfinite(top) and top > 0.0):
        return 1.0
    local_sum4 = (ag / top).pow(4).sum() if ag.numel() else ag.new_zeros(())
    total_sum4 = float(reduce_shards(local_sum4, g, "sum").item())
    return math.exp(-(4.0 * math.log(top) + math.log(total_sum4) - math.log(g.numel())) / 16.0)


def kron_init(param, grad, group, dtype, default_geometry="eq"):
    p_dtype = _psgd_precond_dtype(group, dtype)
    geo = group.get("geometry", default_geometry)
    shape = tuple(grad.shape) or (1,)
    scale = kron_scale(grad)
    if geo in _PSGD_DIRECT_P:
        scale = scale * scale
    factor_scale = scale ** (1.0 / len(shape))
    made = {}
    cache_ok = bool(group.get("cached")) and geo not in _PSGD_DIRECT_P
    for i, (size, diag) in enumerate(zip(shape, kron_diag(shape, group))):
        made[f"q{i}"] = factor_scale * (
            torch.ones(size, dtype=p_dtype, device=grad.device)
            if diag
            else torch.eye(size, dtype=p_dtype, device=grad.device)
        )
        made[f"lb{i}"] = torch.zeros((), dtype=torch.float64, device=grad.device)
        if cache_ok:
            made[f"c{i}"] = made[f"q{i}"].square() if diag else made[f"q{i}"].T @ made[f"q{i}"]
    return made


def h_kron(group, default_geometry="eq"):
    geo = group.get("geometry", default_geometry)
    if geo not in _PSGD_GEOMETRIES:
        raise ValueError(f"invalid PSGD geometry={geo!r}; expected one of {_PSGD_GEOMETRIES}")
    _check_memory_save_mode(group.get("memory_save_mode"))
    base_lr = checked("precond_lr", group["precond_lr"], 0.0, low_open=True)
    min_raw = group.get("precond_lr_min")
    min_lr = base_lr if min_raw is None else checked("precond_lr_min", min_raw, 0.0, low_open=True)
    lr_decay = checked("precond_lr_decay", group.get("precond_lr_decay", 1.0), 0.0, 1.0, low_open=True)
    flat_start = checked("flat_start", group["flat_start"], 0.0)
    checked("min_prob", group["min_prob"], 0.0, 1.0)
    checked("max_prob", group["max_prob"], 0.0, 1.0)
    checked("decay", group["decay"], 0.0, 1.0, low_open=True)
    count("precond_update_power_iterations", group["precond_update_power_iterations"])
    rel_raw = group.get("relative_damping")
    if rel_raw is not None:
        checked("relative_damping", rel_raw, 0.0)
    if group.get("subspace_dim") is not None:
        count("subspace_dim", group["subspace_dim"], low=0)
    max_skew = group.get("max_skew")
    if max_skew is not None and not (isinstance(max_skew, (int, float)) and max_skew == math.inf):
        checked("max_skew", max_skew, 0.0)
    if group.get("procrustes_max_step") is not None:
        checked("procrustes_max_step", group["procrustes_max_step"], 0.0, 0.5, low_open=True)
    if "balance_every" in group:
        count("balance_every", group["balance_every"])
    _resolve_procrustes_steps(geo, group.get("procrustes_steps"))
    _check_lr_scale(group.get("adjust_lr"), (None, "inv_sqrt_in"))
    if "precond_dtype" in group:
        _normalize_precond_dtype(group["precond_dtype"])
    cells = {
        "precond_lr": _annealed_value(base_lr, min_lr, lr_decay, group.get("step", 0), flat_start),
        "lower_bound_beta": checked("lower_bound_beta", group["lower_bound_beta"], 0.0, 1.0, high_open=True),
        "dampening": checked("dampening", group["dampening"]),
    }
    if rel_raw is not None:
        cells["relative_damping"] = float(rel_raw)
    return cells


def _kron_constants(group, default_geometry="eq"):
    geo = group.get("geometry", default_geometry)
    rel_raw = group.get("relative_damping")
    sub_raw = group.get("subspace_dim")
    pm_raw = group.get("procrustes_max_step")
    return {
        "tick": bool(group.get("tick", True)),
        "use_cache": bool(group.get("use_cache", False)),
        "balance_tick": bool(group.get("balance_tick", True)),
        "momentum_into_precond_update": bool(group.get("momentum_into_precond_update", True)),
        "power_iterations": int(group.get("precond_update_power_iterations", 2)),
        "geometry": geo,
        "auto_rel_damping": rel_raw is None,
        "subspace_dim": None if sub_raw is None else int(sub_raw),
        "procrustes_max_step": _default_procrustes_max_step(geo) if pm_raw is None else float(pm_raw),
        "procrustes_steps": _resolve_procrustes_steps(geo, group.get("procrustes_steps")),
        "adjust_lr": group.get("adjust_lr"),
        "direct_p": geo in _PSGD_DIRECT_P,
        "keep_narrow": group.get("precond_dtype") is not None,
    }


def _psgd_factor(x, keep_narrow):
    return raw(x) if keep_narrow else promote(x)


def _psgd_apply_factor(x, keep_narrow):
    f = _psgd_factor(x, keep_narrow)
    return f.to(torch.float32) if f.dtype is torch.float16 else f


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
    if x.ndim == 2 + batch:
        if i == 0:
            return (q.mT if transpose else q) @ x
        if i == 1:
            return x @ (q if transpose else q.mT)
    moved = x.movedim(i + batch, -1)
    mat = q if transpose else q.mT
    if batch and moved.ndim > 3:
        out = (moved.reshape(moved.shape[0], -1, mat.shape[-2]) @ mat).view(moved.shape)
    else:
        out = moved @ mat
    return out.movedim(-1, i + batch)


def _balance_factors(qs, batch=0, *, return_scales=False):
    ndim = len(qs)
    if ndim <= 1:
        return (qs, [None] * ndim) if return_scales else qs
    scale_dt = torch.float32 if qs[0].dtype in (torch.bfloat16, torch.float16) else qs[0].dtype
    maxes = [q.abs().amax(dim=tuple(range(batch, q.ndim))).to(scale_dt) for q in qs]
    all_pos = maxes[0] > 0
    for m in maxes[1:]:
        all_pos = all_pos & (m > 0)
    all_pos = all_pos & torch.stack([torch.isfinite(m) for m in maxes]).all(0)
    safe_logs = [torch.where(all_pos, m, torch.ones_like(m)).log() for m in maxes]
    mean = sum(safe_logs) / ndim
    factors = [
        batch_view(torch.where(all_pos, (mean - log).exp(), torch.ones_like(log)).to(q.dtype), q)
        for q, log in zip(qs, safe_logs)
    ]
    balanced = [q * f for q, f in zip(qs, factors)]
    return (*balanced, *factors) if return_scales else balanced


def _power_init(m):
    tiny = torch.finfo(m.dtype).tiny
    top = m.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(tiny)
    scaled = m / top
    row, row_norm = _max_norm_row(scaled)
    return scaled, row.squeeze(-2) / row_norm.clamp_min(tiny), top.squeeze(-1).squeeze(-1)


def max_eigenvalue(m, iterations):
    """Power iteration from the row of largest norm (max-scaled to avoid squaring overflow)."""
    scaled, x, top = _power_init(m)
    mt = scaled.mT
    for _ in range(iterations):
        v = (x.unsqueeze(-2) @ mt).squeeze(-2)
        x = torch.nn.functional.normalize((v.unsqueeze(-2) @ mt).squeeze(-2), dim=-1)
    return (x.unsqueeze(-2) @ mt).squeeze(-2).norm(dim=-1) * top


def max_singular_value(a, iterations):
    """Power iteration for the largest singular value of `a` (max-scaled to avoid squaring overflow)."""
    scaled, x, top = _power_init(a)
    for _ in range(iterations):
        y = (scaled @ x.unsqueeze(-1)).squeeze(-1)
        x = torch.nn.functional.normalize((scaled.mT @ y.unsqueeze(-1)).squeeze(-1), dim=-1)
    return (scaled @ x.unsqueeze(-1)).squeeze(-1).norm(dim=-1) * top


def lower_bound(ell, lb, beta):
    """The Lipschitz lower bound relaxes slowly in the wide state dtype (`float64`)."""
    lb_t = promote(lb)
    ell = torch.maximum(ell.to(lb_t.dtype), lb_t + (ell.to(lb_t.dtype) - lb_t) * (1 - beta.to(lb_t.dtype)))
    store(lb, ell)
    return ell


def probe(g, leaf, cells, sharded=False, rel_dtype=None):
    """Probe pair: V standard normal from counter-hash, H = g + (dampening + rel * |g|) * V."""
    dtype = g.dtype
    r_dt = dtype if rel_dtype is None else rel_dtype
    if cells.get("auto_rel_damping", False):
        rel = _psgd_rel_damping(r_dt)
    elif "relative_damping" in cells:
        rel = scalar(cells, "relative_damping", dtype)
    else:
        rel = 2.0**-10 if r_dt is torch.float16 else _F32_EPS
    v = hash_normal(g, leaf.step, leaf.offset, leaf.size) if sharded else hash_normal(g, leaf.step)
    return v, g + (scalar(cells, "dampening", dtype) + rel * g.abs()) * v


def _kron_flatten(tensor, i, batch):
    """Move leaf axis `i` to the trailing dimension and flatten all remaining non-batch axes."""
    moved = tensor.movedim(i + batch, -1)
    return moved.reshape(moved.shape[0], -1, moved.shape[-1]) if batch else moved.reshape(-1, moved.shape[-1])


def _psgd_bound(m, leaf, sub_dim, half_iters, offset):
    return (
        norm_lower_bound_spd(m, leaf.step, sub_dim, half_iters, offset=offset)
        if sub_dim > 0
        else max_eigenvalue(m, half_iters)
    )


def _psgd_safe_q(q, min_normal):
    min_t = q.new_full((), min_normal)
    return torch.where(q.abs() >= min_normal, q, torch.where(q >= 0, min_t, -min_t))


def _psgd_diag_step(q, cov_or_t1, target_or_t2, geo, precond_lr, lb, cells, scale_dt, work_dt, min_normal, reduce_fn):
    if geo == "eq":
        ell = lower_bound(reduce_fn(cov_or_t1 + target_or_t2), lb, cells["lower_bound_beta"])
        step = batch_view((precond_lr / ell.to(scale_dt).clamp_min(min_normal)).to(work_dt), q)
        return q - q * (cov_or_t1 - target_or_t2) * step
    ell = lower_bound(reduce_fn(cov_or_t1) + target_or_t2, lb, cells["lower_bound_beta"])
    step = batch_view((precond_lr / ell.to(scale_dt).clamp_min(min_normal)).to(work_dt), q)
    if geo in ("quad", "quad4p"):
        gain = 1.0 - ((0.5 if geo == "quad" else 1.0) * step) * (cov_or_t1 - target_or_t2)
        return q * (gain * gain)
    return q - q * (step * (cov_or_t1 - target_or_t2))


def _psgd_diag_step_scaled(q, cov_s, target, s2, geo, plr64, lb, cells, work_dt, min_normal, reduce_fn):
    ell = lower_bound(reduce_fn(cov_s).double() * s2 + target, lb, cells["lower_bound_beta"])
    denom = ell.clamp_min(min_normal)
    step_cov = batch_view((plr64 * s2 / denom).to(work_dt), q)
    step_tgt = batch_view((plr64 * target / denom).to(work_dt), q)
    diff = step_cov * cov_s - step_tgt
    if geo in ("quad", "quad4p"):
        gain = 1.0 - (0.5 if geo == "quad" else 1.0) * diff
        return q * (gain * gain)
    return q - q * diff


def _tri_solve(q, rhs, *, upper, left, work_dt):
    if work_dt in (torch.bfloat16, torch.float16):
        return torch.linalg.solve_triangular(q.float(), rhs.float(), upper=upper, left=left).to(work_dt)
    return torch.linalg.solve_triangular(q, rhs, upper=upper, left=left)


def _store_kron_factor(state, i, q, batch, p_dtype, direct_p):
    store(state[f"q{i}"], q.to(p_dtype))
    if f"c{i}" in state and not direct_p:
        store(state[f"c{i}"], (q.square() if q.ndim == 1 + batch else _gram_right(q)).to(p_dtype))


def kron_update(g, leaf, state, cells, ndim):
    """Unified Kronecker whitening factor update for eq, q0.5eq1.5, qeq, quad, quad4p, and pro4p."""
    geo, direct_p, keep_narrow = cells["geometry"], cells["direct_p"], cells["keep_narrow"]
    batch = 1 if leaf.batched else 0
    qs = [_psgd_factor(state[f"q{i}"], keep_narrow) for i in range(ndim)]
    p_dtype = qs[0].dtype
    scale_dt = torch.float32 if p_dtype in (torch.bfloat16, torch.float16) else p_dtype
    # Promote fp16 intermediates to fp32 so cov, target, step, solve, and Procrustes stay finite across scales.
    work_dt = torch.float32 if p_dtype is torch.float16 else p_dtype
    min_normal = torch.finfo(work_dt).smallest_normal
    gw = g.to(work_dt)
    if work_dt is not p_dtype:
        qs = [q.to(work_dt) for q in qs]
    if cells["balance_tick"]:
        qs = _balance_factors(qs, batch=batch)
    v, h = probe(gw, leaf, cells, rel_dtype=p_dtype)
    sub_dim = _psgd_subspace_dim(p_dtype, cells["subspace_dim"])
    half_iters = cells["power_iterations"]
    precond_lr = scalar(cells, "precond_lr", scale_dt)

    def _reduce_max(x):
        return x.amax(-1)

    if geo == "eq":
        a, b = h, v
        for i, q in enumerate(qs):
            if q.ndim == 1 + batch:
                continue
            a = along(a, i, q, batch=batch)
            if ndim == 2 and i == 0:
                b = _tri_solve(q.mT, b, upper=False, left=True, work_dt=work_dt)
            else:
                moved = b.movedim(i + batch, -1)
                rhs = moved.reshape(moved.shape[0], -1, q.shape[-1]) if batch else moved.reshape(-1, q.shape[-1])
                b = _tri_solve(q, rhs, upper=True, left=False, work_dt=work_dt).view(moved.shape).movedim(-1, i + batch)
        for i, q in enumerate(qs):
            if q.ndim == 1 + batch:
                view_shape = ([q.shape[0]] if batch else []) + [1] * ndim
                view_shape[i + batch] = -1
                a, b = a * q.view(view_shape), b / _psgd_safe_q(q, min_normal).view(view_shape)
        for i, q in enumerate(qs):
            lb = state[f"lb{i}"]
            if q.ndim == 1 + batch:
                if ndim == 2 and i == 0:
                    t1, t2 = a.square().sum(-1), b.square().sum(-1)
                else:
                    sum_dim = 1 if batch else 0
                    t1, t2 = (
                        _kron_flatten(a, i, batch).square().sum(sum_dim),
                        _kron_flatten(b, i, batch).square().sum(sum_dim),
                    )
                q = _psgd_diag_step(q, t1, t2, geo, precond_lr, lb, cells, scale_dt, work_dt, min_normal, _reduce_max)
            else:
                if ndim == 2 and i == 0:
                    t1, t2 = _gram_left(a), _gram_left(b)
                else:
                    t1, t2 = _gram_right(_kron_flatten(a, i, batch)), _gram_right(_kron_flatten(b, i, batch))
                ell = lower_bound(
                    _psgd_bound(t1 + t2, leaf, sub_dim, half_iters, 17 + i * 31), lb, cells["lower_bound_beta"]
                )
                step = batch_view((precond_lr / ell.to(scale_dt).clamp_min(min_normal)).to(work_dt), q)
                q = q - (t1 - t2).triu() @ q * step
            _store_kron_factor(state, i, q, batch, p_dtype, direct_p)
        return
    pg = _apply_kron_list(h, qs, ndim, batch, sqrt=direct_p, use_cache=False)
    total = gw.numel() // gw.shape[0] if batch else gw.numel()
    # Max-scale pg before squaring/Gram and accumulate ell in fp64 so extreme finite grads never form 0 * inf = NaN.
    pg_s_scale = safe_scale(pg.abs().amax(dim=tuple(range(batch, pg.ndim)), keepdim=True).to(scale_dt))
    pg_s = (pg.to(scale_dt) / pg_s_scale).to(work_dt)
    s2 = pg_s_scale.reshape(-1 if batch else ()).double().square()
    plr64 = cells["precond_lr"].to(torch.float64)
    for i, q in enumerate(qs):
        lb = state[f"lb{i}"]
        target = total / q.shape[-1]
        if q.ndim == 1 + batch:
            cov_s = (
                pg_s.square().sum(-1)
                if (ndim == 2 and i == 0)
                else _kron_flatten(pg_s, i, batch).square().sum(1 if batch else 0)
            )
            q = _psgd_diag_step_scaled(q, cov_s, target, s2, geo, plr64, lb, cells, work_dt, min_normal, _reduce_max)
        else:
            cov_s = _gram_left(pg_s) if (ndim == 2 and i == 0) else _gram_right(_kron_flatten(pg_s, i, batch))
            ell = lower_bound(
                _psgd_bound(cov_s, leaf, sub_dim, half_iters, 17 + i * 31).double() * s2 + target,
                lb,
                cells["lower_bound_beta"],
            )
            denom = ell.clamp_min(min_normal)
            step_cov = batch_view((plr64 * s2 / denom).to(work_dt), q)
            step_tgt = batch_view((plr64 * target / denom).to(work_dt), q)
            if geo == "qeq":
                q = q - (step_cov * (q @ cov_s) - step_tgt * q)
            elif geo in ("quad", "quad4p"):
                c = 0.5 if geo == "quad" else 1.0
                sc, st = c * step_cov, c * step_tgt
                p = q - (sc * (cov_s @ q) - st * q)
                p = p - (sc * (p @ cov_s) - st * p)
                q = 0.5 * (p + p.mT)
            elif geo == "pro4p":
                q = q - (step_cov * (cov_s @ q) - step_tgt * q)
                for pstep in range(cells["procrustes_steps"]):
                    q = procrustes_step3(
                        q,
                        max_step_size=cells["procrustes_max_step"],
                        counter=leaf.step,
                        subspace_dim=sub_dim,
                        half_iters=half_iters,
                        offset=101 + i * 31 + pstep * 7,
                    )
            else:
                q = q - (step_cov * (cov_s @ q) - step_tgt * q)
                q = procrustes_step2(
                    q,
                    max_step_size=cells["procrustes_max_step"],
                    counter=leaf.step,
                    subspace_dim=sub_dim,
                    half_iters=half_iters,
                    offset=101 + i * 31,
                )
        _store_kron_factor(state, i, q, batch, p_dtype, direct_p)


def _apply_kron_list(u, qs, ndim, batch, *, sqrt=False, use_cache=False):
    leaf_numel = u.numel() // u.shape[0] if batch else u.numel()
    # Apply dense matrix factors before diagonal factors: factors on distinct axes commute, and
    # trailing diagonal multiplies fuse into the matmul epilogue rather than a triton_mm prologue
    # (avoiding repeated K-loop vector loads and PyTorch 2.16 triton_mm prologue alignment crashes
    # when a diagonal axis length is not a multiple of 4).
    for i, q in enumerate(qs):
        if q.ndim == 1 + batch:
            continue
        if sqrt:
            u = along(u, i, q, transpose=False, batch=batch)
        elif use_cache:
            u = along(u, i, q, transpose=True, batch=batch)
        else:
            d = q.shape[-1]
            if d * d >= leaf_numel:
                # Q^T (Q u) costs 4 d N FLOPs and 0 scratch vs 2 d^3 + 2 d N for (Q^T Q) u.
                u = along(along(u, i, q, transpose=False, batch=batch), i, q, transpose=True, batch=batch)
            else:
                u = along(u, i, _gram_right(q), transpose=True, batch=batch)
    for i, q in enumerate(qs):
        if q.ndim == 1 + batch:
            view_shape = ([q.shape[0]] if batch else []) + [1] * ndim
            view_shape[i + batch] = -1
            factor = q if (sqrt or use_cache) else q.square()
            u = u * factor.view(view_shape)
    return u


def _kron_slots(group, param=None, init_getter=None, default_geometry="eq"):
    if param is None:
        return ()
    ndim = max(param.ndim, 1)
    cached = bool(group.get("cached")) and group.get("geometry", default_geometry) not in _PSGD_DIRECT_P
    init_fn = (lambda k: None) if init_getter is None else init_getter
    slots = [StateSlot(f"q{i}", init=init_fn(f"q{i}"), wide=True) for i in range(ndim)]
    slots.extend(StateSlot(f"lb{i}", init=init_fn(f"lb{i}")) for i in range(ndim))
    if cached:
        slots.extend(StateSlot(f"c{i}", init=init_fn(f"c{i}"), wide=True) for i in range(ndim))
    return tuple(slots)


def kronecker(update=kron_update, delayed=False, sqrt=False, default_geometry="eq"):
    """Precondition by the Kronecker product of factors' squares (or factors once when `sqrt=True` or direct P)."""
    getter = _group_init(lambda p, g, grp, dt: kron_init(p, g, grp, dt, default_geometry=default_geometry))

    @transform(
        lambda group, param=None: _kron_slots(group, param, getter, default_geometry),
        hyper=lambda group: h_kron(group, default_geometry),
        constants=lambda group: _kron_constants(group, default_geometry),
        cost=_kron_cost,
        whole=True,
    )
    def transformed(u, leaf, state, cells):
        batch = 1 if leaf.batched else 0
        ndim = u.ndim - batch
        source = u if cells["momentum_into_precond_update"] else promote(leaf.grad)
        if cells["tick"] and not delayed:
            update(source, leaf, state, cells, ndim)
        direct = sqrt or cells["direct_p"]
        use_cache = cells["use_cache"] and not direct
        qs = [_psgd_apply_factor(state[f"c{i}" if use_cache else f"q{i}"], cells["keep_narrow"]) for i in range(ndim)]
        out = _apply_kron_list(u.to(qs[0].dtype), qs, ndim, batch, sqrt=direct, use_cache=use_cache).to(u.dtype)
        if cells["tick"] and delayed:
            update(source, leaf, state, cells, ndim)
        if cells["adjust_lr"] is not None and ndim >= 2:
            out = out * _lr_scale(1, math.prod(u.shape[batch + 1 :]), cells["adjust_lr"])
        return out

    return transformed


def diag_init(param, grad, group, dtype, default_geometry="eq"):
    p_dtype = _psgd_precond_dtype(group, dtype)
    geo = group.get("geometry", default_geometry)
    scale = kron_scale(grad)
    if geo in _PSGD_DIRECT_P:
        scale = scale * scale
    made = {
        "q0": torch.full_like(param, scale, dtype=p_dtype),
        "lb0": torch.zeros((), dtype=torch.float64, device=param.device),
    }
    if group.get("cached") and geo not in _PSGD_DIRECT_P:
        made["c0"] = made["q0"].square()
    return made


def kron_update_diag(q, v, h, leaf, state, cells):
    """Unified diagonal Kronecker whitening factor update for all 6 PSGD geometries."""
    geo = cells["geometry"]
    p_dtype = q.dtype
    scale_dt = torch.float32 if p_dtype in (torch.bfloat16, torch.float16) else p_dtype
    work_dt = torch.float32 if p_dtype is torch.float16 else p_dtype
    min_normal = torch.finfo(work_dt).smallest_normal
    if work_dt is not p_dtype:
        q, v, h = q.to(work_dt), v.to(work_dt), h.to(work_dt)
    precond_lr = scalar(cells, "precond_lr", scale_dt)

    def reduce_fn(x):
        return leaf_max(x, leaf)

    if geo == "eq":
        t1, t2 = (q * h).square(), (v / _psgd_safe_q(q, min_normal)).square()
        return _psgd_diag_step(
            q, t1, t2, geo, precond_lr, state["lb0"], cells, scale_dt, work_dt, min_normal, reduce_fn
        ).to(p_dtype)
    pq = h * (q if cells["direct_p"] else q.square())
    pq_scale = safe_scale(leaf_max(pq.abs(), leaf).to(scale_dt))
    pq_s = (pq.to(scale_dt) / batch_view(pq_scale, pq)).to(work_dt)
    cov_s = pq_s.square()
    s2 = pq_scale.double().square()
    plr64 = cells["precond_lr"].to(torch.float64)
    return _psgd_diag_step_scaled(
        q, cov_s, 1.0, s2, geo, plr64, state["lb0"], cells, work_dt, min_normal, reduce_fn
    ).to(p_dtype)


def diagonal(update=kron_update_diag, delayed=False, sqrt=False, default_geometry="eq"):
    """One-dimensional case of `kronecker` on a shard."""
    getter = _group_init(lambda p, g, grp, dt: diag_init(p, g, grp, dt, default_geometry=default_geometry))

    def _diag_slots(group):
        slots = [StateSlot("q0", init=getter("q0"), wide=True), StateSlot("lb0", init=getter("lb0"))]
        if group.get("cached") and group.get("geometry", default_geometry) not in _PSGD_DIRECT_P:
            slots.append(StateSlot("c0", init=getter("c0"), wide=True))
        return tuple(slots)

    def whiten(u, leaf, state, cells):
        q0 = _psgd_factor(state["q0"], cells["keep_narrow"])
        p_dtype = q0.dtype
        work_dt = torch.float32 if p_dtype is torch.float16 else p_dtype
        source = (u if cells["momentum_into_precond_update"] else promote(leaf.grad)).to(work_dt)
        q = update(
            q0.to(work_dt),
            *probe(source, leaf, cells, sharded=True, rel_dtype=p_dtype),
            leaf,
            state,
            cells,
        ).to(p_dtype)
        store(state["q0"], q)
        if "c0" in state and not cells["direct_p"]:
            store(state["c0"], q.to(work_dt).square().to(p_dtype))

    @transform(
        _diag_slots,
        hyper=lambda group: h_kron(group, default_geometry),
        constants=lambda group: _kron_constants(group, default_geometry),
    )
    def transformed(u, leaf, state, cells):
        keep_narrow = cells["keep_narrow"]
        if cells["tick"] and not delayed:
            whiten(u, leaf, state, cells)
        if sqrt or cells["direct_p"]:
            factor = _psgd_apply_factor(state["q0"], keep_narrow)
        elif cells["use_cache"]:
            factor = _psgd_apply_factor(state["c0"], keep_narrow)
        else:
            factor = _psgd_apply_factor(state["q0"], keep_narrow).square()
        out = (u.to(factor.dtype) * factor).to(u.dtype)
        if cells["tick"] and delayed:
            whiten(u, leaf, state, cells)
        return out

    return transformed


class PSGDBase(Matrix):
    """The annealed preconditioner-update schedule of the PSGD family: the group ticks when the
    cumulative update probability crosses an integer, and reads its cache while the probability is low."""

    def _normalize_group(self, group):
        super()._normalize_group(group)
        if "precond_dtype" in group:
            group["precond_dtype"] = _normalize_precond_dtype(group["precond_dtype"])

    def prepare(self, group):
        super().prepare(group)
        group.setdefault("cumulative_prob", 0.0)
        group.setdefault("tick", False)
        group.setdefault("use_cache", False)
        group.setdefault("update_count", 0)
        group.setdefault("balance_tick", True)

    def advance(self, group):
        prob = _annealed_value(group["max_prob"], group["min_prob"], group["decay"], group["step"], group["flat_start"])
        before = group.get("cumulative_prob", 0.0)
        group["cumulative_prob"] = before + prob
        group["tick"] = int(group["cumulative_prob"]) > int(before)
        group["use_cache"] = bool(group["cached"] and prob < 0.5)
        bal_every = group.get("balance_every", 1)
        if group["tick"]:
            cnt = group.get("update_count", 0) + 1
            group["update_count"] = cnt
            group["balance_tick"] = cnt % bal_every == 0
        else:
            group["balance_tick"] = False


class PSGDKron(PSGDBase):
    """Unified Kronecker-whitening PSGD (eq, q0.5eq1.5/PRO, qeq, quad, quad4p, pro4p) supporting
    standard EMA (`momentum='ema'`) and online-debiased Nesterov EMA (`momentum='online_ema'`),
    `max_skew` + `max_size_triangular` factor selection, `precond_dtype`, subspace spectral-norm
    bounds, relative damping, annealed `precond_lr`, and `adjust_lr='inv_sqrt_in'` scaling."""

    default_geometry = "eq"
    sqrt = False
    default_momentum: Literal["ema", "online_ema"] = "ema"

    def __init__(
        self,
        params: Any,
        lr: float = 0.001,
        beta: float | None = None,
        betas: tuple[float, float] | None = None,
        weight_decay: float = 0.0,
        momentum: Literal["ema", "online_ema"] | None = None,
        nesterov: bool = False,
        geometry: str | None = None,
        max_size_triangular: int | float = 2048,
        min_ndim_triangular: int = 2,
        max_skew: float | None = None,
        memory_save_mode: str | None = None,
        momentum_into_precond_update: bool = True,
        delayed: bool = False,
        cached: bool = False,
        exp_avg_input: bool = True,
        precond_dtype: torch.dtype | str | None = None,
        lower_bound_beta: float = 0.9,
        dampening: float = 1e-9,
        relative_damping: float | None = _F32_EPS,
        subspace_dim: int | None = 0,
        precond_update_power_iterations: int = 2,
        precond_lr: float = 0.1,
        precond_lr_min: float | None = None,
        precond_lr_decay: float = 1.0,
        procrustes_max_step: float | None = None,
        procrustes_steps: int | None = None,
        balance_every: int = 1,
        max_prob: float = 1.0,
        min_prob: float = 0.03,
        decay: float = 0.999,
        flat_start: int = 1000,
        adjust_lr: Literal["inv_sqrt_in"] | None = None,
        update_clipping: str | Callable[..., Any] | None = "trust_region_clip",
        **options: Any,
    ) -> None:
        if beta is not None and betas is not None:
            raise ValueError("pass either beta or betas, not both")
        momentum = self.default_momentum if momentum is None else momentum
        if momentum not in ("ema", "online_ema"):
            raise ValueError(f"invalid momentum={momentum!r}; expected 'ema' or 'online_ema'")
        geometry = self.default_geometry if geometry is None else geometry
        if geometry not in _PSGD_GEOMETRIES:
            raise ValueError(f"invalid PSGD geometry={geometry!r}; expected one of {_PSGD_GEOMETRIES}")
        _check_memory_save_mode(memory_save_mode)
        _resolve_procrustes_steps(geometry, procrustes_steps)
        _check_lr_scale(adjust_lr, (None, "inv_sqrt_in"))
        precond_dtype = _normalize_precond_dtype(precond_dtype)
        if self.sqrt or geometry in _PSGD_DIRECT_P:
            cached = False
        defaults = arguments(locals(), "update_clipping", "beta", "betas")
        if betas is not None:
            b_tuple = tuple(betas)
            if len(b_tuple) != 2:
                raise ValueError(f"invalid betas={betas!r}; expected a 2-tuple")
            defaults["betas"] = b_tuple
        else:
            defaults["beta"] = 0.9 if beta is None else beta
        super().__init__(params, defaults, update_clipping=update_clipping, **options)

    def bodies(self, defaults):
        if defaults["exp_avg_input"]:
            head = (
                online_ema(defaults["nesterov"])
                if defaults["momentum"] == "online_ema"
                else (nesterov_ema if defaults["nesterov"] else exp_avg),
            )
        else:
            head = ()
        delayed, geo = defaults["delayed"], defaults["geometry"]
        return {
            "matrix": head + (kronecker(kron_update, delayed, sqrt=self.sqrt, default_geometry=geo),),
            "vector": head + (diagonal(kron_update_diag, delayed, sqrt=self.sqrt, default_geometry=geo),),
        }


class PSGDPRO(PSGDKron):
    """PSGDPRO: PSGDKron preset with the Q0.5EQ1.5 (PRO) factor update."""

    default_geometry = "q0.5eq1.5"


class QSGD(PSGDPRO):
    """QSGD: PSGDPRO applying each symmetric Kronecker factor Q once (Q * u ≈ P^(1/2) * u) instead of P = Q^T Q."""

    sqrt = True


_NS4_DEFAULTS: dict[str, Any] = {
    "lr": 7e-4,
    "beta": 0.95,
    "weight_decay": 0.3,
    "momentum": "online_ema",
    "nesterov": True,
    "max_skew": 1.0,
    "relative_damping": None,
    "subspace_dim": None,
    "precond_lr": 0.5,
    "precond_lr_min": 0.1,
    "precond_lr_decay": 0.999,
    "balance_every": 100,
    "min_prob": 0.05,
    "update_clipping": amp_clip(1.0, 2.5),
}


class PSGDNS4(PSGDKron):
    """PSGDKron preset matching lixilinx/psgd_torch NS4 defaults (online Nesterov EMA, `max_skew=1.0`,
    finite `max_size_triangular=2048`, auto relative damping/subspace dim, annealed `precond_lr`,
    and `amp_clip(1.0, 2.5)`)."""

    default_geometry = "q0.5eq1.5"

    def __init__(self, params: Any, **kwargs: Any) -> None:
        merged = {**_NS4_DEFAULTS, **kwargs}
        if merged.get("betas") is not None:
            merged.pop("beta", None)
        super().__init__(params, **merged)


class PSGDQuad(PSGDNS4):
    """PSGDNS4 with the symmetric SPD quadratic factor update (`geometry='quad'`)."""

    default_geometry = "quad"


# ---- PSGD LRA (one low-rank plus diagonal preconditioner per leaf)


def _lra_rank(group):
    if group.get("rank") is not None:
        return group["rank"]
    if "_lra_rank" in group:
        return group["_lra_rank"]
    return max(1, round(math.log2(max(1, sum(p.numel() for p in group["params"])))))


def lra_init(param, grad, group, dtype):
    numel = grad.numel()
    rank = _lra_rank(group)
    if grad.is_meta:
        return {
            "U": torch.empty(numel, rank, dtype=dtype, device=grad.device),
            "V": torch.empty(numel, rank, dtype=dtype, device=grad.device),
            "d": torch.empty(numel, dtype=dtype, device=grad.device),
        }
    pc = group.get("param_count")
    if pc is None:
        pc = group.get("_lra_param_count")
    if pc is None:
        pc = sum(p.numel() for p in group["params"])
    scale = (max(pc, 1) * (rank + 10)) ** -0.5
    return {
        "U": hash_normal(torch.empty(numel, rank, dtype=dtype, device=grad.device), torch.tensor(1, device=grad.device))
        * scale,
        "V": hash_normal(torch.empty(numel, rank, dtype=dtype, device=grad.device), torch.tensor(2, device=grad.device))
        * scale,
        "d": torch.full((numel,), kron_scale(grad), dtype=dtype, device=grad.device),
    }


def _lra_mv(mat, vec, batched):
    return torch.bmm(mat, vec.unsqueeze(-1)).squeeze(-1) if batched else mat @ vec


def lra_precondition(U, V, d, g):
    dg = d * g
    batched = dg.ndim == 2
    new = dg + _lra_mv(U, _lra_mv(V.mT, dg, batched), batched)
    return d * (new + _lra_mv(V, _lra_mv(U.mT, new, batched), batched))


def lra_update(g, leaf, state, cells, precond_u):
    """One low-rank plus diagonal PSGD update step; `d` moves by the step it stores."""
    dtype = g.dtype
    batched = leaf.batched
    eps_val = scalar(cells, "eps", dtype)
    U, V, d = promote(state["U"]), promote(state["V"]), promote(state["d"])
    u_sq = U.double().square().sum(dim=(-2, -1))
    v_sq = V.double().square().sum(dim=(-2, -1))
    valid_uv = (u_sq > 0) & (v_sq > 0) & torch.isfinite(u_sq) & torch.isfinite(v_sq)
    safe_u_sq = torch.where(valid_uv, u_sq, torch.ones_like(u_sq))
    safe_v_sq = torch.where(valid_uv, v_sq, torch.ones_like(v_sq))
    raw_balance = (0.25 * (safe_u_sq.log() - safe_v_sq.log())).exp().to(dtype)
    balance = torch.where(
        valid_uv & torch.isfinite(raw_balance) & (raw_balance > 0), raw_balance, torch.ones_like(raw_balance)
    )
    bal_uv = batch_view(balance, U)
    U, V = U / bal_uv, V * bal_uv
    v, h = probe(g, leaf, cells)
    dh = d * h
    qh = dh + _lra_mv(U, _lra_mv(V.mT, dh, batched), batched)
    ph = qh + _lra_mv(V, _lra_mv(U.mT, qh, batched), batched)
    rank = U.shape[-1]
    eye = torch.eye(rank, dtype=dtype, device=g.device)
    ipvtu = (eye.unsqueeze(0) + torch.bmm(V.mT, U)) if batched else (eye + V.mT @ U)
    lu, pivots = torch.linalg.lu_factor(ipvtu)
    d_safe = torch.where(d.abs() >= eps_val, d, torch.where(d >= 0, eps_val, -eps_val))
    invqtv = v / d_safe
    invqtv = invqtv - _lra_mv(
        V,
        torch.linalg.lu_solve(lu, pivots, _lra_mv(U.mT, invqtv, batched).unsqueeze(-1), adjoint=True).squeeze(-1),
        batched,
    )
    invpv = _lra_mv(
        U, torch.linalg.lu_solve(lu, pivots, _lra_mv(V.mT, invqtv, batched).unsqueeze(-1)).squeeze(-1), batched
    )
    inverse = invqtv - invpv
    nabla = d.square() * ph * h - v * inverse
    a0, a1, b0, b1 = d * ph, v, inverse / d_safe, h
    # Max-scaled hypot in compute dtype so extreme finite gradients (e.g. 1e20) stay finite without fp64 vectors.
    sa = safe_scale(torch.maximum(a0.abs().amax(dim=-1, keepdim=True), a1.abs().amax(dim=-1, keepdim=True)))
    sb = safe_scale(torch.maximum(b0.abs().amax(dim=-1, keepdim=True), b1.abs().amax(dim=-1, keepdim=True)))
    da = torch.hypot(a0 / sa, a1 / sa)
    db = torch.hypot(b0 / sb, b1 / sb)
    denom_d = ((da * db).amax(dim=-1, keepdim=True).double() * sa.double() * sb.double()).clamp_min(cells["eps"])
    step = (cells["precond_lr"] / denom_d).to(dtype)
    store(state["d"], d - step * nabla)
    a, b = qh, invqtv
    factor = V if precond_u else U
    atv, btv = _lra_mv(factor.mT, a, batched), _lra_mv(factor.mT, b, batched)
    atvvt, btvvt = _lra_mv(factor, atv, batched), _lra_mv(factor, btv, batched)
    denom_uv = (
        _scaled_norm(a, dim=-1, keepdim=True).double() * _scaled_norm(atvvt, dim=-1, keepdim=True).double()
        + _scaled_norm(b, dim=-1, keepdim=True).double() * _scaled_norm(btvvt, dim=-1, keepdim=True).double()
    ).clamp_min(cells["eps"])
    precond_step = (cells["precond_lr"] / denom_uv).to(dtype).unsqueeze(-1)
    if precond_u:
        atv_i = torch.bmm(atv.unsqueeze(1), ipvtu).squeeze(1) if batched else (atv @ ipvtu)
        btv_i = torch.bmm(btv.unsqueeze(1), ipvtu).squeeze(1) if batched else (btv @ ipvtu)
        a_upd = a.unsqueeze(-1) * atv_i.unsqueeze(-2)
        b_upd = b.unsqueeze(-1) * btv_i.unsqueeze(-2)
        store(state["U"], U + precond_step * (b_upd - a_upd))
    else:
        v_atv = _lra_mv(V, atv, batched)
        v_btv = _lra_mv(V, btv, batched)
        a_upd = (a + v_atv).unsqueeze(-1) * atv.unsqueeze(-2)
        b_upd = (b + v_btv).unsqueeze(-1) * btv.unsqueeze(-2)
        store(state["V"], V + precond_step * (b_upd - a_upd))
    store(state["V" if precond_u else "U"], V if precond_u else U)


def _lra_cost(param, group):
    r = (
        PSGDLRA.rank_of(group)
        if "params" in group
        else (group["rank"] if group.get("rank") is not None else max(1, round(math.log2(max(param.numel(), 1)))))
    )
    return param.numel() * max(r, 1)


def _h_lra(group):
    checked("flat_start", group["flat_start"], 0.0)
    checked("min_prob", group["min_prob"], 0.0, 1.0)
    checked("max_prob", group["max_prob"], 0.0, 1.0)
    checked("decay", group["decay"], 0.0, 1.0, low_open=True)
    if group.get("rank") is not None:
        count("rank", group["rank"])
    return {
        "precond_lr": checked("precond_lr", group["precond_lr"], 0.0, low_open=True),
        "dampening": checked("dampening", group["dampening"]),
        "eps": eps(group),
    }


def _lra_constants(group):
    return {
        "tick": bool(group.get("tick", True)),
        "momentum_into_precond_update": bool(group.get("momentum_into_precond_update", True)),
        "precond_u": bool(group.get("precond_u", False)),
    }


@transform(hyper=_h_lra)
def _lra_scalar(u, leaf, state, cells):
    return u


def psgd_lra(delayed):
    getter = _group_init(lra_init)
    slots = tuple(StateSlot(k, init=getter(k), wide=True) for k in ("U", "V", "d"))

    @transform(slots, hyper=_h_lra, constants=_lra_constants, cost=_lra_cost, whole=True)
    def transformed(u, leaf, state, cells):
        flat_dim = 1 if leaf.batched else 0
        g = u.flatten(flat_dim)
        source = g if cells["momentum_into_precond_update"] else promote(leaf.grad).flatten(flat_dim)
        if cells["tick"] and not delayed:
            lra_update(source, leaf, state, cells, cells["precond_u"])
        out = lra_precondition(promote(state["U"]), promote(state["V"]), promote(state["d"]), g)
        if cells["tick"] and delayed:
            lra_update(source, leaf, state, cells, cells["precond_u"])
        return out.view_as(u)

    return transformed


class PSGDLRA(PSGDBase):
    """PSGDLRA: one low-rank plus diagonal preconditioner per leaf, rank log2 of the group's parameter
    count unless given (fixed at the group's first step), factors U and V updated in turn; 0-D scalars
    bypass `lu_factor`."""

    def __init__(
        self,
        params: Any,
        lr: float = 0.001,
        beta: float = 0.9,
        weight_decay: float = 0.0,
        eps: float = 1e-8,
        rank: int | None = None,
        momentum_into_precond_update: bool = True,
        delayed: bool = False,
        exp_avg_input: bool = True,
        dampening: float = 1e-9,
        precond_lr: float = 0.1,
        max_prob: float = 1.0,
        min_prob: float = 0.03,
        decay: float = 0.999,
        flat_start: int = 1000,
        update_clipping: str | Callable[..., Any] | None = "trust_region_clip",
        **options: Any,
    ) -> None:
        defaults = arguments(locals(), "update_clipping")
        defaults["cached"] = False
        super().__init__(params, defaults, update_clipping=update_clipping, **options)

    def bodies(self, defaults):
        head = (exp_avg,) if defaults["exp_avg_input"] else ()
        return {"matrix": head + (psgd_lra(defaults["delayed"]),), "vector": head + (_lra_scalar,)}

    @staticmethod
    def rank_of(group):
        return (
            group["rank"]
            if group.get("rank") is not None
            else max(1, round(math.log2(max(1, sum(p.numel() for p in group["params"])))))
        )

    def route(self, param, group):
        return "matrix" if param.ndim >= 1 else "vector"

    def prepare(self, group):
        super().prepare(group)
        group.setdefault("precond_step", -1)
        group.setdefault("precond_u", False)
        if group.get("param_count") is None:
            group.setdefault("_lra_param_count", sum(p.numel() for p in group["params"]))
        if group.get("rank") is None:
            group.setdefault("_lra_rank", self.rank_of(group))

    def advance(self, group):
        super().advance(group)
        if group["tick"]:
            group["precond_step"] = group.get("precond_step", -1) + 1
        group["precond_u"] = bool(group.get("precond_step", 0) % 2)
        self.prepare(group)


# ---- LATHER: Kron whitening factors with an interchangeable inner optimizer in their eigenbases


def _lather_frame_init(param, grad, group, dtype):
    made = kron_init(param, grad, group, dtype, default_geometry="eq")
    ndim = max(param.ndim, 1)
    for i in range(ndim):
        q = made.get(f"q{i}")
        made[f"b{i}"] = basis(q.T @ q) if q is not None and q.ndim == 2 else None
    return param.to(dtype) if not param.is_meta else torch.empty_like(param, dtype=dtype), made


def lather_project(x, state, ndim, back, batch=0):
    """Into each factor's eigenbasis (x B along the dimension) or back out of it (x B^T)."""
    for i in range(ndim):
        b = state.get(f"b{i}")
        if b is not None:
            x = along(x, i, promote(b), transpose=not back, batch=batch)
    return x


def lather_rotate(state, ndim, floor, transport=(), batch=0, keep_narrow=False):
    """One lifted QR power iteration on Q^T Q per factor (reusing `refine`), transporting inner
    state declared in `transport` (`"linear"` linearly and `"rms"` via squared overlaps)."""
    items = tuple(transport.items()) if isinstance(transport, dict) else tuple(transport)
    for i in range(ndim):
        old = state.get(f"b{i}")
        if old is None:
            continue
        q, old = _psgd_apply_factor(state[f"q{i}"], keep_narrow), promote(old)
        new = refine(_gram_right(q).to(old.dtype), old, floor.to(old.dtype))
        _transport_axis(state, i, old.mT @ new, items, transport_rms=True, batch=batch)
        store(state[f"b{i}"], new)


def lather(inner=adam):
    def step_fn(u, leaf, state, cells, inner_fn, inner_state, transport):
        batch = 1 if leaf.batched else 0
        ndim = u.ndim - batch
        projected = lather_project(u, state, ndim, back=False, batch=batch)
        update = inner_fn(
            projected,
            leaf._replace(grad=projected, clock=leaf.clock - 1, stats=_EMPTY_STATS),
            inner_state,
            cells,
        )
        update = lather_project(update, state, ndim, back=True, batch=batch)
        if cells["tick"]:
            if cells["momentum_into_precond_update"]:
                linear_keys = [k for k, kind in transport if kind == "linear" and k in state]
                linear_key = "exp_avg" if "exp_avg" in linear_keys else (linear_keys[0] if linear_keys else None)
                source = (
                    lather_project(promote(state[linear_key]), state, ndim, back=True, batch=batch)
                    if linear_key is not None
                    else u
                )
            else:
                source = promote(leaf.grad)
            kron_update(source, leaf, state, cells, ndim)
            lather_rotate(
                state,
                ndim,
                scalar(cells, "eps", u.dtype),
                transport=transport,
                batch=batch,
                keep_narrow=cells["keep_narrow"],
            )
        return update

    return _framed(
        inner,
        frame_slots=lambda g, p=None: (
            _kron_slots(g, p, default_geometry="eq")
            + tuple(StateSlot(f"b{i}", wide=True) for i in range(max(p.ndim, 1) if p is not None else 0))
        ),
        frame_key_names=lambda ndim: frozenset(f"{prefix}{i}" for i in range(ndim) for prefix in ("q", "lb", "c", "b")),
        frame_hyper=lambda g: {**h_kron(g), "eps": eps(g)},
        frame_constants=_kron_constants,
        frame_init=_lather_frame_init,
        step_fn=step_fn,
        cost=_kron_cost,
    )


def seeded(inner=adam):
    """Wrap an elementwise transform so its first step only seeds (matching LATHER's 1-D leaves)."""

    @transform(
        lambda group, param=None: resolve_slots(inner, group, param),
        hyper=lambda group: inner.hyper(group),
        constants=lambda group: constants_of(inner, group),
        stage=getattr(inner, "stage", "direction"),
        whole=bool(getattr(inner, "whole", False)),
        seeds=True,
        reads_param=lambda g: reads_param_of(inner, g),
        reads=lambda group: reads_of(inner, group),
        cost=getattr(inner, "cost", None),
        tags=tuple(getattr(inner, "tags", ())),
        wd_commit=getattr(inner, "wd_commit", "none"),
    )
    def wrapped(u, leaf, state, cells):
        return inner(u, leaf._replace(clock=leaf.clock - 1), state, cells)

    return wrapped


class LATHER(PSGDBase):
    """LATHER: PSGD Kron whitening factors whose eigenbases carry an interchangeable inner optimizer
    (Adam by default), as SOAP carries one in Shampoo's; the first gradient seeds the factors."""

    inner = staticmethod(adam)

    def bodies(self, defaults):
        inner = getattr(self, "_inner", self.inner)
        return {"matrix": (lather(inner),), "vector": (seeded(inner),)}

    def __init__(
        self,
        params: Any,
        lr: float = 0.001,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        max_size_triangular: int | float = 2048,
        min_ndim_triangular: int = 2,
        memory_save_mode: str | None = None,
        momentum_into_precond_update: bool = True,
        precond_dtype: torch.dtype | str | None = None,
        lower_bound_beta: float = 0.9,
        dampening: float = 1e-9,
        relative_damping: float | None = _F32_EPS,
        subspace_dim: int | None = 0,
        precond_update_power_iterations: int = 2,
        precond_lr: float = 0.1,
        max_prob: float = 1.0,
        min_prob: float = 0.03,
        decay: float = 0.999,
        flat_start: int = 1000,
        update_clipping: str | Callable[..., Any] | None = "trust_region_clip",
        inner: Callable[..., Any] | None = None,
        **options: Any,
    ) -> None:
        defaults = arguments(locals(), "update_clipping", "inner")
        defaults["cached"] = False
        defaults["precond_dtype"] = _normalize_precond_dtype(precond_dtype)
        self._inner = self.inner if inner is None else inner
        super().__init__(params, defaults, update_clipping=update_clipping, **options)


# ---- SUDS: an inner optimizer in the Householder eigenbasis of a rank-one Fisher estimate


def _unit(v, eps=1e-12):
    norm = _scaled_norm(v, dim=-1, keepdim=True)
    return v / torch.where(norm > eps, norm, torch.full_like(norm, eps))


def _suds_frame_init(param, grad, group, dtype):
    g = grad.to(dtype).flatten()
    return g, {"fisher": _unit(g, 1e-8)}


def _householder_prep(v, eps=1e-12):
    """Prepare implicit reflection constants for `H = I - 2 w w^T` with `w = unit(e1 - unit(v))`
    without allocating full-parameter `e1` or `w` buffers."""
    v_unit = _unit(v, eps)
    u0 = 1.0 - v_unit[..., :1]
    if v_unit.dtype is not torch.float64:
        rest_sq = v_unit[..., 1:].to(torch.float64).square().sum(-1, keepdim=True)
        u_norm = (u0.to(torch.float64).square() + rest_sq).sqrt().to(v_unit.dtype)
    else:
        rest_sq = v_unit[..., 1:].square().sum(-1, keepdim=True)
        u_norm = (u0.square() + rest_sq).sqrt()
    denom = torch.where(u_norm > eps, u_norm, torch.full_like(u_norm, eps))
    return v_unit, u0, 2.0 / (denom * denom)


def _householder_reflect(x, v_unit, u0, inv_u_sq):
    """Apply `(I - 2 w w^T) x` implicitly from `(v_unit, u0 = 1 - v0, 2 / ||e1 - v||^2)`."""
    dot = x[..., :1] * u0 - (x[..., 1:] * v_unit[..., 1:]).sum(-1, keepdim=True)
    gamma = inv_u_sq * dot
    return torch.cat((x[..., :1] - gamma * u0, x[..., 1:] + gamma * v_unit[..., 1:]), dim=-1)


def suds(inner=adam):
    def step_fn(u, leaf, state, cells, inner_fn, inner_state, transport):
        g = u.flatten(1) if leaf.batched else u.flatten()
        v = promote(state["fisher"])
        v_unit, u0, inv_u_sq = _householder_prep(v)
        rotated = _householder_reflect(g, v_unit, u0, inv_u_sq)
        update = inner_fn(
            rotated,
            leaf._replace(grad=rotated, clock=leaf.clock - 1, stats=_EMPTY_STATS),
            inner_state,
            cells,
        )
        update = _householder_reflect(update, v_unit, u0, inv_u_sq)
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

    return _framed(
        inner,
        frame_slots=(StateSlot("fisher", wide=True),),
        frame_hyper=lambda g: {"precond_lr": checked("precond_lr", g["precond_lr"])},
        frame_constants=lambda g: {},
        frame_init=_suds_frame_init,
        step_fn=step_fn,
    )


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
        params: Any,
        lr: float = 0.0025,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        precond_lr: float = 1e-2,
        inner: Callable[..., Any] | None = None,
        **options: Any,
    ) -> None:
        self._inner = self.inner if inner is None else inner
        super().__init__(params, arguments(locals(), "inner"), **options)

    def route(self, param, group):
        return "matrix"


# ---- Polar directions after a momentum: AdaMuon, NorMuon, PolarGrad and Aurora


@transform((StateSlot("rms", wide=True, transport="rms"),), hyper=h_beta2, tags=("palm",), whole=True)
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


def _row_ms_init(param, grad, group, dtype):
    return torch.zeros((param.shape[0], 1), dtype=dtype, device=param.device)


def _row_ms_normalize(ortho, v_sel, omb2, eps_val, *, add_eps=False):
    v_next = v_sel.lerp(ortho.square().mean(dim=-1, keepdim=True), omb2)
    o_norm = _scaled_norm(ortho, dim=(-2, -1), keepdim=True)
    denom = (v_next.sqrt() + eps_val) if add_eps else v_next.sqrt().clamp_min(eps_val)
    out = ortho / denom
    out_norm = _scaled_norm(out, dim=(-2, -1), keepdim=True).clamp_min(eps_val)
    return out * (o_norm / out_norm), v_next


@transform((StateSlot("row_ms", init=_row_ms_init, wide=True),), hyper=h_beta2, tags=("palm",), whole=True)
def normuon(u, leaf, state, cells):
    """NorMuon after the momentum: the Newton-Schulz factor divided by a raw EMA of its own row mean
    square, then rescaled to the factor's norm and by sqrt(max(1, rows / cols))."""
    dtype = u.dtype
    flat_dim = 2 if leaf.batched else 1
    o = newton_schulz(u.flatten(flat_dim), dtype=_ns_dtype(leaf, u))
    out, ms = _row_ms_normalize(o, promote(state["row_ms"]), scalar(cells, "omb2", dtype), scalar(cells, "eps", dtype))
    store(state["row_ms"], ms)
    return (out * _lr_scale(o.shape[-2], o.shape[-1], "muon_aspect")).view_as(u)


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
    return (out * _lr_scale(rows, cols, "muon_aspect")).view_as(u)


# ---- Parameters kept on a manifold: Oblique, SpEL, row/spectral constraints, and Mano


def _row_norm(x, flat_dim=1):
    return _scaled_norm(x.flatten(flat_dim), dim=-1, keepdim=True)


def _row_norm_init(param, grad, group, dtype):
    if param.ndim < 2:
        return None
    if param.is_meta:
        return torch.empty((param.shape[0], 1), dtype=dtype, device=param.device)
    if isinstance(param, DTensor):
        lay = layout(param)
        leaf_ref = Leaf(
            param,
            grad,
            None,
            None,
            lay.shard_groups,
            param.numel(),
            0,
            False,
            _EMPTY_STATS,
            lay.dim0_groups,
            tuple(param.shape),
        )
        raw_p = local(param).detach().to(dtype)
        rn = leaf_row_norm(raw_p.flatten(1), leaf_ref) if param.numel() else raw_p.new_zeros((raw_p.shape[0], 1))
        target_pl = [pl if (is_shard(pl) and pl.dim == 0) else Replicate() for pl in param.placements]
        return DTensor.from_local(
            rn, param.device_mesh, target_pl, run_check=False, shape=(param.shape[0], 1), stride=(1, 1)
        )
    p = param.detach().to(dtype)
    return _row_norm(p, flat_dim=1) if p.numel() else p.new_zeros((p.shape[0], 1))


def _row_constraint(name, radius, eps_in, *, ball):
    eps_f = checked("eps", eps_in, low=0.0, low_open=True)
    cap_f = None if radius is None else checked("max_norm" if ball else "radius", radius)
    slots = (StateSlot("init_row_norm", init=_row_norm_init, wide=True),) if cap_f is None else ()

    @transform(slots, stage="retract")
    def constraint(p, leaf, state, cells):
        min_ndim = 3 if leaf.batched else 2
        row_dim = 1 if leaf.batched else 0
        if p.ndim < min_ndim or p.shape[row_dim] == 0:
            return p
        flat = p.flatten(2 if leaf.batched else 1)
        cap = promote(state["init_row_norm"]) if cap_f is None else cap_f
        scale = cap / leaf_row_norm(flat, leaf).clamp_min(eps_f)
        return (flat * (scale.clamp_max(1.0) if ball else scale)).view_as(p)

    constraint.__name__ = name
    return constraint


def row_ball(max_norm: float | None = None, eps: float = 1e-12) -> Callable[..., Any]:
    """Post-commit per-row L2 ball projection `||W_i||_2 <= max_norm` (initial row norms
    when `max_norm` is `None`). Exact under `Shard(0)`, `Shard(1)`, 2D sharding, and batched chains."""
    return _row_constraint("row_ball", max_norm, eps, ball=True)


def row_sphere(radius: float | None = None, eps: float = 1e-12) -> Callable[..., Any]:
    """Post-commit per-row L2 sphere projection `||W_i||_2 = radius` (initial row norms
    when `radius` is `None`). Exact under `Shard(0)`, `Shard(1)`, 2D sharding, and batched chains."""
    return _row_constraint("row_sphere", radius, eps, ball=False)


def spectral_ball(max_norm: float | None = None, power_iterations: int = 8, eps: float = 1e-12) -> Callable[..., Any]:
    """Post-commit spectral-norm cap `sigma_max(W) <= max_norm` (initial estimated
    spectral norm when `max_norm` is `None`) via max-scaled power iteration."""
    iters = count("power_iterations", power_iterations)
    eps_f = checked("eps", eps, low=0.0, low_open=True)
    cap_f = None if max_norm is None else checked("max_norm", max_norm)

    def _spectral_init(param, grad, group, dtype):
        if param.ndim < 2:
            return None
        if param.is_meta:
            return torch.empty((), dtype=dtype, device=param.device)
        p = param.detach().to(dtype)
        sigma = max_singular_value(p.flatten(1), max(iters, 16)) if p.numel() else p.new_zeros(())
        return sigma.reshape(())

    slots = (StateSlot("init_spectral", init=_spectral_init, wide=True),) if cap_f is None else ()

    @transform(slots, whole=True, stage="retract")
    def spectral_ball(p, leaf, state, cells):
        min_ndim = 3 if leaf.batched else 2
        if p.ndim < min_ndim or p.numel() == 0:
            return p
        cap = promote(state["init_spectral"]) if cap_f is None else cap_f
        sigma = max_singular_value(p.flatten(2 if leaf.batched else 1), iters)
        return p * batch_view((cap / sigma.clamp_min(eps_f)).clamp_max(1.0), p)

    return spectral_ball


def _mano_axis(pf, uf, d, eps_val):
    p_unit = pf / _scaled_norm(pf, dim=d, keepdim=True).clamp_min(eps_val)
    su = safe_scale(uf.abs().amax(dim=d, keepdim=True))
    us = uf / su
    tangent = us - (us * p_unit).sum(dim=d, keepdim=True) * p_unit
    out = tangent / _scaled_norm(tangent, dim=d, keepdim=True).clamp_min(eps_val / su)
    return out * (0.2 * math.sqrt(uf.shape[d]))


@transform(hyper=lambda group: {"eps": eps(group)}, whole=True, reads_param=True)
def mano(u, leaf, state, cells):
    """Mano (arXiv:2601.23000): project momentum onto the tangent space of the alternating column/row
    unit sphere and normalize along that axis, rescaled to RMS 0.2."""
    p, dtype = promote(leaf.param), u.dtype
    if p.ndim < (3 if leaf.batched else 2):
        return u
    d0 = 1 if leaf.batched else 0
    pf, uf = p.flatten(d0 + 1), u.flatten(d0 + 1)
    eps_val = scalar(cells, "eps", dtype)
    use_col = batch_view(((leaf.step - 1) & 1) == 0, uf)
    return torch.where(use_col, _mano_axis(pf, uf, d0, eps_val), _mano_axis(pf, uf, d0 + 1, eps_val)).view_as(u)


@transform(
    hyper=lambda group: {"eps": checked("eps", group.get("eps", 1e-8), 0.0, low_open=True)},
    stage="commit",
)
def oblique(u, leaf, state, cells):
    """ObliqueAdam: make the update tangent to each column's sphere (flattened to `(rows, rest)`),
    apply the decoupled step, and project each column back onto the unit sphere. Exact under `Shard(0)`
    and extreme finite scales, packing dim-0 dot products into a single collective for non-fp64."""
    p, dtype = promote(leaf.param), u.dtype
    if p.ndim < (3 if leaf.batched else 2):
        return p * decay_scale(cells, p.dtype) - scalar(cells, "lr", p.dtype) * u.to(p.dtype)
    flat_dim = 2 if leaf.batched else 1
    w, v, eps_val = p.flatten(flat_dim), u.flatten(flat_dim), scalar(cells, "eps", dtype)
    if dtype is not torch.float64:
        wd, vd = w.to(torch.float64), v.to(torch.float64)
        wv, ww = leaf_sums_dim0((wd * vd, wd * wd), leaf)
        coeff = (wv / torch.maximum(ww, cells["eps"])).to(dtype)
        tangent = v - w * coeff
    else:
        sw_safe = safe_scale(leaf_max_dim0(w.abs(), leaf).clamp_min(0.0))
        sv_safe = safe_scale(leaf_max_dim0(v.abs(), leaf).clamp_min(0.0))
        ws, vs = w / sw_safe, v / sv_safe
        eps_scaled = eps_val / sw_safe / sw_safe
        wv, ww = leaf_sums_dim0((ws * vs, ws * ws), leaf)
        tangent = (vs - ws * (wv / torch.maximum(ww, eps_scaled))) * sv_safe
    lr = scalar(cells, "lr", dtype)
    moved = w * decay_scale(cells, dtype) - lr * tangent
    col_norm = leaf_col_norm(moved, leaf).clamp_min(eps_val)
    return (moved / col_norm).view_as(p)


@transform(whole=True, stage="commit")
def spel(u, leaf, state, cells):
    """SpEL (arXiv:2601.21487): the EMA's unscaled Newton-Schulz factor, the decoupled step, and the
    parameter projected back onto the Stiefel manifold by the same iteration."""
    p, dtype = promote(leaf.param), u.dtype
    if p.ndim < (3 if leaf.batched else 2):
        return p * decay_scale(cells, p.dtype) - scalar(cells, "lr", p.dtype) * u.to(p.dtype)
    flat_dim = 2 if leaf.batched else 1
    ns_dtype = _ns_dtype(leaf, u)
    lr = scalar(cells, "lr", dtype)
    moved = p * decay_scale(cells, dtype) - lr * newton_schulz(u.flatten(flat_dim), dtype=ns_dtype).view_as(p)
    return newton_schulz(moved.flatten(flat_dim), dtype=wide(p.dtype)).view_as(p)


# ---- Shampoo (arXiv:1802.09568): cumulative Grams, inverse fourth roots


def h_shampoo(group):
    count("precondition_frequency", group["precondition_frequency"])
    count("max_precond_dim", group["max_precond_dim"])
    return {}


def shampoo_init(param, grad, group, dtype):
    init_val = eps(group) ** -0.25
    made = {}
    for side, size in zip(
        ("left", "right"), factor_sizes(tuple(param.shape), count("max_precond_dim", group["max_precond_dim"]))
    ):
        if size:
            made[side] = torch.zeros(size, size, dtype=dtype, device=param.device)
            if param.is_meta:
                made[side + "vec"] = torch.empty(size, size, dtype=dtype, device=param.device)
                made[side + "val"] = torch.empty(size, dtype=dtype, device=param.device)
            else:
                made[side + "vec"] = torch.eye(size, dtype=dtype, device=param.device)
                made[side + "val"] = torch.full((size,), init_val, dtype=dtype, device=param.device)
        else:
            made[side] = made[side + "vec"] = made[side + "val"] = None
    return made


def inverse_root(gg, eps_val):
    """(gg + eps I) ** -1/4 as its eigenvectors and powered eigenvalues, applied separately."""
    vectors, values, s_safe = _gram_eigh(gg, eps_lift=0, flip=False, return_values=True)
    return vectors, (values.clamp_min(0) * s_safe.squeeze(-1) + eps_val).pow(-0.25)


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


_shampoo_getter = _group_init(shampoo_init)


@transform(
    tuple(
        StateSlot(k, init=_shampoo_getter(k), wide=True)
        for k in ("left", "leftvec", "leftval", "right", "rightvec", "rightval")
    ),
    hyper=lambda group: {"eps": eps(group), **h_shampoo(group)},
    constants=_shampoo_constants,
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
        updated = promote(gram) + gram_fn(g)
        store(gram, updated)
        if cells["tick"]:
            vectors, values = inverse_root(updated, scalar(cells, "eps", dtype))
            store(state[side + "vec"], vectors)
            store(state[side + "val"], values)
        else:
            vectors, values = promote(state[side + "vec"]), promote(state[side + "val"])
        out = spectral(out, vectors, values, side)
    return out.view_as(u)


class AdaMuon(Matrix):
    """AdaMuon (arXiv:2507.11005): heavy-ball momentum (Nesterov by default), orthogonalized through
    its sign and rescaled by its own second moment for matrices; AdamW for the rest."""

    def __init__(
        self,
        params: Any,
        lr: float = 0.02,
        betas: tuple[float, float] = (0.95, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        nesterov: bool = True,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)

    def bodies(self, defaults: Mapping[str, Any]) -> dict[str, tuple[Callable[..., Any], ...]]:
        ema = nesterov_momentum if defaults["nesterov"] else momentum
        return {"matrix": (ema, adamuon), "vector": (adam,)}


class NorMuon(Matrix):
    """NorMuon: Muon's momentum, orthogonalized, normalized by a raw EMA of its row mean square and
    rescaled to the factor's norm; the rest take the momentum."""

    matrix, vector = (nesterov_convex, normuon), (nesterov_convex,)

    def __init__(
        self,
        params: Any,
        lr: float = 0.02,
        betas: tuple[float, float] = (0.95, 0.95),
        eps: float = 1e-10,
        weight_decay: float = 0.0,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)


class PolarGrad(Matrix):
    """PolarGrad (arXiv:2505.21799): the EMA's polar direction scaled by its nuclear norm for
    matrices; the rest take the EMA."""

    matrix, vector = (exp_avg, polargrad), (exp_avg,)

    def __init__(
        self,
        params: Any,
        lr: float = 0.02,
        betas: tuple[float, float] = (0.95, 0.99),
        weight_decay: float = 0.0,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)


class Aurora(Matrix):
    """Aurora (arXiv:2606.27715): Muon's momentum, polar for square/wide leaves and row-balanced
    `pp_iterations` times for tall ones, scaled by sqrt(max(1, rows / cols)); the rest take momentum."""

    matrix, vector = (nesterov_convex, aurora), (nesterov_convex,)

    def __init__(
        self,
        params: Any,
        lr: float = 0.05,
        betas: tuple[float, float] = (0.95, 0.99),
        eps: float = 1e-7,
        weight_decay: float = 0.025,
        pp_iterations: int = 2,
        pp_beta: float = 0.5,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)


class Oblique(Matrix):
    """Oblique: AdamW's update made tangent to each column's sphere of the flattened leaf, then
    retracted back onto the sphere, for leaves of two or more dimensions; the rest take AdamW."""

    matrix, vector = (adam, oblique), (adam,)

    def __init__(
        self,
        params: Any,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)


class SpEL(Matrix):
    """SpEL (arXiv:2601.21487): an EMA's unscaled Newton-Schulz factor, the decoupled step, and the
    parameter projected back onto the Stiefel manifold for matrices; the rest take AdamW."""

    matrix, vector = (exp_avg, spel), (adam,)

    def __init__(
        self,
        params: Any,
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.95, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)


class Mano(Matrix):
    """Mano (arXiv:2601.23000): momentum projected onto the tangent space of alternating column/row
    unit spheres and normalized along that axis (scaled by `0.2 * sqrt(dim)`), for matrices; AdamW
    for the rest."""

    def __init__(
        self,
        params: Any,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.95, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        nesterov: bool = False,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)

    def bodies(self, defaults: Mapping[str, Any]) -> dict[str, tuple[Callable[..., Any], ...]]:
        ema = nesterov_momentum if defaults["nesterov"] else momentum
        return {"matrix": (ema, mano), "vector": (adam,)}


class Shampoo(Matrix):
    """Shampoo (arXiv:1802.09568): heavy-ball momentum preconditioned by the inverse fourth roots of
    cumulative Grams for leaves of two or more dimensions; the rest take AdamW."""

    matrix, vector = (momentum, shampoo), (adam,)

    def __init__(
        self,
        params: Any,
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        precondition_frequency: int = 10,
        max_precond_dim: int = 2048,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)


# ---- Online KL-Shampoo (OKLS, arXiv:2509.03378 / 2506.10935)

_CANS_COEFFS = (
    (5.182503604966906, -5.178098480082684),
    (2.586120737395915, -0.6479542005271643),
    (2.567364126726186, -0.6454968804392178),
    (2.520560084348265, -0.6393528082067044),
    (2.410759275435182, -0.6248683598710716),
    (2.1883348130094173, -0.5952022073798908),
    (1.8595760874873613, -0.5504490972723968),
    (1.589020160467417, -0.5126569802066718),
    (1.5051653981684994, -0.5007377068751799),
    (1.5, -0.5),
)
_OKLS_M = 16384.0
_OKLS_Z_MAX = (1.0, 5.183, 13.403, 34.409, 86.731, 209.09, 457.55, 850.85, 1352.0, 2035.0, 3052.5)
_OKLS_Y_MAX = (1.0, 1.297, 1.726, 1.473, 1.545, 1.415, 1.273, 1.148, 1.0, 1.0, 1.0)
_OKLS_P_MAX = (1.0, 3.98, 3.95, 3.88, 3.71, 3.32, 2.60, 1.73, 1.15, 1.008, 1.0)
_OKLS_SZ = tuple(_OKLS_M / z for z in _OKLS_Z_MAX)
_OKLS_SY = tuple(_OKLS_M / y for y in _OKLS_Y_MAX)
_OKLS_SP = tuple(_OKLS_M / p for p in _OKLS_P_MAX)
_OKLS_ALPHA_Y0 = _CANS_COEFFS[0][1] * _OKLS_SY[1] / (_OKLS_SY[0] ** 2)
_OKLS_BETA_Y0 = _CANS_COEFFS[0][0] * _OKLS_SY[1] / _OKLS_SY[0]
_OKLS_Z_SCALE0 = _CANS_COEFFS[0][1] * _OKLS_SZ[1] / _OKLS_SY[0]
_OKLS_Z_DIAG0 = _CANS_COEFFS[0][0] * _OKLS_SZ[1]
_OKLS_ALPHA_P = tuple(_OKLS_SP[k] / (_OKLS_SZ[k] * _OKLS_SY[k]) for k in range(1, 10))
_OKLS_ALPHA_Y = tuple(_CANS_COEFFS[k][1] * _OKLS_SY[k + 1] / (_OKLS_SY[k] * _OKLS_SP[k]) for k in range(1, 10))
_OKLS_BETA_Y = tuple(_CANS_COEFFS[k][0] * _OKLS_SY[k + 1] / _OKLS_SY[k] for k in range(1, 10))
_OKLS_ALPHA_Z = tuple(
    (_CANS_COEFFS[k][1] * _OKLS_SZ[k + 1] / (_OKLS_SZ[k] * _OKLS_SP[k])) / (_OKLS_SZ[10] if k == 9 else 1.0)
    for k in range(1, 10)
)
_OKLS_BETA_Z = tuple(
    (_CANS_COEFFS[k][0] * _OKLS_SZ[k + 1] / _OKLS_SZ[k]) / (_OKLS_SZ[10] if k == 9 else 1.0) for k in range(1, 10)
)


_TRIU_CACHE: dict[tuple[int, torch.device], tuple[Tensor, Tensor]] = {}


def _triu_idx(d: int, device: torch.device) -> tuple[Tensor, Tensor]:
    key = (d, device)
    idx = _TRIU_CACHE.get(key)
    if idx is None:
        t = torch.triu_indices(d, d, device=device)
        idx = (t[0], t[1])
        if not torch.compiler.is_compiling():
            _TRIU_CACHE[key] = idx
    return idx


def _pack_sym(matrix, idx=None):
    rows, cols = _triu_idx(matrix.shape[-1], matrix.device) if idx is None else idx
    return matrix[..., rows, cols]


def _unpack_sym(packed, d, idx=None):
    matrix = torch.empty((*packed.shape[:-1], d, d), dtype=packed.dtype, device=packed.device)
    rows, cols = _triu_idx(d, packed.device) if idx is None else idx
    matrix[..., rows, cols] = packed
    matrix[..., cols, rows] = packed
    return matrix


def _estimate_max_eigenvalue(a):
    """Strict SPD spectral-norm upper bound: min(Wolkowicz-Styan, Minc-Sainte-Marie)."""
    n = a.size(-1)
    diag = a.diagonal(dim1=-2, dim2=-1)
    frob_scale = n / math.sqrt(torch.finfo(torch.float32).max if a.dtype is not torch.float64 else 1e150)
    min_c = 1e-30 if a.dtype is not torch.float64 else 1e-200
    c = (diag.abs().amax(dim=-1) * frob_scale).clamp_min(min_c)
    c_inv = c.reciprocal()
    abs_a = (a * c_inv[..., None, None]).abs()
    m_s = diag.sum(dim=-1) * (c_inv / n)
    f_s_n = abs_a.norm(dim=(-2, -1)) * (1.0 / math.sqrt(n))
    s_s = ((f_s_n + m_s) * (f_s_n - m_s)).clamp_min(0.0).sqrt()
    ws = c * (m_s + s_s * math.sqrt(max(n - 1, 0)))
    d_s = abs_a.sum(dim=-1).clamp_min(1e-12)
    y_s = (abs_a @ d_s.unsqueeze(-1)).squeeze(-1)
    minc = c * (y_s / d_s).amax(dim=-1)
    return torch.minimum(ws, minc)


def scaled_cans_coupled_ns(s):
    """10-step Scaled CANS Coupled Newton-Schulz for S^{-1/2}: fp16 GEMMs with fp32 accum (or fp64)."""
    if s.is_meta:
        return torch.empty_like(s)
    orig_dtype, orig_shape = s.dtype, s.shape
    d = orig_shape[-1]
    s3 = s.reshape(-1, d, d)
    b = s3.shape[0]
    if orig_dtype is torch.float64:
        l_bound = (_estimate_max_eigenvalue(s3) * 1.01).clamp_min(torch.finfo(torch.float64).tiny)
        y = s3 / l_bound.view(b, 1, 1)
        a0, b0 = _CANS_COEFFS[0]
        eye = torch.eye(d, dtype=torch.float64, device=s3.device).unsqueeze(0)
        z = a0 * eye + b0 * y
        y = a0 * y + b0 * (y @ y)
        for k in range(1, 9):
            ak, bk = _CANS_COEFFS[k]
            p = z @ y
            y = ak * y + bk * (y @ p)
            z = ak * z + bk * (p @ z)
        a9, b9 = _CANS_COEFFS[9]
        w = (a9 * z + b9 * ((z @ y) @ z)) * torch.rsqrt(l_bound).view(b, 1, 1)
        return (0.5 * (w + w.mT)).reshape(orig_shape)
    sf = s3.float()
    l_bound = (_estimate_max_eigenvalue(sf) * 1.01).clamp_min(torch.finfo(torch.float32).tiny)
    y = sf * (_OKLS_SY[0] / l_bound.view(b, 1, 1))
    eye = torch.eye(d, dtype=torch.float32, device=sf.device).unsqueeze(0)
    z = y * _OKLS_Z_SCALE0 + eye * _OKLS_Z_DIAG0
    y_h = y.half()
    y = _OKLS_BETA_Y0 * y + _OKLS_ALPHA_Y0 * torch.bmm(y_h, y_h, out_dtype=torch.float32)
    for k in range(8):
        y_h, z_h = y.half(), z.half()
        # Accumulate z_h @ y_h in fp32 before scaling by alpha_p; raw products exceed fp16 range.
        p_h = (torch.bmm(z_h, y_h, out_dtype=torch.float32) * _OKLS_ALPHA_P[k]).half()
        y = _OKLS_BETA_Y[k] * y + _OKLS_ALPHA_Y[k] * torch.bmm(y_h, p_h, out_dtype=torch.float32)
        z = _OKLS_BETA_Z[k] * z + _OKLS_ALPHA_Z[k] * torch.bmm(p_h, z_h, out_dtype=torch.float32)
    y_h, z_h = y.half(), z.half()
    p_h = (torch.bmm(z_h, y_h, out_dtype=torch.float32) * _OKLS_ALPHA_P[8]).half()
    w = (_OKLS_BETA_Z[8] * z + _OKLS_ALPHA_Z[8] * torch.bmm(p_h, z_h, out_dtype=torch.float32)) * torch.rsqrt(
        l_bound
    ).view(b, 1, 1)
    return (0.5 * (w + w.mT)).to(orig_dtype).reshape(orig_shape)


def _okls_shape(shape):
    """Interpret 2D as (1, m, n), 3D as batched (N, m, n), and >3D flattened to (1, O, rest)."""
    return (shape[0], shape[1], shape[2]) if len(shape) == 3 else (1, shape[0], math.prod(shape[1:]))


def _okls_factor_sizes(shape, limit):
    _, m, n = _okls_shape(shape)
    return (m if 1 < m <= limit else None), (n if 1 < n <= limit else None)


def _okls_init_factor(g, n_batch, dim, other_dim, left, eps_val, dtype, is_meta):
    if dim is None:
        return None, None
    tri = dim * (dim + 1) // 2
    if is_meta:
        return (
            torch.empty((n_batch, tri), dtype=dtype, device=g.device),
            torch.empty((n_batch, tri), dtype=dtype, device=g.device),
        )
    scale = safe_scale(g.abs().amax(dim=(-2, -1), keepdim=True))
    scale_s = scale.squeeze(-1).squeeze(-1)
    gs = g / scale
    frob_sq = gs.square().sum(dim=(-2, -1))
    gg = torch.bmm(gs, gs.mT) if left else torch.bmm(gs.mT, gs)
    sym = 0.5 * (gg + gg.mT)
    denom = other_dim * frob_sq + (eps_val / scale_s) / scale_s
    # sym and frob_sq carry 1/scale^2, so restore the missing factor of scale (without squaring scale).
    s_mat = (math.sqrt(dim) * (scale_s / denom.sqrt())).view(n_batch, 1, 1) * sym
    k_val = _scaled_norm(s_mat, dim=(-2, -1)) / math.sqrt(dim)
    s_mat.diagonal(dim1=-2, dim2=-1).add_(k_val.view(n_batch, 1) + eps_val)
    idx = _triu_idx(dim, g.device)
    return _pack_sym(s_mat, idx), _pack_sym(scaled_cans_coupled_ns(s_mat), idx)


def _okls_init(param, grad, group, dtype):
    g_raw = grad.to(dtype)
    n_batch, m, n = _okls_shape(tuple(param.shape))
    g = g_raw.reshape(n_batch, m, n)
    lm, rn = _okls_factor_sizes(tuple(param.shape), count("max_precond_dim", group["max_precond_dim"]))
    eps_val = eps(group)
    s_l, p_l = _okls_init_factor(g, n_batch, lm, n, True, eps_val, dtype, param.is_meta)
    s_r, p_r = _okls_init_factor(g, n_batch, rn, m, False, eps_val, dtype, param.is_meta)
    return {"exp_avg": torch.zeros_like(g_raw), "s_left": s_l, "p_left": p_l, "s_right": s_r, "p_right": p_r}


def _okls_cost(param, group):
    n_batch, m, n = _okls_shape(tuple(param.shape))
    lm, rn = _okls_factor_sizes(tuple(param.shape), int(group["max_precond_dim"]))
    return max(param.numel(), n_batch * (((lm or 0) ** 3 + (rn or 0) ** 3) * 10 + m * n * ((lm or 0) + (rn or 0))))


def _h_okls(group):
    count("max_precond_dim", group["max_precond_dim"])
    h = h_adam_raw(group)
    return {**h, "beta2": 1.0 - h["omb2"]}


_okls_getter = _group_init(_okls_init)


@transform(
    (
        StateSlot("exp_avg", init=_okls_getter("exp_avg")),
        *(StateSlot(k, init=_okls_getter(k), wide=True) for k in ("s_left", "p_left", "s_right", "p_right")),
    ),
    hyper=_h_okls,
    constants=lambda group: {"shape_scaling": bool(group.get("shape_scaling", True))},
    cost=_okls_cost,
    whole=True,
)
def online_kl_shampoo(u, leaf, state, cells):
    """Online KL-Shampoo (OKLS): zero-staleness Kronecker whitening with Scaled CANS Coupled NS
    inverse square roots, packed upper-triangular state, fp64 Nesterov variance correction, and muP scaling."""
    dtype = u.dtype
    orig_shape = u.shape
    leaf_shape = orig_shape[1:] if leaf.batched else orig_shape
    n_batch, m, n = _okls_shape(leaf_shape)
    b_lead = orig_shape[0] if leaf.batched else 1
    total_b = b_lead * n_batch
    g = u.reshape(total_b, m, n)
    b1 = scalar(cells, "beta1", dtype)
    omb1 = scalar(cells, "omb1", dtype)
    omb2 = scalar(cells, "omb2", dtype)
    b2 = scalar(cells, "beta2", dtype)
    eps_val = scalar(cells, "eps", dtype)
    mom = promote(state["exp_avg"]).reshape(total_b, m, n).lerp(g, omb1)
    store(state["exp_avg"], mom.view_as(u))
    n_t = g.lerp(mom, b1)
    has_l, has_r = state.get("s_left") is not None, state.get("s_right") is not None
    idx_l = _triu_idx(m, g.device) if has_l else None
    idx_r = _triu_idx(n, g.device) if has_r else None
    p_a_old = _unpack_sym(promote(state["p_left"]), m, idx_l).reshape(total_b, m, m) if has_l else None
    p_b_old = _unpack_sym(promote(state["p_right"]), n, idx_r).reshape(total_b, n, n) if has_r else None
    p_a_new = p_b_new = None
    if has_l:
        s_a = _unpack_sym(promote(state["s_left"]), m, idx_l).reshape(total_b, m, m)
        gpb = torch.bmm(g, p_b_old) if has_r else g
        s_a = s_a * b2 + torch.bmm(gpb, gpb.mT) * (omb2 / n)
        s_a = 0.5 * (s_a + s_a.mT)
        s_a.diagonal(dim1=-2, dim2=-1).add_(eps_val)
        p_a_new = scaled_cans_coupled_ns(s_a)
        packed_shape = (b_lead, n_batch, m * (m + 1) // 2) if leaf.batched else (n_batch, m * (m + 1) // 2)
        store(state["s_left"], _pack_sym(s_a, idx_l).reshape(packed_shape))
        store(state["p_left"], _pack_sym(p_a_new, idx_l).reshape(packed_shape))
    if has_r:
        s_b = _unpack_sym(promote(state["s_right"]), n, idx_r).reshape(total_b, n, n)
        pag = torch.bmm(p_a_old, g) if has_l else g
        s_b = s_b * b2 + torch.bmm(pag.mT, pag) * (omb2 / m)
        s_b = 0.5 * (s_b + s_b.mT)
        s_b.diagonal(dim1=-2, dim2=-1).add_(eps_val)
        p_b_new = scaled_cans_coupled_ns(s_b)
        packed_shape = (b_lead, n_batch, n * (n + 1) // 2) if leaf.batched else (n_batch, n * (n + 1) // 2)
        store(state["s_right"], _pack_sym(s_b, idx_r).reshape(packed_shape))
        store(state["p_right"], _pack_sym(p_b_new, idx_r).reshape(packed_shape))
    out = torch.bmm(p_a_new, n_t) if p_a_new is not None else n_t
    out = torch.bmm(out, p_b_new) if p_b_new is not None else out
    # Compute Nesterov variance correction in fp64 so bfloat16 rounding of beta1 cannot bias the scale.
    b1_d = cells["beta1"]
    v_nest = ((1.0 - b1_d) / (1.0 + b1_d)) * (1.0 + 2.0 * b1_d - 2.0 * b1_d * b1_d * b1_d)
    c_mom = torch.rsqrt(v_nest.clamp_min(torch.finfo(torch.float64).tiny)).to(dtype)
    scale = c_mom * (((m / n) ** 0.5 / (m**0.5 + n**0.5)) if cells["shape_scaling"] else 1.0)
    return (out * scale).reshape(orig_shape)


class OnlineKLShampoo(Matrix):
    """Online KL-Shampoo (OKLS, arXiv:2509.03378): zero-staleness KL-optimal Kronecker preconditioning
    with 10-step Scaled CANS Coupled Newton-Schulz inverse square roots, packed upper-triangular state,
    Nesterov variance correction, muP shape scaling, and AdamC weight decay."""

    matrix, vector = (online_kl_shampoo,), (adam,)

    def __init__(
        self,
        params: Any,
        lr: float = 0.09434,
        betas: tuple[float, float] = (0.9684, 0.9482),
        eps: float = 1e-9,
        weight_decay: float = 0.0303,
        max_precond_dim: int = 2048,
        shape_scaling: bool = True,
        max_lr: float | None = None,
        **options: Any,
    ) -> None:
        defaults = arguments(locals())
        defaults["max_lr"] = float(lr if max_lr is None else max_lr)
        super().__init__(params, defaults, **options)

    def hyper(self, group: Mapping[str, Any], dtype: torch.dtype = torch.float64) -> dict[str, float]:
        cells = super().hyper(group, dtype)
        limit = count("max_precond_dim", group["max_precond_dim"])
        for p in group.get("params", ()):
            if p.ndim >= 2:
                lm, rn = _okls_factor_sizes(tuple(p.shape), limit)
                if lm is not None:
                    _triu_idx(lm, p.device)
                if rn is not None:
                    _triu_idx(rn, p.device)
        max_lr = checked("max_lr", group["max_lr"], 0.0)
        if max_lr == 0.0:
            if cells["weight_decay"] != 0.0:
                checked("max_lr", max_lr, 0.0, low_open=True)
            cells["weight_decay"] = 0.0
        else:
            cells["weight_decay"] = cells["weight_decay"] * cells["lr"] / max_lr
        return cells


# ---- SPlus (arXiv:2506.07254): eigenbasis sign + shape scaling + iterate EMA


def _splus_init(param, grad, group, dtype):
    made = {"exp_avg": torch.zeros_like(param, dtype=dtype)}
    limit = count("max_dim", group["max_dim"])
    if param.ndim == 2:
        for side, size in zip(("left", "right"), param.shape):
            if size < limit:
                made[side] = torch.zeros(size, size, dtype=dtype, device=param.device)
                made["q" + side] = (
                    torch.empty(size, size, dtype=dtype, device=param.device)
                    if param.is_meta
                    else torch.eye(size, dtype=dtype, device=param.device)
                )
            else:
                made[side] = made["q" + side] = None
    else:
        made["left"] = made["qleft"] = made["right"] = made["qright"] = None
    return made


def _h_splus(group):
    count("inverse_every", group["inverse_every"])
    count("max_dim", group["max_dim"])
    return {
        **h_adam_raw(group),
        "ema_rate": checked("ema_rate", group["ema_rate"], 0.0, 1.0, high_open=True),
        "nonstandard_constant": checked("nonstandard_constant", group["nonstandard_constant"], 0.0, low_open=True),
    }


def _splus_consts(group):
    freq = count("inverse_every", group["inverse_every"])
    step = group.get("step", 0)
    return {"tick": step == 1 or step % freq == 0}


def splus_commit(matrix_scale=True):
    """Sharded SPlus iterate-EMA commit: runs on local shards so `ema` stays sharded with `param`
    under FSDP2/HSDP and `eval()`/`train()` require zero cross-rank communication."""

    @transform((StateSlot("ema", wide=True),), hyper=_h_splus, stage="commit")
    def commit(u, leaf, state, cells):
        dtype = u.dtype
        if matrix_scale:
            if leaf.shape:
                rows, cols = leaf.shape[0], leaf.shape[-1]
            else:
                cols = leaf.param.shape[-1]
                rows = leaf.size // max(cols, 1)
            scaled_lr = scalar(cells, "lr", dtype) * (2.0 / (rows + cols))
        else:
            scaled_lr = scalar(cells, "lr", dtype) * scalar(cells, "nonstandard_constant", dtype)
        p_new = promote(leaf.param) - scaled_lr * u.to(dtype)
        ema_next = promote(state["ema"]).lerp(p_new, 1.0 - scalar(cells, "ema_rate", dtype))
        store(state["ema"], ema_next)
        return p_new * (1.0 - scaled_lr * scalar(cells, "weight_decay", dtype))

    commit.__name__ = "splus_commit"
    return commit


_splus_getter = _group_init(_splus_init)


@transform(
    (
        StateSlot("exp_avg", init=_splus_getter("exp_avg")),
        *(StateSlot(k, init=_splus_getter(k), wide=True) for k in ("left", "right", "qleft", "qright")),
    ),
    hyper=_h_splus,
    constants=_splus_consts,
    cost=lambda p, g: (
        max(p.numel(), sum(d**3 for d in p.shape if d < int(g["max_dim"])) // max(int(g["inverse_every"]), 1))
        if p.ndim == 2
        else p.numel()
    ),
    whole=True,
)
def splus_matrix(u, leaf, state, cells):
    """SPlus 2D whitening direction: sign in moving Gram eigenbasis (no `param` gather needed)."""
    dtype = u.dtype
    eps_val = scalar(cells, "eps", dtype)
    omb1 = scalar(cells, "omb1", dtype)
    omb2 = scalar(cells, "omb2", dtype)
    m = promote(state["exp_avg"]).lerp(u, omb1)
    store(state["exp_avg"], m)
    m_rot = project(m, state)
    u_w = promote(u)
    left_next = right_next = None
    if state.get("left") is not None:
        left_next = promote(state["left"]).lerp(_gram_left(u_w), omb2)
        store(state["left"], left_next)
    if state.get("right") is not None:
        right_next = promote(state["right"]).lerp(_gram_right(u_w), omb2)
        store(state["right"], right_next)
    upd = project(m_rot.sign(), state, back=True)
    if cells["tick"]:
        if left_next is not None:
            store(state["qleft"], _gram_eigh(left_next, eps_lift=eps_val, flip=False))
        if right_next is not None:
            store(state["qright"], _gram_eigh(right_next, eps_lift=eps_val, flip=False))
    return upd


@transform(("exp_avg",), hyper=_h_splus)
def splus_vector(u, leaf, state, cells):
    """SPlus fallback direction for non-2D or oversized parameters: signed EMA."""
    m = promote(state["exp_avg"]).lerp(u, scalar(cells, "omb1", u.dtype))
    store(state["exp_avg"], m)
    return m.sign()


class SPlus(Modal):
    """SPlus (arXiv:2506.07254): sign descent in Shampoo's moving Gram eigenbasis with shape-aware
    `2 / (m + n)` scaling and sharded iterate EMA averaging (`eval()` / `train()`)."""

    modal_key = "ema"

    def __init__(
        self,
        params: Any,
        lr: float = 0.1,
        betas: tuple[float, float] = (0.9, 0.999),
        ema_rate: float = 0.999,
        inverse_every: int = 100,
        eps: float = 1e-30,
        weight_decay: float = 0.01,
        max_dim: int = 10000,
        nonstandard_constant: float = 0.001,
        **options: Any,
    ) -> None:
        super().__init__(params, arguments(locals()), **options)

    def bodies(self, defaults):
        return {
            "matrix": (splus_matrix, splus_commit(True)),
            "vector": (splus_vector, splus_commit(False)),
        }

    def route(self, param, group):
        if (
            param.ndim == 2
            and param.shape[0] <= group["max_dim"]
            and param.shape[1] <= group["max_dim"]
            and (param.shape[0] < group["max_dim"] or param.shape[1] < group["max_dim"])
        ):
            return "matrix"
        return "vector"

    def clock(self, param, group, step, cells):
        return step

    @staticmethod
    def switch(param, ema_target, group, mode, *, saved=None):
        ema_rate = checked("ema_rate", group["ema_rate"], 0.0, 1.0, high_open=True)
        step_val = float(saved["step"].item()) if (saved is not None and "step" in saved) else 0.0
        if step_val <= 0.0:
            return
        denom = max(1.0 - ema_rate**step_val, 1e-30)
        held = promote(param).clone()
        if not mode:
            write_modal(param, promote(ema_target) / denom)
            write_modal(ema_target, held)
        else:
            write_modal(param, promote(ema_target))
            write_modal(ema_target, held * denom)


# ---- Dion / Dion2 / Dion3 (arXiv:2504.05295 / 2608.11612)


_DION_LR_MODES = (None, "spectral_norm", "rms_norm")


def _dion_rank(shape, group):
    rows, cols = shape[0], math.prod(shape[1:])
    max_r = min(rows, cols)
    if group.get("rank") is not None:
        return min(count("rank", group["rank"]), max_r)
    frac = checked("rank_fraction", group["rank_fraction"], 0.0, 1.0, low_open=True)
    return min(max(1, math.ceil(frac * max_r)), max_r)


def _dion_q_init(param, grad, group, dtype):
    rows, cols = param.shape[0], math.prod(param.shape[1:])
    small = min(rows, cols)
    r = _dion_rank(tuple(param.shape), group)
    if param.is_meta:
        return torch.empty((small, r), dtype=dtype, device=param.device)
    q = hash_normal(torch.empty((small, r), dtype=dtype, device=param.device), torch.tensor(1, device=param.device))
    return q / _scaled_norm(q, dim=0, keepdim=True).clamp_min(torch.finfo(dtype).tiny)


@transform(
    (StateSlot("exp_avg"), StateSlot("Q", init=_dion_q_init, wide=True)),
    hyper=lambda group: {"mu": checked("mu", group["mu"], 0.0, 1.0), "eps": eps(group)},
    constants=lambda group: {"adjust_lr": _check_lr_scale(group["adjust_lr"], _DION_LR_MODES)},
    cost=lambda p, g: p.numel() * _dion_rank(tuple(p.shape), g),
    whole=True,
)
def dion(u, leaf, state, cells):
    """Dion (arXiv:2504.05295): low-rank QR power iteration with error feedback."""
    dtype = u.dtype
    tiny = torch.finfo(dtype).tiny
    flat_dim = 2 if leaf.batched else 1
    m = promote(state["exp_avg"]).flatten(flat_dim) + u.flatten(flat_dim)
    rows, cols = m.shape[-2], m.shape[-1]
    transpose = rows < cols
    w = m.mT if transpose else m
    q_old = promote(state["Q"])
    p_raw = w @ q_old
    p_norm = _scaled_norm(p_raw, dim=(-2, -1), keepdim=True)
    p_safe = torch.where(p_norm > 0, p_raw / safe_scale(p_norm), q_old if p_raw.shape == q_old.shape else p_raw)
    p_orth, _ = torch.linalg.qr(p_safe)
    p_orth = torch.where(p_norm == 0, torch.zeros_like(p_orth), p_orth)
    r = w.mT @ p_orth
    ef = 1.0 - scalar(cells, "mu", dtype)
    m = m - ef * ((r @ p_orth.mT) if transpose else (p_orth @ r.mT))
    store(state["exp_avg"], m.view_as(u))
    r_col_norm = _scaled_norm(r, dim=-2, keepdim=True)
    q_new = r / (r_col_norm + scalar(cells, "eps", dtype))
    q_new = torch.where(r_col_norm > tiny, q_new, q_old)
    store(state["Q"], q_new)
    out = (q_new @ p_orth.mT) if transpose else (p_orth @ q_new.mT)
    return (out * _lr_scale(rows, cols, cells["adjust_lr"])).view_as(u)


class Dion(Matrix):
    """Dion (arXiv:2504.05295): low-rank orthonormalized momentum with error feedback; AdamW for <2D."""

    matrix, vector = (dion,), (adam,)

    def __init__(
        self,
        params: Any,
        lr: float = 0.01,
        mu: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        eps: float = 1e-8,
        rank: int | None = None,
        rank_fraction: float = 0.25,
        adjust_lr: Literal["spectral_norm", "rms_norm"] | None = "spectral_norm",
        **options: Any,
    ) -> None:
        _check_lr_scale(adjust_lr, _DION_LR_MODES)
        super().__init__(params, arguments(locals()), **options)


def dion_shrink(normuon=False):
    """Dion2 / Dion3 (NorDion2): top-k slice selection by L1 norm, error-feedback decay on selected
    slices, Polar Express / Newton-Schulz orthogonalization, and optional NorMuon row normalization."""

    def _hyper(group):
        checked("fraction", group["fraction"], 0.0, 1.0, low_open=True)
        cells = {
            "ef_decay": checked("mu" if normuon else "ef_decay", group["mu" if normuon else "ef_decay"], 0.0, 1.0),
            "eps": eps(group),
        }
        if normuon:
            cells["muon_beta2"] = checked("muon_beta2", group["muon_beta2"], 0.0, 1.0, high_open=True)
        return cells

    slots = (
        (StateSlot("exp_avg"), StateSlot("row_ms", init=_row_ms_init, wide=True))
        if normuon
        else (StateSlot("exp_avg"),)
    )

    def _cost(p, g):
        rows, cols = p.shape[0], math.prod(p.shape[1:])
        num_sel = rows if (normuon or rows <= cols) else cols
        return int(p.numel() * num_sel * float(g["fraction"]))

    @transform(
        slots,
        hyper=_hyper,
        constants=lambda group: {
            "fraction": float(checked("fraction", group["fraction"], 0.0, 1.0, low_open=True)),
            "use_polar_express": bool(group.get("use_polar_express", True)),
            "adjust_lr": _check_lr_scale(group["adjust_lr"], _DION_LR_MODES),
        },
        cost=_cost,
        whole=True,
    )
    def transformed(u, leaf, state, cells):
        dtype = u.dtype
        flat_dim = 2 if leaf.batched else 1
        m = promote(state["exp_avg"]).flatten(flat_dim) + u.flatten(flat_dim)
        rows, cols = m.shape[-2], m.shape[-1]
        select_dim = -2 if (normuon or rows <= cols) else -1
        norm_dim = -1 if select_dim == -2 else -2
        num_select = rows if select_dim == -2 else cols
        k = min(max(1, math.ceil(cells["fraction"] * num_select)), num_select)
        slice_norms = m.abs().sum(dim=norm_dim)
        _, idx = torch.topk(slice_norms, k, dim=-1, sorted=False)
        if select_dim == -2:
            idx_exp = idx.unsqueeze(-1).expand(*idx.shape, cols)
        else:
            idx_exp = idx.unsqueeze(-2).expand(*idx.shape[:-1], rows, idx.shape[-1])
        sub = torch.gather(m, dim=select_dim, index=idx_exp)
        m_next = m.scatter(dim=select_dim, index=idx_exp, src=sub * scalar(cells, "ef_decay", dtype))
        store(state["exp_avg"], m_next.view_as(u))
        ortho_fn = polar_express if cells["use_polar_express"] else newton_schulz
        ortho = ortho_fn(sub, dtype=_ns_dtype(leaf, u))
        if normuon:
            idx_v = idx.unsqueeze(-1)
            v_full = promote(state["row_ms"])
            v_sel = torch.gather(v_full, dim=-2, index=idx_v)
            ortho, v_sel_next = _row_ms_normalize(
                ortho, v_sel, 1.0 - scalar(cells, "muon_beta2", dtype), scalar(cells, "eps", dtype), add_eps=True
            )
            store(state["row_ms"], v_full.scatter(dim=-2, index=idx_v, src=v_sel_next))
        out = torch.zeros_like(m).scatter(dim=select_dim, index=idx_exp, src=ortho)
        return (out * _lr_scale(rows, cols, cells["adjust_lr"])).view_as(u)

    return transformed


class Dion2(Matrix):
    """Dion2: top-k row/column submatrix selection with error feedback and Polar Express (or Newton-Schulz)."""

    matrix, vector = (dion_shrink(normuon=False),), (adam,)

    def __init__(
        self,
        params: Any,
        lr: float = 0.01,
        fraction: float = 0.25,
        ef_decay: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        eps: float = 1e-8,
        adjust_lr: Literal["spectral_norm", "rms_norm"] | None = "spectral_norm",
        use_polar_express: bool = True,
        **options: Any,
    ) -> None:
        _check_lr_scale(adjust_lr, _DION_LR_MODES)
        super().__init__(params, arguments(locals()), **options)


class Dion3(Matrix):
    """Dion3 / NorDion2 (arXiv:2608.11612): Dion2 top-k row selection with NorMuon row variance normalization."""

    matrix, vector = (dion_shrink(normuon=True),), (adam,)

    def __init__(
        self,
        params: Any,
        lr: float = 0.01,
        fraction: float = 0.25,
        mu: float = 0.95,
        muon_beta2: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        eps: float = 1e-8,
        adjust_lr: Literal["spectral_norm", "rms_norm"] | None = "spectral_norm",
        use_polar_express: bool = True,
        **options: Any,
    ) -> None:
        _check_lr_scale(adjust_lr, _DION_LR_MODES)
        super().__init__(params, arguments(locals()), **options)


# ---- SinkGD (arXiv:2502.06742): stateless alternating row/col L2 normalization


@transform(
    hyper=lambda group: {"eps": eps(group)},
    constants=lambda group: {"num_steps": count("num_steps", group["num_steps"])},
    whole=True,
)
def sinkgd(u, leaf, state, cells):
    """SinkGD (arXiv:2502.06742): stateless alternating row/col L2 normalization scaled to unit RMS
    (`sqrt(cols)` for odd `num_steps`, `sqrt(rows)` for even `num_steps`)."""
    eps_val = scalar(cells, "eps", u.dtype)
    x = u.flatten(2 if leaf.batched else 1)
    rows, cols = x.shape[-2], x.shape[-1]
    num_steps = cells["num_steps"]
    for k in range(num_steps):
        dim = -1 if k % 2 == 0 else -2
        s = safe_scale(torch.maximum(x.abs().amax(dim=dim, keepdim=True), eps_val))
        xs = x / s
        x = xs / (xs.norm(dim=dim, keepdim=True) + eps_val / s)
    return (x * math.sqrt(cols if num_steps % 2 == 1 else rows)).view_as(u)


class SinkGD(Matrix):
    """SinkGD (arXiv:2502.06742): stateless multi-normalized gradient descent via alternating row and
    column L2 balancing (zero matrix optimizer state); AdamW for leaves of fewer than two dimensions."""

    matrix, vector = (sinkgd,), (adam,)

    def __init__(
        self,
        params: Any,
        lr: float = 1e-2,
        num_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        **options: Any,
    ) -> None:
        count("num_steps", num_steps)
        super().__init__(params, arguments(locals()), **options)


# ---- APOLLO / APOLLO-Mini (MLSys 2025, arXiv:2412.05270)


def _apollo_geom(shape, rank):
    rows, cols = shape[0], math.prod(shape[1:])
    r = min(int(rank), rows, cols)
    right = rows >= cols
    return rows, cols, r, right, ((rows, r) if right else (r, cols))


def _apollo_low_zero(param, grad, group, dtype):
    _, _, _, _, low_shape = _apollo_geom(tuple(param.shape), count("rank", group["rank"]))
    return torch.zeros(low_shape, dtype=dtype, device=param.device)


def _apollo_prev_init(param, grad, group, dtype):
    return torch.full((), -1.0, dtype=dtype, device=param.device)


def _apollo_slots(group):
    base = (
        StateSlot("exp_avg", init=_apollo_low_zero),
        StateSlot("rms", init=_apollo_low_zero),
    )
    return (
        base if group.get("disable_nl", False) else (*base, StateSlot("prev_norm", init=_apollo_prev_init, wide=True))
    )


def _h_apollo(group):
    count("rank", group["rank"])
    count("update_proj_gap", group["update_proj_gap"])
    scale_val = checked("scale", group["scale"], 0.0, low_open=True)
    if group["scale_type"] not in ("channel", "tensor"):
        raise ValueError(f"invalid scale_type={group['scale_type']!r}; expected 'channel' or 'tensor'")
    return {**h_adam_raw(group), "scale_sqrt": math.sqrt(scale_val)}


@transform(
    _apollo_slots,
    hyper=_h_apollo,
    constants=lambda group: {
        "rank": count("rank", group["rank"]),
        "update_proj_gap": count("update_proj_gap", group["update_proj_gap"]),
        "scale_type": group["scale_type"],
        "disable_nl": bool(group.get("disable_nl", False)),
    },
    cost=lambda p, g: p.numel() * min(int(g["rank"]), p.shape[0], math.prod(p.shape[1:])),
    whole=True,
)
def apollo(u, leaf, state, cells):
    """APOLLO / APOLLO-Mini (arXiv:2412.05270): deterministic low-rank random projection with
    channel-wise or tensor-wise Adam scaling and Fira norm-growth limiter."""
    dtype = u.dtype
    g = u.flatten(2 if leaf.batched else 1)
    rows, cols = g.shape[-2], g.shape[-1]
    r = min(cells["rank"], rows, cols)
    right = rows >= cols
    epoch = torch.div(leaf.clock - 1, cells["update_proj_gap"], rounding_mode="floor")
    base_proj = (r, cols) if right else (rows, r)
    proj_shape = (g.shape[0], *base_proj) if leaf.batched else base_proj
    proj = hash_normal(torch.empty(proj_shape, dtype=dtype, device=g.device), epoch, offset=19) * (r**-0.5)
    g_low = (g @ proj.mT) if right else (proj.mT @ g)
    norm_dim = (-1 if right else -2) if cells["scale_type"] == "channel" else (-2, -1)
    omb1 = batch_view(scalar(cells, "omb1", dtype), g_low)
    omb2 = batch_view(scalar(cells, "omb2", dtype), g_low)
    m = promote(state["exp_avg"]).lerp(g_low, omb1)
    rms = rms_update(promote(state["rms"]), g_low, omb2)
    store(state["exp_avg"], m)
    store(state["rms"], rms)
    t_d = leaf.clock.to(torch.float64)
    bc1 = batch_view((-torch.expm1(t_d * cells["log_omb1"])).to(dtype), g_low)
    bc2_sqrt = batch_view((-torch.expm1(t_d * cells["log_omb2"])).sqrt().to(dtype), g_low)
    norm_grad = (m / bc1) / (rms / bc2_sqrt + scalar(cells, "eps", dtype))
    factor = _scaled_norm(norm_grad, dim=norm_dim, keepdim=True) / (
        _scaled_norm(g_low, dim=norm_dim, keepdim=True) + 1e-8
    )
    scaled = g * factor
    if not cells["disable_nl"]:
        prev = batch_view(promote(state["prev_norm"]), scaled)
        sn = _scaled_norm(scaled, dim=(-2, -1), keepdim=True)
        has_prev = prev >= 0
        safe_prev = torch.where(has_prev, prev, torch.ones_like(prev))
        limiter = torch.where(has_prev, (sn / (safe_prev + 1e-8)).clamp_min(1.01) / 1.01, torch.ones_like(sn))
        scaled = scaled / limiter
        next_norm = torch.where(sn > 0, sn / limiter, prev)
        store(state["prev_norm"], next_norm.squeeze(-1).squeeze(-1))
    return (scaled * scalar(cells, "scale_sqrt", dtype)).view_as(u)


class APOLLO(Matrix):
    """APOLLO / APOLLO-Mini (arXiv:2412.05270): low-rank random projection channel/tensor-wise scaling
    with Fira norm-growth limiter (`rank=1, scale_type='tensor'` for APOLLO-Mini); AdamW for <2D."""

    matrix, vector = (apollo,), (adam,)

    def __init__(
        self,
        params: Any,
        lr: float = 1e-2,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        rank: int = 128,
        update_proj_gap: int = 200,
        scale: float = 1.0,
        scale_type: Literal["channel", "tensor"] = "channel",
        disable_nl: bool = False,
        **options: Any,
    ) -> None:
        count("rank", rank)
        count("update_proj_gap", update_proj_gap)
        if scale_type not in ("channel", "tensor"):
            raise ValueError(f"invalid scale_type={scale_type!r}; expected 'channel' or 'tensor'")
        super().__init__(params, arguments(locals()), **options)
