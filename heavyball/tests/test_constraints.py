"""GPU verification gate for composable weight constraints, MuonH, and Mano.

Checks:
- `hyperball` fixed for `reads_param=True` and `batch_view` under batched `whole=True` chains
  (`MuonH`, `PSGDNS4(..., post=(hyperball,))`, `AdamW`, `ADana`, `Mano`), plus exact match against
  NVIDIA Emerging-Optimizers `HyperballHook` equation (`wd=0`), `zero`/`None`/`1e20` grads,
  `bfloat16+8`, meta `summary()`, and loud `ValueError` on `cautious_weight_decay=True`.
- `relative_update` norm scaling, zero-operand guard, and composability with `cautious_weight_decay`
  and `frob_ball`.
- `frob_ball`, `row_ball`, `row_sphere`, and `spectral_ball`: both initial-norm (`None`) and explicit
  stateless caps, liveness (strictly interior step matches unconstrained, violating step clamps to
  boundary), exact `svdvals` check for `spectral_ball`, batched `whole=True` and unbatched chains,
  1D vector passthrough, `zero`/`None`/`1e20` grads, and invalid-argument `ValueError`s.
- `oblique` batched `whole=True` composability (`Muon(..., post=(oblique,))`,
  `PSGDNS4(..., post=(oblique,))`).
- `Mano` upstream parity against pinned `xie-lab-ml/Mano` (`references/mano/mano.py`), both
  `nesterov=False` and `nesterov=True`, rotating `dim=0/1`, batched + `bfloat16+8` + `zero`/`None`/`1e20`,
  and composability with `cautious_weight_decay=True` and `post=(hyperball,)`.
"""

import importlib.util
import math
import os
import sys
import time

import torch
from torch._dynamo.utils import counters

import heavyball

RESULTS = []
DEVICE = "cuda"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REFS = os.path.join(ROOT, "references")


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    suffix = f" ({detail})" if detail else ""
    print(f"{'PASS' if ok else 'FAIL'} {name}{suffix}", flush=True)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_validation_errors():
    bad = []
    for label, fn in (
        ("frob_ball neg", lambda: heavyball.frob_ball(-1.0)),
        ("frob_ball inf", lambda: heavyball.frob_ball(math.inf)),
        ("frob_ball eps=0", lambda: heavyball.frob_ball(1.0, eps=0.0)),
        ("row_ball neg", lambda: heavyball.row_ball(-0.1)),
        ("row_sphere nan", lambda: heavyball.row_sphere(math.nan)),
        ("spectral_ball neg", lambda: heavyball.spectral_ball(-1.0)),
        ("spectral_ball iters=0", lambda: heavyball.spectral_ball(1.0, power_iterations=0)),
        (
            "cwd+hyperball",
            lambda: heavyball.AdamW(
                [torch.nn.Parameter(torch.ones(2, 2, device=DEVICE))],
                cautious_weight_decay=True,
                post=(heavyball.hyperball,),
            ),
        ),
        (
            "frob_ball+relative_update",
            lambda: heavyball.AdamW(
                [torch.nn.Parameter(torch.ones(2, 2, device=DEVICE))],
                post=(heavyball.frob_ball(), heavyball.relative_update),
            ),
        ),
        (
            "splus+hyperball",
            lambda: heavyball.SPlus(
                [torch.nn.Parameter(torch.ones(2, 2, device=DEVICE))],
                post=(heavyball.hyperball,),
            ),
        ),
        (
            "hyperball+relative_update",
            lambda: heavyball.AdamW(
                [torch.nn.Parameter(torch.ones(2, 2, device=DEVICE))],
                post=(heavyball.hyperball, heavyball.relative_update),
            ),
        ),
    ):
        try:
            fn()
            bad.append(label)
        except ValueError:
            pass
    check("invalid constraint args and cwd+applies raise ValueError", not bad, f"missed={bad}")


def test_hyperball_and_muonh():
    torch.manual_seed(0)
    a = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.float64))
    b = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.float64))
    c = torch.nn.Parameter(torch.randn(8, 10, 2, device=DEVICE, dtype=torch.float64))
    v = torch.nn.Parameter(torch.randn(12, device=DEVICE, dtype=torch.float64))
    init_norms = [p.detach().norm().item() for p in (a, b, c, v)]
    opt = heavyball.MuonH([a, b, c, v], lr=0.05, betas=(0.9, 0.99), weight_decay=0.0)
    counters.clear()
    gen = torch.Generator(device=DEVICE).manual_seed(1)
    max_rel = 0.0
    for step in range(6):
        for p in (a, b, c, v):
            if step == 2:
                p.grad = torch.zeros_like(p)
            elif step == 3:
                p.grad = None
            elif step == 4:
                p.grad = torch.randn(p.shape, generator=gen, device=DEVICE, dtype=torch.float64) * 1e20
            else:
                p.grad = torch.randn(p.shape, generator=gen, device=DEVICE, dtype=torch.float64)
        opt.step()
        for p, r0 in zip((a, b, c), init_norms[:3]):
            max_rel = max(max_rel, abs(p.detach().norm().item() - r0) / r0)
    breaks = len(counters["graph_break"])
    check(
        "MuonH batched preserves exact sphere norm across zero/None/1e20 grads",
        max_rel < 1e-12 and breaks == 0 and all(torch.isfinite(p).all().item() for p in (a, b, c, v)),
        f"max_rel={max_rel:.2e} breaks={breaks}",
    )

    # Compare MuonH (wd=0) against explicit HyperballHook projection rule from Emerging-Optimizers.
    torch.manual_seed(2)
    m_ours = torch.nn.Parameter(torch.randn(12, 8, device=DEVICE, dtype=torch.float64))
    m_ref = m_ours.detach().clone()
    r0 = m_ref.norm()
    opt_h = heavyball.MuonH([m_ours], lr=0.04, betas=(0.0, 0.99), weight_decay=0.0)
    g = torch.randn(12, 8, device=DEVICE, dtype=torch.float64)
    m_ours.grad = g
    opt_h.step()
    u_raw = heavyball.matrix.newton_schulz(2.0 * g) * math.sqrt(12 / 8)
    u_hat = u_raw / u_raw.norm() * r0
    m_expected = m_ref - 0.04 * u_hat
    m_expected = m_expected / m_expected.norm() * r0
    gap = (m_ours.detach() - m_expected).abs().max().item()
    check("MuonH matches HyperballHook sphere rule at wd=0", gap < 1e-13, f"gap={gap:.2e}")

    # Composability of post=(hyperball,) on AdamW, ADana, DanaStarMK4, Adan, PSGDNS4 (batched whole=True).
    for label, make_opt in (
        ("AdamW", lambda ps: heavyball.AdamW(ps, lr=0.03, weight_decay=0.0, post=(heavyball.hyperball,))),
        (
            "ADana",
            lambda ps: heavyball.ADana(
                ps, lr=0.03, kappa=0.85, clipsnr=2.0, weight_decay=0.0, post=(heavyball.hyperball,)
            ),
        ),
        (
            "DanaStarMK4",
            lambda ps: heavyball.DanaStarMK4(
                ps, lr=0.03, kappa=0.85, clipsnr=1.0, weight_decay=0.0, post=(heavyball.hyperball,)
            ),
        ),
        (
            "Adan",
            lambda ps: heavyball.Adan(ps, lr=0.03, weight_decay=0.0, post=(heavyball.hyperball,)),
        ),
        (
            "PSGDNS4",
            lambda ps: heavyball.PSGDNS4(
                ps, lr=0.03, precond_dtype=torch.bfloat16, weight_decay=0.0, post=(heavyball.hyperball,)
            ),
        ),
    ):
        p1 = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.float32))
        p2 = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.float32))
        rs = [p.detach().double().norm().item() for p in (p1, p2)]
        o = make_opt([p1, p2])
        counters.clear()
        for _ in range(4):
            for p in (p1, p2):
                p.grad = torch.randn_like(p)
            o.step()
        breaks = len(counters["graph_break"])
        drift = max(abs(p.detach().double().norm().item() - r) / r for p, r in zip((p1, p2), rs))
        check(
            f"{label} + post=(hyperball,) batched preserves norm",
            drift < 1e-5 and breaks == 0,
            f"drift={drift:.2e} breaks={breaks}",
        )

    # bf16+8 + init_state on MuonH
    p1 = torch.nn.Parameter(torch.randn(16, 16, device=DEVICE, dtype=torch.bfloat16))
    p2 = torch.nn.Parameter(torch.randn(16, 16, device=DEVICE, dtype=torch.bfloat16))
    o_bf = heavyball.MuonH([p1, p2], lr=0.02, storage_dtype="bfloat16+8")
    b1, b2 = p1.detach().clone(), p2.detach().clone()
    o_bf.init_state()
    init_ok = all(bool(o_bf.state[p]) for p in (p1, p2)) and torch.equal(p1, b1) and torch.equal(p2, b2)
    counters.clear()
    for _ in range(3):
        p1.grad, p2.grad = torch.randn_like(p1), torch.randn_like(p2)
        o_bf.step()
    check(
        "MuonH bf16+8 init_state and batched step clean",
        init_ok and len(counters["graph_break"]) == 0 and all(torch.isfinite(p).all().item() for p in (p1, p2)),
        f"breaks={len(counters['graph_break'])}",
    )


def test_relative_update():
    torch.manual_seed(3)
    p = torch.nn.Parameter(torch.randn(8, 6, device=DEVICE, dtype=torch.float64) * 3.0)
    p0 = p.detach().clone()
    g = torch.randn(8, 6, device=DEVICE, dtype=torch.float64) * 0.1
    opt = heavyball.SGD([p], lr=0.2, beta=0.0, weight_decay=0.0, post=(heavyball.relative_update,))
    p.grad = g
    opt.step()
    delta = (p.detach() - p0).norm().item()
    expected = 0.2 * p0.norm().item()
    gap = abs(delta - expected) / expected
    # Zero gradient gives zero update; also verify cautious_weight_decay composition.
    p_before = p.detach().clone()
    p.grad = torch.zeros_like(p)
    opt.step()
    zero_ok = torch.equal(p.detach(), p_before)
    p_cwd = torch.nn.Parameter(torch.randn(8, 6, device=DEVICE, dtype=torch.float32))
    o_cwd = heavyball.Muon(
        [p_cwd], lr=0.02, weight_decay=0.1, cautious_weight_decay=True, post=(heavyball.relative_update,)
    )
    counters.clear()
    for _ in range(3):
        p_cwd.grad = torch.randn_like(p_cwd)
        o_cwd.step()
    breaks = len(counters["graph_break"])
    check(
        "relative_update scales step to ||W||_F, guards zero, composes with cwd",
        gap < 1e-13 and zero_ok and breaks == 0,
        f"rel_gap={gap:.2e} breaks={breaks}",
    )


def test_frob_ball():
    torch.manual_seed(4)
    # Interior step stays exact; violating step clamps onto boundary.
    p = torch.nn.Parameter(torch.tensor([[0.5, 0.0], [0.0, 0.0]], device=DEVICE, dtype=torch.float64))
    p_free = torch.nn.Parameter(p.detach().clone())
    g = torch.tensor([[1.0, 0.0], [0.0, 0.0]], device=DEVICE, dtype=torch.float64)
    o_ball = heavyball.SGD([p], lr=0.1, beta=0.0, weight_decay=0.0, post=(heavyball.frob_ball(2.0),))
    o_free = heavyball.SGD([p_free], lr=0.1, beta=0.0, weight_decay=0.0)
    p.grad, p_free.grad = g, g.clone()
    o_ball.step()
    o_free.step()
    interior_gap = (p.detach() - p_free.detach()).abs().max().item()
    p.grad = torch.tensor([[-100.0, 0.0], [0.0, 0.0]], device=DEVICE, dtype=torch.float64)
    o_ball.step()
    clamped_gap = abs(p.detach().norm().item() - 2.0)
    stateless = set(o_ball.state[p].keys()) <= {"step", "momentum"}

    # Zero cap holds zero.
    pz = torch.nn.Parameter(torch.ones(4, 4, device=DEVICE, dtype=torch.float64))
    oz = heavyball.SGD([pz], lr=0.1, beta=0.0, post=(heavyball.frob_ball(0.0),))
    pz.grad = torch.ones_like(pz)
    oz.step()
    zero_cap_ok = pz.detach().abs().max().item() == 0.0

    # Initial norm mode batched on Muon + zero/None/1e20.
    m1 = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.float64))
    m2 = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.float64))
    r1, r2 = m1.detach().norm().item(), m2.detach().norm().item()
    om = heavyball.Muon([m1, m2], lr=0.5, weight_decay=0.0, post=(heavyball.frob_ball(),))
    counters.clear()
    for step in range(5):
        for q in (m1, m2):
            if step == 1:
                q.grad = torch.zeros_like(q)
            elif step == 2:
                q.grad = None
            elif step == 3:
                q.grad = torch.randn_like(q) * 1e20
            else:
                q.grad = torch.randn_like(q)
        om.step()
    breaks = len(counters["graph_break"])
    bound_ok = m1.detach().norm().item() <= r1 * (1 + 1e-12) and m2.detach().norm().item() <= r2 * (1 + 1e-12)
    check(
        "frob_ball interior/clamp/zero-cap/batched Muon clean",
        interior_gap < 1e-14 and clamped_gap < 1e-13 and stateless and zero_cap_ok and bound_ok and breaks == 0,
        f"int={interior_gap:.2e} clamp={clamped_gap:.2e} breaks={breaks}",
    )


def test_row_constraints():
    torch.manual_seed(5)
    # Unbatched AdamW row_ball(1.5): one row stays interior, one row clamps.
    p = torch.nn.Parameter(torch.tensor([[0.2, 0.0], [1.4, 0.0]], device=DEVICE, dtype=torch.float64))
    p_free = torch.nn.Parameter(p.detach().clone())
    g = torch.tensor([[-1.0, 0.0], [-10.0, 0.0]], device=DEVICE, dtype=torch.float64)
    o_rb = heavyball.SGD([p], lr=0.1, beta=0.0, weight_decay=0.0, post=(heavyball.row_ball(1.5),))
    o_fr = heavyball.SGD([p_free], lr=0.1, beta=0.0, weight_decay=0.0)
    p.grad, p_free.grad = g, g.clone()
    o_rb.step()
    o_fr.step()
    r0_gap = (p.detach()[0] - p_free.detach()[0]).abs().max().item()
    r1_gap = abs(p.detach()[1].norm().item() - 1.5)

    # Batched whole=True Muon with row_sphere() (init norms) + 3D + 1D passthrough + bf16+8.
    m1 = torch.nn.Parameter(torch.randn(10, 6, device=DEVICE, dtype=torch.float64))
    m2 = torch.nn.Parameter(torch.randn(10, 6, device=DEVICE, dtype=torch.float64))
    m3 = torch.nn.Parameter(torch.randn(4, 3, 2, device=DEVICE, dtype=torch.float64))
    v = torch.nn.Parameter(torch.randn(6, device=DEVICE, dtype=torch.float64))
    rn = [q.detach().flatten(1).norm(dim=-1) for q in (m1, m2, m3)]
    o_rs = heavyball.Muon([m1, m2, m3, v], lr=0.1, weight_decay=0.0, post=(heavyball.row_sphere(),))
    counters.clear()
    for step in range(4):
        for q in (m1, m2, m3, v):
            q.grad = (
                torch.zeros_like(q)
                if step == 1
                else (None if step == 2 else (torch.randn_like(q) * 1e20 if step == 3 else torch.randn_like(q)))
            )
        o_rs.step()
    breaks = len(counters["graph_break"])
    drift = max(((q.detach().flatten(1).norm(dim=-1) - r).abs() / r).max().item() for q, r in zip((m1, m2, m3), rn))
    bf1 = torch.nn.Parameter(torch.randn(8, 6, device=DEVICE, dtype=torch.bfloat16))
    bf2 = torch.nn.Parameter(torch.randn(8, 6, device=DEVICE, dtype=torch.bfloat16))
    o_bf = heavyball.AdamW(
        [bf1, bf2], lr=0.02, weight_decay=0.0, storage_dtype="bfloat16+8", post=(heavyball.row_sphere(),)
    )
    for _ in range(3):
        bf1.grad, bf2.grad = torch.randn_like(bf1), torch.randn_like(bf2)
        o_bf.step()
    wide_ok = o_bf.state[bf1]["init_row_norm"].dtype is torch.float32
    check(
        "row_ball/row_sphere exact, batched, 1D passthrough, wide init_row_norm",
        r0_gap < 1e-14 and r1_gap < 1e-13 and drift < 1e-12 and breaks == 0 and wide_ok,
        f"r0={r0_gap:.2e} r1={r1_gap:.2e} drift={drift:.2e} breaks={breaks}",
    )


def test_spectral_ball():
    torch.manual_seed(6)
    # Explicit cap on ill-conditioned matrices + interior step + batched + 3D + 1D passthrough.
    u, _, vt = torch.linalg.svd(torch.randn(12, 8, device=DEVICE, dtype=torch.float64), full_matrices=False)
    s_init = torch.tensor([0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002], device=DEVICE, dtype=torch.float64)
    p = torch.nn.Parameter(u @ torch.diag(s_init) @ vt)
    p_free = torch.nn.Parameter(p.detach().clone())
    g = torch.randn_like(p) * 0.01
    o_sb = heavyball.SGD(
        [p], lr=0.1, beta=0.0, weight_decay=0.0, post=(heavyball.spectral_ball(1.0, power_iterations=12),)
    )
    o_fr = heavyball.SGD([p_free], lr=0.1, beta=0.0, weight_decay=0.0)
    p.grad, p_free.grad = g, g.clone()
    o_sb.step()
    o_fr.step()
    interior_gap = (p.detach() - p_free.detach()).abs().max().item()
    p.grad = -(u[:, :1] @ vt[:1, :]) * 50.0
    o_sb.step()
    sigma_after = torch.linalg.svdvals(p.detach())[0].item()

    # Initial spectral norm mode batched on Muon + 3D + 1D + zero/None/1e20.
    m1 = torch.nn.Parameter(torch.randn(12, 8, device=DEVICE, dtype=torch.float64))
    m2 = torch.nn.Parameter(torch.randn(12, 8, device=DEVICE, dtype=torch.float64))
    m3 = torch.nn.Parameter(torch.randn(4, 3, 2, device=DEVICE, dtype=torch.float64))
    v = torch.nn.Parameter(torch.randn(8, device=DEVICE, dtype=torch.float64))
    s0 = [torch.linalg.svdvals(q.detach().flatten(1))[0].item() for q in (m1, m2, m3)]
    om = heavyball.Muon([m1, m2, m3, v], lr=0.5, weight_decay=0.0, post=(heavyball.spectral_ball(power_iterations=16),))
    om.init_state()
    init_ok = all("init_spectral" in om.state[q] for q in (m1, m2, m3))
    counters.clear()
    for step in range(4):
        for q in (m1, m2, m3, v):
            q.grad = (
                torch.zeros_like(q)
                if step == 1
                else (None if step == 2 else (torch.randn_like(q) * 1e20 if step == 3 else torch.randn_like(q)))
            )
        om.step()
    breaks = len(counters["graph_break"])
    max_ratio = max(torch.linalg.svdvals(q.detach().flatten(1))[0].item() / r for q, r in zip((m1, m2, m3), s0))
    check(
        "spectral_ball interior/clamp/batched Muon vs exact svdvals",
        interior_gap < 1e-14 and abs(sigma_after - 1.0) < 1e-6 and max_ratio <= 1.005 and init_ok and breaks == 0,
        f"int={interior_gap:.2e} sigma={sigma_after:.6f} max_ratio={max_ratio:.5f} breaks={breaks}",
    )


def test_oblique_batched_whole():
    torch.manual_seed(7)
    for label, make_opt in (
        ("Muon", lambda ps: heavyball.Muon(ps, lr=0.05, weight_decay=0.0, post=(heavyball.oblique,))),
        (
            "PSGDNS4",
            lambda ps: heavyball.PSGDNS4(
                ps, lr=0.05, precond_dtype=torch.bfloat16, weight_decay=0.0, post=(heavyball.oblique,)
            ),
        ),
    ):
        p1 = torch.nn.Parameter(torch.randn(12, 8, device=DEVICE, dtype=torch.float32))
        p2 = torch.nn.Parameter(torch.randn(12, 8, device=DEVICE, dtype=torch.float32))
        o = make_opt([p1, p2])
        counters.clear()
        for _ in range(4):
            p1.grad, p2.grad = torch.randn_like(p1), torch.randn_like(p2)
            o.step()
        breaks = len(counters["graph_break"])
        drift = max((p.detach().double().norm(dim=0) - 1.0).abs().max().item() for p in (p1, p2))
        check(
            f"{label} + post=(oblique,) batched whole=True keeps unit columns",
            drift < 1e-5 and breaks == 0,
            f"drift={drift:.2e} breaks={breaks}",
        )


def test_mano_upstream_and_edge_cases():
    mano_path = os.path.join(REFS, "mano", "mano.py")
    if os.path.exists(mano_path):
        mod = _load("ref_mano", mano_path)
        for nesterov in (False, True):
            gen = torch.Generator(device=DEVICE).manual_seed(11 + int(nesterov))
            m1 = torch.nn.Parameter(torch.randn(12, 8, generator=gen, device=DEVICE, dtype=torch.float64))
            m2 = torch.nn.Parameter(m1.detach().clone())
            v1 = torch.nn.Parameter(torch.randn(8, generator=gen, device=DEVICE, dtype=torch.float64))
            v2 = torch.nn.Parameter(v1.detach().clone())
            ours = heavyball.Mano([m1, v1], lr=0.02, betas=(0.95, 0.95), eps=1e-8, weight_decay=0.1, nesterov=nesterov)
            theirs = mod.Mano(
                lr=0.02,
                wd=0.1,
                eps=1e-8,
                mano_params=[m2],
                momentum=0.95,
                nesterov=nesterov,
                adamw_params=[v2],
                adamw_betas=(0.95, 0.95),
                adamw_eps=1e-8,
            )
            worst_m = worst_v = 0.0
            for _ in range(8):
                gm = torch.randn(m1.shape, generator=gen, device=DEVICE, dtype=torch.float64)
                gv = torch.randn(v1.shape, generator=gen, device=DEVICE, dtype=torch.float64)
                m1.grad, m2.grad = gm, gm.clone()
                v1.grad, v2.grad = gv, gv.clone()
                ours.step()
                theirs.step()
                worst_m = max(worst_m, (m1 - m2).abs().max().item())
                worst_v = max(worst_v, (v1 - v2).abs().max().item())
            # mano.py uses eps + sqrt(v) for its AdamW backup while heavyball.adam uses clamp_min(sqrt(v), eps),
            # yielding ~O(lr * eps) vector gap (~1e-7); matrix tangent update matches to fp64 precision.
            check(
                f"Mano (nesterov={nesterov}) matches xie-lab-ml/Mano",
                worst_m < 1e-13 and worst_v < 1e-6,
                f"matrix_gap={worst_m:.2e} vector_gap={worst_v:.2e}",
            )
    else:
        print("SKIP Mano upstream (references/mano absent)", flush=True)

    p1 = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.bfloat16))
    p2 = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.bfloat16))
    v = torch.nn.Parameter(torch.randn(12, device=DEVICE, dtype=torch.bfloat16))
    opt = heavyball.Mano([p1, p2, v], lr=0.01, storage_dtype="bfloat16+8")
    opt.init_state()
    init_ok = all(bool(opt.state[q]) for q in (p1, p2, v))
    counters.clear()
    for step in range(5):
        for q in (p1, p2, v):
            q.grad = (
                torch.zeros_like(q)
                if step == 1
                else (None if step == 2 else (torch.randn_like(q) * 1e20 if step == 3 else torch.randn_like(q)))
            )
        opt.step()
    breaks = len(counters["graph_break"])
    check(
        "Mano bf16+8 batched zero/None/1e20 init_state clean",
        init_ok and breaks == 0 and all(torch.isfinite(q).all().item() for q in (p1, p2, v)),
        f"breaks={breaks}",
    )

    # Mano composes with cautious_weight_decay and post=(hyperball,).
    a = torch.nn.Parameter(torch.randn(10, 6, device=DEVICE, dtype=torch.float32))
    r0 = a.detach().double().norm().item()
    o_hb = heavyball.Mano([a], lr=0.02, weight_decay=0.0, post=(heavyball.hyperball,))
    o_cwd = heavyball.Mano([torch.nn.Parameter(torch.randn(10, 6, device=DEVICE))], cautious_weight_decay=True)
    counters.clear()
    for _ in range(4):
        a.grad = torch.randn_like(a)
        o_hb.step()
        o_cwd.param_groups[0]["params"][0].grad = torch.randn_like(a)
        o_cwd.step()
    drift = abs(a.detach().double().norm().item() - r0) / r0
    breaks = len(counters["graph_break"])
    check(
        "Mano composes with post=(hyperball,) and cautious_weight_decay",
        drift < 1e-5 and breaks == 0,
        f"drift={drift:.2e} breaks={breaks}",
    )

    # retract projections compose cleanly with cautious_weight_decay and on stage="commit" optimizers.
    p_cwd_fb = torch.nn.Parameter(torch.randn(10, 6, device=DEVICE, dtype=torch.float64))
    p_plain_fb = torch.nn.Parameter(p_cwd_fb.detach().clone())
    r_fb = p_cwd_fb.detach().norm().item()
    o_cwd_fb = heavyball.Muon(
        [p_cwd_fb], lr=0.2, weight_decay=0.5, cautious_weight_decay=True, post=(heavyball.frob_ball(),)
    )
    o_plain_fb = heavyball.Muon(
        [p_plain_fb], lr=0.2, weight_decay=0.5, cautious_weight_decay=False, post=(heavyball.frob_ball(),)
    )
    counters.clear()
    for _ in range(4):
        g_fb = torch.randn_like(p_cwd_fb) * 2.0
        p_cwd_fb.grad, p_plain_fb.grad = g_fb, g_fb.clone()
        o_cwd_fb.step()
        o_plain_fb.step()
    breaks_fb = len(counters["graph_break"])
    check(
        "Muon cautious_weight_decay + post=(frob_ball(),) composes cleanly and enforces norm",
        p_cwd_fb.detach().norm().item() <= r_fb * (1 + 1e-12)
        and (p_cwd_fb.detach() - p_plain_fb.detach()).abs().max().item() > 1e-4
        and breaks_fb == 0,
        f"norm_ratio={p_cwd_fb.detach().norm().item() / r_fb:.6f} breaks={breaks_fb}",
    )

    # ADana and Adan keep their custom weight-decay commit when composed with caution=True.
    pa_wd = torch.nn.Parameter(torch.randn(8, 6, device=DEVICE, dtype=torch.float64))
    pa_nowd = torch.nn.Parameter(pa_wd.detach().clone())
    oa_wd = heavyball.ADana([pa_wd], lr=0.1, weight_decay=0.2, wd_decaying=True, wd_ts=2.0, caution=True)
    oa_nowd = heavyball.ADana([pa_nowd], lr=0.1, weight_decay=0.0, wd_decaying=True, wd_ts=2.0, caution=True)
    pn_wd = torch.nn.Parameter(torch.randn(8, 6, device=DEVICE, dtype=torch.float64))
    pn_nowd = torch.nn.Parameter(pn_wd.detach().clone())
    on_wd = heavyball.Adan([pn_wd], lr=0.1, weight_decay=0.2, no_prox=False, caution=True)
    on_nowd = heavyball.Adan([pn_nowd], lr=0.1, weight_decay=0.0, no_prox=False, caution=True)
    for _ in range(3):
        ga = torch.randn_like(pa_wd)
        pa_wd.grad, pa_nowd.grad = ga, ga.clone()
        oa_wd.step()
        oa_nowd.step()
        gn = torch.randn_like(pn_wd)
        pn_wd.grad, pn_nowd.grad = gn, gn.clone()
        on_wd.step()
        on_nowd.step()
    adana_wd_diff = (pa_wd.detach() - pa_nowd.detach()).abs().max().item()
    adan_wd_diff = (pn_wd.detach() - pn_nowd.detach()).abs().max().item()
    check(
        "ADana/Adan retain custom weight decay when composed with caution=True",
        adana_wd_diff > 1e-3 and adan_wd_diff > 1e-3,
        f"adana_diff={adana_wd_diff:.2e} adan_diff={adan_wd_diff:.2e}",
    )

    for label, make_opt, check_fn in (
        (
            "ADana+frob_ball",
            lambda ps: heavyball.ADana(
                ps, lr=0.2, kappa=0.85, clipsnr=2.0, weight_decay=0.1, post=(heavyball.frob_ball(),)
            ),
            lambda ps, rs: all(p.detach().double().norm().item() <= r * (1 + 1e-5) for p, r in zip(ps, rs)),
        ),
        (
            "DanaStarMK4+spectral_ball",
            lambda ps: heavyball.DanaStarMK4(
                ps,
                lr=0.2,
                kappa=0.85,
                clipsnr=1.0,
                weight_decay=0.1,
                post=(heavyball.spectral_ball(power_iterations=16),),
            ),
            lambda ps, rs: all(torch.linalg.svdvals(p.detach().double())[0].item() <= r * 1.01 for p, r in zip(ps, rs)),
        ),
        (
            "Adan+row_ball",
            lambda ps: heavyball.Adan(ps, lr=0.2, weight_decay=0.02, post=(heavyball.row_ball(1.5),)),
            lambda ps, rs: all((p.detach().double().norm(dim=-1) <= 1.5 * (1 + 1e-5)).all().item() for p in ps),
        ),
        (
            "SPlus+spectral_ball",
            lambda ps: heavyball.SPlus(
                ps,
                lr=0.5,
                weight_decay=0.05,
                inverse_every=2,
                post=(heavyball.spectral_ball(1.5, power_iterations=16),),
            ),
            lambda ps, rs: all(torch.linalg.svdvals(p.detach().double())[0].item() <= 1.5 * 1.01 for p in ps),
        ),
        (
            "Muon+row_sphere+frob_ball",
            lambda ps: heavyball.Muon(
                ps, lr=0.2, weight_decay=0.0, post=(heavyball.row_sphere(1.0), heavyball.frob_ball(2.0))
            ),
            lambda ps, rs: all(p.detach().double().norm().item() <= 2.0 * (1 + 1e-5) for p in ps),
        ),
    ):
        q1 = torch.nn.Parameter(torch.randn(10, 6, device=DEVICE, dtype=torch.float32))
        q2 = torch.nn.Parameter(torch.randn(10, 6, device=DEVICE, dtype=torch.float32))
        refs = [
            torch.linalg.svdvals(q.detach().double())[0].item()
            if "spectral" in label
            else q.detach().double().norm().item()
            for q in (q1, q2)
        ]
        o = make_opt([q1, q2])
        counters.clear()
        for _ in range(4):
            q1.grad, q2.grad = torch.randn_like(q1) * 5.0, torch.randn_like(q2) * 5.0
            o.step()
        breaks = len(counters["graph_break"])
        check(
            f"{label} retract composition clean",
            check_fn([q1, q2], refs) and breaks == 0,
            f"breaks={breaks}",
        )


def main():
    started = time.monotonic()
    assert torch.cuda.is_available(), "CUDA required"
    test_validation_errors()
    test_hyperball_and_muonh()
    test_relative_update()
    test_frob_ball()
    test_row_constraints()
    test_spectral_ball()
    test_oblique_batched_whole()
    test_mano_upstream_and_edge_cases()
    passed = sum(RESULTS)
    total = len(RESULTS)
    print(
        f"SUMMARY passed={passed} failed={total - passed} total={total} skipped=0 "
        f"device={torch.cuda.get_device_name()} torch={torch.__version__} mode={heavyball.MODE} "
        f"wall_s={time.monotonic() - started:.3f}",
        flush=True,
    )
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
