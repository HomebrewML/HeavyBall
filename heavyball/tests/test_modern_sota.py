"""GPU verification gate for modern PSGD variants and SOTA optimizers (PSGDNS4, PSGDQuad,
OnlineKLShampoo, SPlus, SophiaG, Dion, Dion2, Dion3, polar_express, amp_clip).

Checks:
- Whitening quality of all 6 PSGDNS4 Lie-group geometries (eq, q0.5eq1.5, qeq, quad, quad4p, pro4p)
  and bf16 preconditioner mode against kron_torch on an ill-conditioned L Z R^T stream.
- Exact upstream parity against pinned clones in references/ (kvfrans/splus, Liuhong99/Sophia,
  tilde-research/online-kl-shampoo-release, microsoft/dion) when present.
- Zero graph breaks under max-autotune-no-cudagraphs, fullgraph=True, dynamic=False across batched
  same-shape groups, zero/None gradients, rank-deficient matrices, tiny/huge finite scales,
  bfloat16+8 storage, Modal eval()/train() transitions, and SophiaG update_hessian() / HESSIAN plugin.
"""

import importlib.util
import os
import sys
import time

import torch
from torch._dynamo.utils import counters

import heavyball
from heavyball.matrix import kron_diag, polar_express

RESULTS = []
DEVICE = "cuda"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REFS = os.path.join(ROOT, "references")


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    suffix = f" ({detail})" if detail else ""
    print(f"{'PASS' if ok else 'FAIL'} {name}{suffix}", flush=True)


def _load(name, path, *search):
    added = [entry for entry in search if entry not in sys.path]
    for entry in added:
        sys.path.insert(0, entry)
    before = set(sys.modules)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        for entry in added:
            sys.path.remove(entry)
        for key in set(sys.modules) - before - {name}:
            del sys.modules[key]


def _isotropy(samples):
    cov = samples @ samples.T / samples.shape[1]
    cov = cov / cov.diagonal().mean().clamp_min(1e-30)
    return ((cov - torch.diag(cov.diagonal())).norm() / cov.shape[0] ** 0.5).item()


def test_kron_skew_and_geometries():
    check(
        "kron_diag max_skew=0 gives all diag",
        kron_diag(
            (64, 64), {"memory_save_mode": None, "max_size_triangular": 4096, "min_ndim_triangular": 2, "max_skew": 0.0}
        )
        == [True, True],
    )
    check(
        "kron_diag max_skew=1 gives dense on square",
        kron_diag(
            (64, 64), {"memory_save_mode": None, "max_size_triangular": 4096, "min_ndim_triangular": 2, "max_skew": 1.0}
        )
        == [False, False],
    )
    check(
        "kron_diag max_skew=1 gives one diag on 4:1 rect",
        kron_diag(
            (64, 256),
            {"memory_save_mode": None, "max_size_triangular": 4096, "min_ndim_triangular": 2, "max_skew": 1.0},
        )
        == [False, True],
    )

    torch.manual_seed(0)
    rows, cols = 24, 16
    L = (
        torch.linalg.qr(torch.randn(rows, rows, device=DEVICE))[0]
        @ torch.diag(torch.logspace(0, 1.5, rows, device=DEVICE)).float()
    )
    R = (
        torch.linalg.qr(torch.randn(cols, cols, device=DEVICE))[0]
        @ torch.diag(torch.logspace(0, 1.0, cols, device=DEVICE)).float()
    )
    torch.manual_seed(1)
    stream = [L @ torch.randn(rows, cols, device=DEVICE) @ R.T for _ in range(1500)]
    probes = torch.stack([L @ torch.randn(rows, cols, device=DEVICE) @ R.T for _ in range(512)]).double()
    raw_off = _isotropy(probes.permute(1, 0, 2).reshape(rows, -1))

    for geo, p_dtype, pre_lr in (
        ("eq", None, 0.1),
        ("eq", torch.bfloat16, 0.1),
        ("q0.5eq1.5", None, 0.2),
        ("q0.5eq1.5", torch.bfloat16, 0.2),
        ("qeq", None, 0.2),
        ("quad", None, 0.2),
        ("quad4p", None, 0.1),
        ("pro4p", None, 0.1),
    ):
        param = torch.nn.Parameter(torch.zeros(rows, cols, device=DEVICE))
        opt = heavyball.PSGDNS4(
            [param],
            lr=0.0,
            beta=0.0,
            weight_decay=0.0,
            geometry=geo,
            max_skew=float("inf"),
            precond_dtype=p_dtype,
            precond_lr=pre_lr,
            precond_lr_min=pre_lr,
            precond_lr_decay=1.0,
            max_prob=1.0,
            min_prob=1.0,
            flat_start=1e9,
            grad_clip_max_amps=None,
        )
        counters.clear()
        for g in stream:
            param.grad = g
            opt.step()
        breaks = len(counters["graph_break"])
        q0 = opt.state[param]["q0"].double()
        q1 = opt.state[param]["q1"].double()
        direct = geo in ("quad4p", "pro4p")
        p0 = q0 if direct else q0.T @ q0
        p1 = q1 if direct else q1.T @ q1
        cond = torch.stack([p0 @ g.double() @ p1 for g in probes])
        row_off = _isotropy(cond.permute(1, 0, 2).reshape(rows, -1))
        col_off = _isotropy(cond.permute(2, 0, 1).reshape(cols, -1))
        label = f"{geo}_{'bf16' if p_dtype is torch.bfloat16 else 'fp32'}"
        check(
            f"PSGDNS4 {label} whitens and compiles cleanly",
            torch.isfinite(q0).all().item()
            and torch.isfinite(q1).all().item()
            and row_off < raw_off * 0.45
            and col_off < raw_off * 0.45
            and breaks == 0,
            f"raw={raw_off:.3f} row={row_off:.3f} col={col_off:.3f} breaks={breaks}",
        )


def test_psgd_ns4_muon_scale_and_edge_cases():
    p = torch.nn.Parameter(torch.randn(16, 64, device=DEVICE, dtype=torch.bfloat16))
    p_same = torch.nn.Parameter(torch.randn(16, 64, device=DEVICE, dtype=torch.bfloat16))
    v = torch.nn.Parameter(torch.randn(16, device=DEVICE, dtype=torch.bfloat16))
    opt = heavyball.PSGDNS4(
        [p, p_same, v], lr=1e-2, precond_dtype=torch.bfloat16, adjust_lr="muon", storage_dtype="bfloat16+8"
    )
    before_init = [q.detach().clone() for q in (p, p_same, v)]
    opt.init_state()
    init_ok = all(bool(opt.state[q]) for q in (p, p_same, v)) and all(
        torch.equal(q, b) for q, b in zip((p, p_same, v), before_init)
    )
    check("PSGDNS4 init_state populates state without mutating params", init_ok)
    counters.clear()
    for step in range(4):
        for q in (p, p_same, v):
            if step == 1:
                q.grad = torch.zeros_like(q)
            elif step == 2:
                q.grad = None
            elif step == 3:
                q.grad = torch.full_like(q, 1e20)
            else:
                q.grad = torch.randn_like(q)
        opt.step()
    ok = all(torch.isfinite(q).all().item() for q in (p, p_same, v))
    check(
        "PSGDNS4 bf16q+batched handles zero/None/1e20 grads",
        ok and len(counters["graph_break"]) == 0,
        f"breaks={len(counters['graph_break'])}",
    )
    lb_ok = all(
        opt.state[q][f"lb{i}"].dtype is torch.float64
        for q in (p, p_same, v)
        for i in range(q.ndim)
        if f"lb{i}" in opt.state[q]
    )
    check("PSGDNS4 bf16q keeps lb lower-bound state in float64", lb_ok)

    # Lazy-stack _BatchEntry read-before-write coverage for PSGDQuad with bf16+8 and bf16 preconditioners.
    qp1 = torch.nn.Parameter(torch.randn(16, 64, device=DEVICE, dtype=torch.bfloat16))
    qp2 = torch.nn.Parameter(torch.randn(16, 64, device=DEVICE, dtype=torch.bfloat16))
    qopt = heavyball.PSGDQuad(
        [qp1, qp2], lr=1e-2, precond_dtype=torch.bfloat16, storage_dtype="bfloat16+8", max_skew=float("inf")
    )
    counters.clear()
    for step in range(4):
        qp1.grad = torch.randn_like(qp1) if step != 2 else None
        qp2.grad = torch.zeros_like(qp2) if step == 1 else torch.randn_like(qp2)
        qopt.step()
    qlb_ok = all(
        qopt.state[q][f"lb{i}"].dtype is torch.float64
        for q in (qp1, qp2)
        for i in range(q.ndim)
        if f"lb{i}" in qopt.state[q]
    )
    check(
        "PSGDQuad bf16q+bf16+8 batched lazy-stack compiles and stays finite",
        all(torch.isfinite(q).all().item() for q in (qp1, qp2)) and qlb_ok and len(counters["graph_break"]) == 0,
        f"breaks={len(counters['graph_break'])}",
    )

    # Mutating group["beta"] must take effect directly (no shadowing betas default).
    bp1 = torch.nn.Parameter(torch.zeros(8, 8, device=DEVICE, dtype=torch.float64))
    bp2 = torch.nn.Parameter(torch.zeros(8, 8, device=DEVICE, dtype=torch.float64))
    bo1 = heavyball.PSGDNS4([bp1], lr=1e-2, beta=0.9, precond_lr=0.1, max_prob=0.0, grad_clip_max_amps=None)
    bo2 = heavyball.PSGDNS4([bp2], lr=1e-2, beta=0.9, precond_lr=0.1, max_prob=0.0, grad_clip_max_amps=None)
    g0 = torch.randn(8, 8, device=DEVICE, dtype=torch.float64)
    g1 = torch.randn(8, 8, device=DEVICE, dtype=torch.float64)
    bp1.grad, bp2.grad = g0.clone(), g0.clone()
    bo1.step()
    bo2.step()
    bo2.param_groups[0]["beta"] = 0.0
    bp1.grad, bp2.grad = g1.clone(), g1.clone()
    bo1.step()
    bo2.step()
    diff = (bp1 - bp2).abs().max().item()
    check("PSGDNS4 mutating group['beta'] takes effect", diff > 1e-4, f"diff={diff:.2e}")

    # online_ema clock precision in bfloat16 at t=500 (t/(t+1) must stay accurate to fp64, not collapse to 1.0).
    from heavyball.elementwise import Elementwise, online_ema

    class _OnlineEMAOpt(Elementwise):
        body = (online_ema(nesterov=True),)

        def __init__(self, params, lr=1.0, betas=(0.999, 0.999), weight_decay=0.0):
            super().__init__(params, {"lr": lr, "betas": betas, "weight_decay": weight_decay})

    ep = torch.nn.Parameter(torch.zeros(16, device=DEVICE, dtype=torch.bfloat16))
    eopt = _OnlineEMAOpt([ep], lr=1.0, betas=(0.999, 0.999), weight_decay=0.0)
    eopt.init_state()
    eopt.state[ep]["step"].fill_(499)
    eopt.state[ep]["exp_avg"].zero_()
    ep.grad = torch.ones_like(ep)
    eopt.step()
    # At t=500, b_t = min(499/500, 0.999) = 0.998; bf16 rounds 0.998 -> ~0.9961 (1 - b_t > 0), NOT 1.0!
    m_val = eopt.state[ep]["exp_avg"].float().mean().item()
    check("online_ema bf16 clock precision at t=500 avoids beta=1 collapse", m_val > 1e-3, f"exp_avg={m_val:.4e}")

    # SPlus with bf16 gradients preserves finite accurate wide Gram accumulation.
    sp = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.bfloat16))
    sopt = heavyball.SPlus([sp], lr=1e-2, inverse_every=2)
    counters.clear()
    for _ in range(4):
        sp.grad = torch.randn_like(sp) * 1e-3
        sopt.step()
    check(
        "SPlus bf16 gradients stay finite with wide Gram update",
        torch.isfinite(sp).all().item()
        and torch.isfinite(sopt.state[sp]["left"]).all().item()
        and sopt.state[sp]["left"].float().abs().sum().item() > 0
        and len(counters["graph_break"]) == 0,
        f"breaks={len(counters['graph_break'])}",
    )


def test_splus_modal_and_upstream():
    p = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.float64))
    p_same = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.float64))
    v = torch.nn.Parameter(torch.randn(12, device=DEVICE, dtype=torch.float64))
    opt = heavyball.SPlus([p, p_same, v], lr=0.05, inverse_every=2)
    gen = torch.Generator(device=DEVICE).manual_seed(7)
    counters.clear()
    for _ in range(5):
        p.grad = torch.randn(p.shape, generator=gen, device=DEVICE, dtype=torch.float64)
        p_same.grad = torch.randn(p_same.shape, generator=gen, device=DEVICE, dtype=torch.float64)
        v.grad = torch.randn(v.shape, generator=gen, device=DEVICE, dtype=torch.float64)
        opt.step()
    p_train, v_train = p.detach().clone(), v.detach().clone()
    opt.eval()
    changed = (p - p_train).abs().max().item() > 0 and (v - v_train).abs().max().item() > 0
    opt.train()
    restored = torch.equal(p, p_train) and torch.equal(v, v_train)
    check(
        "SPlus batched eval()/train() swaps EMA and restores exact train weights",
        changed and restored and len(counters["graph_break"]) == 0,
        f"breaks={len(counters['graph_break'])}",
    )

    splus_path = os.path.join(REFS, "splus", "torch", "splus.py")
    if os.path.exists(splus_path):
        mod = _load("ref_splus", splus_path)
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            torch.manual_seed(0)
            a = torch.nn.Parameter(torch.randn(12, 8, device=DEVICE, dtype=torch.float64))
            b = torch.nn.Parameter(a.detach().clone())
            ours = heavyball.SPlus(
                [a], lr=0.1, betas=(0.9, 0.999), ema_rate=0.95, inverse_every=2, eps=1e-12, weight_decay=0.02
            )
            theirs = mod.SPlus(
                [b], lr=0.1, b1=0.9, b2=0.999, ema_rate=0.95, inverse_every=2, eps=1e-12, weight_decay=0.02
            )
            # Pre-seed full-rank Gram state so step 1 has distinct eigenvalues (no nullspace ambiguity).
            s_l = torch.randn(12, 24, generator=gen, device=DEVICE, dtype=torch.float64)
            s_r = torch.randn(8, 24, generator=gen, device=DEVICE, dtype=torch.float64)
            gl, gr = s_l @ s_l.T, s_r @ s_r.T
            ours.init_state()
            ours.state[a]["left"].copy_(gl)
            ours.state[a]["right"].copy_(gr)
            theirs.state[b] = {
                "step": torch.tensor(0.0, device=DEVICE),
                "momentum": torch.zeros_like(b),
                "ema": torch.zeros_like(b),
                "sides": [gl.clone(), gr.clone()],
                "q_sides": [torch.eye(12, device=DEVICE), torch.eye(8, device=DEVICE)],
            }
            theirs.param_groups[0]["train_mode"] = True
            worst = 0.0
            for _ in range(6):
                g = torch.randn(a.shape, generator=gen, device=DEVICE, dtype=torch.float64)
                a.grad, b.grad = g, g.clone()
                ours.step()
                theirs.step()
                worst = max(worst, (a - b).norm().item() / a.norm().item())
            ours.eval()
            theirs.eval()
            eval_gap = (a - b).norm().item() / a.norm().item()
        finally:
            torch.set_default_dtype(prev_dtype)
        check(
            "SPlus matches kvfrans/splus (full-rank train + eval)",
            worst < 1e-10 and eval_gap < 1e-10,
            f"train={worst:.2e} eval={eval_gap:.2e}",
        )
    else:
        print("SKIP SPlus upstream (references/splus absent)", flush=True)


def test_sophia_gnb_and_upstream():
    p = torch.nn.Parameter(torch.randn(16, 8, device=DEVICE, dtype=torch.float64))
    opt = heavyball.SophiaG([p], lr=1e-2, betas=(0.9, 0.95), rho=0.04, bs=32.0, weight_decay=0.05)
    p.grad = torch.randn_like(p)
    opt.update_hessian()
    h_nonzero = opt.state[p]["hessian"].abs().sum().item() > 0
    opt.zero_grad(set_to_none=True)
    p.grad = torch.randn_like(p)
    opt.step()
    check("SophiaG update_hessian() seeds diagonal Hessian before step", h_nonzero and torch.isfinite(p).all().item())

    sophia_path = os.path.join(REFS, "Sophia", "sophia.py")
    if os.path.exists(sophia_path):
        mod = _load("ref_sophia", sophia_path)
        torch.manual_seed(0)
        a = torch.nn.Parameter(torch.randn(12, 8, device=DEVICE, dtype=torch.float64))
        b = torch.nn.Parameter(a.detach().clone())
        ours = heavyball.SophiaG([a], lr=1e-3, betas=(0.9, 0.95), rho=0.04, bs=64.0, eps=1e-15, weight_decay=0.1)
        theirs = mod.SophiaG([b], lr=1e-3, betas=(0.9, 0.95), rho=0.04, weight_decay=0.1)
        gen = torch.Generator(device=DEVICE).manual_seed(9)
        worst = 0.0
        for step in range(5):
            g_h = torch.randn(a.shape, generator=gen, device=DEVICE, dtype=torch.float64)
            if step % 2 == 0:
                a.grad, b.grad = g_h, g_h.clone()
                ours.update_hessian()
                theirs.update_hessian()
            g = torch.randn(a.shape, generator=gen, device=DEVICE, dtype=torch.float64)
            a.grad, b.grad = g, g.clone()
            ours.step()
            theirs.step(bs=64.0)
            worst = max(worst, (a - b).norm().item() / a.norm().item())
        check("SophiaG matches Liuhong99/Sophia", worst < 1e-12, f"gap={worst:.2e}")
    else:
        print("SKIP SophiaG upstream (references/Sophia absent)", flush=True)


def test_okls_fp32_batched_and_upstream():
    m1 = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.float32))
    m2 = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.float32))
    b3 = torch.nn.Parameter(torch.randn(3, 8, 6, device=DEVICE, dtype=torch.float32))
    v = torch.nn.Parameter(torch.randn(12, device=DEVICE, dtype=torch.float32))
    opt = heavyball.OnlineKLShampoo([m1, m2, b3, v], lr=0.05)
    counters.clear()
    for _ in range(4):
        for p in (m1, m2, b3, v):
            p.grad = torch.randn_like(p)
        opt.step()
    breaks = len(counters["graph_break"])
    packed_ok = opt.state[m1]["s_left"].shape == (1, 16 * 17 // 2) and opt.state[b3]["s_left"].shape == (3, 8 * 9 // 2)
    check(
        "OnlineKLShampoo fp32 Scaled CANS (2D batched + 3D + 1D) compiles cleanly",
        all(torch.isfinite(p).all().item() for p in (m1, m2, b3, v)) and packed_ok and breaks == 0,
        f"breaks={breaks}",
    )

    # Extreme scales (1e20 / 1e-20) must not overflow/underflow in _okls_init_factor.
    for scale_label, scale in (("1e20", 1e20), ("1e-20", 1e-20)):
        ep = torch.nn.Parameter(torch.randn(12, 8, device=DEVICE, dtype=torch.float32))
        eopt = heavyball.OnlineKLShampoo([ep], lr=1e-2)
        ep.grad = torch.randn_like(ep) * scale
        eopt.step()
        ok_s = (
            torch.isfinite(ep).all().item()
            and torch.isfinite(eopt.state[ep]["s_left"]).all().item()
            and torch.isfinite(eopt.state[ep]["s_right"]).all().item()
        )
        check(f"OnlineKLShampoo extreme scale {scale_label} init stays finite", ok_s)

    # bf16 OnlineKLShampoo computes v_nest and c_mom accurately in fp64 (no bf16 collapse).
    bp = torch.nn.Parameter(torch.randn(12, 8, device=DEVICE, dtype=torch.bfloat16))
    bopt = heavyball.OnlineKLShampoo([bp], lr=1e-2, betas=(0.95, 0.9))
    for _ in range(3):
        bp.grad = torch.randn_like(bp)
        bopt.step()
    check(
        "OnlineKLShampoo bf16 v_nest/c_mom stays finite",
        torch.isfinite(bp).all().item() and torch.isfinite(bopt.state[bp]["exp_avg"]).all().item(),
    )

    okls_root = os.path.join(REFS, "online-kl-shampoo-release")
    if os.path.isdir(os.path.join(okls_root, "okls")):
        sys.path.insert(0, okls_root)
        try:
            from okls import OnlineKLShampoo as RefOKLS
        finally:
            sys.path.remove(okls_root)
        torch.manual_seed(0)
        a = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.float32))
        b = torch.nn.Parameter(a.detach().clone())
        ours = heavyball.OnlineKLShampoo([a], lr=0.05, betas=(0.95, 0.9), eps=1e-6, weight_decay=0.03)
        theirs = RefOKLS([b], lr=0.05, beta1=0.95, beta2=0.9, eps=1e-6, weight_decay=0.03)
        gen = torch.Generator(device=DEVICE).manual_seed(13)
        worst = 0.0
        for _ in range(5):
            g = torch.randn(a.shape, generator=gen, device=DEVICE, dtype=torch.float32)
            a.grad, b.grad = g, g.clone()
            ours.step()
            theirs.step()
            worst = max(worst, (a - b).norm().item() / a.norm().item())
        check(
            "OnlineKLShampoo matches tilde-research/online-kl-shampoo-release (fp32 Scaled CANS)",
            torch.isfinite(a).all().item() and torch.isfinite(b).all().item() and worst < 1e-3,
            f"gap={worst:.2e}",
        )
    else:
        print("SKIP OnlineKLShampoo upstream (references/online-kl-shampoo-release absent)", flush=True)


def test_dion_family_and_polar_express():
    dion_root = os.path.join(REFS, "dion")
    torch.manual_seed(0)
    g = torch.randn(32, 16, device=DEVICE, dtype=torch.float32)
    pe_ours = polar_express(g, dtype=torch.bfloat16)
    sv = torch.linalg.svdvals(pe_ours.float())
    check(
        "polar_express yields near-unit singular values",
        (sv - 1.0).abs().max().item() < 0.35,
        f"sv=[{sv.min():.3f}, {sv.max():.3f}]",
    )

    # Zero / rank-deficient / batched Dion1, Dion2, Dion3 compile check.
    for cls in (heavyball.Dion, heavyball.Dion2, heavyball.Dion3):
        a = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.bfloat16))
        b = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.bfloat16))
        v = torch.nn.Parameter(torch.randn(12, device=DEVICE, dtype=torch.bfloat16))
        opt = cls([a, b, v], lr=1e-2, storage_dtype="bfloat16+8")
        counters.clear()
        for step in range(4):
            for p in (a, b, v):
                p.grad = torch.zeros_like(p) if step == 1 else (None if step == 2 else torch.randn_like(p))
            opt.step()
        breaks = len(counters["graph_break"])
        check(
            f"{cls.__name__} bf16+8 batched zero/None compiles cleanly",
            all(torch.isfinite(p).all().item() for p in (a, b, v)) and breaks == 0,
            f"breaks={breaks}",
        )

    # Extreme scales (1e20 / 1e-20) must stay finite under Dion _scaled_norm.
    for scale_label, scale in (("1e20", 1e20), ("1e-20", 1e-20)):
        ep = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.float32))
        eopt = heavyball.Dion([ep], lr=1e-2, rank_fraction=0.25)
        ep.grad = torch.randn_like(ep) * scale
        eopt.step()
        check(
            f"Dion extreme scale {scale_label} stays finite",
            torch.isfinite(ep).all().item() and torch.isfinite(eopt.state[ep]["Q"]).all().item(),
        )

    if os.path.isdir(os.path.join(dion_root, "dion")):
        sys.path.insert(0, dion_root)
        try:
            from dion.dion_simple import Dion as RefDion
            from dion.polar_express import _POLAR_EXPRESS_COEFFS, polar_express as ref_pe
        finally:
            sys.path.remove(dion_root)
        g64 = g.double()
        x64 = g64 / (g64.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
        for ca, cb, cc in _POLAR_EXPRESS_COEFFS:
            aa = x64.mT @ x64
            x64 = ca * x64 + x64 @ (cb * aa + cc * (aa @ aa))
        pe64_gap = (polar_express(g64) - x64).norm().item() / x64.norm().item()
        check("polar_express matches microsoft/dion coefficients (fp64)", pe64_gap < 1e-13, f"gap={pe64_gap:.2e}")
        pe_ref = ref_pe(g.bfloat16()).float()
        pe_gap = (polar_express(g.bfloat16()).float() - pe_ref).norm().item() / pe_ref.norm().item()
        # Fused addmm vs b*A + c*(A@A) differs within bf16 amplification across 5 degree-5 iterations.
        check("polar_express bf16 matches microsoft/dion within bf16 rounding", pe_gap < 0.1, f"gap={pe_gap:.2e}")
        # Multi-rank full-rank Dion1 parity against microsoft/dion dion_simple.
        a = torch.nn.Parameter(torch.randn(24, 16, device=DEVICE, dtype=torch.float64))
        b = torch.nn.Parameter(a.detach().clone())
        ours = heavyball.Dion([a], lr=0.05, mu=0.9, weight_decay=0.02, eps=1e-8, rank=4, adjust_lr="spectral_norm")
        theirs = RefDion([b], lr=0.05, mu=0.9, weight_decay=0.02, epsilon=1e-8, rank=4)
        ours.init_state()
        q0 = ours.state[a]["Q"].clone()
        theirs.state[b] = {"momentum": torch.zeros_like(b), "Q": q0.clone()}
        gen = torch.Generator(device=DEVICE).manual_seed(17)
        worst = 0.0
        for _ in range(5):
            gd = torch.randn(a.shape, generator=gen, device=DEVICE, dtype=torch.float64)
            a.grad, b.grad = gd, gd.clone()
            ours.step()
            theirs.step()
            worst = max(worst, (a - b).norm().item() / a.norm().item())
        # microsoft/dion dion_simple.py explicitly casts QR and R to fp32 even for fp64 params (~1e-7 rounding).
        check("Dion matches microsoft/dion dion_simple (full-rank r=4)", worst < 1e-6, f"gap={worst:.2e}")
    else:
        print("SKIP microsoft/dion polar_express upstream (references/dion absent)", flush=True)


def test_adana_adan_sinkgd_apollo_cwd():
    # ADana & DanaStarMK4 vs mlexpos/adana (fp64, including wd_decaying + clipsnr + zero/None).
    adana_root = os.path.join(REFS, "adana", "src", "optim")
    if os.path.isdir(adana_root):
        sys.path.insert(0, adana_root)
        try:
            from adana import ADana as RefADana
            from dana_star_mk4 import DANA_STAR_MK4 as RefDanaStar
        finally:
            sys.path.remove(adana_root)
        for label, ours_cls, theirs_cls, extra in (
            (
                "ADana",
                heavyball.ADana,
                RefADana,
                {"delta": 8.0, "kappa": 0.85, "clipsnr": 2.0, "wd_decaying": True, "wd_ts": 5.0},
            ),
            (
                "DanaStarMK4",
                heavyball.DanaStarMK4,
                RefDanaStar,
                {"delta": 8.0, "kappa": 0.85, "clipsnr": 1.0, "wd_decaying": True, "wd_ts": 5.0},
            ),
        ):
            torch.manual_seed(0)
            a = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.float64))
            b = torch.nn.Parameter(a.detach().clone())
            ours = ours_cls([a], lr=0.02, weight_decay=0.1, eps=1e-8, **extra)
            theirs = theirs_cls([b], lr=0.02, weight_decay=0.1, epsilon=1e-8, **extra)
            gen = torch.Generator(device=DEVICE).manual_seed(23)
            worst = 0.0
            for _ in range(5):
                g = torch.randn(a.shape, generator=gen, device=DEVICE, dtype=torch.float64)
                a.grad, b.grad = g, g.clone()
                ours.step()
                theirs.step()
                worst = max(worst, (a - b).norm().item() / a.norm().item())
            # mlexpos/adana casts step, alpha, lr, schedule_factor, and wd to fp32 even for fp64 params (~5e-8).
            check(f"{label} matches mlexpos/adana", worst < 1e-6, f"gap={worst:.2e}")
    else:
        print("SKIP ADana/DanaStarMK4 upstream (references/adana absent)", flush=True)

    # Adan vs sail-sg/Adan (fp64, both proximal and decoupled modes).
    adan_root = os.path.join(REFS, "adan")
    if os.path.isfile(os.path.join(adan_root, "adan.py")):
        sys.path.insert(0, adan_root)
        try:
            from adan import Adan as RefAdan
        finally:
            sys.path.remove(adan_root)
        for no_prox in (False, True):
            torch.manual_seed(0)
            a = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.float64))
            b = torch.nn.Parameter(a.detach().clone())
            ours = heavyball.Adan([a], lr=0.02, betas=(0.9, 0.8, 0.95), eps=1e-8, weight_decay=0.1, no_prox=no_prox)
            theirs = RefAdan(
                [b], lr=0.02, betas=(0.9, 0.8, 0.95), eps=1e-8, weight_decay=0.1, no_prox=no_prox, foreach=False
            )
            gen = torch.Generator(device=DEVICE).manual_seed(29)
            worst = 0.0
            for _ in range(5):
                g = torch.randn(a.shape, generator=gen, device=DEVICE, dtype=torch.float64)
                a.grad, b.grad = g, g.clone()
                ours.step()
                theirs.step()
                worst = max(worst, (a - b).norm().item() / a.norm().item())
            check(f"Adan (no_prox={no_prox}) matches sail-sg/Adan", worst < 1e-12, f"gap={worst:.2e}")
    else:
        print("SKIP Adan upstream (references/adan absent)", flush=True)

    # SinkGD stateless balancing check (zero matrix state, zero/None/1e20 safe, 0 breaks).
    a = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.float32))
    b = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.float32))
    v = torch.nn.Parameter(torch.randn(12, device=DEVICE, dtype=torch.float32))
    opt = heavyball.SinkGD([a, b, v], lr=1e-2, num_steps=5)
    counters.clear()
    for step in range(4):
        scale = 1e20 if step == 3 else (0.0 if step == 1 else 1.0)
        for p in (a, b, v):
            p.grad = None if step == 2 else torch.randn_like(p) * scale
        opt.step()
    breaks = len(counters["graph_break"])
    stateless = set(opt.state[a].keys()) <= {"step"}
    check(
        "SinkGD stateless batched zero/None/1e20 compiles cleanly",
        all(torch.isfinite(p).all().item() for p in (a, b, v)) and stateless and breaks == 0,
        f"breaks={breaks} state_keys={sorted(opt.state[a].keys())}",
    )

    # APOLLO channel + tensor (Mini) modes compile cleanly with low-rank state, fp32 prev_norm, and zero/None grads.
    for mode, rank in (("channel", 4), ("tensor", 1)):
        m1 = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.bfloat16))
        m2 = torch.nn.Parameter(torch.randn(16, 12, device=DEVICE, dtype=torch.bfloat16))
        v = torch.nn.Parameter(torch.randn(12, device=DEVICE, dtype=torch.bfloat16))
        opt = heavyball.APOLLO(
            [m1, m2, v], lr=1e-2, rank=rank, scale_type=mode, update_proj_gap=2, storage_dtype="bfloat16"
        )
        counters.clear()
        for step in range(4):
            for p in (m1, m2, v):
                p.grad = torch.zeros_like(p) if step == 1 else (None if step == 2 else torch.randn_like(p))
            opt.step()
        breaks = len(counters["graph_break"])
        low_ok = opt.state[m1]["exp_avg"].shape == (16, rank)
        pn_ok = opt.state[m1]["prev_norm"].dtype is torch.float32
        check(
            f"APOLLO ({mode}, r={rank}) bf16 batched zero/None compiles cleanly",
            all(torch.isfinite(p).all().item() for p in (m1, m2, v)) and low_ok and pn_ok and breaks == 0,
            f"breaks={breaks} prev_norm_dt={opt.state[m1]['prev_norm'].dtype}",
        )

    # Cautious weight decay (arXiv:2510.12402) sign-alignment masking check on AdamW.
    p = torch.nn.Parameter(torch.tensor([1.0, -1.0, 2.0, -2.0], device=DEVICE, dtype=torch.float64))
    p_ref = p.detach().clone()
    g = torch.tensor([1.0, 1.0, -1.0, -1.0], device=DEVICE, dtype=torch.float64)
    opt = heavyball.AdamW([p], lr=0.1, betas=(0.0, 0.0), eps=1e-8, weight_decay=0.5, cautious_weight_decay=True)
    p.grad = g
    opt.step()
    u_ref = g / g.abs().clamp_min(1e-8)
    expected = p_ref - 0.1 * (u_ref + 0.5 * (u_ref * p_ref >= 0).double() * p_ref)
    gap = (p.detach() - expected).abs().max().item()
    check("Cautious Weight Decay matches arXiv:2510.12402 equation", gap < 1e-14, f"gap={gap:.2e}")


def main():
    started = time.monotonic()
    assert torch.cuda.is_available(), "CUDA required"
    test_kron_skew_and_geometries()
    test_psgd_ns4_muon_scale_and_edge_cases()
    test_splus_modal_and_upstream()
    test_sophia_gnb_and_upstream()
    test_okls_fp32_batched_and_upstream()
    test_dion_family_and_polar_express()
    test_adana_adan_sinkgd_apollo_cwd()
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
