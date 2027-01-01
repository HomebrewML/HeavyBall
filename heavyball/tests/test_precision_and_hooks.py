"""Verification gates for Milestone 1 & 4: float16 stochastic rounding, signed-RTN bfloat16+8 storage,
lossless bfloat16+16 master weights (True/"bfloat16+16" and "bfloat16+8") across elementwise/Modal/SAM/
whole-leaf/retraction families, and opt-in compiled step_in_backward hooks."""

import math
import sys
import time
import traceback

import torch
from torch import nn
from torch._dynamo.utils import counters

import heavyball
from heavyball.optimizer import (
    Stored,
    _pack_bf16_ecc,
    _rounding_scope,
    _stochastic_round_fp16,
    promote,
    step_in_backward,
)

RESULTS: list[bool] = []
DEVICE = "cuda"


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    suffix = f" ({detail})" if detail else ""
    print(f"{'PASS' if ok else 'FAIL'} {name}{suffix}", flush=True)


def test_float16_stochastic_rounding() -> None:
    # 1. Exact unbiasedness & strict two-neighbor support across normals, subnormals, and boundary.
    step = torch.tensor(7, dtype=torch.int64, device=DEVICE)
    n = 200_000
    cases = [
        ("normal_1.0+0.3ulp", 1.0 + 0.3 * 2.0**-10),
        ("normal_neg", -(3.5 + 0.7 * 2.0**-9)),
        ("normal_large", 1024.0 + 0.25 * 1.0),
        ("subnormal_mid", 3.4 * 2.0**-24),
        ("subnormal_tiny", 0.25 * 2.0**-24),
        ("subnormal_neg", -7.6 * 2.0**-24),
        ("boundary_sub_norm", 2.0**-14 - 0.4 * 2.0**-24),
    ]
    unbiased_ok = True
    support_ok = True
    worst_z = 0.0
    for idx, (_label, val) in enumerate(cases):
        x = torch.full((n,), val, dtype=torch.float32, device=DEVICE)
        with _rounding_scope(step, 0, n, idx + 1):
            r = _stochastic_round_fp16(x)
        assert r.dtype is torch.float16 and r.is_cuda
        rf = r.double()
        uniq = torch.unique(rf)
        # Every rounded value must be one of the two bracketing fp16 numbers.
        if uniq.numel() == 1:
            support_ok &= abs(uniq[0].item() - val) == 0.0
        elif uniq.numel() == 2:
            lo, hi = uniq[0].item(), uniq[1].item()
            support_ok &= lo <= val <= hi
            p = (val - lo) / (hi - lo)
            std = math.sqrt(p * (1.0 - p) / n) * (hi - lo)
            z = abs(rf.mean().item() - val) / max(std, 1e-30)
            worst_z = max(worst_z, z)
            unbiased_ok &= z < 5.0
        else:
            support_ok = False
    check(
        "float16 SR unbiasedness + 2-neighbor support across normals/subnormals/boundary",
        unbiased_ok and support_ok,
        f"worst_z={worst_z:.2f}",
    )

    # 2. Finite clamp at +-65504, exact zero preservation, and determinism.
    extreme = torch.tensor(
        [0.0, -0.0, 65504.0, 70000.0, 1e12, -65504.0, -70000.0, -1e12], dtype=torch.float32, device=DEVICE
    )
    with _rounding_scope(step, 0, extreme.numel(), 99):
        r1 = _stochastic_round_fp16(extreme)
    with _rounding_scope(step, 0, extreme.numel(), 99):
        r2 = _stochastic_round_fp16(extreme)
    clamp_ok = (
        torch.equal(r1, r2)
        and torch.isfinite(r1).all().item()
        and r1[0].item() == 0.0
        and r1[1].item() == 0.0
        and r1[3].item() == 65504.0
        and r1[4].item() == 65504.0
        and r1[6].item() == -65504.0
        and r1[7].item() == -65504.0
    )
    check("float16 SR finite clamp +-65504, zero preservation, and determinism", clamp_ok)

    # 3. Compiled optimizer steps with storage_dtype="float16" (0 graph breaks, float16 states, finite).
    opt_ok = True
    for cls, kw in (
        (heavyball.AdamW, dict(lr=1e-2)),
        (heavyball.SGD, dict(lr=1e-2)),
        (heavyball.LaProp, dict(lr=1e-2)),
        (heavyball.MuonAdamW, dict(lr=1e-2)),
        (heavyball.SOAP, dict(lr=1e-2, precondition_frequency=2)),
    ):
        torch.manual_seed(11)
        p1 = nn.Parameter(torch.randn(16, 16, device=DEVICE, dtype=torch.float16) * 0.2)
        p2 = nn.Parameter(torch.randn(16, device=DEVICE, dtype=torch.float16) * 0.2)
        opt = cls([p1, p2], storage_dtype="float16", **kw)
        counters.clear()
        for _ in range(4):
            p1.grad = torch.randn_like(p1) * 0.1
            p2.grad = torch.randn_like(p2) * 0.1
            opt.step()
        breaks = len(counters["graph_break"])
        no_ecc = all(not k.endswith(".ecc") for p in (p1, p2) for k in opt.state[p])
        has_fp16 = any(v.dtype is torch.float16 for p in (p1, p2) for v in opt.state[p].values())
        finite = torch.isfinite(p1).all().item() and torch.isfinite(p2).all().item()
        opt_ok &= breaks == 0 and no_ecc and has_fp16 and finite
    check("storage_dtype='float16' compiled across AdamW/SGD/LaProp/MuonAdamW/SOAP (0 graph breaks)", opt_ok)


def test_bfloat16_plus_16_lossless() -> None:
    # 1. Exact fp32 bit-for-bit round-trip across normals, subnormals, +-0, +-inf, NaN.
    torch.manual_seed(22)
    rand_vals = torch.randn(50_000, dtype=torch.float32, device=DEVICE) * (
        2.0 ** torch.randint(-120, 120, (50_000,), device=DEVICE).float()
    )
    special = torch.tensor(
        [
            0.0,
            -0.0,
            2.0**-149,
            -(2.0**-149),
            2.0**-140,
            2.0**-127,
            2.0**-126,
            -(2.0**-126),
            1.0,
            -1.0,
            math.pi,
            3.38e38,
            -3.38e38,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
        dtype=torch.float32,
        device=DEVICE,
    )
    vals = torch.cat([rand_vals, special])
    bf, ecc = _pack_bf16_ecc(vals, torch.uint8)
    restored = promote(Stored(bf, ecc))
    finite_mask = torch.isfinite(vals)
    bits_exact = torch.equal(restored[finite_mask].view(torch.int32), vals[finite_mask].view(torch.int32))
    # Verify bf is unbiased round-to-nearest (within 0.5 bf16 ULP of vals for every normal).
    normal_mask = finite_mask & (vals.abs() >= 2.0**-126)
    bf_err = (bf[normal_mask].float() - vals[normal_mask]).abs()
    bf_ulp = torch.exp2(((vals[normal_mask].view(torch.int32) >> 23) & 0xFF).float() - 127.0) * (2.0**-7)
    rtn_ok = (bf_err <= 0.5 * bf_ulp * (1.0 + 1e-6)).all().item()
    inf_ok = torch.equal(restored[torch.isinf(vals)], vals[torch.isinf(vals)])
    nan_ok = torch.isnan(restored[torch.isnan(vals)]).all().item()
    u8_shape_ok = ecc.dtype is torch.uint8 and ecc.shape == (*vals.shape, 2)
    check(
        "master_weights bfloat16+16 exact bit-identical fp32 round-trip + round-to-nearest bf16 (normals, subnormals, +-0, +-inf, NaN)",
        bits_exact and rtn_ok and inf_ok and nan_ok and u8_shape_ok,
        f"bits_exact={bits_exact} rtn_ok={rtn_ok} u8_shape_ok={u8_shape_ok}",
    )

    # 2. Signed-RTN bfloat16+8: zero magnitude bias on bf16 primary & reconstructed value, negative int8 residuals.
    step = torch.tensor(7, dtype=torch.int64, device=DEVICE)
    with _rounding_scope(step, 0, vals.numel(), 23):
        bf8, ecc8 = _pack_bf16_ecc(vals, torch.int8)
    r8 = promote(Stored(bf8, ecc8))
    u_mag = 1.0 + torch.rand(200_000, dtype=torch.float32, device=DEVICE)
    u_sign = torch.where(torch.rand(200_000, dtype=torch.float32, device=DEVICE) < 0.5, -1.0, 1.0)
    u_vals = u_mag * u_sign
    with _rounding_scope(step, 0, u_vals.numel(), 29):
        bf8_u, ecc8_u = _pack_bf16_ecc(u_vals, torch.int8)
    r8_u = promote(Stored(bf8_u, ecc8_u))
    bf_mag_bias = (bf8_u.float().abs() - u_vals.abs()).mean().item()
    r8_mag_bias = (r8_u.abs() - u_vals.abs()).mean().item()
    r8_max_err = (r8_u - u_vals).abs().max().item()
    bf8_ok = (
        ecc8.dtype is torch.int8
        and ecc8.shape == vals.shape
        and (ecc8 < 0).any().item()
        and (ecc8_u < 0).any().item()
        and torch.equal(r8[torch.isinf(vals)], vals[torch.isinf(vals)])
        and torch.isnan(r8[torch.isnan(vals)]).all().item()
        and abs(bf_mag_bias) < 1e-4
        and abs(r8_mag_bias) < 1e-5
        and r8_max_err <= 2.0**-15 * (1.0 + 1e-5)
    )
    check(
        "bfloat16+8 signed-RTN pack/promote unbiased on bf16 primary + reconstructed value with negative int8 residuals",
        bf8_ok,
        f"bf_mag_bias={bf_mag_bias:.2e} r8_mag_bias={r8_mag_bias:.2e} max_err={r8_max_err:.2e}",
    )

    # 3. Optimizer trajectory with storage_dtype="bfloat16+8" compiles cleanly and uses signed int8 residuals.
    match_ok = True
    max_gap = 0.0
    for cls, kw in (
        (heavyball.AdamW, dict(lr=1e-2)),
        (heavyball.MuonAdamW, dict(lr=1e-2)),
        (heavyball.SOAP, dict(lr=1e-2, precondition_frequency=2)),
        (heavyball.PSGDKron, dict(lr=1e-2, max_prob=1.0, min_prob=1.0, flat_start=1e9)),
    ):
        torch.manual_seed(33)
        p_a = [nn.Parameter(torch.randn(12, 8, device=DEVICE)), nn.Parameter(torch.randn(8, device=DEVICE))]
        p_b = [nn.Parameter(p.detach().clone()) for p in p_a]
        opt_a = cls(p_a, storage_dtype="bfloat16+8", **kw)
        opt_b = cls(p_b, storage_dtype="float32", **kw)
        counters.clear()
        for step_i in range(5):
            torch.manual_seed(100 + step_i)
            gs = [torch.randn_like(p) for p in p_a]
            for pa, pb, g in zip(p_a, p_b, gs):
                pa.grad, pb.grad = g, g.clone()
            opt_a.step()
            opt_b.step()
        breaks = len(counters["graph_break"])
        gap = max((pa - pb).abs().max().item() for pa, pb in zip(p_a, p_b))
        max_gap = max(max_gap, gap)
        ecc_vals = [v for p in p_a for k, v in opt_a.state[p].items() if k.endswith(".ecc")]
        has_i8 = bool(ecc_vals) and all(v.dtype is torch.int8 for v in ecc_vals)
        has_neg = any((v < 0).any().item() for v in ecc_vals)
        match_ok &= gap <= 1e-3 and breaks == 0 and has_i8 and has_neg
    check(
        "storage_dtype='bfloat16+8' signed-RTN matches 'float32' across AdamW/MuonAdamW/SOAP/PSGDKron",
        match_ok,
        f"max_gap={max_gap:.2e}",
    )


def _fp32_master_oracle_step(cls, params_bf16, grads_list, **kw):
    """Reference fp32-master-weight training loop using plain fp32 copies + bf16 weight cast."""
    masters = [nn.Parameter(p.detach().float().clone()) for p in params_bf16]
    opt = cls(masters, **kw)
    for gs in grads_list:
        for m, g in zip(masters, gs):
            m.grad = g.float().clone()
        opt.step()
    return masters, opt


def test_master_weights() -> None:
    # 1. Tiny-update accumulation: 1000 steps of 1e-5 on bf16 weights around 1.0 (ulp = 7.8125e-3).
    torch.manual_seed(44)
    w0 = torch.ones(256, dtype=torch.bfloat16, device=DEVICE)
    p_ref = nn.Parameter(w0.float().clone())
    o_ref = heavyball.SGD([p_ref], lr=1e-5, beta=0.0, weight_decay=0.0)
    p16 = nn.Parameter(w0.clone())
    p8 = nn.Parameter(w0.clone())
    o16 = heavyball.SGD([p16], lr=1e-5, beta=0.0, weight_decay=0.0, master_weights=True)
    o8 = heavyball.SGD([p8], lr=1e-5, beta=0.0, weight_decay=0.0, master_weights="bfloat16+8")
    g = torch.full_like(w0, -1.0)
    g_ref = g.float()
    counters.clear()
    for _ in range(1000):
        p_ref.grad = g_ref
        p16.grad = g
        p8.grad = g
        o_ref.step()
        o16.step()
        o8.step()
    breaks = len(counters["graph_break"])
    m16 = promote(Stored(p16.detach(), o16.state[p16]["param.ecc"]))
    m8 = promote(Stored(p8.detach(), o8.state[p8]["param.ecc"]))
    err16 = (m16 - p_ref.detach()).abs().max().item()
    err8 = (m8 - p_ref.detach()).abs().mean().item()
    dt_ok = (
        o16.state[p16]["param.ecc"].dtype is torch.uint8
        and o16.state[p16]["param.ecc"].shape == (*p16.shape, 2)
        and o8.state[p8]["param.ecc"].dtype is torch.int8
    )
    bf_moved = p16.float().mean().item() > 1.005 and p8.float().mean().item() > 1.005
    check(
        "master_weights=True & 'bfloat16+8' accumulate 1000 x 1e-5 sub-ULP updates on bf16",
        err16 == 0.0 and err8 < 2e-3 and dt_ok and bf_moved and breaks == 0,
        f"err16={err16:.2e} err8={err8:.2e} breaks={breaks}",
    )

    # 2. Exact match vs fp32 master oracle across elementwise, whole-leaf matrix, and retraction families.
    fam_ok = True
    worst_fam = 0.0
    for label, cls, kw in (
        ("AdamW", heavyball.AdamW, dict(lr=2e-2, weight_decay=0.1)),
        ("LaProp", heavyball.LaProp, dict(lr=2e-2, weight_decay=0.1)),
        ("Lion", heavyball.Lion, dict(lr=1e-2, weight_decay=0.1)),
        ("SOAP", heavyball.SOAP, dict(lr=2e-2, precondition_frequency=2)),
        ("MuonAdamW", heavyball.MuonAdamW, dict(lr=2e-2, weight_decay=0.05)),
        ("PSGDKron", heavyball.PSGDKron, dict(lr=2e-2, max_prob=1.0, min_prob=1.0, flat_start=1e9)),
        ("Oblique", heavyball.Oblique, dict(lr=2e-2)),
        ("SpEL", heavyball.SpEL, dict(lr=2e-2)),
        ("Scion", heavyball.Scion, dict(lr=2e-2)),
        ("AdamW+frob_ball", heavyball.AdamW, dict(lr=5e-2, post=(heavyball.frob_ball(1.5),))),
        ("AdamW+row_ball", heavyball.AdamW, dict(lr=5e-2, post=(heavyball.row_ball(1.0),))),
        ("Muon+spectral_ball", heavyball.Muon, dict(lr=5e-2, post=(heavyball.spectral_ball(1.5),))),
    ):
        torch.manual_seed(55)
        p_init = [
            nn.Parameter(torch.randn(12, 8, device=DEVICE, dtype=torch.bfloat16) * 0.3),
            nn.Parameter(torch.randn(8, device=DEVICE, dtype=torch.bfloat16) * 0.3),
        ]
        grads_seq = [[torch.randn_like(p) * 0.2 for p in p_init] for _ in range(4)]
        # Note: Scion/Oblique/SpEL/retract/SOAP read `param` in fp32 (promoted Stored); fp32 master oracle matches exact fp32 param!
        ref_masters, _ = _fp32_master_oracle_step(cls, p_init, grads_seq, **kw)
        p_mw = [nn.Parameter(p.detach().clone()) for p in p_init]
        opt_mw = cls(p_mw, master_weights=True, **kw)
        counters.clear()
        for gs in grads_seq:
            for p, g in zip(p_mw, gs):
                p.grad = g.clone()
            opt_mw.step()
        breaks = len(counters["graph_break"])
        gap = max(
            (promote(Stored(p.detach(), opt_mw.state[p]["param.ecc"])) - rm.detach()).abs().max().item()
            for p, rm in zip(p_mw, ref_masters)
        )
        # Newton-Schulz / Polar Express runs in bf16 when param.dtype is bfloat16 (SpEL's Stiefel retraction runs
        # in wide(p.dtype)=fp32, while its update NS factor still uses bf16); fp32-compute families match to 1e-6.
        ns_bf16 = label in ("MuonAdamW", "SpEL", "Scion", "Muon+spectral_ball")
        tol = 2e-2 if ns_bf16 else 1e-6
        bf_gap = max(
            (p.detach().float() - rm.detach().bfloat16().float()).abs().max().item() for p, rm in zip(p_mw, ref_masters)
        )
        bf_tol = 2e-2 if ns_bf16 else 0.0
        worst_fam = max(worst_fam, gap)
        if not (gap <= tol and bf_gap <= bf_tol and breaks == 0):
            print(f"  MISMATCH {label}: gap={gap:.2e} bf_gap={bf_gap:.2e} breaks={breaks}", flush=True)
            fam_ok = False
    check(
        "master_weights=True matches fp32-master oracle across 12 families (elementwise/matrix/retract, 0 breaks)",
        fam_ok,
        f"worst_gap={worst_fam:.2e}",
    )

    # 3. Modal optimizers (SFAdamW, MSAM, MSAMLaProp, SPlus): step + eval()/train() restore bit-exact!
    modal_ok = True
    for label, cls, kw in (
        ("SFAdamW", heavyball.SFAdamW, dict(lr=5e-2)),
        ("MSAM", heavyball.MSAM, dict(lr=5e-2, sam_step_size=0.05)),
        ("MSAMLaProp", heavyball.MSAMLaProp, dict(lr=3e-2, sam_step_size=0.05)),
        ("SPlus", heavyball.SPlus, dict(lr=5e-2, inverse_every=2)),
    ):
        torch.manual_seed(66)
        p_init = [
            nn.Parameter(torch.randn(10, 8, device=DEVICE, dtype=torch.bfloat16) * 0.3),
            nn.Parameter(torch.randn(8, device=DEVICE, dtype=torch.bfloat16) * 0.3),
        ]
        grads_seq = [[torch.randn_like(p) * 0.2 for p in p_init] for _ in range(4)]
        ref_masters, ref_opt = _fp32_master_oracle_step(cls, p_init, grads_seq, **kw)
        p_mw = [nn.Parameter(p.detach().clone()) for p in p_init]
        opt_mw = cls(p_mw, master_weights=True, **kw)
        for gs in grads_seq:
            for p, g in zip(p_mw, gs):
                p.grad = g.clone()
            opt_mw.step()
        snap_p = [p.detach().clone() for p in p_mw]
        snap_ecc = [opt_mw.state[p]["param.ecc"].clone() for p in p_mw]
        opt_mw.eval()
        ref_opt.eval()
        eval_gap = max(
            (promote(Stored(p.detach(), opt_mw.state[p]["param.ecc"])) - rm.detach()).abs().max().item()
            for p, rm in zip(p_mw, ref_masters)
        )
        opt_mw.train()
        ref_opt.train()
        restore_gap = max(
            (promote(Stored(p.detach(), opt_mw.state[p]["param.ecc"])) - promote(Stored(sp, se))).abs().max().item()
            for p, sp, se in zip(p_mw, snap_p, snap_ecc)
        )
        # Pure-swap modals (MSAM/MSAMLaProp/SPlus) restore bit-identically; SFAdamW lerps by 1/beta1 (fp32 ~1e-6).
        restored_ok = (
            restore_gap < 1e-5
            if label == "SFAdamW"
            else all(
                torch.equal(p, sp) and torch.equal(opt_mw.state[p]["param.ecc"], se)
                for p, sp, se in zip(p_mw, snap_p, snap_ecc)
            )
        )
        if not (eval_gap < 1e-5 and restored_ok):
            print(f"  MODAL MISMATCH {label}: eval_gap={eval_gap:.2e} restore_gap={restore_gap:.2e}", flush=True)
            modal_ok = False
    check("master_weights=True Modal eval()/train() matches fp32 oracle and restores bit-exact", modal_ok)

    # 4. SAM + master_weights=True matches fp32-master SAM cleanly (0 graph breaks).
    torch.manual_seed(77)
    net_bf = nn.Sequential(nn.Linear(8, 6), nn.Tanh(), nn.Linear(6, 4)).to(DEVICE, torch.bfloat16)
    net_fp = nn.Sequential(nn.Linear(8, 6), nn.Tanh(), nn.Linear(6, 4)).to(DEVICE, torch.float32)
    with torch.no_grad():
        for pf, pb in zip(net_fp.parameters(), net_bf.parameters()):
            pf.copy_(pb.float())
    sam_bf = heavyball.SAM(heavyball.AdamW(net_bf.parameters(), lr=2e-2, master_weights=True), ball=0.05)
    sam_fp = heavyball.SAM(heavyball.AdamW(net_fp.parameters(), lr=2e-2), ball=0.05)
    x_in = torch.randn(4, 8, device=DEVICE, dtype=torch.bfloat16)
    counters.clear()
    for _ in range(3):

        def c_bf():
            sam_bf.zero_grad()
            loss = net_bf(x_in).float().square().mean()
            loss.backward()
            return loss

        def c_fp():
            sam_fp.zero_grad()
            loss = net_fp(x_in.float()).square().mean()
            loss.backward()
            return loss

        sam_bf.step(c_bf)
        sam_fp.step(c_fp)
    sam_breaks = len(counters["graph_break"])
    sam_gap = max(
        (promote(Stored(pb.detach(), sam_bf.optimizer.state[pb]["param.ecc"])) - pf.detach()).abs().max().item()
        for pb, pf in zip(net_bf.parameters(), net_fp.parameters())
    )
    check(
        "SAM + master_weights=True finite, close to fp32 SAM, 0 graph breaks",
        sam_breaks == 0 and sam_gap < 2e-2 and all(torch.isfinite(p).all().item() for p in net_bf.parameters()),
        f"sam_gap={sam_gap:.2e} breaks={sam_breaks}",
    )

    # 5. Mixed bf16+fp32 group, state_dict round-trip, and loud validation errors.
    p_bf = nn.Parameter(torch.randn(8, 8, device=DEVICE, dtype=torch.bfloat16))
    p_fp = nn.Parameter(torch.randn(8, device=DEVICE, dtype=torch.float32))
    opt_mix = heavyball.AdamW([p_bf, p_fp], lr=1e-2, master_weights=True)
    p_bf.grad = torch.randn_like(p_bf) * 0.1
    p_fp.grad = torch.randn_like(p_fp) * 0.1
    opt_mix.step()
    mix_ok = "param.ecc" in opt_mix.state[p_bf] and "param.ecc" not in opt_mix.state[p_fp]
    sd = opt_mix.state_dict()
    p_bf2 = nn.Parameter(p_bf.detach().clone())
    p_fp2 = nn.Parameter(p_fp.detach().clone())
    opt_mix2 = heavyball.AdamW([p_bf2, p_fp2], lr=1e-2, master_weights=True)
    opt_mix2.load_state_dict(sd)
    sd_ok = torch.equal(opt_mix2.state[p_bf2]["param.ecc"], opt_mix.state[p_bf]["param.ecc"])
    g1, g2 = torch.randn_like(p_bf) * 0.1, torch.randn_like(p_fp) * 0.1
    p_bf.grad, p_fp.grad = g1, g2
    p_bf2.grad, p_fp2.grad = g1.clone(), g2.clone()
    opt_mix.step()
    opt_mix2.step()
    sd_step_ok = torch.equal(p_bf, p_bf2) and torch.equal(
        opt_mix.state[p_bf]["param.ecc"], opt_mix2.state[p_bf2]["param.ecc"]
    )

    fp16_rejected = False
    try:
        p16_bad = nn.Parameter(torch.randn(4, device=DEVICE, dtype=torch.float16))
        p16_bad.grad = torch.randn_like(p16_bad)
        heavyball.AdamW([p16_bad], lr=1e-2, master_weights=True).step()
    except ValueError:
        fp16_rejected = True
    invalid_rejected = False
    try:
        heavyball.AdamW([nn.Parameter(torch.randn(4, device=DEVICE))], lr=1e-2, master_weights="float64")  # type: ignore[arg-type]
    except ValueError:
        invalid_rejected = True
    check(
        "master_weights mixed bf16+fp32, state_dict round-trip, and loud float16/invalid rejection",
        mix_ok and sd_ok and sd_step_ok and fp16_rejected and invalid_rejected,
    )


def test_step_in_backward() -> None:
    # 1. Exact numerical match vs opt.step() across elementwise optimizers & storage/master modes.
    match_ok = True
    for label, dtype, make_opt in (
        ("AdamW_fp32", torch.float32, lambda ps: heavyball.AdamW(ps, lr=2e-2, weight_decay=0.05)),
        ("SGD_fp32", torch.float32, lambda ps: heavyball.SGD(ps, lr=5e-2, beta=0.9, weight_decay=0.01)),
        ("LaProp_fp32", torch.float32, lambda ps: heavyball.LaProp(ps, lr=2e-2, weight_decay=0.05)),
        (
            "AdamW_bf16+8_master",
            torch.bfloat16,
            lambda ps: heavyball.AdamW(ps, lr=2e-2, storage_dtype="bfloat16+8", master_weights=True),
        ),
        (
            "AdamW_fp16",
            torch.float16,
            lambda ps: heavyball.AdamW(ps, lr=2e-2, storage_dtype="float16"),
        ),
    ):
        torch.manual_seed(88)
        m_ref = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 8)).to(
            DEVICE, dtype
        )
        m_hook = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 8)).to(
            DEVICE, dtype
        )
        m_hook.load_state_dict(m_ref.state_dict())
        opt_ref = make_opt(m_ref.parameters())
        opt_hook = make_opt(m_hook.parameters())
        with step_in_backward(opt_hook) as handle:
            for step_i in range(4):
                torch.manual_seed(200 + step_i)
                x = torch.randn(4, 16, device=DEVICE, dtype=dtype)
                m_ref(x).float().square().mean().backward()
                opt_ref.step()
                opt_ref.zero_grad(set_to_none=True)

                m_hook(x).float().square().mean().backward()
                # Gradients must already be freed immediately after backward.
                if not all(p.grad is None for p in m_hook.parameters()):
                    match_ok = False
        assert not handle.handles
        tol = 1e-5 if dtype is torch.float32 else 2e-2
        gap = max((a.float() - b.float()).abs().max().item() for a, b in zip(m_ref.parameters(), m_hook.parameters()))
        if gap > tol:
            print(f"  HOOK MISMATCH {label}: gap={gap:.2e}", flush=True)
            match_ok = False
    check("step_in_backward matches opt.step() and frees param.grad across 5 configs", match_ok)

    # 2. Shared kernel reuse across identical-shape layers (0 graph breaks, single compile per shape).
    torch.manual_seed(89)
    stack = nn.Sequential(*[nn.Linear(64, 64, bias=False, device=DEVICE) for _ in range(8)])
    opt_s = heavyball.AdamW(stack.parameters(), lr=1e-2)
    x = torch.randn(4, 64, device=DEVICE)
    counters.clear()
    with step_in_backward(opt_s):
        stack(x).square().mean().backward()
        g_after_step1 = counters["stats"]["unique_graphs"]
        stack(x).square().mean().backward()
        g_after_step2 = counters["stats"]["unique_graphs"]
    breaks = len(counters["graph_break"])
    check(
        "step_in_backward reuses 1 compiled kernel across 8 identical layers (0 graph breaks)",
        g_after_step1 == 1 and g_after_step2 == 1 and breaks == 0,
        f"graphs_s1={g_after_step1} graphs_s2={g_after_step2} breaks={breaks}",
    )

    # 3. Lower peak GPU VRAM than deferred opt.step() on a deep MLP.
    torch.manual_seed(90)

    def measure_peak(use_hook: bool) -> int:
        import gc

        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        m = nn.Sequential(*[nn.Linear(1024, 1024, bias=False, device=DEVICE) for _ in range(16)])
        opt = heavyball.AdamW(m.parameters(), lr=1e-3)
        opt.init_state()
        inp = torch.randn(2, 1024, device=DEVICE)
        # Warmup compilation before measuring steady-state peak VRAM under the same handle.
        if use_hook:
            with step_in_backward(opt):
                m(inp).square().mean().backward()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                m(inp).square().mean().backward()
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated()
        else:
            m(inp).square().mean().backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            m(inp).square().mean().backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
        del m, opt, inp
        gc.collect()
        torch.cuda.empty_cache()
        return peak

    peak_deferred = measure_peak(False)
    peak_hook = measure_peak(True)
    saved_mb = (peak_deferred - peak_hook) / (1024 * 1024)
    # 16 * 1024 * 1024 * 4B = 64 MiB of gradients avoided; expect clear saving (> 30 MiB).
    check(
        "step_in_backward reduces peak GPU memory vs deferred opt.step()",
        saved_mb > 30.0,
        f"deferred={peak_deferred / 1048576:.1f}MiB hook={peak_hook / 1048576:.1f}MiB saved={saved_mb:.1f}MiB",
    )

    # 4. Loud rejection of incompatible optimizers (palm=True is now supported in-graph!).
    p = nn.Parameter(torch.randn(8, 8, device=DEVICE))
    bad_opts = [
        ("SOAP", heavyball.SOAP([p], lr=1e-2)),
        ("MuonAdamW", heavyball.MuonAdamW([p], lr=1e-2)),
        ("SFAdamW", heavyball.SFAdamW([p], lr=1e-2)),
        ("SAM", heavyball.SAM(heavyball.AdamW([p], lr=1e-2))),
        ("TRUEGRAD", heavyball.AdamW([p], lr=1e-2, second_moment=heavyball.TRUEGRAD)),
        ("SNAT_KEY", heavyball.SGD([p], lr=1e-2, gradient=heavyball.SNAT_KEY)),
    ]
    rejected = []
    for name, opt_bad in bad_opts:
        try:
            step_in_backward(opt_bad)  # type: ignore[arg-type]
        except ValueError:
            rejected.append(name)
    m_palm = nn.Sequential(nn.Linear(8, 8, bias=False), nn.Linear(8, 8, bias=False)).to(DEVICE)
    opt_palm = heavyball.AdamW(m_palm.parameters(), lr=1e-2, palm=True)
    with step_in_backward(opt_palm) as h_palm:
        m_palm(torch.randn(4, 8, device=DEVICE)).square().mean().backward()
        palm_graphs = len(h_palm._compiled)
    check(
        "step_in_backward loudly rejects incompatible optimizers and supports palm=True",
        len(rejected) == len(bad_opts) and palm_graphs == 1 and all(q.grad is None for q in m_palm.parameters()),
        f"rejected={rejected} palm_graphs={palm_graphs}",
    )


def main() -> None:
    started = time.monotonic()
    assert torch.cuda.is_available() and torch.ones((), device=DEVICE).is_cuda
    for fn in (
        test_float16_stochastic_rounding,
        test_bfloat16_plus_16_lossless,
        test_master_weights,
        test_step_in_backward,
    ):
        try:
            fn()
        except Exception as err:
            traceback.print_exc()
            check(fn.__name__, False, f"{type(err).__name__}: {err}")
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
