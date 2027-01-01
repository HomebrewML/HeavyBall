"""Single-GPU CUDA verification gates for HeavyBall 4 Elegance Phase 3 fixes.

Run directly with:
    python3 heavyball/tests/test_elegance_phase3.py
"""

import math
import struct
import sys
import time
import traceback
from typing import Any

import torch
from torch import nn
from torch._dynamo.utils import counters
from torch.nn import functional as F

import heavyball
import heavyball.elementwise as hb_elem
import heavyball.matrix as hb_matrix
import heavyball.optimizer as hb_opt
from heavyball.optimizer import (
    CODECS,
    MASTER_CODECS,
    StateSlot,
    StatKey,
    Stored,
    _pack_bf16_ecc,
    _rounding_scope,
    _split_bf16_int8,
    _stochastic_round_fp16,
    compile_step,
    promote,
    reads_of,
    reads_param_of,
    resolve_slots,
    step_in_backward,
    stochastic_round,
    transform,
    use_compile_mode,
    write_modal,
)
from heavyball.stats import (
    SNAT,
    SNAT_KEY,
    TRUEGRAD,
    OuterFactor,
    SingleFactor,
    TrueGrad,
    _damped_solve_batch,
    _unscale,
    attach,
    observe,
    snat_direction,
    snat_param_groups,
)

RESULTS: list[bool] = []
DEVICE = "cuda"


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    suffix = f" ({detail})" if detail else ""
    print(f"{'PASS' if ok else 'FAIL'} {name}{suffix}", flush=True)


def _raises(exc_type: type[BaseException], fn: Any) -> tuple[bool, str]:
    try:
        fn()
    except exc_type as err:
        return True, f"{type(err).__name__}: {err}"
    except Exception as err:
        return False, f"wrong exception {type(err).__name__}: {err}"
    return False, f"did not raise {exc_type.__name__}"


def _i32(bits: int) -> int:
    return struct.unpack("i", struct.pack("I", bits))[0]


def _fp64_snat_oracle(samples: torch.Tensor, damping: float) -> torch.Tensor:
    flat = samples.double().flatten(1)
    s_count = flat.shape[0]
    gram = flat @ flat.T
    reg = gram + (damping * gram.trace() / s_count) * torch.eye(s_count, dtype=torch.float64, device=flat.device)
    alpha = torch.linalg.solve(reg, torch.ones(s_count, dtype=torch.float64, device=flat.device))
    return (samples.double() * alpha.view(s_count, *(1,) * (samples.ndim - 1))).sum(0)


def _fp16_ulp(x: torch.Tensor) -> torch.Tensor:
    exp = torch.floor(torch.log2(x.abs().clamp_min(2.0**-14))).clamp_min(-14.0)
    return torch.exp2(exp - 10.0)


def test_unscale_step1_gradscaler_and_zero_grad() -> None:
    torch.manual_seed(101)
    lin = nn.Linear(8, 8, bias=True, device=DEVICE, dtype=torch.float32)
    ref = nn.Linear(8, 8, bias=True, device=DEVICE, dtype=torch.float32)
    ref.load_state_dict(lin.state_dict())
    x = torch.randn(6, 8, device=DEVICE, dtype=torch.float32)

    scaler = torch.amp.GradScaler("cuda", init_scale=65536.0)
    assert scaler._scale is None and scaler.get_scale() == 65536.0

    # Direct _unscale check before GradScaler.scale() has populated _scale.
    probe = torch.tensor([1.0, -2.5, 0.25], device=DEVICE, dtype=torch.float32)
    unscaled_direct = _unscale(probe, torch.float32, scaler)
    direct_ok = torch.equal(unscaled_direct, probe)

    opt = heavyball.AdamW(lin.parameters(), lr=1e-3, gradient=SNAT_KEY)
    with observe(lin, snat=0.1, scaler=scaler, loss_reduction="mean"), observe(ref, snat=0.1, loss_reduction="mean"):
        # Unscaled step-1 backward with enabled GradScaler whose _scale is still None.
        loss_s1 = lin(x).square().mean()
        loss_s1.backward()
        ref(x).square().mean().backward()

        s0 = lin.weight.snat.detach().clone()
        s0_ref = ref.weight.snat.detach().clone()
        assert s0.is_cuda and s0_ref.is_cuda
        non_vacuous = s0.abs().max().item() > 1e-4
        not_inflated = s0.abs().max().item() < 1e3
        s1_close = torch.allclose(s0, s0_ref, rtol=5e-2, atol=1e-6)
        b1_close = torch.allclose(lin.bias.snat, ref.bias.snat, rtol=5e-2, atol=1e-6)

        # Clear with set_to_none=True, then verify a scaled step-2 (where _scale == 65536) matches unscaled ref.
        opt.zero_grad(set_to_none=True)
        cleared_none = lin.weight.snat is None and lin.bias.snat is None and lin.weight.grad is None
        ref.zero_grad(set_to_none=True)

        loss_s2 = lin(x).square().mean()
        scaler.scale(loss_s2).backward()
        ref(x).square().mean().backward()
        assert scaler._scale is not None and scaler._scale.item() == 65536.0
        s2 = lin.weight.snat.detach().clone()
        s2_close = torch.allclose(s2, ref.weight.snat, rtol=5e-2, atol=1e-6)

        # Clear with set_to_none=False, then confirm a fresh backward overwrites zeroed buffers cleanly.
        opt.zero_grad(set_to_none=False)
        cleared_zero = (
            lin.weight.snat is not None
            and lin.weight.snat.abs().max().item() == 0.0
            and lin.bias.snat is not None
            and lin.bias.snat.abs().max().item() == 0.0
            and lin.weight.grad.abs().max().item() == 0.0
        )
        ref.zero_grad(set_to_none=False)

        scaler.scale(lin(x).square().mean()).backward()
        ref(x).square().mean().backward()
        s3_close = torch.allclose(lin.weight.snat, ref.weight.snat, rtol=5e-2, atol=1e-6)

    check(
        "_unscale preserves unscaled step-1 with GradScaler(65536), unscales step-2, and clears on zero_grad(True/False)",
        direct_ok
        and non_vacuous
        and not_inflated
        and s1_close
        and b1_close
        and cleared_none
        and s2_close
        and cleared_zero
        and s3_close,
        f"direct={direct_ok} s0_max={s0.abs().max().item():.3e} s1_ok={s1_close} b1_ok={b1_close} "
        f"clr_none={cleared_none} s2_ok={s2_close} clr_zero={cleared_zero} s3_ok={s3_close}",
    )


def test_snat_param_groups_and_graft_validation() -> None:
    class _CustomLeaf(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.alpha = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.alpha

    class _MixedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 16)
            self.emb_untied = nn.Embedding(32, 16)
            self.lin = nn.Linear(16, 16)
            self.norm = nn.LayerNorm(16)
            self.custom = _CustomLeaf(16)
            self.head = nn.Linear(16, 32)
            self.head.weight = self.emb.weight

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            h = self.emb(idx) + self.emb_untied(idx)
            h = self.custom(self.norm(torch.tanh(self.lin(h))))
            return self.head(h)

    torch.manual_seed(202)
    model = _MixedModel().to(DEVICE)
    expected_snat = {
        id(model.lin.weight),
        id(model.lin.bias),
        id(model.norm.weight),
        id(model.norm.bias),
        id(model.head.bias),
    }
    expected_tg = {id(model.emb.weight), id(model.emb_untied.weight)}
    expected_other = {id(model.custom.alpha)}

    def _check_groups(groups: list[dict[str, Any]]) -> tuple[bool, str]:
        snat_ids, tg_ids, other_ids = set(), set(), set()
        routing_ok = True
        for g in groups:
            g_key = g.get("gradient")
            sm_key = g.get("second_moment")
            pids = {id(p) for p in g["params"]}
            if g_key == SNAT_KEY and sm_key is None:
                snat_ids |= pids
            elif g_key is None and sm_key == TRUEGRAD:
                tg_ids |= pids
            elif g_key is None and sm_key is None:
                other_ids |= pids
            else:
                routing_ok = False
        exact = routing_ok and snat_ids == expected_snat and tg_ids == expected_tg and other_ids == expected_other
        return exact, f"snat={len(snat_ids)} tg={len(tg_ids)} other={len(other_ids)} route_ok={routing_ok}"

    pg_fn = snat_param_groups(
        model, truegrad=True, snat_kwargs={"lr": 1e-2}, truegrad_kwargs={"lr": 1e-2}, other_kwargs={"lr": 1e-2}
    )
    ok_fn, d_fn = _check_groups(pg_fn)

    with observe(model, truegrad=True, snat=0.1, loss_reduction="mean") as h:
        pg_h = h.param_groups(snat_kwargs={"lr": 1e-2}, truegrad_kwargs={"lr": 1e-2}, other_kwargs={"lr": 1e-2})
        ok_h, d_h = _check_groups(pg_h)
        opt_routed = heavyball.AdamW(pg_h)
        idx = torch.randint(0, 32, (2, 4), device=DEVICE)
        model(idx).square().mean().backward()
        opt_routed.step()
        opt_routed.zero_grad(set_to_none=True)
        stepped_ok = all(torch.isfinite(p).all().item() for p in model.parameters())

    check(
        "snat_param_groups(truegrad=True) and StatsHandle.param_groups() route SNAT/TrueGrad/fallback identically",
        ok_fn and ok_h and stepped_ok,
        f"fn=({d_fn}) handle=({d_h}) stepped={stepped_ok}",
    )

    p_bad = nn.Parameter(torch.randn(8, 8, device=DEVICE))
    ok_err_adam, d_err_adam = _raises(
        ValueError,
        lambda: heavyball.AdamW([p_bad], lr=1e-2, gradient=SNAT_KEY, second_moment=TRUEGRAD, graft=False),
    )
    ok_err_laprop, d_err_lp = _raises(
        ValueError,
        lambda: heavyball.LaProp([p_bad], lr=1e-2, gradient=SNAT_KEY, second_moment=TRUEGRAD, graft=False),
    )
    check(
        "explicit SNAT + TRUEGRAD + graft=False raises ValueError",
        ok_err_adam and ok_err_laprop,
        f"adam={d_err_adam[:60]}; laprop={d_err_lp[:60]}",
    )

    torch.manual_seed(203)
    lin = nn.Linear(8, 8, bias=True, device=DEVICE, dtype=torch.float32)
    x = torch.randn(8, 8, device=DEVICE, dtype=torch.float32)
    target = torch.randn(8, 8, device=DEVICE, dtype=torch.float32)
    opt_graft = heavyball.AdamW(
        lin.parameters(), lr=1e-1, gradient=SNAT_KEY, second_moment=TRUEGRAD, graft=True, weight_decay=0.0
    )
    losses: list[float] = []
    with observe(lin, truegrad=True, snat=0.1, loss_reduction="mean"):
        for _ in range(20):
            loss = (lin(x) - target).square().mean()
            losses.append(float(loss.item()))
            loss.backward()
            opt_graft.step()
            opt_graft.zero_grad(set_to_none=True)
    converged = all(math.isfinite(v) for v in losses) and losses[-1] < 0.25 * losses[0]
    check(
        "explicit SNAT + TRUEGRAD + graft=True converges cleanly",
        converged,
        f"loss0={losses[0]:.4e} loss_end={losses[-1]:.4e}",
    )


def test_compile_plan_invalidation_and_sam_restore() -> None:
    # 1. Mutating routing hyperparameter group["max_dim"] switches chain cleanly (does not reuse stale plan).
    torch.manual_seed(301)
    p = nn.Parameter(torch.randn(16, 16, device=DEVICE, dtype=torch.float32))
    g1 = torch.randn_like(p)
    g2 = torch.randn_like(p)
    opt_sp = heavyball.SPlus(
        [p], lr=1e-2, max_dim=32, weight_decay=0.0, betas=(0.9, 0.999), ema_rate=0.99, inverse_every=100
    )
    p.grad = g1
    opt_sp.step()
    assert "left" in opt_sp.state[p] and opt_sp.route(p, opt_sp.param_groups[0]) == "matrix"
    left_after_s1 = opt_sp.state[p]["left"].clone()
    p_after_s1 = p.detach().clone()
    m_after_s1 = opt_sp.state[p]["exp_avg"].clone()
    plan_routes_1 = {pl.route_snapshot for pl in opt_sp._plans.values()}

    opt_sp.param_groups[0]["max_dim"] = 8
    assert opt_sp.route(p, opt_sp.param_groups[0]) == "vector"
    p.grad = g2
    opt_sp.step()
    plan_routes_2 = {pl.route_snapshot for pl in opt_sp._plans.values()}
    left_untouched = torch.equal(opt_sp.state[p]["left"], left_after_s1)
    # Expected vector step: m = lerp(m1, g2, 0.1), u = sign(m), scaled_lr = lr * nonstandard_constant.
    m_exp = m_after_s1.lerp(g2, 1.0 - 0.9)
    p_exp = p_after_s1 - (1e-2 * 0.001) * m_exp.sign()
    vec_exact = torch.allclose(p.detach(), p_exp, rtol=1e-6, atol=1e-7)
    check(
        "mutating group['max_dim'] invalidates CompiledStepPlan and switches SPlus chain to vector",
        plan_routes_1 == {(("matrix",),)} and (("vector",),) in plan_routes_2 and left_untouched and vec_exact,
        f"routes1={plan_routes_1} routes2={plan_routes_2} left_eq={left_untouched} vec_exact={vec_exact}",
    )

    # 2. Plain-tensor p.set_(...) shape change (and stride change) triggers clean replan.
    torch.manual_seed(302)
    p_sh = nn.Parameter(torch.randn(8, 8, device=DEVICE, dtype=torch.float32))
    opt_sgn = heavyball.SignSGD([p_sh], lr=1e-2, weight_decay=0.0)
    p_sh.grad = torch.randn(8, 8, device=DEVICE, dtype=torch.float32)
    opt_sgn.step()
    plans_before = len(opt_sgn._plans)
    new_val = torch.randn(16, 4, device=DEVICE, dtype=torch.float32)
    new_grad = torch.randn(16, 4, device=DEVICE, dtype=torch.float32)
    with torch.no_grad():
        p_sh.set_(new_val.clone())
    p_sh.grad = new_grad
    opt_sgn.step()
    shape_ok = tuple(p_sh.shape) == (16, 4) and torch.allclose(
        p_sh.detach(), new_val - 1e-2 * new_grad.sign(), rtol=1e-6, atol=1e-7
    )
    compiled_grew = len(opt_sgn._compiled) >= 2 and plans_before == 1

    # Also check same-shape transposed stride change via p.set_(...) on AdamW.
    p_st = nn.Parameter(torch.randn(8, 8, device=DEVICE, dtype=torch.float32))
    opt_st = heavyball.AdamW([p_st], lr=1e-2, weight_decay=0.0)
    p_st.grad = torch.randn(8, 8, device=DEVICE, dtype=torch.float32)
    opt_st.step()
    t_val = torch.randn(8, 8, device=DEVICE, dtype=torch.float32).t()
    assert t_val.stride() == (1, 8)
    with torch.no_grad():
        p_st.set_(t_val.clone(memory_format=torch.preserve_format))
    p_st.grad = torch.randn(8, 8, device=DEVICE, dtype=torch.float32)
    opt_st.step()
    stride_ok = p_st.stride() == (1, 8) and torch.isfinite(p_st).all().item() and len(opt_st._compiled) == 2
    check(
        "plain-tensor p.set_(...) shape and stride changes trigger clean replan",
        shape_ok and compiled_grew and stride_ok,
        f"shape_ok={shape_ok} compiled_grew={compiled_grew} stride_ok={stride_ok}",
    )

    # 3. load_state_dict clears _plans, _compiled, and _bw_handles caches cleanly.
    lin = nn.Linear(8, 8, bias=False, device=DEVICE, dtype=torch.float32)
    opt_lsd = heavyball.AdamW(lin.parameters(), lr=1e-2)
    x = torch.randn(4, 8, device=DEVICE)
    lin(x).square().mean().backward()
    opt_lsd.step()
    opt_lsd.zero_grad(set_to_none=True)
    sd = opt_lsd.state_dict()
    warm_ok = len(opt_lsd._plans) > 0 and len(opt_lsd._compiled) > 0
    opt_lsd.load_state_dict(sd)
    cleared_opt = len(opt_lsd._plans) == 0 and len(opt_lsd._compiled) == 0

    with step_in_backward(opt_lsd) as bw_h:
        lin(x).square().mean().backward()
        bw_warm = len(bw_h._compiled) > 0 and len(bw_h._salts) > 0
        opt_lsd.load_state_dict(sd)
        bw_cleared = (
            len(bw_h._compiled) == 0
            and len(bw_h._salts) == 0
            and len(bw_h._step_cells) == 0
            and len(opt_lsd._plans) == 0
            and len(opt_lsd._compiled) == 0
        )
        bw_rejected, _ = _raises(RuntimeError, lambda: lin(x).square().mean().backward())
        lin.zero_grad(set_to_none=True)
    with step_in_backward(opt_lsd):
        lin(x).square().mean().backward()
        bw_resumed = all(p.grad is None and torch.isfinite(p).all().item() for p in lin.parameters())
    check(
        "load_state_dict clears _plans, _compiled, and attached BackwardStepHandle caches",
        warm_ok and cleared_opt and bw_warm and bw_cleared and bw_rejected and bw_resumed,
        f"warm={warm_ok} cleared={cleared_opt} bw_warm={bw_warm} bw_clr={bw_cleared} rej={bw_rejected} resumed={bw_resumed}",
    )

    # 4. SAM restore graph key is invariant to normalizer and grad.dtype changes.
    torch.manual_seed(304)
    p_sam = nn.Parameter(torch.randn(16, 16, device=DEVICE, dtype=torch.float32))
    p_sam.grad_dtype = None  # PyTorch 2.16 enforces grad_dtype == param.dtype unless explicitly cleared.
    sam = heavyball.SAM(heavyball.SGD([p_sam], lr=1e-2, beta=0.0), ball=0.1, adaptive=True, normalizer="global")
    g_dt = torch.float32

    def _closure() -> torch.Tensor:
        p_sam.grad = torch.randn_like(p_sam, dtype=g_dt)
        return torch.zeros((), device=DEVICE, dtype=torch.float32)

    sam.step(_closure)
    r1 = [k for k in sam._compiled if k[0] == "restore"]
    pr1 = [k for k in sam._compiled if k[0] == "perturb"]

    sam.normalizer = "leaf"
    sam.step(_closure)
    r2 = [k for k in sam._compiled if k[0] == "restore"]
    pr2 = [k for k in sam._compiled if k[0] == "perturb"]

    sam.normalizer = "rms"
    g_dt = torch.bfloat16
    sam.step(_closure)
    r3 = [k for k in sam._compiled if k[0] == "restore"]
    pr3 = [k for k in sam._compiled if k[0] == "perturb"]

    check(
        "SAM restore compile key does not recompile across normalizer and grad.dtype changes",
        len(r1) == len(r2) == len(r3) == 1 and r1 == r2 == r3 and len(pr1) == 1 and len(pr2) == 2 and len(pr3) == 3,
        f"restore_counts=({len(r1)},{len(r2)},{len(r3)}) perturb_counts=({len(pr1)},{len(pr2)},{len(pr3)})",
    )


def test_codec_edge_cases_and_fp16_sr_unbiased() -> None:
    codecs_ok = (
        "bfloat16+16" in MASTER_CODECS
        and "bfloat16+16" not in CODECS
        and "bfloat16+8" in CODECS
        and "bfloat16+8" in MASTER_CODECS
    )
    raw_words = (
        0x7F80_0001,  # +sNaN with payload in lower 16 bits only
        0xFF80_0001,  # -sNaN with payload in lower 16 bits only
        0x7FC0_0000,  # +qNaN
        0x7F80_0000,  # +inf
        0xFF80_0000,  # -inf
        0x7F7F_FFFF,  # +FLT_MAX
        0xFF7F_FFFF,  # -FLT_MAX
        0x7F7F_FF80,  # near +FLT_MAX
        0x7F7F_FF00,  # near +FLT_MAX (exact bf16+8 boundary)
    )
    bits = torch.tensor([_i32(w) for w in raw_words], dtype=torch.int32, device=DEVICE)
    x = bits.view(torch.float32)
    finite = (bits & 0x7F80_0000) != 0x7F80_0000
    step = torch.tensor(7, dtype=torch.int64, device=DEVICE)

    with _rounding_scope(step, 0, x.numel(), 19):
        sr_bf16 = stochastic_round(x)
        v8, c8 = _pack_bf16_ecc(x, torch.int8)
        v16, c16 = _pack_bf16_ecc(x, torch.uint8)
    r8 = promote(Stored(v8, c8))
    r16 = promote(Stored(v16, c16))

    wm_v8, wm_c8 = torch.empty_like(x, dtype=torch.bfloat16), torch.empty_like(x, dtype=torch.int8)
    wm_v16, wm_c16 = (
        torch.empty_like(x, dtype=torch.bfloat16),
        torch.empty((*x.shape, 2), dtype=torch.uint8, device=DEVICE),
    )
    write_modal(Stored(wm_v8, wm_c8), x)
    write_modal(Stored(wm_v16, wm_c16), x)
    wr8, wr16 = promote(Stored(wm_v8, wm_c8)), promote(Stored(wm_v16, wm_c16))

    def _edge_ok(vals: torch.Tensor, corr: torch.Tensor | None = None) -> bool:
        nans = torch.isnan(vals[:3]).all().item()
        infs = torch.isposinf(vals[3]).item() and torch.isneginf(vals[4]).item()
        fins = torch.isfinite(vals[5:]).all().item()
        corr_ok = True if corr is None else (corr[:5] == 0).all().item()
        return nans and infs and fins and corr_ok

    split_ok = True
    for dither in (0x00, 0x80, 0xFF):
        hi, q = _split_bf16_int8(bits, finite, dither)
        split_ok &= _edge_ok(hi.float(), q) and _edge_ok(promote(Stored(hi, q)), q)

    # Force max dither (0xFFFF) on stochastic_round to stress overflow/NaN paths.
    orig_dither = hb_opt._dither_bits
    try:
        hb_opt._dither_bits = lambda b, mask: torch.full_like(b, mask)
        sr_max = stochastic_round(x)
    finally:
        hb_opt._dither_bits = orig_dither

    edges_ok = (
        codecs_ok
        and _edge_ok(sr_bf16.float())
        and _edge_ok(sr_max.float())
        and _edge_ok(v8.float(), c8)
        and _edge_ok(r8, c8)
        and _edge_ok(v16.float(), c16)
        and _edge_ok(r16, c16)
        and _edge_ok(wr8, wm_c8)
        and _edge_ok(wr16, wm_c16)
        and split_ok
    )
    check(
        "CODECS/MASTER_CODECS edge preservation (lower-16 NaN, +-inf, max binade) across SR, bfloat16+8, bfloat16+16",
        edges_ok,
        f"codecs={codecs_ok} sr={_edge_ok(sr_bf16.float())} sr_max={_edge_ok(sr_max.float())} "
        f"b8={_edge_ok(r8, c8)} b16={_edge_ok(r16, c16)} split={split_ok}",
    )

    # Exact midpoint and high-24-bit dither check for _stochastic_round_fp16 (odd 24-bit dither in [1, 2^24 - 1]).
    mid = torch.tensor([1.0 + 2.0**-11, 1.0 + 2.0**-11, 1.0, 1.0], dtype=torch.float32, device=DEVICE)
    forced = torch.tensor([0x3FFFFF, 0x400000, 0, 0x7FFFFF], dtype=torch.int32, device=DEVICE)
    try:
        hb_opt._dither_bits = lambda b, mask: forced.to(b.device)
        out_mid = _stochastic_round_fp16(mid)
    finally:
        hb_opt._dither_bits = orig_dither
    lo_16 = torch.tensor(1.0, dtype=torch.float16, device=DEVICE)
    hi_16 = torch.tensor(1.0 + 2.0**-10, dtype=torch.float16, device=DEVICE)
    exact_dither_ok = (
        out_mid[0].item() == hi_16.item()
        and out_mid[1].item() == lo_16.item()
        and out_mid[2].item() == lo_16.item()
        and out_mid[3].item() == lo_16.item()
    )

    n = 500_000
    gen = torch.Generator(device=DEVICE).manual_seed(404)
    vals = torch.empty(n, dtype=torch.float32, device=DEVICE).uniform_(0.5, 4.0, generator=gen)
    signs = torch.where(torch.randint(0, 2, (n,), device=DEVICE, generator=gen) == 0, -1.0, 1.0)
    samples = vals * signs
    with _rounding_scope(step, 0, n, 71):
        rounded = _stochastic_round_fp16(samples).double()
    err_ulps = (rounded - samples.double()) / _fp16_ulp(samples).double()
    mean_bias = err_ulps.mean().abs().item()

    # Exact fp16 midpoints across normals must round up 50% of the time (zero midpoint bias).
    mids = torch.full((200_000,), 1.0 + 2.0**-11, dtype=torch.float32, device=DEVICE)
    with _rounding_scope(step, 0, mids.numel(), 73):
        mids_r = _stochastic_round_fp16(mids)
    up_frac = (mids_r == hi_16).float().mean().item()
    check(
        "_stochastic_round_fp16 exact boundary dither (d >= 2^23) and unbiased normal/midpoint rounding",
        exact_dither_ok and mean_bias < 0.02 and 0.49 < up_frac < 0.51,
        f"exact_dither={exact_dither_ok} |bias|={mean_bias:.4e} up_frac={up_frac:.4f}",
    )


def _adam_palm_ref(
    p: torch.Tensor,
    m: torch.Tensor,
    rms: torch.Tensor,
    g: torch.Tensor,
    t: int,
    lr: float,
    b1: float,
    eps: float,
    b2s: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    omb1 = 1.0 - b1
    w1 = omb1 / (-math.expm1(t * math.log1p(-omb1)))
    omb2 = float(t) ** (-b2s)
    w2 = 1.0 if omb2 >= 1.0 else omb2 / (-math.expm1(t * math.log1p(-omb2)))
    m_new = m.lerp(g, w1)
    rms_new = torch.hypot(rms * math.sqrt(max(0.0, 1.0 - w2)), g * math.sqrt(min(1.0, w2)))
    return p - lr * (m_new / rms_new.clamp_min(eps)), m_new, rms_new


def _ademamix_ref(
    p: torch.Tensor,
    fast: torch.Tensor,
    slow: torch.Tensor,
    rms: torch.Tensor,
    g: torch.Tensor,
    t: int,
    lr: float,
    b1: float,
    b2: float,
    b3: float,
    alpha: float,
    eps: float,
    wa: int,
    wb: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    omb1, omb2, omb3 = 1.0 - b1, 1.0 - b2, 1.0 - b3
    w1 = omb1 / (-math.expm1(t * math.log1p(-omb1)))
    w2 = omb2 / (-math.expm1(t * math.log1p(-omb2)))
    alpha_t = alpha * (t / wa) if t < wa else alpha
    if t < wb:
        hl1 = math.log(0.5) / math.log(min(b1 + 1e-8, 1.0 - 1e-15)) - 1.0
        hl3 = math.log(0.5) / math.log(min(b3 + 1e-8, 1.0 - 1e-15)) - 1.0
        frac = t / wb
        tp1 = (1.0 - frac) * hl1 + frac * hl3 + 1.0
        b3_w = min(max(math.pow(2.0, -1.0 / tp1), 0.0), 1.0 - 1e-8) if tp1 > 0.0 else 0.0
        omb3_t = 1.0 - b3_w
    else:
        omb3_t = omb3
    fast_n = fast.lerp(g, w1)
    slow_n = slow.lerp(g, omb3_t)
    rms_n = torch.hypot(rms * math.sqrt(max(0.0, 1.0 - w2)), g * math.sqrt(min(1.0, w2)))
    return p - lr * ((fast_n + slow_n * alpha_t) / rms_n.clamp_min(eps)), fast_n, slow_n, rms_n


def test_per_leaf_clock_and_step_in_backward() -> None:
    # 1. Asymmetric grad=None steps for palm=True, AdEMAMix, and SophiaG(hessian_update_every=...).
    torch.manual_seed(501)
    pA0 = torch.randn(8, 8, device=DEVICE, dtype=torch.float64)
    pB0 = torch.randn(8, 8, device=DEVICE, dtype=torch.float64)
    gA1, gB1 = torch.randn_like(pA0), torch.randn_like(pB0)
    gA2, gB3 = torch.randn_like(pA0), torch.randn_like(pB0)

    # 1a. AdamW(palm=True)
    pA, pB = nn.Parameter(pA0.clone()), nn.Parameter(pB0.clone())
    opt_p = heavyball.AdamW(
        [pA, pB], lr=1e-2, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, palm=True, beta2_scale=0.8
    )
    rA, mA, vA = pA0.clone(), torch.zeros_like(pA0), torch.zeros_like(pA0)
    rB, mB, vB = pB0.clone(), torch.zeros_like(pB0), torch.zeros_like(pB0)
    for ga, gb, ta, tb in ((gA1, gB1, 1, 1), (gA2, None, 2, None), (None, gB3, None, 2)):
        pA.grad, pB.grad = ga, gb
        opt_p.step()
        if ga is not None and ta is not None:
            rA, mA, vA = _adam_palm_ref(rA, mA, vA, ga, ta, 1e-2, 0.9, 1e-8, 0.8)
        if gb is not None and tb is not None:
            rB, mB, vB = _adam_palm_ref(rB, mB, vB, gb, tb, 1e-2, 0.9, 1e-8, 0.8)
    palm_err = max((pA - rA).abs().max().item(), (pB - rB).abs().max().item())
    palm_ok = (
        opt_p.param_groups[0]["step"] == 3
        and opt_p.state[pA]["step"].item() == 2
        and opt_p.state[pB]["step"].item() == 2
        and palm_err < 1e-12
    )

    # 1b. AdEMAMix with alpha_warmup=4, beta3_warmup=6
    pA, pB = nn.Parameter(pA0.clone()), nn.Parameter(pB0.clone())
    opt_am = heavyball.AdEMAMix(
        [pA, pB],
        lr=1e-2,
        betas=(0.9, 0.99, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        alpha=2.0,
        alpha_warmup=4,
        beta3_warmup=6,
    )
    rA, fA, sA, vA = pA0.clone(), torch.zeros_like(pA0), torch.zeros_like(pA0), torch.zeros_like(pA0)
    rB, fB, sB, vB = pB0.clone(), torch.zeros_like(pB0), torch.zeros_like(pB0), torch.zeros_like(pB0)
    for ga, gb, ta, tb in ((gA1, gB1, 1, 1), (gA2, None, 2, None), (None, gB3, None, 2)):
        pA.grad, pB.grad = ga, gb
        opt_am.step()
        if ga is not None and ta is not None:
            rA, fA, sA, vA = _ademamix_ref(rA, fA, sA, vA, ga, ta, 1e-2, 0.9, 0.99, 0.999, 2.0, 1e-8, 4, 6)
        if gb is not None and tb is not None:
            rB, fB, sB, vB = _ademamix_ref(rB, fB, sB, vB, gb, tb, 1e-2, 0.9, 0.99, 0.999, 2.0, 1e-8, 4, 6)
    am_err = max((pA - rA).abs().max().item(), (pB - rB).abs().max().item())
    am_ok = opt_am.param_groups[0]["step"] == 3 and opt_am.state[pB]["step"].item() == 2 and am_err < 1e-12

    # 1c. SophiaG(hessian_update_every=2): on host step 3, leaf B has clock=2 -> must NOT tick.
    pA, pB = nn.Parameter(pA0.clone()), nn.Parameter(pB0.clone())
    opt_so = heavyball.SophiaG([pA, pB], lr=1e-2, betas=(0.9, 0.99), weight_decay=0.0, hessian_update_every=2)
    pA.grad, pB.grad = gA1, gB1
    opt_so.step()
    hB_s1 = opt_so.state[pB]["hessian"].clone()
    hA_s1 = opt_so.state[pA]["hessian"].clone()
    pA.grad, pB.grad = gA2, None
    opt_so.step()
    hA_s2_same = torch.equal(opt_so.state[pA]["hessian"], hA_s1)
    pA.grad, pB.grad = None, gB3
    opt_so.step()
    hB_s3_same = torch.equal(opt_so.state[pB]["hessian"], hB_s1)
    pA.grad, pB.grad = torch.randn_like(pA0), None
    opt_so.step()  # leaf A clock == 3 -> (3 - 1) % 2 == 0 -> MUST tick
    hA_s4_ticked = not torch.equal(opt_so.state[pA]["hessian"], hA_s1)
    sophia_clock_ok = hA_s2_same and hB_s3_same and hA_s4_ticked

    check(
        "per-leaf clock under asymmetric grad=None steps for palm=True, AdEMAMix, and SophiaG",
        palm_ok and am_ok and sophia_clock_ok,
        f"palm_err={palm_err:.2e} am_err={am_err:.2e} sophia=({hA_s2_same},{hB_s3_same},{hA_s4_ticked})",
    )

    # 2. step_in_backward on 16 identical-shape linear layers shares exactly 1 compiled graph.
    bw_ok = True
    bw_details = []
    for label, make_opt in (
        ("palm", lambda ps: heavyball.AdamW(ps, lr=1e-2, palm=True, beta2_scale=0.8)),
        ("AdEMAMix", lambda ps: heavyball.AdEMAMix(ps, lr=1e-2, alpha=2.0, alpha_warmup=4, beta3_warmup=6)),
        ("SophiaG", lambda ps: heavyball.SophiaG(ps, lr=1e-2, hessian_update_every=3)),
    ):
        torch.manual_seed(502)
        model = nn.Sequential(*[nn.Linear(16, 16, bias=False, device=DEVICE, dtype=torch.float32) for _ in range(16)])
        init_w = model[0].weight.detach().clone()
        opt_bw = make_opt(model.parameters())
        with step_in_backward(opt_bw) as h:
            for _s in range(3):
                x = torch.randn(4, 16, device=DEVICE)
                model(x).square().mean().backward()
            n_comp = len(h._compiled)
        grads_freed = all(p.grad is None for p in model.parameters())
        steps_ok = all(opt_bw.state[p]["step"].item() == 3 for p in model.parameters())
        moved = (model[0].weight.detach() - init_w).abs().max().item() > 0.0
        cur_ok = n_comp == 1 and grads_freed and steps_ok and moved
        bw_ok &= cur_ok
        bw_details.append(f"{label}:compiled={n_comp},freed={grads_freed},steps={steps_ok}")
    check(
        "step_in_backward on 16 identical layers compiles 1 graph for palm/AdEMAMix/SophiaG",
        bw_ok,
        " ".join(bw_details),
    )

    # 3. SophiaG(hessian_update_every=5) late-arriving leaf on step 2 initializes Hessian immediately.
    pL1 = nn.Parameter(torch.randn(8, 8, device=DEVICE, dtype=torch.float64))
    pL2 = nn.Parameter(torch.randn(8, 8, device=DEVICE, dtype=torch.float64))
    opt_late = heavyball.SophiaG([pL1, pL2], lr=1e-2, betas=(0.9, 0.99), hessian_update_every=5)
    g1, g2, gL2 = torch.randn_like(pL1), torch.randn_like(pL1), torch.randn_like(pL2)
    pL1.grad, pL2.grad = g1, None
    opt_late.step()
    hL1_s1 = opt_late.state[pL1]["hessian"].clone()
    pL1.grad, pL2.grad = g2, gL2
    opt_late.step()
    hL2 = opt_late.state[pL2]["hessian"]
    expected_hL2 = (1.0 - 0.99) * gL2.square()
    late_ok = (
        hL2.abs().max().item() > 0.0
        and torch.allclose(hL2, expected_hL2, rtol=1e-12, atol=1e-15)
        and torch.equal(opt_late.state[pL1]["hessian"], hL1_s1)
    )
    check(
        "SophiaG(hessian_update_every=5) initializes late-arriving leaf Hessian immediately on arrival",
        late_ok,
        f"hL2_max={hL2.abs().max().item():.3e}",
    )


def test_modal_rollback_add_param_group_and_splus_toggles() -> None:
    # 1. SFAdamW.eval() validation error leaves train_mode=True and all params/z unchanged.
    torch.manual_seed(601)
    p0 = nn.Parameter(torch.randn(8, 8, device=DEVICE, dtype=torch.float32))
    p1 = nn.Parameter(torch.randn(8, 8, device=DEVICE, dtype=torch.float32))
    opt_sf = heavyball.SFAdamW(
        [
            {"params": [p0], "lr": 1e-2, "betas": (0.9, 0.99)},
            {"params": [p1], "lr": 1e-2, "betas": (0.0, 0.99)},
        ]
    )
    for _ in range(2):
        p0.grad, p1.grad = torch.randn_like(p0), torch.randn_like(p1)
        opt_sf.step()
        opt_sf.zero_grad(set_to_none=True)
    p0_ref, p1_ref = p0.detach().clone(), p1.detach().clone()
    z0_ref, z1_ref = opt_sf.state[p0]["z"].clone(), opt_sf.state[p1]["z"].clone()
    raised_val, msg_val = _raises(ValueError, opt_sf.eval)
    val_atomic = (
        raised_val
        and all(g["train_mode"] is True for g in opt_sf.param_groups)
        and torch.equal(p0.detach(), p0_ref)
        and torch.equal(p1.detach(), p1_ref)
        and torch.equal(opt_sf.state[p0]["z"], z0_ref)
        and torch.equal(opt_sf.state[p1]["z"], z1_ref)
    )

    # Also test mid-swap exception rollback (group 0 swapped, group 1 fails).
    opt_sf.param_groups[1]["betas"] = (0.9, 0.99)
    orig_swap = opt_sf._swap_group
    calls = 0

    def _boom_swap(group: dict[str, Any], mode: bool) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected swap failure")
        orig_swap(group, mode)

    opt_sf._swap_group = _boom_swap  # type: ignore[method-assign]
    try:
        raised_mid, msg_mid = _raises(RuntimeError, opt_sf.eval)
    finally:
        opt_sf._swap_group = orig_swap  # type: ignore[method-assign]
    mid_atomic = (
        raised_mid
        and all(g["train_mode"] is True for g in opt_sf.param_groups)
        and torch.allclose(p0.detach(), p0_ref, rtol=1e-5, atol=1e-6)
        and torch.equal(p1.detach(), p1_ref)
    )
    check(
        "SFAdamW.eval() rolls back atomically on validation error and mid-swap exception",
        val_atomic and mid_atomic,
        f"val={val_atomic} ({msg_val[:40]}) mid={mid_atomic} ({msg_mid[:40]})",
    )

    # 2. add_param_group() in eval() mode inherits train_mode=False and rejects conflicting train_mode=True.
    p_a = nn.Parameter(torch.randn(8, 8, device=DEVICE))
    p_b = nn.Parameter(torch.randn(8, 8, device=DEVICE))
    p_c = nn.Parameter(torch.randn(8, 8, device=DEVICE))
    opt_ev = heavyball.SFAdamW([p_a], lr=1e-2, betas=(0.9, 0.99))
    p_a.grad = torch.randn_like(p_a)
    opt_ev.step()
    opt_ev.eval()
    opt_ev.add_param_group({"params": [p_b], "lr": 1e-2})
    inherited_false = opt_ev.param_groups[1]["train_mode"] is False
    conflict_raised, msg_cf = _raises(
        ValueError, lambda: opt_ev.add_param_group({"params": [p_c], "lr": 1e-2, "train_mode": True})
    )
    unchanged_len = len(opt_ev.param_groups) == 2
    step_rejected, _ = _raises(RuntimeError, opt_ev.step)
    opt_ev.train()
    all_train = all(g["train_mode"] is True for g in opt_ev.param_groups)
    check(
        "Modal.add_param_group inherits eval mode and rejects conflicting train_mode=True",
        inherited_false and conflict_raised and unchanged_len and step_rejected and all_train,
        f"inh={inherited_false} conflict={conflict_raised} ({msg_cf[:40]}) len_ok={unchanged_len}",
    )

    # 3. SPlus has no param_buffer, keeps ema in float32, and 20 eval()/train() toggles give param drift == 0.0.
    sp_ok = True
    sp_details = []
    for mw in ("bfloat16+16", "bfloat16+8", False):
        torch.manual_seed(603)
        p_dt = torch.bfloat16 if mw else torch.float32
        p_sp = nn.Parameter(torch.randn(16, 16, device=DEVICE, dtype=p_dt))
        opt_s = heavyball.SPlus([p_sp], lr=5e-2, ema_rate=0.9, storage_dtype="bfloat16", master_weights=mw)
        for _ in range(3):
            p_sp.grad = torch.randn_like(p_sp)
            opt_s.step()
            opt_s.zero_grad(set_to_none=True)
        st = opt_s.state[p_sp]
        no_pb = "param_buffer" not in st
        ema_fp32 = st["ema"].dtype is torch.float32 and "ema.ecc" not in st
        p_train0 = p_sp.detach().clone()
        ecc_train0 = st["param.ecc"].clone() if mw else None
        ema0 = st["ema"].clone()
        p_eval1: torch.Tensor | None = None
        for i in range(20):
            opt_s.eval()
            cur_ev = promote(Stored(p_sp.detach(), st["param.ecc"])) if mw else p_sp.detach().float()
            if i == 0:
                p_eval1 = cur_ev.clone()
            else:
                if not torch.allclose(cur_ev, p_eval1, rtol=1e-4 if mw == "bfloat16+8" else 1e-5, atol=1e-6):  # type: ignore[arg-type]
                    sp_ok = False
            opt_s.train()
        p_drift = (promote(p_sp.detach()) - promote(p_train0)).abs().max().item()
        ecc_drift = 0 if ecc_train0 is None else int((st["param.ecc"] != ecc_train0).sum().item())
        ema_rel = ((st["ema"] - ema0).abs().max() / ema0.abs().max().clamp_min(1e-12)).item()
        ema_ok = ema_rel < (1e-3 if mw == "bfloat16+8" else 1e-5)
        cur_ok = no_pb and ema_fp32 and p_drift == 0.0 and ecc_drift == 0 and ema_ok
        sp_ok &= cur_ok
        sp_details.append(
            f"mw={mw}:no_pb={no_pb},ema_dt={st['ema'].dtype},p_drift={p_drift:.1e},ecc_diff={ecc_drift},ema_rel={ema_rel:.2e}"
        )
    check(
        "SPlus omits param_buffer, keeps fp32 ema, and has 0.0 param drift across 20 eval/train toggles",
        sp_ok,
        " ".join(sp_details),
    )


def test_matrix_p0_p1_regressions() -> None:
    # 1. APOLLO step-1 allocated zero grad leaves prev_norm == -1.0; step-2 recovers full norm.
    torch.manual_seed(701)
    p_ap = nn.Parameter(torch.randn(16, 16, device=DEVICE, dtype=torch.float32))
    p_ap_nl = nn.Parameter(p_ap.detach().clone())
    o_ap = heavyball.APOLLO([p_ap], lr=1e-2, rank=4, disable_nl=False, weight_decay=0.0)
    o_ap_nl = heavyball.APOLLO([p_ap_nl], lr=1e-2, rank=4, disable_nl=True, weight_decay=0.0)
    p_ap.grad, p_ap_nl.grad = torch.zeros_like(p_ap), torch.zeros_like(p_ap_nl)
    o_ap.step()
    o_ap_nl.step()
    prev_after_zero = o_ap.state[p_ap]["prev_norm"].item()
    p_before_s2, p_nl_before_s2 = p_ap.detach().clone(), p_ap_nl.detach().clone()
    g_s2 = torch.randn_like(p_ap)
    p_ap.grad, p_ap_nl.grad = g_s2, g_s2.clone()
    o_ap.step()
    o_ap_nl.step()
    upd_norm = (p_ap.detach() - p_before_s2).norm().item()
    upd_nl_norm = (p_ap_nl.detach() - p_nl_before_s2).norm().item()
    apollo_ok = (
        prev_after_zero == -1.0
        and o_ap.state[p_ap]["prev_norm"].item() > 0.1
        and upd_norm > 1e-3
        and math.isclose(upd_norm, upd_nl_norm, rel_tol=1e-5)
    )
    check(
        "APOLLO step-1 allocated zero grad keeps prev_norm=-1.0 and step-2 recovers full update norm",
        apollo_ok,
        f"prev_s1={prev_after_zero} upd={upd_norm:.3e} upd_nl={upd_nl_norm:.3e}",
    )

    # 2. SinkGD num_steps=4 and num_steps=5 both produce update RMS ~= 1.0 on (512, 64) and (64, 512).
    sink_ok = True
    sink_details = []
    for shape in ((512, 64), (64, 512)):
        for n_steps in (4, 5):
            torch.manual_seed(702)
            p_sk = nn.Parameter(torch.zeros(shape, device=DEVICE, dtype=torch.float32))
            o_sk = heavyball.SinkGD([p_sk], lr=1.0, num_steps=n_steps, weight_decay=0.0)
            p_sk.grad = torch.randn(shape, device=DEVICE, dtype=torch.float32)
            o_sk.step()
            rms = p_sk.detach().square().mean().sqrt().item()
            ok_one = abs(rms - 1.0) < 1e-2
            sink_ok &= ok_one
            sink_details.append(f"{shape}/k={n_steps}:rms={rms:.4f}")
    check("SinkGD num_steps=4,5 produce update RMS ~= 1.0 on tall and wide matrices", sink_ok, " ".join(sink_details))

    # 3. PSGDPRO (q0.5eq1.5) and PSGDNS4(geometry="pro4p") procrustes_max_step defaults (0.125 / 1/3) and overrides.
    p_p1, p_p2, p_p3, p_p4 = (nn.Parameter(torch.randn(8, 8, device=DEVICE)) for _ in range(4))
    o_pro_def = heavyball.PSGDPRO([p_p1], max_prob=1.0, min_prob=1.0)
    o_pro_ovr = heavyball.PSGDPRO([p_p2], procrustes_max_step=0.2, max_prob=1.0, min_prob=1.0)
    o_p4_def = heavyball.PSGDNS4([p_p3], geometry="pro4p", max_prob=1.0, min_prob=1.0)
    o_p4_ovr = heavyball.PSGDNS4([p_p4], geometry="pro4p", procrustes_max_step=0.25, max_prob=1.0, min_prob=1.0)
    c_ok = (
        math.isclose(o_pro_def.constants(o_pro_def.param_groups[0])["procrustes_max_step"], 0.125)
        and math.isclose(o_pro_ovr.constants(o_pro_ovr.param_groups[0])["procrustes_max_step"], 0.2)
        and math.isclose(o_p4_def.constants(o_p4_def.param_groups[0])["procrustes_max_step"], 1.0 / 3.0)
        and math.isclose(o_p4_ovr.constants(o_p4_ovr.param_groups[0])["procrustes_max_step"], 0.25)
    )
    for p_i, o_i in ((p_p1, o_pro_def), (p_p2, o_pro_ovr), (p_p3, o_p4_def), (p_p4, o_p4_ovr)):
        p_i.grad = torch.randn_like(p_i)
        o_i.step()
    fin_p = all(torch.isfinite(p_i).all().item() for p_i in (p_p1, p_p2, p_p3, p_p4))
    bad_pm, _ = _raises(ValueError, lambda: heavyball.PSGDPRO([p_p1], procrustes_max_step=0.6))
    check(
        "PSGDPRO and PSGDNS4(pro4p) default procrustes_max_step to 0.125 and 1/3 and honor overrides",
        c_ok and fin_p and bad_pm,
        f"consts={c_ok} fin={fin_p} bad_pm={bad_pm}",
    )

    # 4. PSGDNS4 finite default max_size_triangular=2048 routes oversized matrices to diagonal.
    o_ns4 = heavyball.PSGDNS4([nn.Parameter(torch.randn(8, 8, device=DEVICE))])
    mst = o_ns4.param_groups[0]["max_size_triangular"]
    diag_32k = hb_matrix.kron_diag((32768, 32768), o_ns4.param_groups[0])
    diag_4k = hb_matrix.kron_diag((4096, 4096), o_ns4.param_groups[0])
    check(
        "PSGDNS4 defaults to finite max_size_triangular=2048 and routes oversized tensors to diagonal",
        mst == 2048 and diag_32k == [True, True] and diag_4k == [True, True],
        f"mst={mst} diag_32k={diag_32k} diag_4k={diag_4k}",
    )

    # 5. PSGDLRA: extreme imbalance rebalance, float32 U/V/d under bfloat16 storage, 0-D scalar, rank not mutated.
    torch.manual_seed(705)
    p_lra = nn.Parameter(torch.randn(16, 16, device=DEVICE, dtype=torch.float32))
    p_sc = nn.Parameter(torch.randn((), device=DEVICE, dtype=torch.float32))
    o_lra = heavyball.PSGDLRA(
        [p_lra, p_sc], lr=1e-2, storage_dtype="bfloat16", max_prob=1.0, min_prob=1.0, flat_start=1e9
    )
    rank_init = o_lra.param_groups[0]["rank"]
    p_lra.grad, p_sc.grad = torch.randn_like(p_lra), torch.randn_like(p_sc)
    o_lra.step()
    rank_after = o_lra.param_groups[0]["rank"]
    st_lra = o_lra.state[p_lra]
    uvd_fp32 = (
        st_lra["U"].dtype is torch.float32
        and st_lra["V"].dtype is torch.float32
        and st_lra["d"].dtype is torch.float32
        and st_lra["exp_avg"].dtype is torch.bfloat16
        and "U.ecc" not in st_lra
        and "V.ecc" not in st_lra
        and "d.ecc" not in st_lra
    )
    scalar_ok = torch.isfinite(p_sc).item() and "U" not in o_lra.state[p_sc]
    st_lra["U"].mul_(1e15)
    st_lra["V"].mul_(1e-15)
    p_lra.grad, p_sc.grad = torch.randn_like(p_lra), torch.randn_like(p_sc)
    o_lra.step()
    u_n, v_n = st_lra["U"].norm().item(), st_lra["V"].norm().item()
    ratio = u_n / max(v_n, 1e-30)
    rebal_ok = (
        torch.isfinite(st_lra["U"]).all().item() and torch.isfinite(st_lra["V"]).all().item() and 0.1 < ratio < 10.0
    )
    check(
        "PSGDLRA rebalances extreme U/V imbalance, keeps U/V/d fp32, handles 0-D scalar, leaves rank=None",
        rank_init is None and rank_after is None and uvd_fp32 and scalar_ok and rebal_ok,
        f"rank={rank_after} uvd_fp32={uvd_fp32} scalar_ok={scalar_ok} u/v={ratio:.3f}",
    )

    # 6. Scion 5D tensor (4, 4, 2, 2, 2) init and step match exact fp64 math.
    torch.manual_seed(706)
    p_sc5 = nn.Parameter(torch.empty(4, 4, 2, 2, 2, device=DEVICE, dtype=torch.float64))
    p_sc5_ref = torch.empty_like(p_sc5)
    hb_matrix.scion_init(p_sc5_ref, 2.0, 0)
    eye_ref = torch.eye(4, dtype=torch.float64, device=DEVICE) * ((2.0 / 8.0) ** 2)
    init_ortho_ok = all(
        torch.allclose(p_sc5_ref[:, :, i, j, k].T @ p_sc5_ref[:, :, i, j, k], eye_ref, rtol=1e-12, atol=1e-12)
        for i in range(2)
        for j in range(2)
        for k in range(2)
    )
    o_sc5 = heavyball.Scion([p_sc5], lr=1e-2, scale=2.0, weight_decay=0.0)
    g5 = torch.randn_like(p_sc5)
    p_sc5.grad = g5
    o_sc5.step()
    expected_step = p_sc5_ref - 1e-2 * (hb_matrix.newton_schulz(g5.flatten(1)).view_as(g5) * (2.0 / 8.0))
    sc5_gap = (p_sc5.detach() - expected_step).abs().max().item()
    check(
        "Scion 5D tensor (4,4,2,2,2) init and step match exact fp64 oracle",
        init_ortho_ok and sc5_gap < 1e-12,
        f"init_ortho={init_ortho_ok} gap={sc5_gap:.2e}",
    )

    # 7. kron_init / diag_init honor default_geometry="quad4p".
    torch.manual_seed(707)
    p2d = torch.randn(8, 8, device=DEVICE, dtype=torch.float64)
    g2d = torch.randn(8, 8, device=DEVICE, dtype=torch.float64)
    p1d = torch.randn(16, device=DEVICE, dtype=torch.float64)
    g1d = torch.randn(16, device=DEVICE, dtype=torch.float64)
    grp_cfg = {"max_size_triangular": 2048, "min_ndim_triangular": 2, "memory_save_mode": None, "cached": True}
    m_eq = hb_matrix.kron_init(p2d, g2d, grp_cfg, torch.float64, default_geometry="eq")
    m_q4 = hb_matrix.kron_init(p2d, g2d, grp_cfg, torch.float64, default_geometry="quad4p")
    d_eq = hb_matrix.diag_init(p1d, g1d, grp_cfg, torch.float64, default_geometry="eq")
    d_q4 = hb_matrix.diag_init(p1d, g1d, grp_cfg, torch.float64, default_geometry="quad4p")
    sc2 = hb_matrix.kron_scale(g2d)
    kd_ok = (
        "c0" in m_eq
        and "c0" not in m_q4
        and math.isclose(m_q4["q0"][0, 0].item(), m_eq["q0"][0, 0].item() * (sc2**0.5), rel_tol=1e-12)
        and "c0" in d_eq
        and "c0" not in d_q4
        and math.isclose(d_q4["q0"][0].item(), d_eq["q0"][0].item() ** 2, rel_tol=1e-12)
    )
    check("kron_init and diag_init honor default_geometry='quad4p' (direct-P scale and no cache)", kd_ok)

    # 8. LATHER(inner=laprop) with momentum_into_precond_update=True converges and respects precond_dtype.
    torch.manual_seed(708)
    w_lat = nn.Parameter(torch.randn(16, 16, device=DEVICE, dtype=torch.float32))
    t_lat = torch.randn_like(w_lat)
    o_lat = heavyball.LATHER(
        [w_lat],
        lr=5e-2,
        inner=hb_elem.laprop,
        momentum_into_precond_update=True,
        precond_dtype="bfloat16",
        max_prob=1.0,
        min_prob=1.0,
    )
    lat_losses: list[float] = []
    for _ in range(20):
        loss = (w_lat - t_lat).square().mean()
        lat_losses.append(float(loss.item()))
        loss.backward()
        o_lat.step()
        o_lat.zero_grad(set_to_none=True)
    lat_st = o_lat.state[w_lat]
    lat_ok = (
        lat_st["q0"].dtype is torch.bfloat16
        and lat_st["q1"].dtype is torch.bfloat16
        and lat_st["b0"].dtype is torch.float32
        and all(math.isfinite(v) for v in lat_losses)
        and lat_losses[-1] < 0.5 * lat_losses[0]
    )
    check(
        "LATHER(inner=laprop, momentum_into_precond_update=True) converges and honors precond_dtype='bfloat16'",
        lat_ok,
        f"q0={lat_st['q0'].dtype} b0={lat_st['b0'].dtype} loss0={lat_losses[0]:.3e} loss_end={lat_losses[-1]:.3e}",
    )

    # 9. OnlineKLShampoo caches _TRIU_CACHE (zero per-step triu_indices calls) and converges finitely.
    torch.manual_seed(709)
    hb_matrix._TRIU_CACHE.clear()
    w_okls = nn.Parameter(torch.randn(16, 16, device=DEVICE, dtype=torch.float32))
    t_okls = torch.randn_like(w_okls)
    o_okls = heavyball.OnlineKLShampoo([w_okls], lr=5e-2, weight_decay=0.0)
    l0 = float((w_okls - t_okls).square().mean().item())
    (w_okls - t_okls).square().mean().backward()
    o_okls.step()
    o_okls.zero_grad(set_to_none=True)
    cache_key = (16, w_okls.device)
    cached_entry = hb_matrix._TRIU_CACHE.get(cache_key)
    triu_calls = 0
    real_triu = torch.triu_indices

    def _spy_triu(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal triu_calls
        triu_calls += 1
        return real_triu(*args, **kwargs)

    torch.triu_indices = _spy_triu  # type: ignore[assignment]
    try:
        for _ in range(45):
            (w_okls - t_okls).square().mean().backward()
            o_okls.step()
            o_okls.zero_grad(set_to_none=True)
    finally:
        torch.triu_indices = real_triu  # type: ignore[assignment]
    l_end = float((w_okls - t_okls).square().mean().item())
    okls_ok = (
        cached_entry is not None
        and hb_matrix._TRIU_CACHE.get(cache_key) is cached_entry
        and triu_calls == 0
        and math.isfinite(l_end)
        and l_end < 0.25 * l0
    )
    check(
        "OnlineKLShampoo uses cached _TRIU_CACHE across steps and converges finitely",
        okls_ok,
        f"triu_calls={triu_calls} loss0={l0:.3e} loss_end={l_end:.3e}",
    )


def test_dana_star_wide_tau_and_beta_validation() -> None:
    torch.manual_seed(801)
    p = nn.Parameter(torch.randn(16, 16, device=DEVICE, dtype=torch.float32))
    opt_d = heavyball.DanaStarMK4([p], lr=1e-2, storage_dtype="bfloat16")
    p.grad = torch.randn_like(p)
    opt_d.step()
    st = opt_d.state[p]
    tau_ok = (
        st["tau"].dtype is torch.float32
        and "tau.ecc" not in st
        and st["exp_avg"].dtype is torch.bfloat16
        and st["rms"].dtype is torch.bfloat16
    )

    p_v = nn.Parameter(torch.randn(4, device=DEVICE))
    rms_ok, d_rms = _raises(ValueError, lambda: heavyball.RMSprop([p_v], betas=(999.0, 0.99)))
    sgd_ok, d_sgd = _raises(ValueError, lambda: heavyball.SGD([p_v], beta=(0.9, 0.9)))
    check(
        "DanaStarMK4 keeps tau in fp32 under bfloat16 storage; RMSprop betas[0] and SGD beta tuple raise ValueError",
        tau_ok and rms_ok and sgd_ok,
        f"tau={st['tau'].dtype} rms=({d_rms[:50]}) sgd=({d_sgd[:50]})",
    )


def test_stats_tf32_kwargs_empty_custom_factor_and_compile_modes() -> None:
    # 1. TF32 Gram safety under torch.set_float32_matmul_precision("high").
    prev_prec = torch.get_float32_matmul_precision()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.set_float32_matmul_precision("high")
        torch.manual_seed(901)
        lin = nn.Linear(16, 16, bias=False, device=DEVICE, dtype=torch.float32)
        base = torch.ones(1, 16, device=DEVICE, dtype=torch.float32)
        x_ill = base + 2e-2 * torch.randn(8, 16, device=DEVICE, dtype=torch.float32)
        d_ill = base + 2e-2 * torch.randn(8, 16, device=DEVICE, dtype=torch.float32)
        direct_snat = snat_direction([OuterFactor(x_ill, d_ill)], (16, 16), damping=1e-5)
        oracle_snat = _fp64_snat_oracle(d_ill[:, :, None] * x_ill[:, None, :], 1e-5)
        direct_tf32_ok = torch.isfinite(direct_snat).all().item() and torch.allclose(
            direct_snat.double(), oracle_snat, rtol=5e-2, atol=1e-4
        )

        with observe(lin, snat=1e-5, loss_reduction="sum"):
            (lin(x_ill) * d_ill).sum().backward()
            obs_tf32_ok = torch.isfinite(lin.weight.snat).all().item() and torch.allclose(
                lin.weight.snat.double(), oracle_snat, rtol=5e-2, atol=1e-4
            )
    finally:
        torch.set_float32_matmul_precision(prev_prec)
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    check(
        "SNAT Gram solve stays finite and accurate under float32_matmul_precision='high' (TF32 disabled internally)",
        direct_tf32_ok and obs_tf32_ok,
        f"direct={direct_tf32_ok} obs={obs_tf32_ok}",
    )

    # 2. module(input=x) kwargs capture works for both TrueGrad and SNAT.
    torch.manual_seed(902)
    l_kw = nn.Linear(8, 8, bias=True, device=DEVICE, dtype=torch.float32)
    l_pos = nn.Linear(8, 8, bias=True, device=DEVICE, dtype=torch.float32)
    l_pos.load_state_dict(l_kw.state_dict())
    xk = torch.randn(5, 8, device=DEVICE, dtype=torch.float32)
    with (
        observe(l_kw, truegrad=True, snat=0.1, loss_reduction="mean"),
        observe(l_pos, truegrad=True, snat=0.1, loss_reduction="mean"),
    ):
        l_kw(input=xk).square().mean().backward()
        l_pos(xk).square().mean().backward()
    kw_ok = (
        torch.allclose(l_kw.weight.sum_grad_squared, l_pos.weight.sum_grad_squared, rtol=1e-5, atol=1e-7)
        and torch.allclose(l_kw.weight.snat, l_pos.weight.snat, rtol=1e-5, atol=1e-7)
        and torch.allclose(l_kw.bias.snat, l_pos.bias.snat, rtol=1e-5, atol=1e-7)
    )
    check("module(input=x) kwargs capture works for both TrueGrad and SNAT", kw_ok)

    # 3. S == 0 empty batch guard does not crash cholesky_ex.
    x0 = torch.empty(0, 4, device=DEVICE, dtype=torch.float32)
    d0 = torch.empty(0, 8, device=DEVICE, dtype=torch.float32)
    s_out = snat_direction([OuterFactor(x0, d0)], (8, 4), 0.1)
    s_single = snat_direction([SingleFactor(d0)], (8,), 0.1)
    sol_b, _, _, ok_b = _damped_solve_batch(
        torch.empty(2, 0, 0, device=DEVICE),
        torch.empty(2, 0, device=DEVICE),
        torch.ones(2, device=DEVICE),
        0,
        torch.tensor(0.1, dtype=torch.float64, device=DEVICE),
        torch.tensor(0.0, dtype=torch.float64, device=DEVICE),
    )
    lin0 = nn.Linear(4, 8, bias=True, device=DEVICE, dtype=torch.float32)
    with observe(lin0, truegrad=True, snat=0.1, loss_reduction="sum"):
        lin0(x0).sum().backward()
        live_empty_ok = (
            tuple(lin0.weight.snat.shape) == (8, 4)
            and lin0.weight.snat.abs().max().item() == 0.0
            and lin0.weight.sum_grad_squared.abs().max().item() == 0.0
        )
    empty_ok = (
        s_out.shape == (8, 4)
        and s_out.abs().max().item() == 0.0
        and s_single.shape == (8,)
        and s_single.abs().max().item() == 0.0
        and sol_b.shape == (2, 0)
        and ok_b.all().item()
        and live_empty_ok
    )
    check("S == 0 empty batch guards skip cholesky_ex cleanly across direct and observed SNAT", empty_ok)

    # 4. Custom Factor (OuterFactor/SingleFactor) handler shared cleanly across TrueGrad and SNAT.
    class _CustomAffine(nn.Module):
        def __init__(self, inp: int, out: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(out, inp))
            self.bias = nn.Parameter(torch.randn(out))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.weight, self.bias)

    handler_calls = 0

    def _custom_handler(mod: nn.Module, leaves: Any, x: torch.Tensor, d: torch.Tensor, scaler: Any) -> Any:
        nonlocal handler_calls
        handler_calls += 1
        yield leaves["weight"], OuterFactor(x.reshape(-1, x.shape[-1]), d.reshape(-1, d.shape[-1]))
        yield leaves["bias"], SingleFactor(d.reshape(-1, d.shape[-1]))

    torch.manual_seed(904)
    cmod = _CustomAffine(8, 6).to(DEVICE)
    ref_l = nn.Linear(8, 6, bias=True, device=DEVICE, dtype=torch.float32)
    with torch.no_grad():
        ref_l.weight.copy_(cmod.weight)
        ref_l.bias.copy_(cmod.bias)
    tg = TrueGrad(handlers={_CustomAffine: _custom_handler})
    sn = SNAT(0.1, handlers={_CustomAffine: _custom_handler})
    xc = torch.randn(5, 8, device=DEVICE, dtype=torch.float32)
    with (
        attach(cmod, [tg, sn], loss_reduction="mean") as h_c,
        observe(ref_l, truegrad=True, snat=0.1, loss_reduction="mean"),
    ):
        cmod(xc).square().mean().backward()
        ref_l(xc).square().mean().backward()
        pg_c = h_c.param_groups()
        shared_ok = (
            handler_calls == 1
            and torch.allclose(cmod.weight.sum_grad_squared, ref_l.weight.sum_grad_squared, rtol=1e-5, atol=1e-7)
            and torch.allclose(cmod.weight.snat, ref_l.weight.snat, rtol=1e-5, atol=1e-7)
            and torch.allclose(cmod.bias.snat, ref_l.bias.snat, rtol=1e-5, atol=1e-7)
            and len(pg_c) == 1
            and pg_c[0]["gradient"] == SNAT_KEY
            and pg_c[0]["second_moment"] is None
        )
    check(
        "custom Factor handler is shared (called once) across TrueGrad and SNAT",
        shared_ok,
        f"handler_calls={handler_calls}",
    )

    # 5. SNAT solver compile mode check under both "max-autotune-no-cudagraphs" and "default".
    cm_ok = True
    cm_details = []
    for mode in ("max-autotune-no-cudagraphs", "default"):
        torch.manual_seed(905)
        mlp = nn.Sequential(
            nn.Linear(16, 16, bias=True, device=DEVICE, dtype=torch.float32),
            nn.Tanh(),
            nn.Linear(16, 8, bias=True, device=DEVICE, dtype=torch.float32),
        )
        xm = torch.randn(6, 16, device=DEVICE, dtype=torch.float32)
        direct_fn = compile_step(lambda a, b: a @ b.T, mode=mode, combo=False, aten_gemm=True)
        d_res = direct_fn(torch.randn(4, 8, device=DEVICE), torch.randn(4, 8, device=DEVICE))
        counters.clear()
        with use_compile_mode(mode), observe(mlp, snat=0.1, compile_mode=mode, loss_reduction="mean") as h_m:
            mlp(xm).square().mean().backward()
            keys_ok = bool(h_m.ctx.solvers) and all(k[0] == mode for k in h_m.ctx.solvers)
            fin_ok = (
                all(torch.isfinite(p.snat).all().item() for p in mlp.parameters())
                and torch.isfinite(d_res).all().item()
            )
        breaks = len(counters["graph_break"])
        cur_ok = keys_ok and fin_ok and breaks == 0
        cm_ok &= cur_ok
        cm_details.append(f"{mode}:solvers={len(h_m.ctx.solvers)},fin={fin_ok},brk={breaks}")
    check("SNAT solver (aten_gemm=True, combo=False) runs under both compile modes", cm_ok, " ".join(cm_details))


def test_combinator_and_stateslot_forwarding() -> None:
    s1, _ = _raises(ValueError, lambda: StateSlot("step"))
    s2, _ = _raises(ValueError, lambda: StateSlot("param.ecc"))
    s3, _ = _raises(ValueError, lambda: StateSlot(""))
    s4, _ = _raises(ValueError, lambda: StateSlot("m", transport="bogus"))  # type: ignore[arg-type]
    s_lin = StateSlot("m", wide=True, transport="linear")
    s_rms = StateSlot("v", wide=False, transport="rms")
    slot_ok = s1 and s2 and s3 and s4 and s_lin.transport == "linear" and s_rms.transport == "rms"

    custom_stat = StatKey("custom_phase3_stat", sharded=True)
    p = torch.zeros(8, 8, device=DEVICE)

    @transform((StateSlot("m", transport="linear"),), reads=lambda g: (custom_stat,), cost=lambda param, grp: 1234)
    def _inner_fr(u, leaf, state, cells):
        return u

    fr_soap = hb_matrix.soap(_inner_fr)
    fr_lather = hb_matrix.lather(_inner_fr)
    fr_suds = hb_matrix.suds(_inner_fr)
    framed_ok = (
        reads_of(fr_soap, {}) == (custom_stat,)
        and reads_of(fr_lather, {}) == (custom_stat,)
        and reads_of(fr_suds, {}) == (custom_stat,)
        and fr_soap.cost is not None
        and fr_lather.cost is not None
        and "palm" in hb_matrix.soap(hb_elem.laprop).tags
    )

    @transform((StateSlot("a", wide=True, transport="linear"),), cost=lambda param, grp: 100)
    def _mag(u, leaf, state, cells):
        return u

    @transform((StateSlot("b", wide=False, transport="rms"),), reads=(custom_stat,), cost=lambda param, grp: 500)
    def _dir(u, leaf, state, cells):
        return u

    gf = hb_elem.grafted(_mag, _dir)
    gf_slots = [(s.name, s.wide, s.transport) for s in resolve_slots(gf, {}, p)]
    grafted_ok = (
        gf_slots == [("mag.0.a", True, "linear"), ("dir.0.b", False, "rms")]
        and gf.cost is not None
        and gf.cost(p, {}) == 500
        and reads_of(gf, {}) == (custom_stat,)
    )

    @transform(
        (StateSlot("x", wide=True, transport="rms"),),
        stage="commit",
        reads_param=True,
        reads=(custom_stat,),
        cost=lambda param, grp: 777,
        tags=("palm",),
        wd_commit="cautious",
    )
    def _inner_sd_commit(u, leaf, state, cells):
        return u

    @transform((StateSlot("y"),), stage="direction", reads_param=False, reads=(), cost=lambda param, grp: 33)
    def _inner_sd_dir(u, leaf, state, cells):
        return u

    sd_c = hb_matrix.seeded(_inner_sd_commit)
    sd_d = hb_matrix.seeded(_inner_sd_dir)
    seeded_ok = (
        sd_c.seeds is True
        and sd_c.stage == "commit"
        and reads_param_of(sd_c, {}) is True
        and reads_of(sd_c, {}) == (custom_stat,)
        and sd_c.cost is not None
        and sd_c.cost(p, {}) == 777
        and "palm" in sd_c.tags
        and sd_c.wd_commit == "cautious"
        and [(s.name, s.wide, s.transport) for s in resolve_slots(sd_c, {}, p)] == [("x", True, "rms")]
        and sd_d.seeds is True
        and sd_d.stage == "direction"
        and reads_param_of(sd_d, {}) is False
        and reads_of(sd_d, {}) == ()
        and sd_d.cost is not None
        and sd_d.cost(p, {}) == 33
    )
    check(
        "StateSlot validation and _framed/grafted/seeded metadata forwarding",
        slot_ok and framed_ok and grafted_ok and seeded_ok,
        f"slot={slot_ok} framed={framed_ok} grafted={grafted_ok} seeded={seeded_ok}",
    )


def main() -> None:
    started = time.monotonic()
    assert torch.cuda.is_available() and torch.ones((), device=DEVICE).is_cuda
    for fn in (
        test_unscale_step1_gradscaler_and_zero_grad,
        test_snat_param_groups_and_graft_validation,
        test_compile_plan_invalidation_and_sam_restore,
        test_codec_edge_cases_and_fp16_sr_unbiased,
        test_per_leaf_clock_and_step_in_backward,
        test_modal_rollback_add_param_group_and_splus_toggles,
        test_matrix_p0_p1_regressions,
        test_dana_star_wide_tau_and_beta_validation,
        test_stats_tf32_kwargs_empty_custom_factor_and_compile_modes,
        test_combinator_and_stateslot_forwarding,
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
