"""Single-GPU CUDA verification gates for HeavyBall 4 Elegance Phase 2 fixes.

Run directly with:
    python3 heavyball/tests/test_elegance_phase2.py
"""

import inspect
import math
import struct
import sys
import time
import traceback
from typing import Any

import torch
from torch import nn
from torch._dynamo.utils import counters

import heavyball
import heavyball.matrix as hb_matrix
import heavyball.optimizer as hb_opt
from heavyball.elementwise import clip
from heavyball.optimizer import (
    Optimizer,
    StatKey,
    Stored,
    _pack_bf16_ecc,
    _rounding_scope,
    get_compile_mode,
    promote,
    set_compile_mode,
    step_in_backward,
    transform,
    use_compile_mode,
    write_modal,
)
from heavyball.stats import SNAT, SNAT_KEY, TRUEGRAD, OuterFactor, SingleFactor, attach, observe, snat_param_groups
from heavyball.tests.bench_ablations import CausalLM, _build_corpus_tables, _sample_sequences
from heavyball.tests.oracles import soap_reference
from heavyball.tests.test_observe import reference_snat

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


def _bf16_8_ulp(x: torch.Tensor) -> torch.Tensor:
    exp = torch.floor(torch.log2(x.abs().clamp_min(2.0**-126))).clamp_min(-126.0)
    return torch.exp2(exp - 15.0)


def test_signed_rtn_bf16_plus_8() -> None:
    # 1. IEEE-754 edge cases: normals, subnormals, power-of-two boundaries, +-0, +-inf, NaN, max finite fp32.
    edge_bits = torch.tensor(
        [
            struct.unpack("i", struct.pack("I", b))[0]
            for b in (
                0x00000000,  # +0.0
                0x80000000,  # -0.0
                0x00000001,  # min positive fp32 subnormal
                0x80000001,  # min negative fp32 subnormal
                0x00400000,  # mid fp32 subnormal
                0x007FFFFF,  # max fp32 subnormal
                0x00800000,  # min positive fp32 normal
                0x3F7FFE00,  # 1.0 - 2^-15 (exact signed int8 residual -2 below 1.0)
                0x3F7FFF00,  # 1.0 - 2^-16 (exact signed int8 residual -1 below 1.0)
                0x3F7FFF80,  # 1.0 - 2^-17 (midpoint between 1.0 - 2^-16 and 1.0)
                0x3F800000,  # 1.0
                0x3F800080,  # 1.0 + 2^-16
                0x3F800100,  # 1.0 + 2^-15
                0xBF7FFE00,  # -(1.0 - 2^-15)
                0x3FFFFFFF,  # just below 2.0
                0x40000000,  # 2.0
                0x7F7FFFFF,  # max finite fp32
                0xFF7FFFFF,  # -max finite fp32
                0x7F800000,  # +inf
                0xFF800000,  # -inf
                0x7FC00000,  # NaN
            )
        ],
        dtype=torch.int32,
        device=DEVICE,
    )
    edges = edge_bits.view(torch.float32)
    step = torch.tensor(3, dtype=torch.int64, device=DEVICE)

    with _rounding_scope(step, 0, edges.numel(), 11):
        v_sr, c_sr = _pack_bf16_ecc(edges, torch.int8)
    r_sr = promote(Stored(v_sr, c_sr))
    assert v_sr.is_cuda and c_sr.is_cuda and c_sr.dtype is torch.int8 and r_sr.is_cuda

    v_wm = torch.empty_like(edges, dtype=torch.bfloat16)
    c_wm = torch.empty_like(edges, dtype=torch.int8)
    write_modal(Stored(v_wm, c_wm), edges)
    r_wm = promote(Stored(v_wm, c_wm))

    edges_ok = True
    for r, c, label in ((r_sr, c_sr, "sr"), (r_wm, c_wm, "wm")):
        zero_ok = (
            r[0].item() == 0.0 and r[1].item() == 0.0 and torch.signbit(r[1]).item() and not torch.signbit(r[0]).item()
        )
        # 1.0 - 2^-15 and 1.0 - 2^-16 must reconstruct exactly with negative int8 residuals.
        pow2_ok = (
            r[7].item() == edges[7].item()
            and c[7].item() == -2
            and r[8].item() == edges[8].item()
            and c[8].item() == -1
            and r[10].item() == 1.0
            and c[10].item() == 0
            and r[12].item() == edges[12].item()
            and c[12].item() == 1
            and r[13].item() == edges[13].item()
            and c[13].item() == -2
        )
        max_fin_ok = torch.isfinite(r[16]).item() and torch.isfinite(r[17]).item() and r[16].item() > 3.3e38
        sub_ok = torch.isfinite(r[2:7]).all().item()
        inf_nan_ok = (
            torch.isposinf(r[18]).item()
            and c[18].item() == 0
            and torch.isneginf(r[19]).item()
            and c[19].item() == 0
            and torch.isnan(r[20]).item()
        )
        cur_ok = zero_ok and pow2_ok and max_fin_ok and sub_ok and inf_nan_ok
        if not cur_ok:
            print(
                f"  edge failure ({label}): zero={zero_ok} pow2={pow2_ok} max_fin={max_fin_ok} "
                f"sub={sub_ok} inf_nan={inf_nan_ok}",
                flush=True,
            )
        edges_ok &= cur_ok
    check("signed-RTN bfloat16+8 IEEE-754 edge cases (pack + write_modal)", edges_ok)

    # 2. Unbiasedness (|mean_signed_mag_bias_ulps| < 0.02) and ~50% negative int8 residuals.
    n = 500_000
    gen = torch.Generator(device=DEVICE).manual_seed(2026)
    mag = torch.empty(n, dtype=torch.float32, device=DEVICE).uniform_(0.5, 4.0, generator=gen)
    sgn = torch.where(torch.randint(0, 2, (n,), device=DEVICE, generator=gen) == 0, -1.0, 1.0)
    x = mag * sgn
    ulp = _bf16_8_ulp(x).double()
    with _rounding_scope(step, 0, n, 42):
        vs, cs = _pack_bf16_ecc(x, torch.int8)
    rs = promote(Stored(vs, cs))
    bias_sr = ((rs.abs().double() - x.abs().double()) / ulp).mean().item()
    neg_frac_sr = (cs < 0).float().mean().item()

    vw = torch.empty_like(x, dtype=torch.bfloat16)
    cw = torch.empty_like(x, dtype=torch.int8)
    write_modal(Stored(vw, cw), x)
    rw = promote(Stored(vw, cw))
    bias_wm = ((rw.abs().double() - x.abs().double()) / ulp).mean().item()
    neg_frac_wm = (cw < 0).float().mean().item()
    check(
        "signed-RTN bfloat16+8 near-zero magnitude bias and ~50% negative residuals",
        abs(bias_sr) < 0.02 and 0.45 < neg_frac_sr < 0.55 and abs(bias_wm) < 0.02 and 0.45 < neg_frac_wm < 0.55,
        f"bias_sr={bias_sr:+.5f} neg_sr={neg_frac_sr:.3f} bias_wm={bias_wm:+.5f} neg_wm={neg_frac_wm:.3f}",
    )

    # 3. Validation errors for removed bfloat16+16 storage, 'none' master_weights, and mid-run ecc mismatch.
    p_f32 = nn.Parameter(torch.randn(16, 16, device=DEVICE))
    ok_s16, d_s16 = _raises(ValueError, lambda: heavyball.AdamW([p_f32], storage_dtype="bfloat16+16"))  # type: ignore[arg-type]
    ok_none, d_none = _raises(ValueError, lambda: heavyball.AdamW([p_f32], master_weights="none"))  # type: ignore[arg-type]
    p_bf = nn.Parameter(torch.randn(16, 16, device=DEVICE, dtype=torch.bfloat16))
    opt_mw = heavyball.AdamW([p_bf], lr=1e-2, master_weights="bfloat16+8")
    p_bf.grad = torch.randn_like(p_bf)
    opt_mw.step()

    def _mutate_mw() -> None:
        opt_mw.param_groups[0]["master_weights"] = "bfloat16+16"
        p_bf.grad = torch.randn_like(p_bf)
        opt_mw.step()

    ok_mm1, d_mm1 = _raises(ValueError, _mutate_mw)
    opt_mw2 = heavyball.AdamW(
        [nn.Parameter(torch.randn(16, 16, device=DEVICE, dtype=torch.bfloat16))], lr=1e-2, master_weights="bfloat16+8"
    )
    p_bf2 = opt_mw2.param_groups[0]["params"][0]
    p_bf2.grad = torch.randn_like(p_bf2)
    opt_mw2.step()

    def _mutate_ecc() -> None:
        opt_mw2.state[p_bf2]["param.ecc"] = torch.zeros((*p_bf2.shape, 2), dtype=torch.uint8, device=DEVICE)
        p_bf2.grad = torch.randn_like(p_bf2)
        opt_mw2.step()

    ok_mm2, d_mm2 = _raises(ValueError, _mutate_ecc)
    check(
        "bfloat16+8 rejects storage='bfloat16+16', master_weights='none', and mid-run ecc mismatch",
        ok_s16 and ok_none and ok_mm1 and ok_mm2,
        f"s16={ok_s16} none={ok_none} mm1={ok_mm1} mm2={ok_mm2} ({d_s16}; {d_none}; {d_mm1}; {d_mm2})",
    )

    # 4. Short CausalLM lr=3e-4 400-step check: signed-RTN mw8 stays close to fp32 & lossless mw16.
    vocab, seq_len, batch = 256, 64, 8
    probs, motif_map = _build_corpus_tables(vocab=vocab, seed=1234)
    tokens = _sample_sequences(n_seq=256, seq_len=seq_len, probs=probs, motif_map=motif_map, seed=5678).to(DEVICE)

    torch.manual_seed(77)
    m_fp32 = CausalLM(layers=2, d_model=128, vocab=vocab, seq_len=seq_len).to(DEVICE, torch.float32)
    m_mw16 = CausalLM(layers=2, d_model=128, vocab=vocab, seq_len=seq_len).to(DEVICE, torch.bfloat16)
    m_mw8 = CausalLM(layers=2, d_model=128, vocab=vocab, seq_len=seq_len).to(DEVICE, torch.bfloat16)
    with torch.no_grad():
        sd = m_fp32.state_dict()
        m_mw16.load_state_dict({k: v.to(torch.bfloat16) for k, v in sd.items()})
        m_mw8.load_state_dict({k: v.to(torch.bfloat16) for k, v in sd.items()})

    o_fp32 = heavyball.AdamW(m_fp32.parameters(), lr=3e-4, weight_decay=0.01)
    o_mw16 = heavyball.AdamW(m_mw16.parameters(), lr=3e-4, weight_decay=0.01, master_weights=True)
    o_mw8 = heavyball.AdamW(m_mw8.parameters(), lr=3e-4, weight_decay=0.01, master_weights="bfloat16+8")

    n_batches = tokens.shape[0] // batch
    losses: dict[str, list[float]] = {"fp32": [], "mw16": [], "mw8": []}
    for step_i in range(400):
        b_idx = step_i % n_batches
        chunk = tokens[b_idx * batch : (b_idx + 1) * batch]
        inp, tgt = chunk[:, :-1], chunk[:, 1:]
        for tag, model, opt in (("fp32", m_fp32, o_fp32), ("mw16", m_mw16, o_mw16), ("mw8", m_mw8, o_mw8)):
            logits = model(inp)
            loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, vocab), tgt.reshape(-1))
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step_i < 20 or step_i >= 380:
                losses[tag].append(float(loss.detach().item()))

    avg_init = {k: sum(v[:20]) / 20.0 for k, v in losses.items()}
    avg_end = {k: sum(v[-20:]) / 20.0 for k, v in losses.items()}
    ecc_neg_counts = [(o_mw8.state[p]["param.ecc"] < 0).sum().item() for p in m_mw8.parameters()]
    ecc_tot_counts = [o_mw8.state[p]["param.ecc"].numel() for p in m_mw8.parameters()]
    ecc_neg_frac = sum(ecc_neg_counts) / max(sum(ecc_tot_counts), 1)
    lm_ok = (
        all(math.isfinite(v) for v in avg_end.values())
        and avg_end["mw8"] < avg_init["mw8"] - 0.5
        and abs(avg_end["mw8"] - avg_end["fp32"]) < 0.08
        and abs(avg_end["mw8"] - avg_end["mw16"]) < 0.05
        and 0.40 < ecc_neg_frac < 0.60
    )
    check(
        "CausalLM lr=3e-4 400-step signed-RTN mw8 tracks fp32 and mw16",
        lm_ok,
        f"init={avg_init['mw8']:.3f} end_fp32={avg_end['fp32']:.3f} end_mw16={avg_end['mw16']:.3f} "
        f"end_mw8={avg_end['mw8']:.3f} ecc_neg={ecc_neg_frac:.3f}",
    )


def test_first_class_compile_mode() -> None:
    orig_mode = get_compile_mode()
    try:
        bad_ok = True
        details = []
        for bad in ("eager", False, "reduce-overhead"):
            ok, msg = _raises(ValueError, lambda b=bad: set_compile_mode(b))  # type: ignore[arg-type]
            bad_ok &= ok and get_compile_mode() == orig_mode
            details.append(f"{bad!r}:{ok}")
        check("set_compile_mode rejects eager/False/reduce-overhead", bad_ok, " ".join(details))

        restored_on_exc = False
        inside_mode = None
        try:
            with use_compile_mode("default"):
                inside_mode = get_compile_mode()
                raise RuntimeError("boom")
        except RuntimeError:
            restored_on_exc = get_compile_mode() == orig_mode
        check(
            "use_compile_mode('default') restores previous mode on exception",
            inside_mode == "default" and restored_on_exc,
            f"inside={inside_mode!r} after={get_compile_mode()!r}",
        )

        # Spy on torch.compile to verify fullgraph=True, dynamic=False, and mode='default' propagation.
        calls: list[dict[str, Any]] = []
        real_compile = torch.compile

        def _spy_compile(fn: Any, *args: Any, **kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            return real_compile(fn, *args, **kwargs)

        torch.compile = _spy_compile  # type: ignore[assignment]
        try:
            # 1. Optimizer(..., compile_mode='default')
            p_opt = nn.Parameter(torch.randn(16, 16, device=DEVICE))
            opt_d = heavyball.AdamW([p_opt], lr=1e-2, compile_mode="default")
            p_opt.grad = torch.randn_like(p_opt)
            counters.clear()
            calls.clear()
            opt_d.step()
            opt_breaks = len(counters["graph_break"])
            opt_calls_ok = (
                bool(calls)
                and all(c.get("fullgraph") is True and c.get("dynamic") is False for c in calls)
                and all(not (c.get("options") or {}).get("max_autotune") for c in calls)
            )

            # 2. SAM(..., compile_mode='default') + inheriting optimizer.compile_mode
            p_sam = nn.Parameter(torch.randn(16, 16, device=DEVICE))
            sam_opt = heavyball.SAM(heavyball.AdamW([p_sam], lr=1e-2, compile_mode="default"), ball=0.05)
            assert sam_opt.compile_mode == "default"
            x_sam = torch.randn(4, 16, device=DEVICE)

            def _sam_closure() -> torch.Tensor:
                sam_opt.zero_grad(set_to_none=True)
                loss = (x_sam @ p_sam).square().mean()
                loss.backward()
                return loss

            counters.clear()
            calls.clear()
            sam_opt.step(_sam_closure)
            sam_breaks = len(counters["graph_break"])
            sam_calls_ok = (
                bool(calls)
                and all(c.get("fullgraph") is True and c.get("dynamic") is False for c in calls)
                and all(not (c.get("options") or {}).get("max_autotune") for c in calls)
            )

            # 3. BackwardStepHandle inherits optimizer.compile_mode
            m_bh = nn.Sequential(nn.Linear(16, 16, device=DEVICE), nn.ReLU(), nn.Linear(16, 8, device=DEVICE))
            opt_bh = heavyball.AdamW(m_bh.parameters(), lr=1e-2, compile_mode="default")
            x_bh = torch.randn(4, 16, device=DEVICE)
            counters.clear()
            calls.clear()
            with step_in_backward(opt_bh):
                m_bh(x_bh).square().mean().backward()
            bh_breaks = len(counters["graph_break"])
            bh_calls_ok = bool(calls) and all(
                c.get("fullgraph") is True and c.get("dynamic") is False and c.get("mode") == "default" for c in calls
            )

            # 4. observe(..., snat=0.1, compile_mode='default')
            m_obs = nn.Sequential(
                nn.Linear(8, 8, bias=False, device=DEVICE), nn.Tanh(), nn.Linear(8, 4, bias=False, device=DEVICE)
            )
            x_obs = torch.randn(16, 8, device=DEVICE)
            counters.clear()
            calls.clear()
            with observe(m_obs, snat=0.1, compile_mode="default"):
                m_obs(x_obs).square().mean().backward()
            obs_breaks = len(counters["graph_break"])
            obs_calls_ok = (
                bool(calls)
                and all(c.get("fullgraph") is True and c.get("dynamic") is False for c in calls)
                and all(not (c.get("options") or {}).get("max_autotune") for c in calls)
            )
        finally:
            torch.compile = real_compile  # type: ignore[assignment]

        check(
            "compile_mode='default' propagates to Optimizer/SAM/BackwardStepHandle/observe with 0 breaks",
            opt_calls_ok
            and sam_calls_ok
            and bh_calls_ok
            and obs_calls_ok
            and opt_breaks == 0
            and sam_breaks == 0
            and bh_breaks == 0
            and obs_breaks == 0,
            f"opt=({opt_calls_ok},{opt_breaks}) sam=({sam_calls_ok},{sam_breaks}) "
            f"bh=({bh_calls_ok},{bh_breaks}) obs=({obs_calls_ok},{obs_breaks})",
        )

        # Parity between default and max-autotune-no-cudagraphs on AdamW and SOAP.
        parity_ok = True
        worst_gap = 0.0
        for cls, kw in (
            (heavyball.AdamW, dict(lr=1e-2, weight_decay=0.05)),
            (heavyball.SOAP, dict(lr=1e-2, weight_decay=0.05, precondition_frequency=2)),
        ):
            torch.manual_seed(31)
            base = [torch.randn(32, 24, device=DEVICE), torch.randn(24, device=DEVICE)]
            pa = [nn.Parameter(t.clone()) for t in base]
            pb = [nn.Parameter(t.clone()) for t in base]
            oa = cls(pa, compile_mode="default", **kw)
            ob = cls(pb, compile_mode="max-autotune-no-cudagraphs", **kw)
            for s in range(5):
                torch.manual_seed(500 + s)
                gs = [torch.randn_like(t) * 0.2 for t in base]
                for a, b, g in zip(pa, pb, gs):
                    a.grad, b.grad = g, g.clone()
                oa.step()
                ob.step()
            gap = max((a - b).abs().max().item() for a, b in zip(pa, pb))
            worst_gap = max(worst_gap, gap)
            parity_ok &= gap < 1e-5
        check(
            "compile_mode='default' matches max-autotune-no-cudagraphs (<1e-5) on AdamW/SOAP",
            parity_ok,
            f"worst={worst_gap:.2e}",
        )

        # combo_kernels kwarg removed -> raises TypeError across all concrete optimizers, and absent from Optimizer.__init__.
        ok_ck1, d_ck1 = _raises(
            TypeError, lambda: heavyball.AdamW([nn.Parameter(torch.randn(8, device=DEVICE))], combo_kernels=False)
        )  # type: ignore[call-arg]
        ok_ck2, d_ck2 = _raises(
            TypeError, lambda: heavyball.AdamW([nn.Parameter(torch.randn(8, device=DEVICE))], nonexistent_kwarg=1)
        )  # type: ignore[call-arg]
        ok_ck3 = "combo_kernels" not in inspect.signature(Optimizer.__init__).parameters
        check(
            "combo_kernels removed and unknown kwargs raise TypeError",
            ok_ck1 and ok_ck2 and ok_ck3,
            f"{d_ck1}; {d_ck2}; sig_absent={ok_ck3}",
        )
    finally:
        set_compile_mode(orig_mode)


def test_fast_cache_multi_consts_and_invalidation() -> None:
    # 1. SOAP(precondition_frequency=2) hits _plans 100/100 steady steps (0 _build_plan calls).
    torch.manual_seed(12)
    params = [nn.Parameter(torch.randn(32, 32, device=DEVICE)), nn.Parameter(torch.randn(32, device=DEVICE))]
    opt = heavyball.SOAP(params, lr=1e-2, precondition_frequency=2)
    for _ in range(3):
        for p in params:
            p.grad = torch.randn_like(p) * 0.1
        opt.step()
    real_build_plan = opt._build_plan
    plan_calls = 0

    def _count_build_plan(*args: Any, **kwargs: Any) -> Any:
        nonlocal plan_calls
        plan_calls += 1
        return real_build_plan(*args, **kwargs)

    opt._build_plan = _count_build_plan  # type: ignore[method-assign]
    try:
        for _ in range(100):
            for p in params:
                p.grad = torch.randn_like(p) * 0.1
            opt.step()
    finally:
        opt._build_plan = real_build_plan  # type: ignore[method-assign]
    cache_len = len(opt._plans)
    check(
        "SOAP(precondition_frequency=2) hits _plans 100/100 steady steps",
        plan_calls == 0 and cache_len == 3,
        f"build_plan_calls={plan_calls} cache_entries={cache_len}",
    )

    # 2. Mutating opt.state[p]['exp_avg'] = new_tensor invalidates and updates new_tensor, not stale old tensor.
    p_m = nn.Parameter(torch.randn(16, 16, device=DEVICE))
    opt_m = heavyball.AdamW([p_m], lr=1e-2)
    p_m.grad = torch.ones_like(p_m)
    opt_m.step()
    opt_m.step()  # populate _plans
    old_m = opt_m.state[p_m]["exp_avg"]
    old_snap = old_m.clone()
    new_m = torch.full_like(old_m, 5.0)
    opt_m.state[p_m]["exp_avg"] = new_m
    p_m.grad = torch.zeros_like(p_m)
    opt_m.step()
    old_untouched = torch.equal(old_m, old_snap)
    exp_mean = 5.0 * (1.0 - (1.0 - 0.9) / (1.0 - 0.9**3))
    new_updated = abs(new_m.mean().item() - exp_mean) < 1e-4
    check(
        "_plans invalidates on opt.state[p]['exp_avg'] replacement",
        old_untouched and new_updated,
        f"old_untouched={old_untouched} new_mean={new_m.mean().item():.4f} exp={exp_mean:.4f}",
    )

    # 3. Mutating group['stats'] invalidates _plans cleanly.
    p_st = nn.Parameter(torch.randn(16, device=DEVICE))
    opt_st = heavyball.AdamW([p_st], lr=1e-2)
    p_st.grad = torch.ones_like(p_st)
    opt_st.step()
    opt_st.step()
    assert len(opt_st._plans) == 1
    real_bp2 = opt_st._build_plan
    bp2_calls = 0

    def _count_bp2(*args: Any, **kwargs: Any) -> Any:
        nonlocal bp2_calls
        bp2_calls += 1
        return real_bp2(*args, **kwargs)

    opt_st._build_plan = _count_bp2  # type: ignore[method-assign]
    try:
        opt_st.param_groups[0]["stats"] = (StatKey("custom_obs", sharded=False),)
        p_st.grad = torch.ones_like(p_st)
        opt_st.step()
    finally:
        opt_st._build_plan = real_bp2  # type: ignore[method-assign]
    check("_plans invalidates cleanly on group['stats'] mutation", bp2_calls == 1, f"build_plan_calls={bp2_calls}")

    # 4. Invalid hyper() on group 1 leaves group 0's step unchanged (both plan-hit and plan-miss paths).
    p0 = nn.Parameter(torch.randn(8, device=DEVICE))
    p1 = nn.Parameter(torch.randn(8, device=DEVICE))
    opt_v = heavyball.AdamW([{"params": [p0], "lr": 1e-2}, {"params": [p1], "lr": 1e-2}])
    for _ in range(2):
        p0.grad, p1.grad = torch.ones_like(p0), torch.ones_like(p1)
        opt_v.step()
    g0_before, g1_before = opt_v.param_groups[0]["step"], opt_v.param_groups[1]["step"]
    opt_v.param_groups[1]["lr"] = -1.0
    ok_fast, _ = _raises(ValueError, opt_v.step)
    fast_unchanged = opt_v.param_groups[0]["step"] == g0_before and opt_v.param_groups[1]["step"] == g1_before
    # Force plan-miss path via _plans.clear().
    opt_v._plans.clear()
    ok_slow, _ = _raises(ValueError, opt_v.step)
    slow_unchanged = opt_v.param_groups[0]["step"] == g0_before and opt_v.param_groups[1]["step"] == g1_before
    check(
        "invalid hyper() on group 1 leaves group 0 and group 1 step unchanged",
        ok_fast and fast_unchanged and ok_slow and slow_unchanged,
        f"fast=({ok_fast},{fast_unchanged}) slow=({ok_slow},{slow_unchanged})",
    )


def test_psgd_lra_batched_fp64_parity() -> None:
    assert not hasattr(hb_matrix.psgd_lra(False), "batchable")
    for precond_u_init in (False, True):
        torch.manual_seed(64)
        base = [torch.randn(128, 128, device=DEVICE, dtype=torch.float64) * 0.1 for _ in range(4)]
        p_batched = [nn.Parameter(t.clone()) for t in base]
        p_ref = [nn.Parameter(t.clone()) for t in base]
        kw = dict(lr=1e-3, rank=8, max_prob=1.0, min_prob=1.0, flat_start=1e9, weight_decay=0.0)
        opt_b = heavyball.PSGDLRA(p_batched, **kw)
        opt_b.prepare(opt_b.param_groups[0])
        opt_b.param_groups[0]["precond_u"] = precond_u_init

        total_count = sum(p.numel() for p in p_ref)
        opts_r = []
        for p in p_ref:
            o = heavyball.PSGDLRA([p], **kw)
            o.prepare(o.param_groups[0])
            o.param_groups[0]["param_count"] = total_count
            o.param_groups[0]["precond_u"] = precond_u_init
            opts_r.append(o)

        captured_buckets: list[tuple[tuple[int, ...], ...]] = []
        real_gp = hb_opt._GroupPlan

        def _spy_gp(*args: Any, _buf=captured_buckets, _real=real_gp, **kwargs: Any) -> Any:
            if "buckets" in kwargs:
                _buf.append(kwargs["buckets"])
            elif len(args) > 21:
                _buf.append(args[21])
            return _real(*args, **kwargs)

        hb_opt._GroupPlan = _spy_gp  # type: ignore[misc]
        try:
            counters.clear()
            worst_gap = 0.0
            for s in range(4):
                torch.manual_seed(900 + s)
                gs = [torch.randn_like(t) * 0.05 for t in base]
                for pb, pr, g, o_r in zip(p_batched, p_ref, gs, opts_r):
                    pb.grad, pr.grad = g, g.clone()
                    o_r.step()
                opt_b.step()
                gap = max((pb - pr).abs().max().item() for pb, pr in zip(p_batched, p_ref))
                worst_gap = max(worst_gap, gap)
            breaks = len(counters["graph_break"])
        finally:
            hb_opt._GroupPlan = real_gp  # type: ignore[misc]

        batched_fired = any(b == ((0, 1, 2, 3),) for b in captured_buckets)
        check(
            f"PSGDLRA batched 4x(128,128) fp64 parity (precond_u={precond_u_init})",
            batched_fired and worst_gap < 1e-10 and breaks == 0,
            f"buckets={captured_buckets} max_gap={worst_gap:.2e} breaks={breaks}",
        )


def test_psgd_18_combos_and_controls() -> None:
    dtypes = (torch.float16, torch.bfloat16, torch.float32)
    geos = ("eq", "q0.5eq1.5", "qeq", "quad", "quad4p", "pro4p")
    scales = (1e-5, 1.0, 1e3)
    combos_ok = True
    bad_combos: list[str] = []
    for dt in dtypes:
        for geo in geos:
            for sc in scales:
                torch.manual_seed(17)
                pw = nn.Parameter(torch.randn(32, 24, device=DEVICE, dtype=torch.float32) * 0.1)
                pb = nn.Parameter(torch.randn(24, device=DEVICE, dtype=torch.float32) * 0.1)
                opt = heavyball.PSGDNS4(
                    [pw, pb],
                    lr=1e-3,
                    geometry=geo,
                    precond_dtype=dt,
                    max_prob=1.0,
                    min_prob=1.0,
                    flat_start=1e9,
                )
                counters.clear()
                finite = True
                for s in range(2):
                    torch.manual_seed(100 + s)
                    pw.grad = torch.randn_like(pw) * sc
                    pb.grad = torch.randn_like(pb) * sc
                    opt.step()
                    finite &= torch.isfinite(pw).all().item() and torch.isfinite(pb).all().item()
                    for p in (pw, pb):
                        for v in opt.state[p].values():
                            if isinstance(v, torch.Tensor):
                                finite &= torch.isfinite(v).all().item()
                breaks = len(counters["graph_break"])
                if not (finite and breaks == 0):
                    combos_ok = False
                    bad_combos.append(f"{dt}:{geo}:{sc}(fin={finite},brk={breaks})")
    check(
        "PSGDNS4 all 18 precond_dtype x geometry x 3 scales compile cleanly and stay finite",
        combos_ok,
        f"bad={bad_combos}" if bad_combos else "54/54 finite, 0 graph breaks",
    )

    # kron_diag one_triu skips size==1 axes.
    cfg = {"memory_save_mode": "one_triu", "max_size_triangular": 2048, "min_ndim_triangular": 2}
    f1 = hb_matrix.kron_diag((1, 16, 32), cfg)
    f2 = hb_matrix.kron_diag((1, 1), cfg)
    check(
        "kron_diag one_triu skips size==1 axes",
        f1 == [True, False, True] and f2 == [True, True],
        f"(1,16,32)->{f1} (1,1)->{f2}",
    )

    # PSGDNS4 validation & controls.
    p_tmp = nn.Parameter(torch.randn(16, 16, device=DEVICE))
    ok_ps, d_ps = _raises(ValueError, lambda: heavyball.PSGDNS4([p_tmp], geometry="q0.5eq1.5", procrustes_steps=2))
    ok_gc, d_gc = _raises(TypeError, lambda: heavyball.PSGDNS4([p_tmp], grad_clip_max_amps=(1.0, 2.5)))  # type: ignore[call-arg]
    p_d = nn.Parameter(torch.randn(16, 16, device=DEVICE))
    p_d_init = p_d.detach().clone()
    opt_del = heavyball.PSGDNS4([p_d], lr=1e-3, delayed=True, max_prob=1.0, min_prob=1.0, flat_start=1e9)
    counters.clear()
    p_d.grad = torch.randn_like(p_d)
    opt_del.step()
    del_ok = torch.isfinite(p_d).all().item() and not torch.equal(p_d, p_d_init) and len(counters["graph_break"]) == 0
    check(
        "PSGDNS4 rejects procrustes_steps=2 on q0.5eq1.5 and grad_clip_max_amps; delayed=True runs cleanly",
        ok_ps and ok_gc and del_ok,
        f"ps={ok_ps} gc={ok_gc} delayed={del_ok} ({d_ps}; {d_gc})",
    )

    # Explicit None vs float/int for relative_damping / subspace_dim (zero tri-state bug).
    base_g = {
        "geometry": "q0.5eq1.5",
        "precond_lr": 0.5,
        "precond_lr_min": 0.1,
        "precond_lr_decay": 0.999,
        "flat_start": 1000,
        "lower_bound_beta": 0.9,
        "dampening": 1e-9,
        "max_prob": 1.0,
        "min_prob": 0.05,
        "decay": 0.999,
        "precond_update_power_iterations": 2,
    }
    c_none = hb_matrix._kron_constants({**base_g, "relative_damping": None, "subspace_dim": None})
    h_none = hb_matrix.h_kron({**base_g, "relative_damping": None, "subspace_dim": None})
    c_exp = hb_matrix._kron_constants({**base_g, "relative_damping": 1e-2, "subspace_dim": 16})
    h_exp = hb_matrix.h_kron({**base_g, "relative_damping": 1e-2, "subspace_dim": 16})
    c_zero = hb_matrix._kron_constants({**base_g, "relative_damping": 0.0, "subspace_dim": 0})
    h_zero = hb_matrix.h_kron({**base_g, "relative_damping": 0.0, "subspace_dim": 0})
    # Liveness: auto_rel_damping (None) vs explicit 1e-2 actually produce different bf16 updates.
    torch.manual_seed(21)
    w0 = torch.randn(32, 32, device=DEVICE, dtype=torch.float32) * 0.1
    g0 = torch.randn_like(w0) * 1.0
    pa = nn.Parameter(w0.clone())
    pb = nn.Parameter(w0.clone())
    oa = heavyball.PSGDNS4(
        [pa],
        precond_dtype=torch.bfloat16,
        relative_damping=None,
        subspace_dim=None,
        max_prob=1.0,
        min_prob=1.0,
        flat_start=1e9,
    )
    ob = heavyball.PSGDNS4(
        [pb],
        precond_dtype=torch.bfloat16,
        relative_damping=1e-2,
        subspace_dim=16,
        max_prob=1.0,
        min_prob=1.0,
        flat_start=1e9,
    )
    pa.grad, pb.grad = g0, g0.clone()
    oa.step()
    ob.step()
    diff_rd = (pa - pb).abs().max().item()
    tri_ok = (
        c_none["auto_rel_damping"] is True
        and "relative_damping" not in h_none
        and c_none["subspace_dim"] is None
        and c_exp["auto_rel_damping"] is False
        and h_exp["relative_damping"] == 1e-2
        and c_exp["subspace_dim"] == 16
        and c_zero["auto_rel_damping"] is False
        and h_zero["relative_damping"] == 0.0
        and c_zero["subspace_dim"] == 0
        and diff_rd > 0.0
    )
    check(
        "PSGD relative_damping/subspace_dim None vs float/int has zero tri-state bug",
        tri_ok,
        f"diff_rd={diff_rd:.2e}",
    )


def test_spel_bf16_master_weights() -> None:
    torch.manual_seed(42)
    q_init, _ = torch.linalg.qr(torch.randn(32, 16, device=DEVICE, dtype=torch.float64), mode="reduced")
    w_bf16 = q_init.to(torch.bfloat16)
    grads = [torch.randn(32, 16, device=DEVICE, dtype=torch.bfloat16) * 0.2 for _ in range(20)]

    p_ref = nn.Parameter(w_bf16.float().clone())
    o_ref = heavyball.SpEL([p_ref], lr=2e-2, weight_decay=0.0)
    p_mw = nn.Parameter(w_bf16.clone())
    o_mw = heavyball.SpEL([p_mw], lr=2e-2, weight_decay=0.0, master_weights=True)

    # Control: manual bf16-retraction loop replicating pre-Phase-2 SpEL behavior.
    p_ctrl = w_bf16.float().clone()
    m_ctrl = torch.zeros_like(p_ctrl)
    for g in grads:
        gf = g.float()
        p_ref.grad = gf.clone()
        o_ref.step()
        p_mw.grad = g
        o_mw.step()
        m_ctrl = m_ctrl.lerp(gf, 1.0 - 0.95)
        u_dir = hb_matrix.newton_schulz(m_ctrl, dtype=torch.bfloat16)
        moved = p_ctrl - 2e-2 * u_dir
        p_ctrl = hb_matrix.newton_schulz(moved, dtype=torch.bfloat16)

    w_mw = promote(Stored(p_mw.detach(), o_mw.state[p_mw]["param.ecc"])).double()
    w_ref = p_ref.detach().double()
    w_ctrl = p_ctrl.double()
    eye = torch.eye(16, device=DEVICE, dtype=torch.float64)
    orth_mw = (w_mw.mT @ w_mw - eye).norm().item()
    orth_ref = (w_ref.mT @ w_ref - eye).norm().item()
    orth_ctrl = (w_ctrl.mT @ w_ctrl - eye).norm().item()
    drift_mw = (w_mw - w_ref).norm().item()
    drift_ctrl = (w_ctrl - w_ref).norm().item()
    check(
        "SpEL bf16 + master_weights=True retracts in fp32 with tight Stiefel orthogonality",
        orth_mw <= orth_ref * 1.15 and drift_mw < drift_ctrl * 0.25,
        f"orth_mw={orth_mw:.2e} orth_ref={orth_ref:.2e} orth_ctrl={orth_ctrl:.2e} "
        f"drift_mw={drift_mw:.2e} drift_ctrl={drift_ctrl:.2e}",
    )


def test_sam_bf16_master_weights() -> None:
    all_ok = True
    details = []
    for mw_spec in (True, "bfloat16+8"):
        for ball in (0.01, 1e-3):
            torch.manual_seed(71)
            p = nn.Parameter(
                torch.ones(16, 16, device=DEVICE, dtype=torch.bfloat16)
                + torch.randn(16, 16, device=DEVICE, dtype=torch.bfloat16) * 0.05
            )
            x = torch.randn(4, 16, device=DEVICE, dtype=torch.bfloat16)
            inner = heavyball.AdamW([p], lr=1e-2, master_weights=mw_spec)
            inner.init_state()
            sam = heavyball.SAM(inner, ball=ball, adaptive=True, normalizer="global")

            base_p = p.detach().clone()
            base_ecc = inner.state[p]["param.ecc"].clone()
            base_master = promote(Stored(base_p, base_ecc)).clone()

            # Spy right before inner.step() to verify bit-exact restore on normal return.
            real_inner_step = inner.step
            restored_normal = False

            def _check_restored(
                *args: Any, _p=p, _bp=base_p, _in=inner, _be=base_ecc, _real=real_inner_step, **kwargs: Any
            ) -> Any:
                nonlocal restored_normal
                restored_normal = torch.equal(_p.detach(), _bp) and torch.equal(_in.state[_p]["param.ecc"], _be)
                return _real(*args, **kwargs)

            inner.step = _check_restored  # type: ignore[method-assign]
            call_idx = 0
            ecc_changed = False
            master_changed = False

            def _closure(_p=p, _in=inner, _be=base_ecc, _bm=base_master, _sam=sam, _x=x) -> torch.Tensor:
                nonlocal call_idx, ecc_changed, master_changed
                call_idx += 1
                if call_idx == 2:
                    ecc_changed = not torch.equal(_in.state[_p]["param.ecc"], _be)
                    cur_master = promote(Stored(_p.detach(), _in.state[_p]["param.ecc"]))
                    master_changed = (cur_master - _bm).abs().max().item() > 0.0
                _sam.zero_grad(set_to_none=True)
                loss = (_x @ _p).float().square().mean()
                loss.backward()
                return loss

            try:
                sam.step(_closure)
            finally:
                inner.step = real_inner_step  # type: ignore[method-assign]

            # Exception inside 2nd closure call must restore (param, param.ecc) bit-exact.
            pre_exc_p = p.detach().clone()
            pre_exc_ecc = inner.state[p]["param.ecc"].clone()
            exc_idx = 0

            def _bad_closure(_p=p, _sam=sam, _x=x) -> torch.Tensor:
                nonlocal exc_idx
                exc_idx += 1
                if exc_idx == 2:
                    raise RuntimeError("closure abort")
                _sam.zero_grad(set_to_none=True)
                loss = (_x @ _p).float().square().mean()
                loss.backward()
                return loss

            exc_raised, _ = _raises(RuntimeError, lambda _sam=sam, _c=_bad_closure: _sam.step(_c))
            restored_exc = torch.equal(p.detach(), pre_exc_p) and torch.equal(inner.state[p]["param.ecc"], pre_exc_ecc)
            cur_ok = ecc_changed and master_changed and restored_normal and exc_raised and restored_exc
            all_ok &= cur_ok
            details.append(
                f"{mw_spec}@{ball}:(ecc={ecc_changed},m={master_changed},rn={restored_normal},re={restored_exc})"
            )
    check(
        "SAM bf16 + master_weights perturbs param.ecc and restores bit-exact on return/exception",
        all_ok,
        " ".join(details),
    )

    # Replacing callable normalizer re-compiles cleanly with the new callable.
    torch.manual_seed(72)
    w0 = torch.randn(16, 16, device=DEVICE)
    x = torch.randn(4, 16, device=DEVICE)

    def _norm_1x(entries: Any, eps: float) -> list[torch.Tensor]:
        return [g / (g.norm() + eps) for _, g, _, _ in entries]

    def _norm_3x(entries: Any, eps: float) -> list[torch.Tensor]:
        return [3.0 * g / (g.norm() + eps) for _, g, _, _ in entries]

    p_a = nn.Parameter(w0.clone())
    p_b = nn.Parameter(w0.clone())
    sam_a = heavyball.SAM(heavyball.SGD([p_a], lr=0.0, beta=0.0), ball=0.05, adaptive=False, normalizer=_norm_1x)
    sam_b = heavyball.SAM(heavyball.SGD([p_b], lr=0.0, beta=0.0), ball=0.05, adaptive=False, normalizer=_norm_3x)
    g_seen: dict[str, torch.Tensor] = {}

    def _make_closure(tag: str, sam_o: heavyball.SAM, param: nn.Parameter) -> Any:
        calls = 0

        def _cl() -> torch.Tensor:
            nonlocal calls
            calls += 1
            sam_o.zero_grad(set_to_none=True)
            loss = (x @ param).square().mean()
            loss.backward()
            if calls == 2:
                g_seen[tag] = param.grad.detach().clone()
            return loss

        return _cl

    sam_a.step(_make_closure("a1", sam_a, p_a))
    sam_b.step(_make_closure("b", sam_b, p_b))
    sam_a.normalizer = _norm_3x
    sam_a.step(_make_closure("a2", sam_a, p_a))
    gap_after_swap = (g_seen["a2"] - g_seen["b"]).abs().max().item()
    gap_vs_old = (g_seen["a2"] - g_seen["a1"]).abs().max().item()
    check(
        "SAM replacing callable normalizer recompiles cleanly and matches new callable",
        gap_after_swap < 1e-6 and gap_vs_old > 1e-4,
        f"gap_new={gap_after_swap:.2e} gap_old={gap_vs_old:.2e}",
    )


def test_kl_shampoo_pinv_and_soap_flags() -> None:
    # 1. Exact rank-2 rotating matrix (16, 16) in fp64 with eps=1e-6: kl_pinv=True stays finite and differs from False.
    torch.manual_seed(81)
    w0 = torch.randn(16, 16, device=DEVICE, dtype=torch.float64) * 0.1
    p_true = nn.Parameter(w0.clone())
    p_false = nn.Parameter(w0.clone())
    o_true = heavyball.KLShampoo([p_true], lr=1e-2, eps=1e-6, precondition_frequency=1, kl_pinv=True)
    o_false = heavyball.KLShampoo([p_false], lr=1e-2, eps=1e-6, precondition_frequency=1, kl_pinv=False)

    for s in range(6):
        theta = 0.25 * s
        c, sn = math.cos(theta), math.sin(theta)
        rot = torch.eye(16, device=DEVICE, dtype=torch.float64)
        rot[0, 0], rot[0, 2], rot[2, 0], rot[2, 2] = c, -sn, sn, c
        torch.manual_seed(800 + s)
        u = rot @ torch.randn(16, 2, device=DEVICE, dtype=torch.float64)
        v = torch.randn(2, 16, device=DEVICE, dtype=torch.float64)
        g = u @ v
        p_true.grad, p_false.grad = g, g.clone()
        o_true.step()
        o_false.step()

    diff_pinv_rank = (p_true - p_false).abs().max().item()
    rank_fin = torch.isfinite(p_true).all().item() and torch.isfinite(p_false).all().item()

    # 2. Non-degenerate sub-eps spectrum (2 O(1) modes + 14 distinct 1e-7*(1..14) << eps=1e-4 modes):
    # unique eigenbasis makes KLShampoo(kl_pinv=True) vs independent fp64 oracle deterministic to < 1e-10.
    torch.manual_seed(82)
    w1 = torch.randn(16, 16, device=DEVICE, dtype=torch.float64) * 0.1
    q_true = nn.Parameter(w1.clone())
    q_false = nn.Parameter(w1.clone())
    oq_true = heavyball.KLShampoo([q_true], lr=1e-2, eps=1e-4, precondition_frequency=1, kl_pinv=True)
    oq_false = heavyball.KLShampoo([q_false], lr=1e-2, eps=1e-4, precondition_frequency=1, kl_pinv=False)
    ref_pinv = soap_reference(shampoo=True, kl_pinv=True).from_param(q_true)
    sing = torch.tensor([2.0, 1.0] + [1e-7 * i for i in range(1, 15)], device=DEVICE, dtype=torch.float64)
    u_base, _ = torch.linalg.qr(torch.randn(16, 16, device=DEVICE, dtype=torch.float64))
    v_base, _ = torch.linalg.qr(torch.randn(16, 16, device=DEVICE, dtype=torch.float64))
    for s in range(6):
        theta = 0.25 * s
        c, sn = math.cos(theta), math.sin(theta)
        rot = torch.eye(16, device=DEVICE, dtype=torch.float64)
        rot[0, 0], rot[0, 2], rot[2, 0], rot[2, 2] = c, -sn, sn, c
        g = (rot @ u_base) @ torch.diag(sing) @ v_base.mT
        q_true.grad, q_false.grad = g, g.clone()
        oq_true.step()
        oq_false.step()
        ref_pinv.step(
            g, lr=1e-2, eps=1e-4, weight_decay=0.01, betas=(0.9, 0.95), shampoo_beta=0.95, precondition_frequency=1
        )

    diff_pinv = (q_true - q_false).abs().max().item()
    diff_oracle = (q_true - ref_pinv.param).abs().max().item()
    all_fin = rank_fin and torch.isfinite(q_true).all().item() and torch.isfinite(q_false).all().item()
    check(
        "KLShampoo(kl_pinv=True) differs from False (rank-2 & distinct sub-eps) and matches fp64 oracle",
        all_fin and diff_pinv_rank > 1e-3 and diff_pinv > 1e-3 and diff_oracle < 1e-10,
        f"diff_rank={diff_pinv_rank:.2e} diff_pinv={diff_pinv:.2e} diff_oracle={diff_oracle:.2e}",
    )

    # SOAP(kl=False, kl_pinv=True) raises ValueError; SOAPNAdam/SOAPAdEMAMix/SOLP accept all three flags.
    p_s = nn.Parameter(torch.randn(8, 8, device=DEVICE))
    ok_soap_bad, d_sb = _raises(ValueError, lambda: heavyball.SOAP([p_s], kl=False, kl_pinv=True))
    variants_ok = True
    var_details = []
    for cls in (heavyball.SOAPNAdam, heavyball.SOAPAdEMAMix, heavyball.SOLP):
        ok_rej, _ = _raises(ValueError, lambda c=cls: c([p_s], kl=False, kl_pinv=True))
        pv = nn.Parameter(torch.randn(8, 8, device=DEVICE))
        ov = cls([pv], lr=1e-2, kl=True, transport_rms=True, kl_pinv=True)
        pv.grad = torch.randn_like(pv) * 0.1
        ov.step()
        pv.grad = torch.randn_like(pv) * 0.1
        ov.step()
        ok_run = torch.isfinite(pv).all().item()
        variants_ok &= ok_rej and ok_run
        var_details.append(f"{cls.__name__}:(rej={ok_rej},run={ok_run})")
    check(
        "SOAP rejects kl=False+kl_pinv=True; SOAPNAdam/SOAPAdEMAMix/SOLP accept kl/transport_rms/kl_pinv",
        ok_soap_bad and variants_ok,
        f"soap_bad={ok_soap_bad} ({d_sb}) {' '.join(var_details)}",
    )


def test_backward_step_handle_fixes() -> None:
    # 1. group['step'] increments by 1 per backward (not len(params)).
    m = nn.Sequential(*[nn.Linear(16, 16, bias=False, device=DEVICE) for _ in range(4)])
    opt = heavyball.AdamW(m.parameters(), lr=1e-2)
    x = torch.randn(4, 16, device=DEVICE)
    with step_in_backward(opt):
        m(x).square().mean().backward()
        s1 = opt.param_groups[0]["step"]
        m(x).square().mean().backward()
        s2 = opt.param_groups[0]["step"]
    check(
        "BackwardStepHandle increments group['step'] by 1 per backward (not len(params))",
        s1 == 1 and s2 == 2,
        f"s1={s1} s2={s2}",
    )

    # 2. cells['_memo'] exists inside compiled hook.
    saw_memo: dict[str, bool] = {"ok": False}

    @transform()
    def _check_memo(u: torch.Tensor, leaf: Any, state: Any, cells: Any) -> torch.Tensor:
        if "_memo" not in cells or not isinstance(cells["_memo"], dict):
            raise RuntimeError("missing _memo dict in cells")
        saw_memo["ok"] = True
        return u

    p_memo = nn.Parameter(torch.randn(8, 8, device=DEVICE))
    opt_memo = Optimizer([p_memo], chains=(_check_memo,), defaults={"lr": 1e-2, "weight_decay": 0.0})
    with step_in_backward(opt_memo):
        p_memo.square().mean().backward()
    check("BackwardStepHandle provides cells['_memo'] inside compiled hook", saw_memo["ok"])

    # 3. Mid-run add_param_group() raises RuntimeError.
    m_ag = nn.Sequential(nn.Linear(8, 8, bias=False, device=DEVICE), nn.Linear(8, 4, bias=False, device=DEVICE))
    opt_ag = heavyball.AdamW(m_ag.parameters(), lr=1e-2)
    x_ag = torch.randn(2, 8, device=DEVICE)
    with step_in_backward(opt_ag):
        opt_ag.add_param_group({"params": [nn.Parameter(torch.randn(4, device=DEVICE))]})
        ok_ag, d_ag = _raises(RuntimeError, lambda: m_ag(x_ag).square().mean().backward())
    check("BackwardStepHandle raises RuntimeError on mid-run add_param_group()", ok_ag, d_ag)

    # 4. Mismatched param.ecc dtype raises ValueError.
    p_ecc = nn.Parameter(torch.randn(8, 8, device=DEVICE, dtype=torch.bfloat16))
    opt_ecc = heavyball.AdamW([p_ecc], lr=1e-2, master_weights="bfloat16+8")
    opt_ecc.state[p_ecc] = {
        "step": torch.zeros((), dtype=torch.int64, device=DEVICE),
        "param.ecc": torch.zeros((*p_ecc.shape, 2), dtype=torch.uint8, device=DEVICE),
    }
    with step_in_backward(opt_ecc):
        ok_ecc, d_ecc = _raises(ValueError, lambda: p_ecc.float().square().mean().backward())
    check("BackwardStepHandle raises ValueError on mismatched param.ecc dtype", ok_ecc, d_ecc)


def test_elementwise_fixes() -> None:
    p = nn.Parameter(torch.randn(16, 16, device=DEVICE))
    p2 = nn.Parameter(torch.randn(16, 16, device=DEVICE))

    cases: list[tuple[str, bool, str]] = []
    for label, fn in (
        (
            "ADana wd=0.1 + post=(hyperball,)",
            lambda: heavyball.ADana([p], weight_decay=0.1, post=(heavyball.hyperball,)),
        ),
        ("Adan wd=0.1 + post=(hyperball,)", lambda: heavyball.Adan([p], weight_decay=0.1, post=(heavyball.hyperball,))),
        (
            "NAdam decoupled=False + cautious_wd=True",
            lambda: heavyball.NAdam([p], decoupled_weight_decay=False, cautious_weight_decay=True),
        ),
        ("AdamW pre=(hyperball,)", lambda: heavyball.AdamW([p], pre=(heavyball.hyperball,))),
        ("AdamW gradient_clipping=''", lambda: heavyball.AdamW([p], gradient_clipping="")),
        ("AdamW update_clipping=''", lambda: heavyball.AdamW([p], update_clipping="")),
        ("clip(hyperball)", lambda: clip(heavyball.hyperball)),
        (
            "SophiaG hessian + hessian_update_every",
            lambda: heavyball.SophiaG([p], hessian=heavyball.HESSIAN, hessian_update_every=10),
        ),
        (
            "SophiaG(hessian_update_every).update_hessian()",
            lambda: heavyball.SophiaG([p], hessian_update_every=10).update_hessian(),
        ),
        (
            "SophiaG(hessian=HESSIAN).update_hessian()",
            lambda: heavyball.SophiaG([p], hessian=heavyball.HESSIAN).update_hessian(),
        ),
        (
            "grafted rejects stage='retract' (frob_ball)",
            lambda: heavyball.grafted((heavyball.frob_ball(1.0),), (heavyball.sign,)),
        ),
        ("cross_layer_sharding=True", lambda: heavyball.AdamW([p], cross_layer_sharding=True)),  # type: ignore[arg-type]
    ):
        ok, msg = _raises(ValueError, fn)
        cases.append((label, ok, msg))

    # cautious_weight_decay per-group mismatch (no grad and populated _fast_cache).
    opt_cwd = heavyball.AdamW([p], cautious_weight_decay=False)
    ok_cwd_add, d_cwd_add = _raises(
        ValueError, lambda: opt_cwd.add_param_group({"params": [p2], "cautious_weight_decay": True})
    )
    cases.append(("cautious_weight_decay add_param_group mismatch", ok_cwd_add, d_cwd_add))
    p.grad = None
    opt_cwd.param_groups[0]["cautious_weight_decay"] = True
    ok_cwd_mut, d_cwd_mut = _raises(ValueError, opt_cwd.step)
    cases.append(("cautious_weight_decay mutation mismatch (no grad)", ok_cwd_mut, d_cwd_mut))
    opt_cwd.param_groups[0]["cautious_weight_decay"] = False
    p.grad = torch.ones_like(p)
    opt_cwd.step()
    opt_cwd.step()  # populate _fast_cache
    opt_cwd.param_groups[0]["cautious_weight_decay"] = True
    ok_cwd_fc, d_cwd_fc = _raises(ValueError, opt_cwd.step)
    cases.append(("cautious_weight_decay mutation mismatch (fast_cache)", ok_cwd_fc, d_cwd_fc))

    all_rej = all(ok for _, ok, _ in cases)
    bad_rej = [f"{lbl}:{msg}" for lbl, ok, msg in cases if not ok]
    check(
        "elementwise validation gates reject all invalid combinations",
        all_rej,
        f"bad={bad_rej}" if bad_rej else f"{len(cases)}/{len(cases)} rejected",
    )

    # AdEMAMix near b3 = 1 - 1e-8 (and b1=0, b3=0) does not raise ZeroDivisionError.
    p_em = nn.Parameter(torch.randn(16, device=DEVICE))
    opt_em = heavyball.AdEMAMix([p_em], lr=1e-3, betas=(0.9, 0.999, 1.0 - 1e-8), beta3_warmup=10)
    opt_em0 = heavyball.AdEMAMix(
        [nn.Parameter(torch.randn(16, device=DEVICE))], lr=1e-3, betas=(0.0, 0.999, 0.0), beta3_warmup=10
    )
    p_em0 = opt_em0.param_groups[0]["params"][0]
    p_em.grad, p_em0.grad = torch.randn_like(p_em), torch.randn_like(p_em0)
    opt_em.step()
    opt_em0.step()
    check(
        "AdEMAMix near b3=1-1e-8 and b1=b3=0 step cleanly without ZeroDivisionError",
        torch.isfinite(p_em).all().item() and torch.isfinite(p_em0).all().item(),
    )

    # hyperball / frob_ball / spectral_ball keep wide init norm under storage_dtype='bfloat16'.
    wide_ok = True
    w_info = []
    for label, opt_fn, state_key in (
        (
            "hyperball",
            lambda x: heavyball.AdamW([x], lr=1e-2, storage_dtype="bfloat16", post=(heavyball.hyperball,)),
            "init_norm",
        ),
        (
            "frob_ball",
            lambda x: heavyball.AdamW([x], lr=1e-2, storage_dtype="bfloat16", post=(heavyball.frob_ball(),)),
            "init_norm",
        ),
        (
            "spectral_ball",
            lambda x: heavyball.Muon([x], lr=1e-2, storage_dtype="bfloat16", post=(heavyball.spectral_ball(),)),
            "init_spectral",
        ),
    ):
        pw = nn.Parameter(torch.randn(16, 16, device=DEVICE, dtype=torch.float32))
        ow = opt_fn(pw)
        pw.grad = torch.randn_like(pw)
        ow.step()
        t = ow.state[pw][state_key]
        cur_ok = t.dtype is torch.float32 and (state_key + ".ecc") not in ow.state[pw]
        wide_ok &= cur_ok
        w_info.append(f"{label}:{t.dtype}")
    check(
        "hyperball/frob_ball/spectral_ball keep wide fp32 init norm under bfloat16 storage", wide_ok, " ".join(w_info)
    )

    # AdamC / ADana / OnlineKLShampoo accept lr=0.0, weight_decay=0.0.
    zero_ok = True
    for cls in (heavyball.AdamC, heavyball.ADana, heavyball.OnlineKLShampoo):
        pz = nn.Parameter(torch.randn(16, 16, device=DEVICE))
        z0 = pz.detach().clone()
        oz = cls([pz], lr=0.0, weight_decay=0.0)
        pz.grad = torch.randn_like(pz)
        oz.step()
        zero_ok &= torch.isfinite(pz).all().item() and torch.equal(pz, z0)
    check("AdamC/ADana/OnlineKLShampoo accept lr=0.0, weight_decay=0.0", zero_ok)

    # TrueGrad graft defaults to False (and graft=True still works and differs).
    def _run_tg(graft_kw: dict[str, Any]) -> torch.Tensor:
        torch.manual_seed(99)
        m = nn.Linear(8, 8, bias=False, device=DEVICE)
        x = torch.randn(8, 8, device=DEVICE)
        opt = heavyball.AdamW(m.parameters(), lr=1e-2, second_moment=TRUEGRAD, **graft_kw)
        with observe(m, truegrad=True, loss_reduction="sum"):
            m(x).square().mean().backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            m(x).square().mean().backward()
            opt.step()
        return m.weight.detach().clone()

    w_def = _run_tg({})
    w_false = _run_tg({"graft": False})
    w_true = _run_tg({"graft": True})
    gap_def_false = (w_def - w_false).abs().max().item()
    gap_def_true = (w_def - w_true).abs().max().item()
    check(
        "TrueGrad graft defaults to False and graft=True still works",
        gap_def_false == 0.0 and gap_def_true > 1e-6,
        f"gap_def_false={gap_def_false:.2e} gap_def_true={gap_def_true:.2e}",
    )


def test_stats_fixes() -> None:
    # 1. observe(model, snat=0.1) leaves sum_grad_squared absent.
    m_sn = nn.Sequential(
        nn.Linear(8, 8, bias=False, device=DEVICE), nn.Tanh(), nn.Linear(8, 4, bias=False, device=DEVICE)
    )
    x_sn = torch.randn(16, 8, device=DEVICE)
    with observe(m_sn, snat=0.1):
        m_sn(x_sn).square().mean().backward()
    has_tg = any(hasattr(p, "sum_grad_squared") for p in m_sn.parameters())
    has_snat = all(hasattr(p, "snat") for p in m_sn.parameters())
    check(
        "observe(model, snat=0.1) omits sum_grad_squared",
        (not has_tg) and has_snat,
        f"has_tg={has_tg} has_snat={has_snat}",
    )

    # 2. Handler lookup follows MRO (subclass beats base even if base registered after subclass).
    class BaseMod(nn.Linear):
        pass

    class SubMod(BaseMod):
        pass

    hits: list[str] = []

    def _mk_handler(tag: str) -> Any:
        def _h(module: Any, leaves: Any, saved: Any, grad_out: Any, scaler: Any) -> Any:
            hits.append(tag)
            w = leaves["weight"]
            return [(w, SingleFactor(torch.ones(1, w.numel(), device=w.device, dtype=w.dtype)))]

        return _h

    sub_m = SubMod(4, 4, bias=False, device=DEVICE)
    snat_inst = SNAT(damping=0.1, handlers={SubMod: _mk_handler("sub"), BaseMod: _mk_handler("base")})
    with attach(sub_m, [snat_inst]):
        sub_m(torch.randn(2, 4, device=DEVICE)).sum().backward()
    inst_hits = list(hits)
    hits.clear()
    sub_m.zero_grad(set_to_none=True)
    sub_m.weight.snat = None  # type: ignore[attr-defined]

    saved_defaults = dict(SNAT._DEFAULT_HANDLERS)
    try:
        SNAT.register_default(SubMod, _mk_handler("default_sub"))
        SNAT.register_default(BaseMod, _mk_handler("default_base"))
        with observe(sub_m, snat=0.1):
            sub_m(torch.randn(2, 4, device=DEVICE)).sum().backward()
        def_hits = list(hits)
    finally:
        SNAT._DEFAULT_HANDLERS.clear()
        SNAT._DEFAULT_HANDLERS.update(saved_defaults)
    check(
        "SNAT handler lookup follows MRO (subclass beats base registered later)",
        inst_hits == ["sub"] and def_hits == ["default_sub"],
        f"inst={inst_hits} default={def_hits}",
    )

    # 3. StatProducer missing `accumulates` defaults fail-closed to False.
    no_acc_key = StatKey("no_acc_stat", sharded=False)

    class _NoAccumProducer:
        key = no_acc_key

        @property
        def module_types(self) -> tuple[type[nn.Module], ...]:
            return (nn.Linear,)

        def capture(self, module: nn.Module, args: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
            return args[0].detach()

        def consume(self, module: nn.Module, leaves: Any, saved: torch.Tensor, grad_out: torch.Tensor, ctx: Any) -> Any:
            return [(leaves["weight"], grad_out.detach().sum(0, keepdim=True))]

        def finalize(self, records: Any, ctx: Any) -> dict[nn.Parameter, torch.Tensor]:
            return {leaf: torch.zeros_like(leaf) for leaf in records}

    m_na = nn.Linear(4, 4, bias=False, device=DEVICE)
    x_na = torch.randn(2, 4, device=DEVICE)
    with attach(m_na, [_NoAccumProducer()]):  # type: ignore[list-item]
        m_na(x_na).sum().backward()
        ok_na, d_na = _raises(RuntimeError, lambda: m_na(x_na).sum().backward())
    check("StatProducer missing accumulates defaults fail-closed to False", ok_na, d_na)

    # 4. Tied Embedding+Linear omits param.snat and routes tied param to gradient=None.
    class _TiedLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(16, 8)
            self.mid = nn.Linear(8, 8, bias=False)
            self.head = nn.Linear(8, 16, bias=False)
            self.head.weight = self.embed.weight

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            return self.head(torch.tanh(self.mid(self.embed(idx))))

    lm = _TiedLM().to(DEVICE)
    tok = torch.randint(0, 16, (4, 6), device=DEVICE)
    static_pgs = snat_param_groups(lm)
    with observe(lm, snat=0.1) as handle:
        obs_pgs = handle.param_groups()
        lm(tok).square().mean().backward()
        tied_has_snat = hasattr(lm.embed.weight, "snat")
        mid_has_snat = hasattr(lm.mid.weight, "snat")

    def _grad_field_of(pgs: list[dict[str, Any]], target: nn.Parameter) -> Any:
        for g in pgs:
            if any(p is target for p in g["params"]):
                return g.get("gradient")
        return "MISSING"

    check(
        "tied Embedding+Linear omits param.snat and routes tied param to gradient=None",
        (not tied_has_snat)
        and mid_has_snat
        and _grad_field_of(static_pgs, lm.embed.weight) is None
        and _grad_field_of(obs_pgs, lm.embed.weight) is None
        and _grad_field_of(static_pgs, lm.mid.weight) == SNAT_KEY
        and _grad_field_of(obs_pgs, lm.mid.weight) == SNAT_KEY,
        f"tied_snat={tied_has_snat} mid_snat={mid_has_snat} "
        f"static={_grad_field_of(static_pgs, lm.embed.weight)!r} obs={_grad_field_of(obs_pgs, lm.embed.weight)!r}",
    )

    # 5. SNAT _use_dual boundary + fp64 oracle parity on Linear, LayerNorm, and mixed-scale tied factors.
    budget = 1024
    # N=8, S=8, elem=8 -> (64 + 64) * 8 = 1024 <= 1024
    b_ok = (
        heavyball.stats._use_dual(8, 8, 8, budget=budget) is True
        and heavyball.stats._use_dual(9, 8, 8, budget=budget) is False
        and heavyball.stats._use_dual(8, 8, 8, budget=budget - 1) is False
    )
    torch.manual_seed(51)
    # Linear (N=12 <= S=24) & LayerNorm (N=6 <= S=24) in fp64 against reference_snat.
    lin = nn.Linear(4, 3, bias=False, device=DEVICE, dtype=torch.float64)
    ln = nn.LayerNorm(6, elementwise_affine=True, device=DEVICE, dtype=torch.float64)
    damping = 0.05
    xl = torch.randn(24, 4, device=DEVICE, dtype=torch.float64)
    wl = torch.randn(24, 3, device=DEVICE, dtype=torch.float64)
    with observe(lin, snat=damping, loss_reduction="sum"):
        (lin(xl) * wl).sum().backward()
    samples_l = wl.unsqueeze(-1) * xl.unsqueeze(-2)
    ref_l = reference_snat(samples_l, damping)
    gap_l = (lin.weight.snat - ref_l).abs().max().item()

    xln = torch.randn(24, 6, device=DEVICE, dtype=torch.float64)
    wln = torch.randn(24, 6, device=DEVICE, dtype=torch.float64)
    with observe(ln, snat=damping, loss_reduction="sum"):
        (ln(xln) * wln).sum().backward()
    normed = torch.nn.functional.layer_norm(xln, (6,), eps=ln.eps)
    ref_ln_w = reference_snat(wln * normed, damping)
    ref_ln_b = reference_snat(wln, damping)
    gap_ln = max((ln.weight.snat - ref_ln_w).abs().max().item(), (ln.bias.snat - ref_ln_b).abs().max().item())

    # Tied mixed-scale factors (1e-6 and 1e6) in dual path (N=9 <= S=32).
    xt1 = torch.randn(32, 3, device=DEVICE, dtype=torch.float64) * 1e-6
    dt1 = torch.randn(32, 3, device=DEVICE, dtype=torch.float64)
    xt2 = torch.randn(32, 3, device=DEVICE, dtype=torch.float64) * 1e6
    dt2 = torch.randn(32, 3, device=DEVICE, dtype=torch.float64)
    tied_actual = heavyball.stats.snat_direction(
        [OuterFactor(xt1, dt1), OuterFactor(xt2, dt2)], (3, 3), damping=damping, abs_damping=0.0
    )
    tied_samples = dt1.unsqueeze(-1) * xt1.unsqueeze(-2) + dt2.unsqueeze(-1) * xt2.unsqueeze(-2)
    tied_ref = reference_snat(tied_samples, damping)
    rel_tied = ((tied_actual - tied_ref).norm() / tied_ref.norm().clamp_min(1e-30)).item()
    check(
        "SNAT _use_dual matches N<=S within budget and agrees with fp64 oracle (Linear/LayerNorm/mixed-scale tied)",
        b_ok and gap_l < 1e-10 and gap_ln < 1e-10 and torch.isfinite(tied_actual).all().item() and rel_tied < 1e-9,
        f"b_ok={b_ok} gap_l={gap_l:.2e} gap_ln={gap_ln:.2e} rel_tied={rel_tied:.2e}",
    )


def test_dion_suds_apollo_lather_fixes() -> None:
    # 1. Invalid group['adjust_lr'] mutation raises ValueError on Dion / Dion2 / Dion3.
    dion_ok = True
    dion_info = []
    for cls in (heavyball.Dion, heavyball.Dion2, heavyball.Dion3):
        p = nn.Parameter(torch.randn(16, 16, device=DEVICE))
        o = cls([p], lr=1e-2)
        p.grad = torch.randn_like(p)
        o.step()
        o.param_groups[0]["adjust_lr"] = "bogus"
        p.grad = torch.randn_like(p)
        ok, _ = _raises(ValueError, o.step)
        dion_ok &= ok
        dion_info.append(f"{cls.__name__}:{ok}")
    check("Dion/Dion2/Dion3 reject invalid group['adjust_lr'] mutation", dion_ok, " ".join(dion_info))

    # 2. SUDSAdamW keeps 'fisher' in fp32 under storage_dtype='bfloat16'.
    p_suds = nn.Parameter(torch.randn(16, 16, device=DEVICE))
    opt_suds = heavyball.SUDSAdamW([p_suds], lr=1e-2, storage_dtype="bfloat16")
    p_suds.grad = torch.randn_like(p_suds)
    opt_suds.step()
    p_suds.grad = torch.randn_like(p_suds)
    opt_suds.step()
    fisher = opt_suds.state[p_suds]["fisher"]
    check(
        "SUDSAdamW keeps 'fisher' in fp32 under storage_dtype='bfloat16'",
        fisher.dtype is torch.float32 and "fisher.ecc" not in opt_suds.state[p_suds],
        f"fisher.dtype={fisher.dtype}",
    )

    # 3. APOLLO(disable_nl=True) does NOT allocate 'prev_norm' (while False does).
    p_ap1 = nn.Parameter(torch.randn(16, 16, device=DEVICE))
    p_ap2 = nn.Parameter(torch.randn(16, 16, device=DEVICE))
    o_ap1 = heavyball.APOLLO([p_ap1], lr=1e-2, rank=4, disable_nl=True)
    o_ap2 = heavyball.APOLLO([p_ap2], lr=1e-2, rank=4, disable_nl=False)
    p_ap1.grad, p_ap2.grad = torch.randn_like(p_ap1), torch.randn_like(p_ap2)
    o_ap1.step()
    o_ap2.step()
    check(
        "APOLLO(disable_nl=True) omits 'prev_norm' allocation",
        "prev_norm" not in o_ap1.state[p_ap1] and "prev_norm" in o_ap2.state[p_ap2],
    )

    # 4. _framed rejects inner.seeds and reads_param_of(inner).
    ok_seed_s, d_ss = _raises(ValueError, lambda: hb_matrix.soap(heavyball.elementwise.adopt))
    ok_seed_l, d_sl = _raises(ValueError, lambda: hb_matrix.lather(heavyball.elementwise.adopt))
    ok_seed_u, d_su = _raises(ValueError, lambda: hb_matrix.suds(heavyball.elementwise.adopt))
    p_f = nn.Parameter(torch.randn(16, 16, device=DEVICE))
    ok_par_s, d_ps = _raises(ValueError, lambda: heavyball.SOAP([p_f], inner=heavyball.hyperball))
    ok_par_l, d_pl = _raises(ValueError, lambda: heavyball.LATHER([p_f], inner=heavyball.hyperball))
    ok_par_u, d_pu = _raises(ValueError, lambda: heavyball.SUDSAdamW([p_f], inner=heavyball.hyperball))
    check(
        "_framed rejects inner.seeds and reads_param_of(inner) across soap/lather/suds",
        ok_seed_s and ok_seed_l and ok_seed_u and ok_par_s and ok_par_l and ok_par_u,
        f"seeds=({ok_seed_s},{ok_seed_l},{ok_seed_u}) param=({ok_par_s},{ok_par_l},{ok_par_u}) "
        f"({d_ss}; {d_sl}; {d_su}; {d_ps}; {d_pl}; {d_pu})",
    )


def main() -> None:
    started = time.monotonic()
    assert torch.cuda.is_available() and torch.ones((), device=DEVICE).is_cuda
    for fn in (
        test_signed_rtn_bf16_plus_8,
        test_first_class_compile_mode,
        test_fast_cache_multi_consts_and_invalidation,
        test_psgd_lra_batched_fp64_parity,
        test_psgd_18_combos_and_controls,
        test_spel_bf16_master_weights,
        test_sam_bf16_master_weights,
        test_kl_shampoo_pinv_and_soap_flags,
        test_backward_step_handle_fixes,
        test_elementwise_fixes,
        test_stats_fixes,
        test_dion_suds_apollo_lather_fixes,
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
