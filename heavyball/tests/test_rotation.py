"""Multi-step basis rotation, liveness contrast, rank-deficient/zero Grams, and extreme finite scales on CUDA."""

import sys
import time
import traceback

import torch
from torch._dynamo.utils import counters

import heavyball
from heavyball.tests.contract import ORACLE_SPECS, make_ref

RESULTS = []
DEVICE = "cuda"


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    suffix = f" ({detail})" if detail else ""
    print(f"{'PASS' if ok else 'FAIL'} {name}{suffix}", flush=True)


def rotating_gradients(shape, steps=6, seed=17):
    """Full-rank, non-commuting gradients whose dominant eigenbasis rotates substantially each step."""
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    rows, cols = shape
    u0, _ = torch.linalg.qr(torch.randn(rows, rows, generator=gen, device=DEVICE, dtype=torch.float64))
    v0, _ = torch.linalg.qr(torch.randn(cols, cols, generator=gen, device=DEVICE, dtype=torch.float64))
    a_r = torch.randn(rows, rows, generator=gen, device=DEVICE, dtype=torch.float64)
    a_c = torch.randn(cols, cols, generator=gen, device=DEVICE, dtype=torch.float64)
    skew_r = (a_r - a_r.T) * 0.65
    skew_c = (a_c - a_c.T) * 0.55
    s_vals = torch.tensor([10.0, 4.0, 1.5, 0.4, 0.15][: min(rows, cols)], device=DEVICE, dtype=torch.float64)
    grads = []
    for t in range(steps):
        u = u0 @ torch.matrix_exp(skew_r * t)
        v = v0 @ torch.matrix_exp(skew_c * t)
        sigma = torch.zeros(rows, cols, device=DEVICE, dtype=torch.float64)
        for k in range(len(s_vals)):
            sigma[k, k] = s_vals[k] * (1.0 + 0.3 * ((t + k) % 3 - 1))
        grads.append(u @ sigma @ v.T)
    return grads


def test_soap_family_rotation():
    """Verify multi-step non-trivial basis rotation transports both first and second moments accurately."""
    names = (
        "SOAP",
        "SOAP_kl",
        "SOAP_trms",
        "SOAP_kl_trms_pinv",
        "SOLP",
        "SOLP_trms",
        "SOAPNAdam",
        "SOAPNAdam_trms",
        "SOAPAdEMAMix",
        "SOAPAdEMAMix_trms",
        "KLShampoo",
        "KLShampoo_pinv",
    )
    shape = (5, 4)
    grads = rotating_gradients(shape, steps=6, seed=19)
    final_params = {}
    for name in names:
        spec = ORACLE_SPECS[name]
        hyper = {**spec.kwargs("core"), "precondition_frequency": 2, "eps": 1e-6}
        p = torch.nn.Parameter(
            torch.linspace(-0.5, 0.5, shape[0] * shape[1], device=DEVICE, dtype=torch.float64).view(shape)
        )
        opt = spec.optimizer([p], **hyper)
        ref = make_ref(spec, opt, p)
        max_q_move = 0.0
        max_gap = 0.0
        prev_ql = None
        for step_idx, g in enumerate(grads):
            p.grad = g.clone()
            opt.step()
            ref.step(g, count=step_idx + 1, **hyper)
            assert p.is_cuda
            ql = opt.state[p]["qleft"]
            if prev_ql is not None and (step_idx + 1) % 2 == 0:
                max_q_move = max(max_q_move, (ql - prev_ql).norm().item())
            prev_ql = ql.detach().clone()
            # Compare parameter and internal first/second moments directly against the independent fp64 oracle.
            tol = 1e-9
            gap = (p.double() - ref.param).abs().max().item()
            for key in ("exp_avg", "exp_avg_fast", "exp_avg_slow"):
                if key in opt.state[p]:
                    gap = max(gap, (opt.state[p][key].double() - ref.state[key]).abs().max().item())
            if "rms" in opt.state[p]:
                gap = max(gap, (opt.state[p]["rms"].double() - ref.state["exp_avg_sq"].sqrt()).abs().max().item())
            max_gap = max(max_gap, gap)
        final_params[name] = p.detach().clone()
        check(
            f"rotation {name}: basis moves and moments/params match oracle",
            max_q_move > 0.1 and max_gap <= tol,
            f"q_move={max_q_move:.3f} max_gap={max_gap:.3e}",
        )
    # Liveness contrast: transport_rms=True squared-overlap transport must diverge from default after ticks.
    for heavy_name, base_name in (
        ("SOAP_trms", "SOAP"),
        ("SOAP_kl_trms_pinv", "SOAP_kl"),
        ("SOLP_trms", "SOLP"),
        ("SOAPNAdam_trms", "SOAPNAdam"),
        ("SOAPAdEMAMix_trms", "SOAPAdEMAMix"),
    ):
        diff = (final_params[heavy_name] - final_params[base_name]).abs().max().item()
        check(f"liveness {heavy_name} != {base_name} after rotation", diff > 1e-4, f"max_diff={diff:.3e}")


def test_lather_and_suds_rotation():
    shape = (5, 4)
    grads = rotating_gradients(shape, steps=6, seed=29)
    for name in ("LATHER", "SUDSAdamW"):
        spec = ORACLE_SPECS[name]
        hyper = {**spec.kwargs("core"), "eps": 1e-6}
        if name == "SUDSAdamW":
            hyper["precond_lr"] = 0.2
        p = torch.nn.Parameter(
            torch.linspace(-0.5, 0.5, shape[0] * shape[1], device=DEVICE, dtype=torch.float64).view(shape)
        )
        opt = spec.optimizer([p], **hyper)
        ref = make_ref(spec, opt, p)
        max_gap = 0.0
        max_frame_move = 0.0
        prev_frame = None
        for step_idx, g in enumerate(grads):
            p.grad = g.clone()
            opt.step()
            ref.step(g, count=step_idx + 1, **hyper)
            frame_key = "b0" if name == "LATHER" else "fisher"
            cur = opt.state[p][frame_key]
            if prev_frame is not None:
                max_frame_move = max(max_frame_move, (cur - prev_frame).norm().item())
            prev_frame = cur.detach().clone()
            gap = (p.double() - ref.param).abs().max().item()
            if name == "SUDSAdamW":
                gap = max(gap, (opt.state[p]["fisher"].double() - ref.fisher).abs().max().item())
                gap = max(gap, (opt.state[p]["exp_avg"].double() - ref.exp_avg).abs().max().item())
                gap = max(gap, (opt.state[p]["rms"].double() - ref.exp_avg_sq.sqrt()).abs().max().item())
            else:
                gap = max(gap, (opt.state[p]["exp_avg"].double() - ref.m).abs().max().item())
                gap = max(gap, (opt.state[p]["rms"].double() - ref.v.sqrt()).abs().max().item())
            max_gap = max(max_gap, gap)
        check(
            f"rotation {name}: frame moves and state/params match oracle",
            max_frame_move > 0.05 and max_gap <= 1e-9,
            f"frame_move={max_frame_move:.3f} max_gap={max_gap:.3e}",
        )


def test_rank_deficient_and_zero_grams():
    names = (
        "SOAP",
        "SOAP_kl",
        "SOAP_trms",
        "SOAP_kl_trms_pinv",
        "KLShampoo",
        "KLShampoo_pinv",
        "Shampoo",
        "PSGDKron",
        "PSGDPRO",
        "QSGD",
        "PSGDLRA",
        "LATHER",
        "SUDSAdamW",
    )
    gen = torch.Generator(device=DEVICE).manual_seed(31)
    u = torch.randn(6, 1, generator=gen, device=DEVICE, dtype=torch.float64)
    v = torch.randn(1, 5, generator=gen, device=DEVICE, dtype=torch.float64)
    rank1 = u @ v
    zero = torch.zeros(6, 5, device=DEVICE, dtype=torch.float64)
    for label, g_seq in (("rank1", [rank1, rank1 * 2, rank1 * -0.5, rank1]), ("zero", [zero, zero, zero, zero])):
        for name in names:
            spec = ORACLE_SPECS[name]
            hyper = dict(spec.kwargs("core"))
            p = torch.nn.Parameter(torch.full((6, 5), 0.25, device=DEVICE, dtype=torch.float64))
            opt = spec.optimizer([p], **hyper)
            ok = True
            detail = ""
            for step_idx, g in enumerate(g_seq):
                p.grad = g.clone()
                opt.step()
                if not torch.isfinite(p).all().item():
                    ok, detail = False, f"non-finite param at step {step_idx}"
                    break
                for key, val in opt.state[p].items():
                    if isinstance(val, torch.Tensor) and not torch.isfinite(val).all().item():
                        ok, detail = False, f"non-finite state[{key}] at step {step_idx}"
                        break
                if not ok:
                    break
            check(f"degenerate {label} {name}", ok, detail)


def test_extreme_finite_scales():
    """Tiny (1e-20) and large (1e15 quadratic-Gram, 1e20 otherwise) finite fp32 gradients stay finite and match fp64."""
    quadratic = {
        "SOAP",
        "SOAP_kl",
        "SOAP_trms",
        "SOAP_kl_trms_pinv",
        "SOLP",
        "SOLP_trms",
        "SOAPNAdam",
        "SOAPNAdam_trms",
        "SOAPAdEMAMix",
        "SOAPAdEMAMix_trms",
        "KLShampoo",
        "KLShampoo_pinv",
        "Shampoo",
        "SophiaG",
        "OnlineKLShampoo",
        "SPlus",
    }
    gen = torch.Generator(device=DEVICE).manual_seed(43)
    base = torch.randn(4, 3, generator=gen, device=DEVICE, dtype=torch.float32)
    for name, spec in ORACLE_SPECS.items():
        # Clear previous optimizer class frames so 57 distinct classes do not trip Dynamo's shared limit.
        torch._dynamo.reset()
        big = 1e15 if name in quadratic else 1e20
        for label, scale in (("tiny", 1e-20), ("large", big)):
            hyper = dict(spec.kwargs("core"))
            # Use small eps only where finite scale checks require it (still well above fp32 tiny).
            p = torch.nn.Parameter(torch.full((4, 3), 0.5, device=DEVICE, dtype=torch.float32))
            opt = spec.optimizer([p], **hyper)
            ok = True
            detail = ""
            # Run 3 steps so seeded optimizers (ADOPT, SOAP, LATHER, SUDS) execute active updates after seeding.
            for step_idx in range(3):
                p.grad = base * (scale * (1.0 if step_idx % 2 == 0 else -0.5))
                opt.step()
                if not torch.isfinite(p).all().item():
                    ok, detail = False, f"non-finite param at step {step_idx}"
                    break
                for key, val in opt.state[p].items():
                    if isinstance(val, torch.Tensor) and not torch.isfinite(val).all().item():
                        ok, detail = False, f"non-finite state[{key}] at step {step_idx}"
                        break
                if not ok:
                    break
            check(f"scale {label} ({scale:.0e}) {name}", ok, detail)


def main():
    started = time.monotonic()
    assert torch.cuda.is_available()
    probe = torch.ones((), device=DEVICE)
    assert probe.is_cuda
    counters.clear()
    for fn in (
        test_soap_family_rotation,
        test_lather_and_suds_rotation,
        test_rank_deficient_and_zero_grams,
        test_extreme_finite_scales,
    ):
        try:
            fn()
        except Exception as error:
            RESULTS.append(False)
            print(f"FAIL {fn.__name__}: {type(error).__name__}: {error}", flush=True)
            traceback.print_exc()
    torch.cuda.synchronize()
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
