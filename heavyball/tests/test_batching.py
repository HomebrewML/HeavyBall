"""Horizontal same-shape batching with divergent per-leaf clocks against independent fp64 oracles,
plus bit-exact fast `promote(Stored)` and exact batched `caution` on CUDA."""

import argparse
import sys
import time

import torch
from torch._dynamo.utils import counters

import heavyball
import heavyball.optimizer as core
from heavyball.tests.contract import ORACLE_SPECS, make_ref

RESULTS = []
DEVICE = "cuda"


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    suffix = f" ({detail})" if detail else ""
    print(f"{'PASS' if ok else 'FAIL'} {name}{suffix}", flush=True)


def test_fast_promote_codec():
    edge_bits = torch.tensor(
        [0x0000, -0x8000, 0x0001, 0x007F, 0x0080, 0x7F7F, 0x7F80, -0x0080, 0x7FC0, 0x7F81, -0x0001, 0x3F80],
        dtype=torch.int16,
        device=DEVICE,
    )
    vals = edge_bits.repeat_interleave(256).view(torch.bfloat16)
    corrs = torch.arange(-128, 128, dtype=torch.int8, device=DEVICE).repeat(len(edge_bits))
    word = vals.view(torch.int16).to(torch.int32)
    exp = (word >> 7) & 0xFF
    q = corrs.to(torch.int32)
    # Signed RTN bfloat16+8: power-of-two boundary with negative residual steps down one binade.
    step_exp = torch.where(((word & 0x7F) == 0) & (q < 0) & (exp > 1), exp - 1, exp)
    corr64 = (q.to(torch.float64) * 2.0**-15) * torch.exp2(step_exp.clamp(1, 254).to(torch.float64) - 127.0)
    corr64 = torch.where(word < 0, -corr64, corr64)
    old = (vals.to(torch.float64) + torch.where(exp == 255, 0.0, corr64)).to(torch.float32)
    new = core.promote(core.Stored(vals, corrs))
    fin = ~torch.isnan(old)
    codec_ok = torch.equal(torch.isnan(old), torch.isnan(new)) and torch.equal(
        old[fin].view(torch.int32), new[fin].view(torch.int32)
    )
    check("fast promote(Stored) bit-exact on edges/subnormals/inf/NaN", codec_ok)


def test_batched_divergent_clocks():
    names = (
        "AdamW",
        "NAdam",
        "MuonAdamW",
        "SOAP",
        "SOAP_trms",
        "SOAP_kl",
        "KLShampoo",
        "Shampoo",
        "PSGDKron",
        "PSGDPRO",
        "QSGD",
        "LATHER",
        "AdaMuon",
        "NorMuon",
        "PolarGrad",
        "Aurora",
        "SpEL",
        "Scion",
        "SUDSAdamW",
    )
    shapes = [(6, 6)] * 4 + [(8, 4)] * 4
    base_tol = 64 * torch.finfo(torch.float64).eps
    for name in names:
        spec = ORACLE_SPECS[name]
        hyper = dict(spec.kwargs("core"))
        if name in ("SOAP", "SOAP_trms", "SOAP_kl", "KLShampoo", "Shampoo"):
            hyper["precondition_frequency"] = 1
        elif name in ("PSGDKron", "PSGDPRO", "QSGD", "LATHER"):
            hyper.update(max_prob=1.0, min_prob=1.0, flat_start=1e9)
        gen = torch.Generator(device=DEVICE).manual_seed(99)
        starts = [torch.randn(s, generator=gen, device=DEVICE, dtype=torch.float64) * 0.5 for s in shapes]
        params = [torch.nn.Parameter(s.clone()) for s in starts]
        opt = spec.optimizer(params, **hyper)
        if name == "MuonAdamW":
            # Compare against pure fp64 (HB32Reference stores exp_avg in float32 by default).
            from heavyball.tests.oracles import _oracle_newton_schulz

            class _MuonFp64Ref:
                def __init__(self, p):
                    self.param = p.detach().double().clone()
                    self.m = torch.zeros_like(self.param)

                def step(self, g, count=None, lr=0.0, betas=(0.9, 0.99), weight_decay=0.0, **_):
                    if g is None:
                        return
                    self.m = self.m.lerp(g, 1.0 - betas[0])
                    u = g + self.m
                    flat = u.flatten(1)
                    d = (_oracle_newton_schulz(flat) * max(1.0, flat.shape[0] / flat.shape[1]) ** 0.5).view_as(u)
                    self.param = self.param * (1.0 - lr * weight_decay) - lr * d

            refs = [_MuonFp64Ref(p) for p in params]
        else:
            refs = [make_ref(spec, opt, p, index=i) for i, p in enumerate(params)]
        tol = max(base_tol, spec.tolerance)
        counters.clear()
        worst = 0.0
        for step_idx in range(4):
            grads = [
                torch.randn(s, generator=gen, device=DEVICE, dtype=torch.float64) * (0.25 + 0.1 * i)
                for i, s in enumerate(shapes)
            ]
            # Leaves 0 and 4 skip step 2 so batched step/clock vectors diverge inside every bucket.
            if step_idx == 1:
                grads[0] = None
                grads[4] = None
            for p, g in zip(params, grads):
                p.grad = None if g is None else g.clone()
            opt.step()
            for p, ref, g in zip(params, refs, grads):
                assert p.is_cuda
                ref.step(g, count=step_idx + 1, **hyper)
                worst = max(worst, (p.double() - ref.param).abs().max().item())
        breaks = len(counters["graph_break"])
        check(
            f"batched divergent clocks {name} vs fp64 oracle",
            worst <= tol and breaks == 0,
            f"max_gap={worst:.3e} tol={tol:.3e} graph_breaks={breaks}",
        )


def test_batched_caution():
    gen = torch.Generator(device=DEVICE).manual_seed(123)
    starts = [torch.randn(6, 4, generator=gen, device=DEVICE, dtype=torch.float64) for _ in range(3)]
    bp = [torch.nn.Parameter(s.clone()) for s in starts]
    sp = [torch.nn.Parameter(s.clone()) for s in starts]
    bopt = heavyball.MuonAdamW(bp, lr=0.05, caution=True)
    sopts = [heavyball.MuonAdamW([p], lr=0.05, caution=True) for p in sp]
    for _ in range(3):
        for p, q in zip(bp, sp):
            g = torch.randn(p.shape, generator=gen, device=DEVICE, dtype=torch.float64)
            p.grad, q.grad = g, g.clone()
        bopt.step()
        for o in sopts:
            o.step()
    tol = 64 * torch.finfo(torch.float64).eps
    c_gap = max((p - q).abs().max().item() for p, q in zip(bp, sp))
    check("batched caution matches single-leaf exact", c_gap <= tol, f"max_gap={c_gap:.3e}")


def test_newton_schulz_bf16():
    from heavyball.matrix import newton_schulz

    torch.manual_seed(7)
    for shape in ((64, 64), (128, 64), (64, 128), (3, 64, 64), (3, 128, 64), (3, 64, 128)):
        g = torch.randn(shape, device=DEVICE, dtype=torch.float32)
        eager_bf16 = newton_schulz(g, dtype=torch.bfloat16)
        ref_fp32 = newton_schulz(g, dtype=torch.float32)
        counters.clear()
        compiled_bf16 = core.compile_step(lambda x: newton_schulz(x, dtype=torch.bfloat16))(g)
        breaks = len(counters["graph_break"])
        assert compiled_bf16.is_cuda
        finite = torch.isfinite(compiled_bf16).all().item()
        ce_gap = (compiled_bf16 - eager_bf16).abs().max().item()
        rel_fp32 = ((compiled_bf16 - ref_fp32).norm() / ref_fp32.norm().clamp_min(1e-12)).item()
        cos_fp32 = torch.nn.functional.cosine_similarity(compiled_bf16.flatten(), ref_fp32.flatten(), dim=0).item()
        gram_bf = (
            compiled_bf16.mT @ compiled_bf16
            if compiled_bf16.shape[-2] >= compiled_bf16.shape[-1]
            else compiled_bf16 @ compiled_bf16.mT
        )
        gram_fp = ref_fp32.mT @ ref_fp32 if ref_fp32.shape[-2] >= ref_fp32.shape[-1] else ref_fp32 @ ref_fp32.mT
        eye = torch.eye(gram_bf.shape[-1], device=DEVICE, dtype=torch.float32)
        orth_bf = (gram_bf - eye).abs().amax().item()
        orth_fp = (gram_fp - eye).abs().amax().item()
        ok = (
            finite
            and breaks == 0
            and ce_gap <= 2e-2
            and rel_fp32 <= 0.08
            and cos_fp32 >= 0.99
            and orth_bf <= orth_fp + 0.15
        )
        check(
            f"ns_bf16 {shape}",
            ok,
            f"ce_gap={ce_gap:.3e} rel_fp32={rel_fp32:.3e} cos={cos_fp32:.5f} orth_bf={orth_bf:.3f} orth_fp={orth_fp:.3f} breaks={breaks}",
        )

    # Verify zero 2D square addmm aliasing when two bf16 NS calls share a graph with a distinct square mm.
    x = torch.randn(64, 64, device=DEVICE, dtype=torch.float32)
    a = torch.randn(64, 64, device=DEVICE, dtype=torch.bfloat16)
    b = torch.randn(64, 64, device=DEVICE, dtype=torch.bfloat16)

    def alias_fn(x_, a_, b_):
        u = newton_schulz(x_, dtype=torch.bfloat16)
        p = newton_schulz(x_ - 0.05 * u, dtype=torch.bfloat16)
        return p, a_ @ b_

    counters.clear()
    got_p, got_ab = core.compile_step(alias_fn)(x, a, b)
    ref_p, ref_ab = alias_fn(x, a, b)
    breaks = len(counters["graph_break"])
    p_gap = (got_p - ref_p).abs().max().item()
    ab_gap = (got_ab.float() - ref_ab.float()).abs().max().item()
    check(
        "ns_bf16 2D square aliasing check",
        breaks == 0 and p_gap <= 2e-2 and ab_gap <= 1e-1,
        f"p_gap={p_gap:.3e} ab_gap={ab_gap:.3e} breaks={breaks}",
    )

    # Multi-step bf16 optimizer checks (single-leaf 2D addmm and 3-leaf same-shape batched 3D baddbmm).
    def make_orth_init(shape, gen):
        m = torch.randn(shape, generator=gen, device=DEVICE, dtype=torch.float32)
        if shape[0] >= shape[1]:
            return torch.linalg.qr(m).Q
        return torch.linalg.qr(m.mT).Q.mT

    def stiefel_resid(p):
        pf = p.float()
        gram = pf.mT @ pf if pf.shape[0] >= pf.shape[1] else pf @ pf.mT
        return (gram - torch.eye(gram.shape[0], device=DEVICE, dtype=torch.float32)).abs().max().item()

    for label, shapes, count_leaves, steps in (
        ("single_sq", [(64, 64)], 1, 5),
        ("batch_sq", [(64, 64)], 3, 5),
        ("single_tall", [(96, 48)], 1, 5),
        ("batch_tall", [(96, 48)], 3, 5),
        ("single_wide", [(48, 96)], 1, 5),
        ("batch_wide", [(48, 96)], 3, 5),
    ):
        gen = torch.Generator(device=DEVICE).manual_seed(42)
        inits = [make_orth_init(shapes[0], gen) for _ in range(count_leaves)]
        p_bf = [torch.nn.Parameter(t.to(torch.bfloat16).clone()) for t in inits]
        p_fp = [torch.nn.Parameter(t.clone()) for t in inits]
        o_bf = heavyball.SpEL(p_bf, lr=0.02, weight_decay=0.01)
        o_fp = heavyball.SpEL(p_fp, lr=0.02, weight_decay=0.01)
        counters.clear()
        for _ in range(steps):
            for pb, pf in zip(p_bf, p_fp):
                g = torch.randn(pb.shape, generator=gen, device=DEVICE, dtype=torch.float32)
                pb.grad = g.to(torch.bfloat16)
                pf.grad = g.clone()
            o_bf.step()
            o_fp.step()
        breaks = len(counters["graph_break"])
        res_bf = max(stiefel_resid(p) for p in p_bf)
        res_fp = max(stiefel_resid(p) for p in p_fp)
        moved = all(not torch.equal(p, t.to(torch.bfloat16)) for p, t in zip(p_bf, inits))
        rel_gap = max(((pb.float() - pf).norm() / pf.norm().clamp_min(1e-12)).item() for pb, pf in zip(p_bf, p_fp))
        finite = all(torch.isfinite(p).all().item() for p in p_bf)
        ok = finite and moved and breaks == 0 and res_bf <= res_fp + 0.15 and rel_gap <= 0.10
        check(
            f"bf16 SpEL {label}",
            ok,
            f"stiefel_bf={res_bf:.3f} stiefel_fp={res_fp:.3f} rel_gap={rel_gap:.3e} breaks={breaks}",
        )

    for pp_iters in (2, 3):
        for label, shape, count_leaves in (
            (f"single_tall_pp{pp_iters}", (96, 48), 1),
            (f"batch_tall_pp{pp_iters}", (96, 48), 3),
            (f"batch_sq_pp{pp_iters}", (64, 64), 3),
        ):
            gen = torch.Generator(device=DEVICE).manual_seed(77 + pp_iters)
            inits = [
                torch.randn(shape, generator=gen, device=DEVICE, dtype=torch.float32) * 0.2 for _ in range(count_leaves)
            ]
            p_bf = [torch.nn.Parameter(t.to(torch.bfloat16).clone()) for t in inits]
            p_fp = [torch.nn.Parameter(t.clone()) for t in inits]
            o_bf = heavyball.Aurora(p_bf, lr=0.05, pp_iterations=pp_iters)
            o_fp = heavyball.Aurora(p_fp, lr=0.05, pp_iterations=pp_iters)
            row_scale = torch.linspace(0.05, 5.0, shape[0], device=DEVICE).view(-1, 1)
            counters.clear()
            for _ in range(5):
                for pb, pf in zip(p_bf, p_fp):
                    g = torch.randn(pb.shape, generator=gen, device=DEVICE, dtype=torch.float32) * row_scale
                    pb.grad = g.to(torch.bfloat16)
                    pf.grad = g.clone()
                o_bf.step()
                o_fp.step()
            breaks = len(counters["graph_break"])
            finite = all(torch.isfinite(p).all().item() for p in p_bf)
            moved = all(not torch.equal(p, t.to(torch.bfloat16)) for p, t in zip(p_bf, inits))
            rel_gap = max(((pb.float() - pf).norm() / pf.norm().clamp_min(1e-12)).item() for pb, pf in zip(p_bf, p_fp))
            delta_cos = min(
                torch.nn.functional.cosine_similarity((pb.float() - t).flatten(), (pf - t).flatten(), dim=0).item()
                for pb, pf, t in zip(p_bf, p_fp, inits)
            )
            ok = finite and moved and breaks == 0 and rel_gap <= 0.10 and delta_cos >= 0.99
            check(
                f"bf16 Aurora {label}",
                ok,
                f"rel_gap={rel_gap:.3e} delta_cos={delta_cos:.5f} breaks={breaks}",
            )

    for label, shape, count_leaves in (
        ("single_sq", (64, 64), 1),
        ("batch_sq", (64, 64), 3),
        ("batch_tall", (96, 48), 3),
        ("batch_wide", (48, 96), 3),
    ):
        gen = torch.Generator(device=DEVICE).manual_seed(88)
        inits = [
            torch.randn(shape, generator=gen, device=DEVICE, dtype=torch.float32) * 0.2 for _ in range(count_leaves)
        ]
        p_bf = [torch.nn.Parameter(t.to(torch.bfloat16).clone()) for t in inits]
        p_fp = [torch.nn.Parameter(t.clone()) for t in inits]
        o_bf = heavyball.PolarGrad(p_bf, lr=0.05)
        o_fp = heavyball.PolarGrad(p_fp, lr=0.05)
        counters.clear()
        align_min = float("inf")
        for _ in range(5):
            prev_bf = [p.float().clone() for p in p_bf]
            for pb, pf in zip(p_bf, p_fp):
                g = torch.randn(pb.shape, generator=gen, device=DEVICE, dtype=torch.float32)
                pb.grad = g.to(torch.bfloat16)
                pf.grad = g.clone()
            o_bf.step()
            o_fp.step()
            for pb, prev in zip(p_bf, prev_bf):
                m_bf = o_bf.state[pb]["exp_avg"].float()
                step_dir = prev - pb.float()
                align_min = min(align_min, (step_dir * m_bf).sum().item())
        breaks = len(counters["graph_break"])
        finite = all(torch.isfinite(p).all().item() for p in p_bf)
        moved = all(not torch.equal(p, t.to(torch.bfloat16)) for p, t in zip(p_bf, inits))
        rel_gap = max(((pb.float() - pf).norm() / pf.norm().clamp_min(1e-12)).item() for pb, pf in zip(p_bf, p_fp))
        delta_cos = min(
            torch.nn.functional.cosine_similarity((pb.float() - t).flatten(), (pf - t).flatten(), dim=0).item()
            for pb, pf, t in zip(p_bf, p_fp, inits)
        )
        ok = finite and moved and breaks == 0 and align_min > 0 and rel_gap <= 0.12 and delta_cos >= 0.99
        check(
            f"bf16 PolarGrad {label}",
            ok,
            f"rel_gap={rel_gap:.3e} delta_cos={delta_cos:.5f} align_min={align_min:.3e} breaks={breaks}",
        )

    for name, cls, kwargs in (
        ("Muon", heavyball.Muon, {"lr": 0.05}),
        ("MuonAdamW", heavyball.MuonAdamW, {"lr": 0.05}),
        ("MuonLaProp", heavyball.MuonLaProp, {"lr": 0.05}),
        ("Scion", heavyball.Scion, {"lr": 0.05}),
        ("AdaMuon", heavyball.AdaMuon, {"lr": 0.05}),
        ("NorMuon", heavyball.NorMuon, {"lr": 0.05}),
    ):
        for label, count_leaves in (("single", 1), ("batch3", 3)):
            gen = torch.Generator(device=DEVICE).manual_seed(101)
            inits = [
                torch.randn(64, 48, generator=gen, device=DEVICE, dtype=torch.float32) * 0.2
                for _ in range(count_leaves)
            ]
            p_bf = [torch.nn.Parameter(t.to(torch.bfloat16).clone()) for t in inits]
            p_fp = [torch.nn.Parameter(t.clone()) for t in inits]
            o_bf = cls(p_bf, **kwargs)
            o_fp = cls(p_fp, **kwargs)
            counters.clear()
            for _ in range(3):
                for pb, pf in zip(p_bf, p_fp):
                    g = torch.randn(pb.shape, generator=gen, device=DEVICE, dtype=torch.float32)
                    pb.grad = g.to(torch.bfloat16)
                    pf.grad = g.clone()
                o_bf.step()
                o_fp.step()
            breaks = len(counters["graph_break"])
            finite = all(torch.isfinite(p).all().item() for p in p_bf)
            moved = all(not torch.equal(p, t.to(torch.bfloat16)) for p, t in zip(p_bf, inits))
            rel_gap = max(((pb.float() - pf).norm() / pf.norm().clamp_min(1e-12)).item() for pb, pf in zip(p_bf, p_fp))
            ok = finite and moved and breaks == 0 and rel_gap <= 0.15
            check(f"bf16 {name} {label}", ok, f"rel_gap={rel_gap:.3e} breaks={breaks}")


def test_debias_cell():
    worst_64, worst_32 = 0.0, 0.0
    ok = True
    for dtype, tol in (
        (torch.float64, 2 * torch.finfo(torch.float64).eps),
        (torch.float32, 4 * torch.finfo(torch.float32).eps),
    ):
        for beta in (0.0, 0.5, 0.9, 0.999, 0.999999):
            omb = 1.0 - beta
            cells = {
                "omb1": torch.tensor(omb, dtype=torch.float64, device=DEVICE),
                "log_omb1": torch.tensor(core.log_decay(omb), dtype=torch.float64, device=DEVICE),
                "_memo": {},
            }
            for step_val in (1, 2, 10, 1000):
                step = torch.tensor(step_val, dtype=torch.int64, device=DEVICE)
                got = core.debias_cell(step, "omb1", cells, dtype)
                ref = core.debias(step, torch.tensor(omb, dtype=dtype, device=DEVICE))
                gap = (got - ref).abs().item()
                if dtype is torch.float64:
                    worst_64 = max(worst_64, gap)
                else:
                    worst_32 = max(worst_32, gap)
                ok = ok and got.dtype == dtype and gap <= tol
    check("debias_cell matches debias across beta/step", ok, f"fp64_gap={worst_64:.3e} fp32_gap={worst_32:.3e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("all", "clocks", "bf16"), default="all")
    args = parser.parse_args()
    started = time.monotonic()
    assert torch.cuda.is_available() and torch.ones((), device=DEVICE).is_cuda
    if args.part in ("all", "clocks"):
        test_fast_promote_codec()
        test_debias_cell()
        test_batched_divergent_clocks()
        test_batched_caution()
    if args.part in ("all", "bf16"):
        test_newton_schulz_bf16()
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
