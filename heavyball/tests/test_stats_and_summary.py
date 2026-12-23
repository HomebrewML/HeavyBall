"""Verification gates for HeavyBall 4's typed `stats.py` producers (`TrueGrad`, global owner-solved
`SNAT`, custom `StatProducer`), `ExecutionSummary` via `meta` tensors, loud unused-stat rejection,
context-managed handles, gradient release, and `LATHER` (single-GPU and `--mesh 4` / `--mesh 2x2`)."""

import gc
import os
import sys
import time
import traceback
import weakref

import torch
import torch.distributed as dist
from torch import nn
from torch._dynamo.utils import counters
from torch.func import functional_call, grad, vmap

import heavyball
from heavyball import SNAT, ExecutionSummary, Optimizer, StatKey, TrueGrad, attach, transform
from heavyball.tests.contract import ORACLE_SPECS, make_ref

RESULTS: list[bool] = []
DEVICE = "cuda"


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    suffix = f" ({detail})" if detail else ""
    print(f"{'PASS' if ok else 'FAIL'} {name}{suffix}", flush=True)


def close(a: torch.Tensor, b: torch.Tensor, tol: float = 1e-10) -> bool:
    assert a.is_cuda and b.is_cuda
    return torch.allclose(a.double(), b.double(), rtol=tol, atol=tol)


def ref_snat(samples: torch.Tensor, damping: float) -> torch.Tensor:
    flat = samples.flatten(1)
    gram = flat @ flat.T
    s = flat.shape[0]
    reg = gram + (damping * gram.trace() / s) * torch.eye(s, dtype=flat.dtype, device=flat.device)
    alpha = torch.linalg.solve(reg, torch.ones(s, dtype=flat.dtype, device=flat.device))
    return (samples * alpha.view(s, *(1,) * (samples.ndim - 1))).sum(0)


def test_summary_exact_bytes() -> None:
    bad: list[str] = []
    alloc_delta_max = 0
    for name, spec in ORACLE_SPECS.items():
        for storage in ("float32", "bfloat16", "bfloat16+8"):
            dtype = torch.bfloat16 if storage != "float32" else torch.float32
            params = [
                nn.Parameter(torch.randn(8, 6, device=DEVICE, dtype=dtype) * 0.2),
                nn.Parameter(torch.randn(6, device=DEVICE, dtype=dtype) * 0.2),
            ]
            kwargs = dict(spec.kwargs("core"))
            kwargs["storage_dtype"] = storage
            if name in ("PSGDKron", "PSGDPRO", "QSGD", "LATHER"):
                kwargs.update(max_prob=1.0, min_prob=1.0, flat_start=1e9)
            opt = spec.optimizer(params, **kwargs)
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            summary = opt.summary()
            torch.cuda.synchronize()
            after = torch.cuda.memory_allocated()
            alloc_delta_max = max(alloc_delta_max, after - before)
            opt.init_state()
            actual = sum(t.numel() * t.element_size() for p in params for t in opt.state[p].values())
            if not isinstance(summary, ExecutionSummary) or summary.persistent_state_bytes != actual or after != before:
                bad.append(
                    f"{name}/{storage}: pred={summary.persistent_state_bytes} actual={actual} delta={after - before}"
                )
    check(
        f"summary() exact bytes across {len(ORACLE_SPECS) * 3} optimizer/storage configs (0 GPU alloc)",
        not bad,
        f"max_alloc_delta={alloc_delta_max} bad={bad[:4]}",
    )


def test_unused_stat_rejection() -> None:
    rejected: list[str] = []
    for cls in (
        heavyball.ADOPT,
        heavyball.NAdam,
        heavyball.AdEMAMix,
        heavyball.UnscaledAdamW,
        heavyball.SGD,
        heavyball.Lion,
    ):
        p = nn.Parameter(torch.randn(4, device=DEVICE))
        try:
            cls([p], lr=1e-2, second_moment="truegrad")
        except ValueError:
            rejected.append(cls.__name__)
    check(
        "rejects second_moment='truegrad' on non-consuming elementwise optimizers",
        len(rejected) == 6,
        f"rejected={rejected}",
    )
    matrix_rejected = []
    for cls in (heavyball.SOAP, heavyball.MuonAdamW):
        p = nn.Parameter(torch.randn(6, 4, device=DEVICE))
        p.grad = torch.randn_like(p)
        p.sum_grad_squared = torch.ones_like(p)
        opt = cls([p], lr=1e-2, second_moment="truegrad")
        try:
            opt.step()
        except ValueError:
            matrix_rejected.append(cls.__name__)
    check(
        "rejects second_moment='truegrad' on matrix leaf chains that do not consume it",
        len(matrix_rejected) == 2,
        f"rejected={matrix_rejected}",
    )


def _example_per_sample_grads(module: nn.Module, x: torch.Tensor, w: torch.Tensor) -> dict[str, torch.Tensor]:
    def single_loss(params, xi, wi):
        return (functional_call(module, params, (xi.unsqueeze(0),)).squeeze(0) * wi).sum()

    return vmap(grad(single_loss), in_dims=(None, 0, 0))(dict(module.named_parameters()), x, w)


def test_example_truegrad_and_snat() -> None:
    torch.manual_seed(17)
    cases = [
        ("Linear_3d", nn.Linear(6, 5), torch.randn(4, 3, 6, device=DEVICE, dtype=torch.float64)),
        (
            "Embedding_repeated",
            nn.Embedding(7, 4),
            torch.tensor([[1, 1, 2, 1], [0, 3, 3, 3], [2, 2, 4, 5], [6, 0, 0, 6]], device=DEVICE),
        ),
        ("LayerNorm_3d", nn.LayerNorm(6), torch.randn(4, 3, 6, device=DEVICE, dtype=torch.float64)),
        ("RMSNorm_3d", nn.RMSNorm(6), torch.randn(4, 3, 6, device=DEVICE, dtype=torch.float64)),
        ("Conv1d", nn.Conv1d(3, 4, 3, padding=1), torch.randn(4, 3, 5, device=DEVICE, dtype=torch.float64)),
        ("Conv2d", nn.Conv2d(2, 3, 3, padding=1), torch.randn(4, 2, 4, 4, device=DEVICE, dtype=torch.float64)),
    ]
    for label, mod, x in cases:
        mod = mod.to(DEVICE, dtype=torch.float64)
        with torch.no_grad():
            out_probe = mod(x)
        w = torch.randn_like(out_probe)
        handle = attach(
            mod, [TrueGrad(granularity="example"), SNAT(0.125, granularity="example")], loss_reduction="mean"
        )
        ((mod(x) * w).sum() / x.shape[0]).backward()
        handle.remove()
        psg = _example_per_sample_grads(mod, x, w)
        ok_tg = True
        ok_sn = True
        for name, p in mod.named_parameters():
            gs = psg[name] / x.shape[0]
            ok_tg &= close(p.sum_grad_squared, gs.square().sum(0), 1e-9)
            ok_sn &= close(p.snat, ref_snat(gs, 0.125), 1e-9)
        check(f"example TrueGrad+SNAT {label}", ok_tg and ok_sn, f"tg={ok_tg} snat={ok_sn}")

    # Verify max_samples guard fails loudly before Gram allocation.
    lin = nn.Linear(4, 4, device=DEVICE, dtype=torch.float64)
    x = torch.randn(5, 4, device=DEVICE, dtype=torch.float64)
    h = attach(lin, [SNAT(0.1, granularity="example", max_samples=4)], loss_reduction="mean")
    raised = False
    try:
        lin(x).square().mean().backward()
    except ValueError:
        raised = True
    h.remove()
    check("SNAT max_samples guard raises ValueError before OOM", raised)


def test_custom_research_producer() -> None:
    GRAD_VAR = StatKey("grad_var", "wide", "shard", "none")

    class GradVarProducer:
        key = GRAD_VAR
        module_types = (nn.Linear,)

        def capture(self, module, args, output):
            return args[0]

        def consume(self, module, leaves, saved, grad_output, ctx):
            X = saved.reshape(saved.shape[0], -1, leaves["weight"].shape[1]).double()
            D = grad_output.reshape(grad_output.shape[0], -1, leaves["weight"].shape[0]).double()
            gb = torch.bmm(D.transpose(1, 2), X)
            yield leaves["weight"], gb.var(dim=0, unbiased=False)

        def finalize(self, leaf_records, ctx):
            return {leaf: recs[0] for leaf, recs in leaf_records.items()}

    @transform(reads=(GRAD_VAR,))
    def var_scale(u, leaf, state, cells):
        return u * (1.0 + leaf.stats[GRAD_VAR].to(u.dtype)).rsqrt()

    class VarSGD(Optimizer):
        chains = {"all": (var_scale,)}

        def __init__(self, params, lr=0.05):
            super().__init__(params, {"lr": lr, "weight_decay": 0.0})

    torch.manual_seed(5)
    lin = nn.Linear(6, 4, bias=False, device=DEVICE, dtype=torch.float64)
    x = torch.randn(5, 2, 6, device=DEVICE, dtype=torch.float64)
    w = torch.randn(5, 2, 4, device=DEVICE, dtype=torch.float64)
    h = attach(lin, [GradVarProducer()])
    opt = VarSGD(lin.parameters(), lr=0.1)
    before = lin.weight.detach().clone()
    counters.clear()
    (lin(x) * w).sum().backward()
    h.remove()
    expected_var = _example_per_sample_grads(lin, x, w)["weight"].var(dim=0, unbiased=False)
    expected_p = before - 0.1 * lin.weight.grad * (1.0 + expected_var).rsqrt()
    opt.step()
    breaks = len(counters["graph_break"])
    check(
        "custom StatProducer + @transform(reads=...) end-to-end",
        close(lin.weight, expected_p, 1e-11) and breaks == 0,
        f"breaks={breaks}",
    )


def test_fixed_lather() -> None:
    torch.manual_seed(13)
    p = nn.Parameter(torch.randn(6, 4, device=DEVICE, dtype=torch.float64) * 0.5)
    spec = ORACLE_SPECS["LATHER"]
    hyper = {**spec.kwargs("core"), "eps": 1e-6, "max_prob": 1.0, "min_prob": 1.0, "flat_start": 1e9}
    opt = spec.optimizer([p], **hyper)
    ref = make_ref(spec, opt, p)
    worst = 0.0
    prev_rms = None
    rms_changed = False
    for step_idx in range(6):
        g = torch.randn(6, 4, device=DEVICE, dtype=torch.float64) * (1.0 + 0.2 * step_idx)
        p.grad = g.clone()
        opt.step()
        ref.step(g, count=step_idx + 1, **hyper)
        worst = max(worst, (p - ref.param).abs().max().item())
        cur_rms = opt.state[p]["rms"].clone()
        if prev_rms is not None:
            rms_changed = rms_changed or not torch.equal(cur_rms, prev_rms)
        prev_rms = cur_rms
        worst = max(worst, (opt.state[p]["exp_avg"] - ref.m).abs().max().item())
        worst = max(worst, (opt.state[p]["rms"] - ref.v.sqrt()).abs().max().item())
        worst = max(worst, (opt.state[p]["b0"] - ref.basis[0]).abs().max().item())
    check(
        "LATHER matches independent fp64 oracle (clock-1, momentum back-proj, refine, rms transport)",
        worst <= 1e-13 and rms_changed,
        f"max_gap={worst:.3e}",
    )


def test_ergonomics_and_grad_release() -> None:
    model = nn.Sequential(nn.Linear(8, 6, device=DEVICE), nn.Tanh(), nn.Linear(6, 4, device=DEVICE))
    opt = heavyball.MuonAdamW(model.parameters(), lr=1e-2)
    summary = opt.summary()
    text = str(summary)
    param_ids = [str(id(p)) for p in model.parameters()]
    summary_ok = (
        "ExecutionSummary" in text
        and "persistent_state:" in text
        and "estimated_workspace:" in text
        and "leaves:" in text
        and all(pid not in text for pid in param_ids)
    )
    check("ExecutionSummary.__str__ is readable and hides raw param ids", summary_ok, text.replace("\n", " | "))

    # Context manager removes hooks on exit.
    x = torch.randn(4, 8, device=DEVICE)
    with heavyball.observe(model, truegrad=True) as handle:
        active_hooks = len(handle.handles)
        model(x).square().mean().backward()
    removed_hooks = len(handle.handles)
    check("observe() context manager removes hooks on exit", active_hooks > 0 and removed_hooks == 0)

    # Optimizer does not retain gradient references after step() when model.zero_grad(set_to_none=True) is used.
    m2 = nn.Sequential(nn.Linear(8, 6, device=DEVICE), nn.Linear(6, 4, device=DEVICE))
    opt2 = heavyball.AdamW(m2.parameters(), lr=1e-2)
    refs = []
    for step_idx in range(3):
        refs.clear()
        m2(torch.randn(4, 8, device=DEVICE)).square().mean().backward()
        refs.extend(weakref.ref(p.grad) for p in m2.parameters() if p.grad is not None)
        opt2.step()
        m2.zero_grad(set_to_none=True)
        gc.collect()
        alive = sum(r() is not None for r in refs)
        if alive != 0:
            check("step() releases gradient references immediately", False, f"step={step_idx} alive={alive}")
            return
    check("step() releases gradient references immediately", True)


def run_mesh(mesh_shape: tuple[int, ...]) -> None:
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    r, w = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    assert w == 4, f"expected world 4, got {w}"
    sizes = [2, 5, 1, 4]
    torch.manual_seed(2026)
    names = ("replicate", "shard") if len(mesh_shape) == 2 else ("shard",)
    model = nn.Sequential(
        nn.Linear(6, 8, device=DEVICE, dtype=torch.float64),
        nn.Tanh(),
        nn.Linear(8, 4, device=DEVICE, dtype=torch.float64),
    )
    ref_model = nn.Sequential(
        nn.Linear(6, 8, device=DEVICE, dtype=torch.float64),
        nn.Tanh(),
        nn.Linear(8, 4, device=DEVICE, dtype=torch.float64),
    )
    with torch.no_grad():
        for pm, pr in zip(model.parameters(), ref_model.parameters()):
            pr.copy_(pm)
    x_all = torch.randn(sum(sizes), 3, 6, device=DEVICE, dtype=torch.float64)
    w_all = torch.randn(sum(sizes), 3, 4, device=DEVICE, dtype=torch.float64)
    # Run the single-process reference before init_process_group so zero collectives fire on ref_model.
    ref_h = attach(
        ref_model, [TrueGrad(granularity="example"), SNAT(0.125, granularity="example")], loss_reduction="mean"
    )
    ((ref_model(x_all) * w_all).sum() / sum(sizes)).backward()
    ref_tg = [p.sum_grad_squared.detach().clone() for p in ref_model.parameters()]
    ref_sn = [p.snat.detach().clone() for p in ref_model.parameters()]
    ref_opt = heavyball.AdamW(ref_model.parameters(), lr=0.05, gradient="snat", second_moment="truegrad")
    ref_opt.step()
    ref_after = [p.detach().clone() for p in ref_model.parameters()]
    ref_h.remove()

    dist.init_process_group("nccl")
    fully_shard(model, mesh=init_device_mesh("cuda", mesh_shape, mesh_dim_names=names))
    starts = [0]
    for s in sizes[:-1]:
        starts.append(starts[-1] + s)
    x_r = x_all[starts[r] : starts[r] + sizes[r]]
    w_r = w_all[starts[r] : starts[r] + sizes[r]]

    h = attach(
        model,
        [TrueGrad(granularity="example"), SNAT(0.125, granularity="example", distributed="global")],
        loss_reduction="mean",
    )
    ((model(x_r) * w_r).sum() / sizes[r]).backward()

    tg_ok = True
    sn_ok = True
    local_counts = []
    for (_name, p_sh), exp_tg, exp_sn in zip(model.named_parameters(), ref_tg, ref_sn):
        rows = slice(*heavyball.sharding.layout(p_sh).rows)
        tg_ok &= p_sh.sum_grad_squared.placements == p_sh.placements and close(
            p_sh.sum_grad_squared.to_local(), exp_tg[rows], 1e-9
        )
        sn_ok &= p_sh.snat.placements == p_sh.placements and close(p_sh.snat.to_local(), exp_sn[rows], 1e-9)
        local_counts.append(h.solve_counts.get(p_sh, 0))
    counts_t = torch.tensor(local_counts, dtype=torch.int64, device=DEVICE)
    dist.all_reduce(counts_t, op=dist.ReduceOp.SUM)
    once_ok = all(int(c.item()) == 1 for c in counts_t)
    opt = heavyball.AdamW(model.parameters(), lr=0.05, gradient="snat", second_moment="truegrad")
    counters.clear()
    opt.step()
    breaks = len(counters["graph_break"])
    step_ok = breaks == 0
    for p_sh, exp_p in zip(model.parameters(), ref_after):
        rows = slice(*heavyball.sharding.layout(p_sh).rows)
        step_ok &= close(p_sh.to_local(), exp_p[rows], 1e-9)
    h.remove()

    # Global max_samples guard must raise cleanly on ALL ranks without deadlocking.
    h_cap = attach(
        model,
        [SNAT(0.125, granularity="example", distributed="global", max_samples=sum(sizes) - 1)],
        loss_reduction="mean",
    )
    cap_raised = False
    try:
        ((model(x_r) * w_r).sum() / sizes[r]).backward()
    except ValueError:
        cap_raised = True
    h_cap.remove()

    flags = torch.tensor(
        [int(tg_ok), int(sn_ok), int(once_ok), int(cap_raised), int(step_ok)], dtype=torch.int64, device=DEVICE
    )
    dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    if r == 0:
        check(f"mesh {mesh_shape} unequal-microbatch TrueGrad (2,5,1,4) == global batch 12", bool(flags[0].item()))
        check(f"mesh {mesh_shape} unequal-microbatch global SNAT (2,5,1,4) == global batch 12", bool(flags[1].item()))
        check(
            f"mesh {mesh_shape} global SNAT solves each layer exactly once across 4 ranks",
            bool(flags[2].item()),
            f"counts={counts_t.tolist()}",
        )
        check(f"mesh {mesh_shape} global SNAT max_samples raises on all ranks cleanly", bool(flags[3].item()))
        check(
            f"mesh {mesh_shape} AdamW(snat, truegrad) step == global batch 12 (0 graph breaks)",
            bool(flags[4].item()),
            f"breaks={breaks}",
        )
        print(
            f"SUMMARY passed={sum(RESULTS)} failed={len(RESULTS) - sum(RESULTS)} total={len(RESULTS)} skipped=0 "
            f"device={torch.cuda.get_device_name()} torch={torch.__version__} mode={heavyball.MODE}",
            flush=True,
        )
    ok = bool(flags.min().item())
    dist.destroy_process_group()
    sys.exit(0 if ok else 1)


def main() -> None:
    if "--mesh" in sys.argv:
        run_mesh(tuple(int(n) for n in sys.argv[sys.argv.index("--mesh") + 1].split("x")))
        return
    started = time.monotonic()
    assert torch.cuda.is_available() and torch.ones((), device=DEVICE).is_cuda
    for fn in (
        test_summary_exact_bytes,
        test_unused_stat_rejection,
        test_example_truegrad_and_snat,
        test_custom_research_producer,
        test_fixed_lather,
        test_ergonomics_and_grad_release,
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
