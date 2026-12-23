"""Verification gates for HeavyBall 4's decoupled plugin engine, fast factored `TrueGrad` and dual/
cross-Gram `SNAT`, custom `StatProducer` / `@transform` extensibility, `ExecutionSummary`,
`palm`/warmup schedules, `SAM` observation pausing, `Scion` rollback, `cross_layer_sharding="shard"`,
and world-4 FSDP2/HSDP execution."""

import gc
import inspect
import math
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
from heavyball import (
    SNAT,
    SNAT_KEY,
    TRUEGRAD,
    ExecutionSummary,
    Optimizer,
    StatKey,
    TrueGrad,
    attach,
    decay_cells,
    grafted,
    set_param_stat,
    transform,
)
from heavyball.elementwise import adam, exp_avg, laprop, lion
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


def _site_grads_linear(mod: nn.Linear, x: torch.Tensor, w: torch.Tensor) -> dict[str, torch.Tensor]:
    xf = x.reshape(-1, x.shape[-1])
    wf = w.reshape(-1, w.shape[-1])
    out = {"weight": wf[:, :, None] * xf[:, None, :]}
    if mod.bias is not None:
        out["bias"] = wf
    return out


def _site_grads_module(mod: nn.Module, x: torch.Tensor, w: torch.Tensor, *, site_fn=None) -> dict[str, torch.Tensor]:
    """Independent per-site gradient oracle using `torch.func.vmap(grad)`."""
    if site_fn is not None:
        return site_fn(mod, x, w)
    out_probe = mod(x)
    # Build per-site masks over (batch, *spatial) or (batch, seq).
    if isinstance(mod, nn.Linear):
        return _site_grads_linear(mod, x, w)
    if isinstance(mod, nn.Embedding):
        idx = x.reshape(-1)
        wf = w.reshape(-1, w.shape[-1])
        S = idx.shape[0]
        g = torch.zeros((S, *mod.weight.shape), dtype=wf.dtype, device=wf.device)
        if mod.padding_idx is not None:
            keep = (idx != mod.padding_idx)[:, None]
            wf = torch.where(keep, wf, torch.zeros_like(wf))
        g[torch.arange(S, device=wf.device), idx] = wf
        return {"weight": g}
    if isinstance(mod, (nn.LayerNorm, nn.RMSNorm)):
        fn = (
            (lambda t: nn.functional.layer_norm(t, mod.normalized_shape, eps=mod.eps))
            if isinstance(mod, nn.LayerNorm)
            else (lambda t: nn.functional.rms_norm(t, mod.normalized_shape, eps=mod.eps))
        )
        normed = fn(x).reshape(-1, *mod.normalized_shape)
        wf = w.reshape(-1, *mod.normalized_shape)
        res = {}
        if mod.weight is not None:
            res["weight"] = wf * normed
        if getattr(mod, "bias", None) is not None:
            res["bias"] = wf
        return res
    if isinstance(mod, (nn.GroupNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
        if isinstance(mod, nn.GroupNorm):
            normed = nn.functional.group_norm(x, mod.num_groups, None, None, eps=mod.eps)
        else:
            use_b = mod.training or not mod.track_running_stats
            rm = None if use_b else mod.running_mean
            rv = None if use_b else mod.running_var
            normed = nn.functional.batch_norm(x, rm, rv, None, None, training=use_b, momentum=0.0, eps=mod.eps)
        perm = (0, *range(2, normed.ndim), 1)
        nf = normed.permute(perm).reshape(-1, normed.shape[1])
        wf = w.permute(perm).reshape(-1, w.shape[1])
        res = {}
        if mod.weight is not None:
            res["weight"] = wf * nf
        if getattr(mod, "bias", None) is not None:
            res["bias"] = wf
        return res
    # Conv1d/2d/3d per output site via vmap(grad) of the full conv with one-hot spatial mask.
    B = x.shape[0]
    spatial = out_probe.shape[2:]
    S = B * math.prod(spatial)
    masks = torch.eye(S, dtype=w.dtype, device=w.device).view(S, B, 1, *spatial)

    def one_site(params, mask):
        y = functional_call(mod, params, (x,))
        return (y * w * mask).sum()

    return vmap(grad(one_site), in_dims=(None, 0))(dict(mod.named_parameters()), masks)


def test_structural_no_hardcodes() -> None:
    source = inspect.getsource(heavyball.optimizer).lower()
    forbidden = (
        "truegrad",
        "snat",
        "sum_grad_squared",
        "qleft",
        "qright",
        "leftvec",
        "rightvec",
        "leftval",
        "rightval",
        "exp_avg_fast",
        "exp_avg_slow",
        "omb1",
        "omb2",
        "ombs",
        "_wide_keys",
        "palm",
        "beta2_scale",
        "leaf.stat",
    )
    hits = [tok for tok in forbidden if tok in source]
    check("optimizer.py contains zero hardcoded plugin/transform names", not hits, f"hits={hits}")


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
    for cls in (heavyball.SGD, heavyball.Lion, heavyball.SignSGD):
        p = nn.Parameter(torch.randn(4, device=DEVICE))
        try:
            cls([p], lr=1e-2, second_moment=TRUEGRAD)
        except ValueError:
            rejected.append(cls.__name__)
    check(
        "rejects second_moment=TRUEGRAD on non-consuming elementwise optimizers",
        len(rejected) == 3,
        f"rejected={rejected}",
    )
    matrix_rejected = []
    for cls in (heavyball.SOAP, heavyball.MuonAdamW):
        p = nn.Parameter(torch.randn(6, 4, device=DEVICE))
        p.grad = torch.randn_like(p)
        set_param_stat(p, TRUEGRAD, torch.ones_like(p))
        opt = cls([p], lr=1e-2, second_moment=TRUEGRAD)
        try:
            opt.step()
        except ValueError:
            matrix_rejected.append(cls.__name__)
    check(
        "rejects second_moment=TRUEGRAD on matrix leaf chains that do not consume it",
        len(matrix_rejected) == 2,
        f"rejected={matrix_rejected}",
    )
    str_rejected = []
    p = nn.Parameter(torch.randn(4, device=DEVICE))
    for label, fn in (
        ("second_moment='truegrad'", lambda: heavyball.AdamW([p], lr=1e-2, second_moment="truegrad")),
        ("gradient='snat'", lambda: heavyball.SGD([p], lr=1e-2, gradient="snat")),
    ):
        try:
            fn()
        except ValueError:
            str_rejected.append(label)
    check("rejects legacy string aliases loudly", len(str_rejected) == 2, f"rejected={str_rejected}")


def test_truegrad_and_snat_all_modules() -> None:
    torch.manual_seed(17)
    cases = [
        ("Linear_3d_dual_bias", nn.Linear(6, 5), torch.randn(4, 3, 6, device=DEVICE, dtype=torch.float64)),
        (
            "Embedding_pad_idx",
            nn.Embedding(7, 4, padding_idx=0),
            torch.tensor([[0, 1, 2, 1], [0, 3, 0, 3], [2, 2, 4, 5], [6, 0, 0, 6]], device=DEVICE),
        ),
        ("LayerNorm_3d_dual", nn.LayerNorm(6), torch.randn(4, 3, 6, device=DEVICE, dtype=torch.float64)),
        ("RMSNorm_3d_dual", nn.RMSNorm(6), torch.randn(4, 3, 6, device=DEVICE, dtype=torch.float64)),
        ("GroupNorm_4d_dual", nn.GroupNorm(2, 6), torch.randn(3, 6, 3, 2, device=DEVICE, dtype=torch.float64)),
        ("BatchNorm2d_train", nn.BatchNorm2d(4), torch.randn(3, 4, 3, 2, device=DEVICE, dtype=torch.float64)),
        ("BatchNorm2d_eval", nn.BatchNorm2d(4).eval(), torch.randn(3, 4, 3, 2, device=DEVICE, dtype=torch.float64)),
        (
            "Conv1d_stride2",
            nn.Conv1d(3, 4, 3, stride=2, padding=1),
            torch.randn(2, 3, 5, device=DEVICE, dtype=torch.float64),
        ),
        (
            "Conv2d_groups2_same",
            nn.Conv2d(4, 6, 3, groups=2, padding="same"),
            torch.randn(2, 4, 3, 3, device=DEVICE, dtype=torch.float64),
        ),
        (
            "Conv2d_reflect",
            nn.Conv2d(3, 4, 3, padding=1, padding_mode="reflect"),
            torch.randn(2, 3, 3, 3, device=DEVICE, dtype=torch.float64),
        ),
        ("Conv3d", nn.Conv3d(2, 3, 3, padding=1), torch.randn(2, 2, 2, 2, 2, device=DEVICE, dtype=torch.float64)),
    ]
    for label, mod, x in cases:
        mod = mod.to(DEVICE, dtype=torch.float64)
        rm_before = mod.running_mean.clone() if isinstance(mod, nn.BatchNorm2d) else None
        rv_before = mod.running_var.clone() if isinstance(mod, nn.BatchNorm2d) else None
        with torch.no_grad():
            out_probe = mod(x)
        w = torch.randn_like(out_probe)
        # Recompute per-site oracle before running module forward if BatchNorm in train mode.
        psg = _site_grads_module(mod, x, w)
        if rm_before is not None:
            with torch.no_grad():
                mod.running_mean.copy_(rm_before)
                mod.running_var.copy_(rv_before)
        handle = attach(mod, [TrueGrad(), SNAT(0.125)], loss_reduction="sum")
        (mod(x) * w).sum().backward()
        handle.remove()
        bn_clean = True
        if rm_before is not None:
            # Verify our producer hook itself did not mutate BatchNorm running stats beyond PyTorch's own forward.
            ref_bn = nn.BatchNorm2d(4).to(DEVICE, dtype=torch.float64)
            if not mod.training:
                ref_bn.eval()
            with torch.no_grad():
                ref_bn.running_mean.copy_(rm_before)
                ref_bn.running_var.copy_(rv_before)
            ref_bn(x)
            bn_clean = torch.equal(mod.running_mean, ref_bn.running_mean) and torch.equal(
                mod.running_var, ref_bn.running_var
            )
        ok_tg = True
        ok_sn = True
        for name, p in mod.named_parameters():
            gs = psg[name]
            ok_tg &= close(p.sum_grad_squared, gs.square().sum(0), 1e-9)
            ok_sn &= close(p.snat, ref_snat(gs, 0.125), 1e-9)
        check(f"TrueGrad+SNAT {label}", ok_tg and ok_sn and bn_clean, f"tg={ok_tg} snat={ok_sn} bn={bn_clean}")

    # Verify max_samples guard fails loudly before Gram allocation.
    lin = nn.Linear(4, 4, device=DEVICE, dtype=torch.float64)
    x = torch.randn(5, 4, device=DEVICE, dtype=torch.float64)
    h = attach(lin, [SNAT(0.1, max_samples=4)], loss_reduction="mean")
    raised = False
    try:
        lin(x).square().mean().backward()
    except ValueError:
        raised = True
    h.remove()
    check("SNAT max_samples guard raises ValueError before OOM", raised)


def test_tied_and_custom_module_handlers() -> None:
    torch.manual_seed(23)

    class TiedConv(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(2, 3, 3, padding=1, bias=False, device=DEVICE, dtype=torch.float64)

        def forward(self, x):
            return self.conv(x) + 0.5 * self.conv(x.flip(-1))

    m = TiedConv()
    x = torch.randn(2, 2, 3, 3, device=DEVICE, dtype=torch.float64)
    w = torch.randn(2, 3, 3, 3, device=DEVICE, dtype=torch.float64)
    masks = torch.eye(18, dtype=torch.float64, device=DEVICE).view(18, 2, 1, 3, 3)

    def one_site(params, mask):
        return (functional_call(m, params, (x,)) * w * mask).sum()

    expected_gs = vmap(grad(one_site), in_dims=(None, 0))(dict(m.named_parameters()), masks)["conv.weight"]
    with attach(m, [TrueGrad(), SNAT(0.125)], loss_reduction="sum"):
        (m(x) * w).sum().backward()
    check(
        "tied Conv2d factored conv-conv cross-Gram matches vmap(grad)",
        close(m.conv.weight.snat, ref_snat(expected_gs, 0.125), 1e-9),
    )

    class ScaleShift(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.scale = nn.Parameter(torch.linspace(0.5, 1.5, width, device=DEVICE, dtype=torch.float64))

        def forward(self, t):
            return t * self.scale

    def tg_ss(mod, leaves, inp, d, scaler):
        dw = d.double()
        iw = inp.double()
        yield leaves["scale"], ((dw * iw).square().sum(0), int(dw.shape[0]))

    def sn_ss(mod, leaves, inp, d, scaler):
        yield leaves["scale"], ("single", d.double() * inp.double())

    tg_prod = TrueGrad()
    sn_prod = SNAT(0.125)
    tg_prod.register(ScaleShift, tg_ss)
    sn_prod.register(ScaleShift, sn_ss)
    ss = ScaleShift(4)
    xs = torch.randn(6, 4, device=DEVICE, dtype=torch.float64)
    ws = torch.randn(6, 4, device=DEVICE, dtype=torch.float64)
    with attach(ss, [tg_prod, sn_prod], loss_reduction="sum"):
        (ss(xs) * ws).sum().backward()
    gs = xs * ws
    check(
        "per-instance TrueGrad/SNAT.register() works without mutating defaults",
        close(ss.scale.sum_grad_squared, gs.square().sum(0), 1e-10)
        and close(ss.scale.snat, ref_snat(gs, 0.125), 1e-10)
        and ScaleShift not in TrueGrad._DEFAULT_HANDLERS
        and ScaleShift not in SNAT._DEFAULT_HANDLERS,
    )


def test_custom_research_producer_and_graft() -> None:
    GRAD_VAR = StatKey("grad_var", sharded=True)

    class GradVarProducer:
        key = GRAD_VAR
        module_types = (nn.Linear,)

        def capture(self, module, args, output):
            return args[0].detach()

        def consume(self, module, leaves, saved, grad_output, ctx):
            X = saved.reshape(-1, leaves["weight"].shape[1]).double()
            D = grad_output.reshape(-1, leaves["weight"].shape[0]).double()
            gs = D[:, :, None] * X[:, None, :]
            yield leaves["weight"], gs.square().sum(0)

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
    opt = VarSGD(lin.parameters(), lr=0.1)
    before = lin.weight.detach().clone()
    counters.clear()
    with attach(lin, [GradVarProducer()]):
        (lin(x) * w).sum().backward()
    expected_stat = (w.reshape(-1, 4)[:, :, None] * x.reshape(-1, 6)[:, None, :]).square().sum(0)
    expected_p = before - 0.1 * lin.weight.grad * (1.0 + expected_stat).rsqrt()
    opt.step()
    breaks = len(counters["graph_break"])
    opt.zero_grad(set_to_none=True)
    cleared = getattr(lin.weight, "grad_var", None) is None
    check(
        "custom StatProducer + @transform(reads=...) + zero_grad() auto-clear",
        close(lin.weight, expected_p, 1e-11) and breaks == 0 and cleared,
        f"breaks={breaks} cleared={cleared}",
    )

    # Custom producer plugged into second_moment with graft=False vs graft=True.
    lin_ng = nn.Linear(6, 4, bias=False, device=DEVICE, dtype=torch.float64)
    lin_g = nn.Linear(6, 4, bias=False, device=DEVICE, dtype=torch.float64)
    with torch.no_grad():
        lin_g.weight.copy_(lin_ng.weight)
    opt_ng = heavyball.AdamW(
        lin_ng.parameters(), lr=0.05, betas=(0.8, 0.9), eps=1e-6, second_moment=GRAD_VAR, graft=False
    )
    opt_g = heavyball.AdamW(lin_g.parameters(), lr=0.05, betas=(0.8, 0.9), eps=1e-6, second_moment=GRAD_VAR, graft=True)
    init_w = lin_ng.weight.detach().clone()
    with attach(lin_ng, [GradVarProducer()]):
        (lin_ng(x) * w).sum().backward()
    with attach(lin_g, [GradVarProducer()]):
        (lin_g(x) * w).sum().backward()
    g = lin_ng.weight.grad.clone()
    opt_ng.step()
    opt_g.step()
    # Step 1 (debiased w1=w2=1): graft=False updates purely with sqrt(expected_stat).
    exp_ng = init_w - 0.05 * (g / expected_stat.sqrt().clamp_min(1e-6))
    raw_out = g / g.abs().clamp_min(1e-6)
    raw_dir = g / expected_stat.sqrt().clamp_min(1e-6)
    mass = 1.0 - 0.8
    exp_g = init_w - 0.05 * raw_dir * (mass * raw_out.norm() / (mass * raw_dir.norm() + 1e-6))
    has_no_extra_buf = "true_rms" not in opt_ng.state[lin_ng.weight]
    has_extra_buf = "true_rms" in opt_g.state[lin_g.weight]
    check(
        "custom second_moment plugin supports graft=False and graft=True",
        close(lin_ng.weight, exp_ng, 1e-11)
        and close(lin_g.weight, exp_g, 1e-11)
        and has_no_extra_buf
        and has_extra_buf,
    )


def test_extensibility_features() -> None:
    torch.manual_seed(31)
    # 1. Ad-hoc Optimizer(params, chains=..., route=...) without subclassing + duplicate-key scoping.
    p1 = nn.Parameter(torch.randn(5, device=DEVICE, dtype=torch.float64))
    p1_ref = p1.detach().clone()
    opt_dup = Optimizer([p1], chains=(exp_avg, exp_avg), lr=0.1, betas=(0.5, 0.9), weight_decay=0.0)
    m1 = torch.zeros_like(p1_ref)
    m2 = torch.zeros_like(p1_ref)
    for _ in range(3):
        g = torch.randn_like(p1_ref)
        p1.grad = g.clone()
        opt_dup.step()
        m1 = m1.lerp(g, 0.5)
        m2 = m2.lerp(m1, 0.5)
        p1_ref = p1_ref - 0.1 * m2
    scoped_keys = {"0.exp_avg", "1.exp_avg"}.issubset(opt_dup.state[p1])
    check(
        "ad-hoc Optimizer + duplicate-key occurrence scoping (exp_avg, exp_avg)",
        scoped_keys and close(p1, p1_ref, 1e-12),
        f"keys={sorted(opt_dup.state[p1])}",
    )

    # 2. grafted(adam, lion) combinator.
    p2 = nn.Parameter(torch.randn(6, device=DEVICE, dtype=torch.float64))
    p2_ref = p2.detach().clone()
    opt_gr = Optimizer(
        [p2],
        chains=(grafted(adam, lion),),
        lr=0.05,
        betas=(0.8, 0.9),
        eps=1e-6,
        weight_decay=0.0,
    )
    a_m, a_v, l_m = torch.zeros_like(p2_ref), torch.zeros_like(p2_ref), torch.zeros_like(p2_ref)
    for s in range(1, 4):
        g = torch.randn_like(p2_ref)
        p2.grad = g.clone()
        opt_gr.step()
        w1 = 0.2 / (1 - 0.8**s)
        w2 = 0.1 / (1 - 0.9**s)
        a_m = a_m.lerp(g, w1)
        a_v = a_v.lerp(g.square(), w2)
        mag = a_m / a_v.sqrt().clamp_min(1e-6)
        direc = (l_m * 0.8 + g * 0.2).sign()
        l_m = l_m * 0.9 + g * 0.1
        p2_ref = p2_ref - 0.05 * direc * (mag.norm() / direc.norm().clamp_min(1e-6))
    check("grafted(adam, lion) matches independent fp64 oracle", close(p2, p2_ref, 1e-11))

    # 3. Custom clip callable + pre/post hooks on AdamW.
    @transform()
    def half_scale(u, leaf, state, cells):
        return u * 0.5

    p3 = nn.Parameter(torch.randn(4, device=DEVICE, dtype=torch.float64))
    p3_ctrl = nn.Parameter(p3.detach().clone())
    o_custom = heavyball.AdamW(
        [p3], lr=0.1, betas=(0.8, 0.9), eps=1e-6, gradient_clipping=half_scale, post=(half_scale,)
    )
    o_ctrl = heavyball.AdamW([p3_ctrl], lr=0.05, betas=(0.8, 0.9), eps=1e-6)
    g3 = torch.randn_like(p3)
    p3.grad = g3.clone()
    p3_ctrl.grad = (g3 * 0.5).clone()
    o_custom.step()
    o_ctrl.step()
    check("custom clip callable + post=(...) on AdamW", close(p3, p3_ctrl, 1e-12))

    # 4. SOAP(..., inner=laprop) matches SOLP exactly; LATHER/SUDS accept inner=laprop.
    p4 = nn.Parameter(torch.randn(5, 4, device=DEVICE, dtype=torch.float64))
    p4_ref = nn.Parameter(p4.detach().clone())
    o_s1 = heavyball.SOAP([p4], inner=laprop, lr=0.03, betas=(0.8, 0.9), eps=1e-6, precondition_frequency=1)
    o_s2 = heavyball.SOLP([p4_ref], lr=0.03, betas=(0.8, 0.9), eps=1e-6, precondition_frequency=1)
    for _ in range(4):
        g = torch.randn(5, 4, device=DEVICE, dtype=torch.float64)
        p4.grad, p4_ref.grad = g, g.clone()
        o_s1.step()
        o_s2.step()
    check("SOAP(..., inner=laprop) matches SOLP", close(p4, p4_ref, 1e-12))

    # 5. Custom transport & wide declared on inner transform inside HeavySOAP.
    @transform(
        "my_m",
        "my_r",
        hyper=lambda g: {**decay_cells("omb_c", 0.5)},
        transport={"my_m": "linear", "my_r": "rms"},
        wide=("my_m",),
    )
    def custom_inner(u, leaf, state, cells):
        m = state["my_m"].lerp(u, 0.5)
        r = torch.hypot(state["my_r"] * 0.7, u * 0.7)
        state["my_m"].copy_(m)
        state["my_r"].copy_(r)
        return m / r.clamp_min(1e-6)

    p5 = nn.Parameter(torch.randn(4, 3, device=DEVICE, dtype=torch.float64))
    o_hcustom = heavyball.HeavySOAP([p5], inner=custom_inner, lr=0.02, precondition_frequency=1, eps=1e-6)
    for _ in range(4):
        p5.grad = torch.randn(4, 3, device=DEVICE, dtype=torch.float64)
        o_hcustom.step()
    check(
        "HeavySOAP transports custom inner linear/rms state keys",
        torch.isfinite(p5).all().item() and "my_m" in o_hcustom.state[p5] and "my_r" in o_hcustom.state[p5],
    )

    # 6. Arbitrary-rank PSGDKron (7-D tensor; previously crashed at KRON_DIMS = 6).
    p7 = nn.Parameter(torch.randn(2, 2, 2, 2, 2, 2, 2, device=DEVICE, dtype=torch.float32))
    o7 = heavyball.PSGDKron([p7], lr=0.01, max_prob=1.0, min_prob=1.0, flat_start=1e9)
    p7.grad = torch.randn_like(p7)
    o7.step()
    has_q6 = "q6" in o7.state[p7] and torch.isfinite(p7).all().item()
    check("PSGDKron supports arbitrary tensor rank (7-D tensor, q6 allocated)", has_q6)


def test_palm_ademamix_warmup_and_scion_rollback() -> None:
    # 1. palm=True must refresh omb2 on the fast path across steps 1..5.
    p = nn.Parameter(torch.randn(6, device=DEVICE, dtype=torch.float64))
    p_ref = p.detach().clone()
    opt = heavyball.AdamW([p], lr=0.05, betas=(0.8, 0.99), eps=1e-6, palm=True, beta2_scale=0.8)
    m, v = torch.zeros_like(p_ref), torch.zeros_like(p_ref)
    for s in range(1, 6):
        g = torch.randn_like(p_ref)
        p.grad = g.clone()
        opt.step()
        b1 = 0.8
        b2 = 1.0 - s**-0.8
        w1 = (1.0 - b1) / (1.0 - b1**s)
        w2 = 1.0 if b2 == 0.0 else (1.0 - b2) / (1.0 - b2**s)
        m = m.lerp(g, w1)
        v = v.lerp(g.square(), w2)
        p_ref = p_ref - 0.05 * m / v.sqrt().clamp_min(1e-6)
    check("AdamW(palm=True) refreshes omb2 on fast path vs fp64 oracle", close(p, p_ref, 1e-12))

    # 2. AdEMAMix(alpha_warmup=4, beta3_warmup=4) must advance on step 1 and refresh on fast path.
    pa = nn.Parameter(torch.randn(6, device=DEVICE, dtype=torch.float64))
    pa_ref = pa.detach().clone()
    opt_a = heavyball.AdEMAMix(
        [pa], lr=0.05, betas=(0.8, 0.9, 0.99), eps=1e-6, alpha=2.0, alpha_warmup=4, beta3_warmup=4
    )
    mf, ms, vv = torch.zeros_like(pa_ref), torch.zeros_like(pa_ref), torch.zeros_like(pa_ref)

    def hl(b: float) -> float:
        return math.log(0.5) / math.log(b + 1e-8) - 1

    for s in range(1, 7):
        g = torch.randn_like(pa_ref)
        pa.grad = g.clone()
        opt_a.step()
        alpha = 2.0 * s / 4 if s < 4 else 2.0
        b3 = 0.99
        if s < 4:
            target = (1 - s / 4) * hl(0.8) + (s / 4) * hl(0.99)
            b3 = min(max(0.5 ** (1 / (target + 1)), 0.0), 1 - 1e-8)
        mf = mf.lerp(g, 0.2 / (1 - 0.8**s))
        ms = ms.lerp(g, 1.0 - b3)
        vv = vv.lerp(g.square(), 0.1 / (1 - 0.9**s))
        pa_ref = pa_ref - 0.05 * (mf + alpha * ms) / vv.sqrt().clamp_min(1e-6)
    check("AdEMAMix warmup steps match fp64 oracle from step 1 on fast path", close(pa, pa_ref, 1e-12))

    # 3. Scion invalid hyper in group 1 must not mutate live weights in group 0 via scion_init.
    w0 = nn.Parameter(torch.randn(4, 3, device=DEVICE, dtype=torch.float64))
    w1 = nn.Parameter(torch.randn(4, 3, device=DEVICE, dtype=torch.float64))
    before0 = w0.detach().clone()
    sc = heavyball.Scion([{"params": [w0], "lr": 0.05}, {"params": [w1], "lr": 0.05}])
    sc.param_groups[1]["lr"] = -1.0
    w0.grad = torch.ones_like(w0)
    w1.grad = torch.ones_like(w1)
    raised = False
    try:
        sc.step()
    except ValueError:
        raised = True
    check("Scion invalid-hyper rollback leaves group 0 live weights untouched", raised and torch.equal(w0, before0))


def test_sam_pauses_observation() -> None:
    torch.manual_seed(41)
    m = nn.Linear(4, 3, device=DEVICE, dtype=torch.float64)
    x = torch.randn(5, 4, device=DEVICE, dtype=torch.float64)
    w = torch.randn(5, 3, device=DEVICE, dtype=torch.float64)
    # Reference: compute stats ONLY at the perturbed point.
    ref_m = nn.Linear(4, 3, device=DEVICE, dtype=torch.float64)
    with torch.no_grad():
        ref_m.load_state_dict(m.state_dict())
    (ref_m(x) * w).sum().backward()
    with torch.no_grad():
        for p in ref_m.parameters():
            p.add_(p.grad * 0.1)
    ref_m.zero_grad(set_to_none=True)
    with attach(ref_m, [TrueGrad(), SNAT(0.125)], loss_reduction="sum"):
        (ref_m(x) * w).sum().backward()
    ref_tg = {n: p.sum_grad_squared.clone() for n, p in ref_m.named_parameters()}
    ref_sn = {n: p.snat.clone() for n, p in ref_m.named_parameters()}

    handle = attach(m, [TrueGrad(), SNAT(0.125)], loss_reduction="sum")
    sam = heavyball.SAM(heavyball.SGD(m.parameters(), lr=0.05, beta=0.0, gradient=SNAT_KEY), ball=0.1, adaptive=False)
    captured_tg: dict[str, torch.Tensor] = {}
    captured_sn: dict[str, torch.Tensor] = {}
    orig_step = sam.optimizer.step

    def spy_step():
        for n, p in m.named_parameters():
            captured_tg[n] = p.sum_grad_squared.clone()
            captured_sn[n] = p.snat.clone()
        return orig_step()

    sam.optimizer.step = spy_step

    def closure():
        loss = (m(x) * w).sum()
        loss.backward()
        return loss

    sam.step(closure)
    handle.remove()
    counts_ok = all(c == 1 for c in handle.solve_counts.values()) and len(handle.solve_counts) == 2
    stats_ok = all(close(captured_tg[n], ref_tg[n], 1e-10) and close(captured_sn[n], ref_sn[n], 1e-10) for n in ref_tg)
    check(
        "SAM pauses observation hooks during perturbation pass",
        counts_ok and stats_ok,
        f"counts={list(handle.solve_counts.values())}",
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


def test_ergonomics_grad_release_and_fast_path_stats() -> None:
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
    split = heavyball.SplitOpt(
        [
            {"params": [model[0].weight, model[0].bias], "optimizer": heavyball.AdamW, "lr": 1e-2},
            {"params": [model[2].weight, model[2].bias], "optimizer": heavyball.SGD, "lr": 1e-2},
        ]
    )
    ss = split.summary()
    split_ok = isinstance(ss, ExecutionSummary) and len(ss.per_param_state_bytes) == 4
    check("ExecutionSummary.__str__ and SplitOpt.summary()", summary_ok and split_ok)

    # Context manager removes hooks on exit.
    x = torch.randn(4, 8, device=DEVICE)
    with heavyball.observe(model, truegrad=True) as handle:
        active_hooks = len(handle.handles)
        model(x).square().mean().backward()
    removed_hooks = len(handle.handles)
    check("observe() context manager removes hooks on exit", active_hooks > 0 and removed_hooks == 0)

    # Fast path works WITH stats (TrueGrad + SNAT) and releases grad & stat refs even on exception.
    m2 = nn.Sequential(nn.Linear(8, 6, device=DEVICE), nn.Linear(6, 4, device=DEVICE))
    opt2 = heavyball.AdamW(m2.parameters(), lr=1e-2, gradient=SNAT_KEY, second_moment=TRUEGRAD)
    with heavyball.observe(m2, truegrad=True, snat=0.1):
        for step_idx in range(3):
            m2(torch.randn(4, 8, device=DEVICE)).square().mean().backward()
            refs = [weakref.ref(p.grad) for p in m2.parameters()]
            refs += [weakref.ref(p.snat) for p in m2.parameters()]
            refs += [weakref.ref(p.sum_grad_squared) for p in m2.parameters()]
            opt2.step()
            cached_hit = opt2._last_step is not None
            opt2.zero_grad(set_to_none=True)
            gc.collect()
            alive = sum(r() is not None for r in refs)
            if alive != 0 or not cached_hit:
                check(
                    "fast path with stats releases grad/stat refs",
                    False,
                    f"step={step_idx} alive={alive} cached={cached_hit}",
                )
                return
        # Trigger exception on fast path and verify refs still cleared.
        m2(torch.randn(4, 8, device=DEVICE)).square().mean().backward()
        refs = [weakref.ref(p.grad) for p in m2.parameters()]
        refs += [weakref.ref(p.snat) for p in m2.parameters()]
        refs += [weakref.ref(p.sum_grad_squared) for p in m2.parameters()]
        opt2.param_groups[0]["lr"] = -1.0
        raised = False
        try:
            opt2.step()
        except ValueError:
            raised = True
        opt2.zero_grad(set_to_none=True)
        gc.collect()
        alive_err = sum(r() is not None for r in refs)
    check(
        "fast path with stats caches and releases grad/stat refs (normal + exception)",
        raised and alive_err == 0,
        f"raised={raised} alive_err={alive_err}",
    )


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
    conv_model = nn.Conv2d(2, 4, 3, padding=1, device=DEVICE, dtype=torch.float64)
    conv_ref = nn.Conv2d(2, 4, 3, padding=1, device=DEVICE, dtype=torch.float64)
    with torch.no_grad():
        for pm, pr in zip(model.parameters(), ref_model.parameters()):
            pr.copy_(pm)
        for pm, pr in zip(conv_model.parameters(), conv_ref.parameters()):
            pr.copy_(pm)
    x_all = torch.randn(sum(sizes), 3, 6, device=DEVICE, dtype=torch.float64)
    w_all = torch.randn(sum(sizes), 3, 4, device=DEVICE, dtype=torch.float64)
    cx_all = torch.randn(sum(sizes), 2, 3, 3, device=DEVICE, dtype=torch.float64)
    cw_all = torch.randn(sum(sizes), 4, 3, 3, device=DEVICE, dtype=torch.float64)
    # Run the single-process reference before init_process_group so zero collectives fire on ref_model.
    with attach(ref_model, [TrueGrad(), SNAT(0.125)], loss_reduction="mean"):
        ((ref_model(x_all) * w_all).sum() / sum(sizes)).backward()
    ref_tg = [p.sum_grad_squared.detach().clone() for p in ref_model.parameters()]
    ref_sn = [p.snat.detach().clone() for p in ref_model.parameters()]
    ref_opt = heavyball.AdamW(ref_model.parameters(), lr=0.05, gradient=SNAT_KEY, second_moment=TRUEGRAD)
    ref_opt.step()
    ref_after = [p.detach().clone() for p in ref_model.parameters()]

    with attach(conv_ref, [TrueGrad(), SNAT(0.125)], loss_reduction="mean"):
        ((conv_ref(cx_all) * cw_all).sum() / sum(sizes)).backward()
    ref_conv_sn = [p.snat.detach().clone() for p in conv_ref.parameters()]

    dist.init_process_group("nccl")
    mesh = init_device_mesh("cuda", mesh_shape, mesh_dim_names=names)
    fully_shard(model, mesh=mesh)
    fully_shard(conv_model, mesh=mesh)
    starts = [0]
    for s in sizes[:-1]:
        starts.append(starts[-1] + s)
    x_r = x_all[starts[r] : starts[r] + sizes[r]]
    w_r = w_all[starts[r] : starts[r] + sizes[r]]
    cx_r = cx_all[starts[r] : starts[r] + sizes[r]]
    cw_r = cw_all[starts[r] : starts[r] + sizes[r]]

    h = attach(model, [TrueGrad(), SNAT(0.125, distributed="global")], loss_reduction="mean")
    ((model(x_r) * w_r).sum() / sizes[r]).backward()

    tg_ok = True
    sn_ok = True
    local_counts = []
    for _name, p_sh in model.named_parameters():
        rows = slice(*heavyball.sharding.layout(p_sh).rows)
        tg_ok &= p_sh.sum_grad_squared.placements == p_sh.placements and close(
            p_sh.sum_grad_squared.to_local(), ref_tg[len(local_counts)][rows], 1e-9
        )
        sn_ok &= p_sh.snat.placements == p_sh.placements and close(
            p_sh.snat.to_local(), ref_sn[len(local_counts)][rows], 1e-9
        )
        local_counts.append(h.solve_counts.get(p_sh, 0))
    counts_t = torch.tensor(local_counts, dtype=torch.int64, device=DEVICE)
    dist.all_reduce(counts_t, op=dist.ReduceOp.SUM)
    once_ok = all(int(c.item()) == 1 for c in counts_t)
    opt = heavyball.AdamW(model.parameters(), lr=0.05, gradient=SNAT_KEY, second_moment=TRUEGRAD)
    counters.clear()
    opt.step()
    breaks = len(counters["graph_break"])
    step_ok = breaks == 0
    for p_sh, exp_p in zip(model.parameters(), ref_after):
        rows = slice(*heavyball.sharding.layout(p_sh).rows)
        step_ok &= close(p_sh.to_local(), exp_p[rows], 1e-9)
    h.remove()

    # Global Conv2d SNAT under FSDP2/HSDP.
    with attach(conv_model, [TrueGrad(), SNAT(0.125, distributed="global")], loss_reduction="mean"):
        ((conv_model(cx_r) * cw_r).sum() / sizes[r]).backward()
    conv_sn_ok = True
    for p_sh, exp_sn in zip(conv_model.parameters(), ref_conv_sn):
        rows = slice(*heavyball.sharding.layout(p_sh).rows)
        conv_sn_ok &= p_sh.snat.placements == p_sh.placements and close(p_sh.snat.to_local(), exp_sn[rows], 1e-9)

    # Whole-leaf transform reading a sharded custom stat DTensor.
    WHOLE_STAT = StatKey("whole_stat", sharded=True)

    @transform(whole=True, reads=(WHOLE_STAT,))
    def scale_by_full_stat(u, leaf, state, cells):
        s = leaf.stats[WHOLE_STAT].to(u.dtype)
        return u * (1.0 + s.sum()).reciprocal()

    ws_net = nn.Linear(4, 8, bias=False, device=DEVICE, dtype=torch.float64)
    ws_full_w = ws_net.weight.detach().clone()
    ws_full_g = torch.randn_like(ws_full_w)
    ws_full_s = torch.rand_like(ws_full_w) + 0.1
    fully_shard(ws_net, mesh=mesh)
    w_rows = slice(*heavyball.sharding.layout(ws_net.weight).rows)
    ws_net.weight.grad = torch.distributed.tensor.DTensor.from_local(
        ws_full_g[w_rows].clone(), mesh, ws_net.weight.placements, run_check=False
    )
    set_param_stat(
        ws_net.weight,
        WHOLE_STAT,
        torch.distributed.tensor.DTensor.from_local(
            ws_full_s[w_rows].clone(), mesh, ws_net.weight.placements, run_check=False
        ),
    )
    ws_opt = Optimizer([ws_net.weight], chains=(scale_by_full_stat,), lr=0.1)
    ws_opt.step()
    expected_ws = ws_full_w - 0.1 * ws_full_g / (1.0 + ws_full_s.sum())
    whole_stat_ok = close(ws_net.weight.to_local(), expected_ws[w_rows], 1e-11)

    # cross_layer_sharding="shard" keeps owners inside each replica's shard group and matches single process.
    shard_ok = True
    if len(mesh_shape) == 2:
        sh_net = nn.Sequential(
            nn.Linear(6, 8, bias=False, device=DEVICE, dtype=torch.float64),
            nn.Linear(8, 4, bias=False, device=DEVICE, dtype=torch.float64),
        )
        sh_ref_w = [p.detach().clone() for p in sh_net.parameters()]
        sh_grads = [torch.randn_like(p) for p in sh_net.parameters()]
        fully_shard(sh_net, mesh=mesh)
        for p, g in zip(sh_net.parameters(), sh_grads):
            rr = slice(*heavyball.sharding.layout(p).rows)
            p.grad = torch.distributed.tensor.DTensor.from_local(g[rr].clone(), mesh, p.placements, run_check=False)
        sh_opt = heavyball.MuonAdamW(sh_net.parameters(), lr=0.05, cross_layer_sharding="shard")
        for p in sh_net.parameters():
            allowed = heavyball.sharding.layout(p).group_members(r)
            shard_ok &= sh_opt._owners[id(p)] in allowed
        sh_opt.step()
        # Compare against local single-rank reference computed before stepping or on full clone.
        single_sh = nn.Sequential(
            nn.Linear(6, 8, bias=False, device=DEVICE, dtype=torch.float64),
            nn.Linear(8, 4, bias=False, device=DEVICE, dtype=torch.float64),
        )
        with torch.no_grad():
            for p, orig in zip(single_sh.parameters(), sh_ref_w):
                p.copy_(orig)
        for p, g in zip(single_sh.parameters(), sh_grads):
            p.grad = g.clone()
        single_opt = heavyball.MuonAdamW(single_sh.parameters(), lr=0.05, cross_layer_sharding=False)
        single_opt.step()
        for p, pr in zip(sh_net.parameters(), single_sh.parameters()):
            rr = slice(*heavyball.sharding.layout(p).rows)
            shard_ok &= close(p.to_local(), pr[rr], 1e-10)

    # Global max_samples guard must raise cleanly on ALL ranks without deadlocking.
    with attach(
        model,
        [SNAT(0.125, distributed="global", max_samples=sum(sizes) - 1)],
        loss_reduction="mean",
    ):
        cap_raised = False
        try:
            ((model(x_r) * w_r).sum() / sizes[r]).backward()
        except ValueError:
            cap_raised = True

    # Global SNAT must raise ValueError when ranks observe mismatched parameter sets.
    # Keep mm_net unwrapped: FSDP2 itself deadlocks on unmatched reduce_scatter when ranks skip a submodule.
    class MismatchedNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l0 = nn.Linear(4, 4, bias=False, device=DEVICE, dtype=torch.float64)
            self.l1 = nn.Linear(4, 4, bias=False, device=DEVICE, dtype=torch.float64)

        def forward(self, x: torch.Tensor, use_l1: bool) -> torch.Tensor:
            y = self.l0(x)
            return self.l1(y) if use_l1 else y

    mm_net = MismatchedNet()
    mm_x = torch.randn(2, 4, device=DEVICE, dtype=torch.float64)
    mm_raised = False
    with attach(mm_net, [SNAT(0.125, distributed="global")], loss_reduction="mean"):
        try:
            mm_net(mm_x, r == 0).square().mean().backward()
        except ValueError:
            mm_raised = True

    flags = torch.tensor(
        [
            int(tg_ok),
            int(sn_ok),
            int(once_ok),
            int(cap_raised),
            int(step_ok),
            int(conv_sn_ok),
            int(whole_stat_ok),
            int(shard_ok),
            int(mm_raised),
        ],
        dtype=torch.int64,
        device=DEVICE,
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
            f"mesh {mesh_shape} AdamW(SNAT_KEY, TRUEGRAD) step == global batch 12 (0 graph breaks)",
            bool(flags[4].item()),
            f"breaks={breaks}",
        )
        check(f"mesh {mesh_shape} global Conv2d SNAT == global batch 12", bool(flags[5].item()))
        check(f"mesh {mesh_shape} whole-leaf transform gathers sharded custom stat", bool(flags[6].item()))
        check(f"mesh {mesh_shape} cross_layer_sharding='shard' stays within replica shard group", bool(flags[7].item()))
        check(f"mesh {mesh_shape} global SNAT raises on mismatched observed param sets", bool(flags[8].item()))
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
        test_structural_no_hardcodes,
        test_summary_exact_bytes,
        test_unused_stat_rejection,
        test_truegrad_and_snat_all_modules,
        test_tied_and_custom_module_handlers,
        test_custom_research_producer_and_graft,
        test_extensibility_features,
        test_palm_ademamix_warmup_and_scion_rollback,
        test_sam_pauses_observation,
        test_fixed_lather,
        test_ergonomics_grad_release_and_fast_path_stats,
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
