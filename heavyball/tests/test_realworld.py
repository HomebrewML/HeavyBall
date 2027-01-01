"""Real-world integration gate: serialization (`torch.load(weights_only=True)` + DCP-safe primitives),
ergonomics (`pre`/`post` bare callables, `SplitOpt`/`SAM` live LR schedulers), odd non-4-aligned shapes,
tied weights, LoRA frozen backbones, `GradScaler`, Conv3d/MoE, and multi-GPU FSDP2 / DCP (`cpu_offload`
and lossless `full_state_dict=True` without `init_state()`), `MixedPrecisionPolicy`, `DDP`, and FSDP1 rejection."""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
import traceback
import warnings
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

import heavyball

RESULTS: list[bool] = []
DEVICE = "cuda"


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank == 0:
        suffix = f" ({detail})" if detail else ""
        print(f"{'PASS' if ok else 'FAIL'} {name}{suffix}", flush=True)


def _is_dcp_primitive(value: Any) -> bool:
    if isinstance(value, (int, float, str, bytes, bool, type(None))):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_dcp_primitive(x) for x in value)
    if isinstance(value, dict):
        return all(isinstance(k, (str, int)) and _is_dcp_primitive(v) for k, v in value.items())
    return False


class _RealLM(nn.Module):
    def __init__(
        self,
        layers: int = 2,
        d: int = 64,
        vocab: int = 513,
        *,
        tied: bool = False,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.RMSNorm(d),
                nn.Linear(d, 2 * d, bias=False),
                nn.GELU(),
                nn.Linear(2 * d, d, bias=False),
            )
            for _ in range(layers)
        )
        self.head = nn.Linear(d, vocab, bias=False)
        if tied:
            self.head.weight = self.embed.weight
        if freeze_backbone:
            for p in self.parameters():
                p.requires_grad_(False)
            self.lora_a = nn.Parameter(torch.randn(8, d) * 0.02)
            self.lora_b = nn.Parameter(torch.zeros(vocab, 8))
        else:
            self.lora_a = None
            self.lora_b = None

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.embed(idx)
        for blk in self.blocks:
            x = x + blk(x)
        out = self.head(x)
        if self.lora_a is not None and self.lora_b is not None:
            out = out + (x @ self.lora_a.T) @ self.lora_b.T
        return out


def test_single_serialization_and_ergonomics() -> None:
    # 1. Every exported Optimizer subclass must keep param_groups strictly DCP/weights_only primitive-safe.
    opt_classes = [
        name
        for name in heavyball.__all__
        if isinstance(getattr(heavyball, name), type)
        and issubclass(getattr(heavyball, name), heavyball.Optimizer)
        and getattr(heavyball, name) is not heavyball.Optimizer
    ]
    bad_prim: list[tuple[str, str]] = []
    for name in opt_classes:
        cls = getattr(heavyball, name)
        p = nn.Parameter(torch.randn(8, 6, device=DEVICE))
        v = nn.Parameter(torch.randn(6, device=DEVICE))
        opt = cls([p, v], lr=1e-3)
        for g in opt.param_groups:
            for k, val in g.items():
                if k != "params" and not _is_dcp_primitive(val):
                    bad_prim.append((name, f"{k}={type(val).__name__}"))
    check(f"all {len(opt_classes)} optimizers have primitive-only param_groups", not bad_prim, f"bad={bad_prim[:5]}")

    # 2. torch.save + torch.load(weights_only=True) round-trip across special stateful configs.
    special_bad: list[tuple[str, str]] = []
    for label, make in (
        (
            "PSGDKron_mw",
            lambda m: (
                heavyball.PSGDKron(m.parameters(), lr=1e-3, storage_dtype="bfloat16+8", master_weights=True),
                None,
            ),
        ),
        ("PSGDNS4_bf16pdt", lambda m: (heavyball.PSGDNS4(m.parameters(), lr=1e-3, precond_dtype=torch.bfloat16), None)),
        (
            "AdamW_TRUEGRAD",
            lambda m: (
                heavyball.AdamW(m.parameters(), lr=1e-3, second_moment=heavyball.TRUEGRAD),
                heavyball.observe(m, truegrad=True, snat=None),
            ),
        ),
        (
            "SGD_SNAT",
            lambda m: (
                heavyball.SGD(heavyball.snat_param_groups(m), lr=1e-3, beta=0.0),
                heavyball.observe(m, truegrad=False, snat=0.1),
            ),
        ),
        ("SophiaG_HESSIAN", lambda m: (heavyball.SophiaG(m.parameters(), lr=1e-3, hessian=heavyball.HESSIAN), None)),
        (
            "SplitOpt_Muon+AdamW",
            lambda m: (
                heavyball.SplitOpt(
                    [
                        {
                            "params": [p for p in m.parameters() if p.ndim >= 2],
                            "optimizer": heavyball.MuonAdamW,
                            "lr": 1e-3,
                        },
                        {"params": [p for p in m.parameters() if p.ndim < 2], "optimizer": heavyball.AdamW, "lr": 1e-3},
                    ]
                ),
                None,
            ),
        ),
        ("SAM_AdamW", lambda m: (heavyball.SAM(heavyball.AdamW(m.parameters(), lr=1e-3), ball=0.05), None)),
    ):
        try:
            dt = torch.bfloat16 if label == "PSGDKron_mw" else torch.float32
            m = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 8)).to(DEVICE, dt)
            opt, h = make(m)
            x = torch.randn(4, 16, device=DEVICE, dtype=dt)
            if label == "SAM_AdamW":

                def cl(o: Any = opt, mod: nn.Module = m, inp: torch.Tensor = x) -> torch.Tensor:
                    o.zero_grad(set_to_none=True)
                    ls = mod(inp).float().square().mean()
                    ls.backward()
                    return ls

                opt.step(cl)
            else:
                m(x).float().square().mean().backward()
                if label == "SophiaG_HESSIAN":
                    for p in m.parameters():
                        heavyball.set_param_stat(p, heavyball.HESSIAN, p.grad.square())
                opt.step()
            if h is not None:
                h.remove()
            for g in opt.param_groups:
                for k, val in g.items():
                    if k != "params" and not _is_dcp_primitive(val):
                        special_bad.append((label, f"non-primitive {k}={type(val).__name__}"))
            buf = io.BytesIO()
            torch.save(opt.state_dict(), buf)
            buf.seek(0)
            loaded = torch.load(buf, weights_only=True)
            m2 = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 8)).to(DEVICE, dt)
            opt2, h2 = make(m2)
            opt2.load_state_dict(loaded)
            if h2 is not None:
                h2.remove()
        except Exception as exc:
            special_bad.append((label, f"{type(exc).__name__}: {exc}"))
    check("torch.load(weights_only=True) round-trip across special configs", not special_bad, f"bad={special_bad}")

    # 3. Bare callables for pre= / post=, plus live LR schedulers on SplitOpt and SAM before/after reload.
    p = nn.Parameter(torch.randn(16, 16, device=DEVICE))
    opt_b = heavyball.AdamW([p], lr=1e-2, pre=heavyball.orthograd, post=heavyball.hyperball)
    p.grad = torch.randn_like(p)
    opt_b.step()
    p2 = nn.Parameter(torch.randn(16, 16, device=DEVICE))
    opt_b2 = heavyball.Muon([p2], lr=1e-2, post=heavyball.spectral_ball())
    p2.grad = torch.randn_like(p2)
    opt_b2.step()
    check(
        "bare callables accepted for pre= and post=", torch.isfinite(p).all().item() and torch.isfinite(p2).all().item()
    )

    m = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 8)).to(DEVICE)
    split = heavyball.SplitOpt(
        [
            {"params": [m[0].weight, m[1].weight], "optimizer": heavyball.MuonAdamW, "lr": 1e-2},
            {"params": [m[0].bias, m[1].bias], "optimizer": heavyball.AdamW, "lr": 1e-3},
        ]
    )
    empty_before = not bool(split.state)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(split, T_max=4, eta_min=1e-4)
    x = torch.randn(4, 16, device=DEVICE)
    m(x).square().mean().backward()
    split.step()
    sched.step()
    lr0_a = split.optimizers[0].param_groups[0]["lr"]
    lr1_a = split.optimizers[1].param_groups[0]["lr"]
    live_state = bool(split.state) and all(p in split.state for p in m.parameters())
    sd = split.state_dict()
    split.load_state_dict(sd)
    sched.step()
    lr0_b = split.optimizers[0].param_groups[0]["lr"]
    check(
        "SplitOpt live _SplitState + CosineAnnealingLR before/after load_state_dict",
        empty_before
        and live_state
        and lr0_a < 1e-2
        and lr1_a < 1e-3
        and lr0_b < lr0_a
        and lr0_b == split.param_groups[0]["lr"],
        f"lr0={lr0_a:.5f}->{lr0_b:.5f}",
    )

    ms = nn.Linear(16, 8).to(DEVICE)
    sam = heavyball.SAM(heavyball.AdamW(ms.parameters(), lr=1e-2), ball=0.05)
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(sam, T_max=4, eta_min=1e-4)

    def cl_s() -> torch.Tensor:
        sam.zero_grad(set_to_none=True)
        ls = ms(x).square().mean()
        ls.backward()
        return ls

    sam.step(cl_s)
    sched_s.step()
    s_lr_a = sam.optimizer.param_groups[0]["lr"]
    sd_s = sam.state_dict()
    sam.load_state_dict(sd_s)
    sched_s.step()
    s_lr_b = sam.optimizer.param_groups[0]["lr"]
    check(
        "SAM live CosineAnnealingLR + ball/adaptive preserved in state_dict",
        s_lr_a < 1e-2 and s_lr_b < s_lr_a and "ball" in sd_s["param_groups"][0],
        f"lr={s_lr_a:.5f}->{s_lr_b:.5f}",
    )


def test_single_odd_shapes_tied_lora_scaler_conv3d() -> None:
    # 1. Odd non-multiple-of-4 shapes across PSGD family (regression for triton_mm prologue alignment).
    odd_ok = True
    for cls, shape in (
        (heavyball.PSGDNS4, (513, 128)),
        (heavyball.PSGDQuad, (514, 128)),
        (lambda ps, **kw: heavyball.PSGDKron(ps, memory_save_mode="one_diag", **kw), (129, 128)),
    ):
        p = nn.Parameter(torch.randn(*shape, device=DEVICE))
        opt = cls([p], lr=1e-3)
        for _ in range(2):
            p.grad = torch.randn_like(p)
            opt.step()
        odd_ok &= bool(torch.isfinite(p).all().item())
    check("PSGDNS4/PSGDQuad/PSGDKron odd non-4-aligned shapes (513/514/129 x 128)", odd_ok)

    # 2. Tied weights (vocab=513) + GradScaler + LoRA frozen backbone + Conv2d/Conv3d/3D MoE.
    torch.manual_seed(0)
    toks = torch.randint(0, 513, (4, 16), device=DEVICE)

    m_tied = _RealLM(layers=2, d=64, vocab=513, tied=True).to(DEVICE)
    opt_tied = heavyball.PSGDNS4(m_tied.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda")
    for _ in range(3):
        opt_tied.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg = m_tied(toks[:, :-1]).float()
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), toks[:, 1:].reshape(-1))
        scaler.scale(loss).backward()
        scaler.step(opt_tied)
        scaler.update()
    tied_ok = m_tied.head.weight is m_tied.embed.weight and all(
        torch.isfinite(p).all().item() for p in m_tied.parameters()
    )
    check("tied weights (vocab=513) + GradScaler + PSGDNS4", tied_ok)

    m_lora = _RealLM(layers=1, d=64, vocab=513, freeze_backbone=True).to(DEVICE, torch.bfloat16)
    opt_lora = heavyball.PSGDKron(
        m_lora.parameters(), lr=1e-3, max_size_triangular=128, storage_dtype="bfloat16+8", master_weights=True
    )
    for _ in range(3):
        opt_lora.zero_grad(set_to_none=True)
        lg = m_lora(toks[:, :-1]).float()
        F.cross_entropy(lg.reshape(-1, lg.shape[-1]), toks[:, 1:].reshape(-1)).backward()
        opt_lora.step()
    lora_ok = all(torch.isfinite(p).all().item() for p in m_lora.parameters()) and all(
        not opt_lora.state[p] for p in m_lora.parameters() if not p.requires_grad
    )
    check("LoRA frozen backbone leaves frozen params stateless and trains adapters", lora_ok)

    c2 = nn.Conv2d(8, 17, 3, padding=1).to(DEVICE)
    c3 = nn.Conv3d(4, 7, 3, padding=1).to(DEVICE)
    moe = nn.Parameter(torch.randn(4, 33, 65, device=DEVICE) * 0.02)
    opt_cm = heavyball.PSGDNS4([*c2.parameters(), *c3.parameters(), moe], lr=1e-3)
    for _ in range(2):
        opt_cm.zero_grad(set_to_none=True)
        loss = (
            c2(torch.randn(2, 8, 6, 6, device=DEVICE)).square().mean()
            + c3(torch.randn(2, 4, 4, 4, 4, device=DEVICE)).square().mean()
            + moe.square().mean()
        )
        loss.backward()
        opt_cm.step()
    check("Conv2d + Conv3d + odd 3D MoE tensor with PSGDNS4", bool(torch.isfinite(moe).all().item()))


def test_single_wave2_regressions() -> None:
    # 1. compile_step PyCodeObject cloning prevents shared accumulated_recompile_limit exhaustion.
    with torch._dynamo.config.patch(accumulated_recompile_limit=4):
        recomp_ok = True
        for width in range(8, 28, 2):
            p = nn.Parameter(torch.randn(width, 6, device=DEVICE))
            opt = heavyball.AdamW([p], lr=1e-3)
            p.grad = torch.randn_like(p)
            opt.step()
            recomp_ok &= bool(torch.isfinite(p).all().item())
    check("compile_step isolates PyCodeObject across 10+ plans under accumulated_recompile_limit=4", recomp_ok)

    # 2. truegrad_param_groups & snat_param_groups(truegrad=True) handle custom unsupported modules (e.g. HF Conv1D/RMSNorm).
    class _CustomProj(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(d, d) * 0.05)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ self.weight

    class _CustomModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 16)
            self.norm = nn.RMSNorm(16)
            self.custom = _CustomProj(16)
            self.lin = nn.Linear(16, 8)
            self.scale = nn.Parameter(torch.ones(1))

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            return self.lin(self.custom(self.norm(self.emb(idx)))) * self.scale

    toks = torch.randint(0, 32, (4, 8), device=DEVICE)
    for label, make_groups, obs_kw in (
        ("truegrad_param_groups", lambda m: heavyball.truegrad_param_groups(m), {"truegrad": True, "snat": None}),
        (
            "snat_param_groups(truegrad=True)",
            lambda m: heavyball.snat_param_groups(m, truegrad=True),
            {"truegrad": True, "snat": 0.1},
        ),
    ):
        cm = _CustomModel().to(DEVICE)
        opt_c = heavyball.AdamW(make_groups(cm), lr=1e-3)
        with heavyball.observe(cm, **obs_kw):
            for _ in range(2):
                opt_c.zero_grad(set_to_none=True)
                cm(toks).square().mean().backward()
                opt_c.step()
        check(
            f"{label} routes custom modules & standalone params cleanly",
            all(torch.isfinite(p).all().item() for p in cm.parameters()),
        )

    # 3. model.zero_grad(True/False) and GradScaler forced-inf skips do not leave stale observe() stats.
    mz = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 8)).to(DEVICE)
    opt_z = heavyball.AdamW(heavyball.snat_param_groups(mz, truegrad=True), lr=1e-3)
    scaler_z = torch.amp.GradScaler("cuda", init_scale=2.0**16)
    xz = torch.randn(4, 16, device=DEVICE)

    def _exact_s0() -> torch.Tensor:
        acc = torch.zeros_like(mz[0].weight)
        with heavyball.pause_observation():
            for i in range(xz.shape[0]):
                mz.zero_grad(set_to_none=True)
                (mz(xz[i : i + 1]).square().mean() / xz.shape[0]).backward()
                acc.add_(mz[0].weight.grad.square())
        mz.zero_grad(set_to_none=True)
        return acc

    with heavyball.observe(mz, truegrad=True, snat=0.1, scaler=scaler_z):
        mz(xz).square().mean().backward()
        s0 = mz[0].weight.sum_grad_squared.clone()
        sn0_max = mz[0].weight.snat.abs().max().item()
        s0_max = s0.abs().max().item()
        unscaled_ok = s0_max > 1e-4 and sn0_max < 1e3
        assert unscaled_ok, f"unexpected initial GradScaler-attached stats: s0_max={s0_max:.3e} sn0_max={sn0_max:.3e}"
        opt_z.step()
        exact_1 = _exact_s0()
        mz.zero_grad(set_to_none=True)
        mz(xz).square().mean().backward()
        fresh_none = torch.allclose(mz[0].weight.sum_grad_squared, exact_1, rtol=1e-4, atol=1e-6)
        opt_z.step()
        exact_2 = _exact_s0()
        mz.zero_grad(set_to_none=False)
        mz(xz).square().mean().backward()
        fresh_zero = torch.allclose(mz[0].weight.sum_grad_squared, exact_2, rtol=1e-4, atol=1e-6)
        opt_z.step()
        mz.zero_grad(set_to_none=True)
        scaler_z.scale(mz(xz).square().mean()).backward()
        mz[0].weight.grad.fill_(float("inf"))
        scaler_z.step(opt_z)
        scaler_z.update()
        mz.zero_grad(set_to_none=True)
        scaler_z.scale(mz(xz).square().mean()).backward()
        scaler_z.step(opt_z)
        scaler_z.update()
    check(
        "model.zero_grad(True/False) + GradScaler forced-inf skip clears stale observe() stats",
        unscaled_ok and fresh_none and fresh_zero and all(torch.isfinite(p).all().item() for p in mz.parameters()),
    )

    # 4. Modal eval() checkpoint save/reload -> train() bit-exact continuation.
    for cls_name, cls in (("SFAdamW", heavyball.SFAdamW), ("SPlus", heavyball.SPlus)):
        torch.manual_seed(7)
        m_ref = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 8)).to(DEVICE, torch.bfloat16)
        o_ref = cls(m_ref.parameters(), lr=1e-3, storage_dtype="bfloat16+8", master_weights=True)
        xs = [torch.randn(4, 16, device=DEVICE, dtype=torch.bfloat16) for _ in range(4)]
        for i in range(2):
            o_ref.zero_grad(set_to_none=True)
            m_ref(xs[i]).float().square().mean().backward()
            o_ref.step()
        o_ref.eval()
        buf = io.BytesIO()
        torch.save({"m": m_ref.state_dict(), "o": o_ref.state_dict()}, buf)
        o_ref.train()
        for i in range(2, 4):
            o_ref.zero_grad(set_to_none=True)
            m_ref(xs[i]).float().square().mean().backward()
            o_ref.step()
        buf.seek(0)
        ckpt = torch.load(buf, weights_only=True)
        m_rel = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 8)).to(DEVICE, torch.bfloat16)
        m_rel.load_state_dict(ckpt["m"])
        o_rel = cls(m_rel.parameters(), lr=1e-3, storage_dtype="bfloat16+8", master_weights=True)
        o_rel.load_state_dict(ckpt["o"])
        o_rel.train()
        for i in range(2, 4):
            o_rel.zero_grad(set_to_none=True)
            m_rel(xs[i]).float().square().mean().backward()
            o_rel.step()
        exact = all(torch.equal(a, b) for a, b in zip(m_ref.parameters(), m_rel.parameters()))
        check(f"Modal eval() checkpoint reload -> train() bit-exact ({cls_name})", exact)

    # 5. observe() on an already-compiled-and-run nn.Sequential invalidates stale hook-free Dynamo cache.
    m_seq = nn.Sequential(nn.RMSNorm(16), nn.Linear(16, 32, bias=False), nn.GELU(), nn.Linear(32, 16, bias=False)).to(
        DEVICE
    )
    c_seq = torch.compile(m_seq)
    opt_seq = heavyball.AdamW(m_seq.parameters(), lr=1e-3)
    x_seq = torch.randn(2, 4, 16, device=DEVICE)
    c_seq(x_seq).sum().backward()
    opt_seq.step()
    opt_seq.zero_grad(set_to_none=True)
    with heavyball.observe(m_seq, truegrad=True, snat=0.1):
        c_seq(x_seq).sum().backward()
        obs_ok = all(
            getattr(p, "sum_grad_squared", None) is not None and getattr(p, "snat", None) is not None
            for p in m_seq.parameters()
        )
    check("observe() fires hooks on already-compiled-and-run nn.Sequential", obs_ok)

    # 6. Composable post=oblique / post=spel / pre=mano on mixed 0-D / 1-D / 2-D / 3-D params.
    from heavyball.matrix import mano as _mano

    for cname, kw in (
        ("post=oblique", dict(post=heavyball.oblique)),
        ("post=spel", dict(post=heavyball.spel)),
        ("pre=mano", dict(pre=_mano)),
    ):
        ps_mix = [
            nn.Parameter(torch.tensor(1.0, device=DEVICE)),
            nn.Parameter(torch.randn(8, device=DEVICE)),
            nn.Parameter(torch.randn(8, 6, device=DEVICE)),
            nn.Parameter(torch.randn(2, 4, 6, device=DEVICE)),
        ]
        opt_mix = heavyball.AdamW(ps_mix, lr=1e-2, **kw)
        for _ in range(2):
            for p_m in ps_mix:
                p_m.grad = torch.randn_like(p_m) * 0.1
            opt_mix.step()
        check(f"composable {cname} on 0D/1D/2D/3D params", all(torch.isfinite(p_m).all().item() for p_m in ps_mix))

    # 7. step_in_backward + CosineAnnealingLR emits zero spurious ordering warnings and rejects fp16 master_weights.
    m_bk = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 8)).to(DEVICE, torch.bfloat16)
    opt_bk = heavyball.AdamW(m_bk.parameters(), lr=1e-2, storage_dtype="bfloat16+8", master_weights=True)
    sched_bk = torch.optim.lr_scheduler.CosineAnnealingLR(opt_bk, T_max=4, eta_min=1e-4)
    x_bk = torch.randn(4, 16, device=DEVICE, dtype=torch.bfloat16)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with heavyball.step_in_backward(opt_bk):
            m_bk(x_bk).float().square().mean().backward()
            sched_bk.step()
            lr_after_1 = opt_bk.param_groups[0]["lr"]
            m_bk(x_bk).float().square().mean().backward()
            sched_bk.step()
            lr_after_2 = opt_bk.param_groups[0]["lr"]
    lr_warns = [str(w.message) for w in caught if "optimizer.step" in str(w.message)]
    check(
        "step_in_backward + CosineAnnealingLR zero warnings & advances LR",
        not lr_warns and lr_after_1 < 1e-2 and lr_after_2 < lr_after_1,
        f"warns={lr_warns} lr={lr_after_1:.5f}->{lr_after_2:.5f}",
    )

    # 8. SplitOpt & SAM eval() atomicity (no partial mutation) and add_param_group semantics.
    p_a = nn.Parameter(torch.ones(4, device=DEVICE))
    p_b = nn.Parameter(torch.ones(4, device=DEVICE))
    sp_m = heavyball.SplitOpt(
        [
            {"params": [p_a], "optimizer": heavyball.AdamW, "lr": 0.1},
            {"params": [p_b], "optimizer": heavyball.SFAdamW, "lr": 0.1},
        ]
    )
    p_a.grad, p_b.grad = torch.ones_like(p_a), torch.ones_like(p_b)
    sp_m.step()
    sp_m.eval()
    snap_a = p_a.detach().clone()
    p_a.grad, p_b.grad = torch.ones_like(p_a), torch.ones_like(p_b)
    sp_eval_raised = False
    try:
        sp_m.step()
    except RuntimeError:
        sp_eval_raised = True
    check(
        "SplitOpt[AdamW,SFAdamW] eval() rejects atomically without mutating AdamW",
        sp_eval_raised and torch.equal(p_a, snap_a),
    )

    p_c = nn.Parameter(torch.ones(4, device=DEVICE))
    sp_add = heavyball.SplitOpt([{"params": [p_c], "optimizer": heavyball.AdamW, "lr": 0.1}])
    p_d = nn.Parameter(torch.ones(4, device=DEVICE))
    missing_opt_rejected = False
    try:
        sp_add.add_param_group({"params": [p_d]})
    except ValueError:
        missing_opt_rejected = True
    sp_add.add_param_group({"params": [p_d], "optimizer": heavyball.SGD, "lr": 0.1, "beta": 0.0})
    snap_d = p_d.detach().clone()
    p_c.grad, p_d.grad = torch.ones_like(p_c), torch.ones_like(p_d)
    sp_add.step()
    check(
        "SplitOpt.add_param_group rejects missing optimizer & steps valid added group",
        missing_opt_rejected and not torch.equal(p_d, snap_d) and p_d in sp_add.state,
    )

    p_s1 = nn.Parameter(torch.ones(4, device=DEVICE))
    p_s2 = nn.Parameter(torch.ones(4, device=DEVICE))
    sam_add = heavyball.SAM(heavyball.SFAdamW([p_s1], lr=0.1), ball=0.05)
    sam_add.add_param_group({"params": [p_s2], "lr": 0.1})

    def _sam_cl() -> torch.Tensor:
        sam_add.zero_grad(set_to_none=True)
        ls = (p_s1.square() + p_s2.square()).sum()
        ls.backward()
        return ls

    snap_s2 = p_s2.detach().clone()
    sam_add.step(_sam_cl)
    sam_stepped_s2 = not torch.equal(p_s2, snap_s2)
    sam_add.eval()
    closure_ran = False

    def _sam_eval_cl() -> torch.Tensor:
        nonlocal closure_ran
        closure_ran = True
        return _sam_cl()

    sam_eval_raised = False
    try:
        sam_add.step(_sam_eval_cl)
    except RuntimeError:
        sam_eval_raised = True
    check(
        "SAM.add_param_group steps added group & SAM eval() raises before closure",
        sam_stepped_s2 and sam_eval_raised and not closure_ran,
    )

    # 9. Tied weights + model.zero_grad(True/False) 10-step stress + multi-layer act_ckpt observe oracle.
    class _TiedObsLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(16, 8)
            self.h1 = nn.Linear(8, 8, bias=False)
            self.h2 = nn.Linear(8, 8, bias=False)
            self.h2.weight = self.h1.weight
            self.head = nn.Linear(8, 16, bias=False)
            self.head.weight = self.emb.weight

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            return self.head(self.h2(F.gelu(self.h1(self.emb(idx)))))

    m_ti = _TiedObsLM().to(DEVICE)
    opt_ti = heavyball.AdamW(heavyball.snat_param_groups(m_ti, truegrad=True), lr=1e-3)
    toks_ti = torch.randint(0, 16, (4, 6), device=DEVICE)
    with heavyball.observe(m_ti, truegrad=True, snat=0.1):
        for step_i in range(10):
            m_ti.zero_grad(set_to_none=(step_i % 2 == 0))
            m_ti(toks_ti).square().mean().backward()
            opt_ti.step()
    check(
        "tied weights + model.zero_grad(True/False) 10 steps under observe(TG+SNAT)",
        all(torch.isfinite(p_t).all().item() for p_t in m_ti.parameters()),
    )

    # 10. Wave-3 first-principles regressions:
    # (a) SPlus.eval() at step == 0 (after init_state() or unstepped param) must preserve live weights, never zero them.
    torch.manual_seed(47)
    p_sp0 = nn.Parameter(torch.randn(8, 6, device=DEVICE, dtype=torch.bfloat16) * 0.5 + 1.0)
    p_sp1 = nn.Parameter(torch.randn(6, device=DEVICE, dtype=torch.bfloat16) * 0.5 - 1.0)
    snap_sp0, snap_sp1 = p_sp0.detach().clone(), p_sp1.detach().clone()
    opt_sp0 = heavyball.SPlus([p_sp0, p_sp1], lr=1e-2, master_weights=True)
    opt_sp0.init_state()
    opt_sp0.eval()
    sp0_eval_intact = torch.equal(p_sp0, snap_sp0) and torch.equal(p_sp1, snap_sp1)
    opt_sp0.train()
    sp0_train_intact = torch.equal(p_sp0, snap_sp0) and torch.equal(p_sp1, snap_sp1)
    # Step only p_sp0; p_sp1 stays at step == 0 and must remain untouched across eval()/train().
    p_sp0.grad = torch.randn_like(p_sp0) * 0.1
    opt_sp0.step()
    opt_sp0.eval()
    sp0_mixed_ok = torch.equal(p_sp1, snap_sp1) and not torch.equal(p_sp0, snap_sp0)
    opt_sp0.train()
    check(
        "SPlus.eval() preserves step==0 weights (init_state & unstepped branch)",
        sp0_eval_intact and sp0_train_intact and sp0_mixed_ok and torch.equal(p_sp1, snap_sp1),
    )

    # (b) step_in_backward asymmetric step followed by opt.step() must keep independent per-leaf clocks.
    torch.manual_seed(48)
    w_a0 = torch.randn(8, 8, device=DEVICE) * 0.3
    w_b0 = torch.randn(8, 8, device=DEVICE) * 0.3
    pa, pb = nn.Parameter(w_a0.clone()), nn.Parameter(w_b0.clone())
    ref_a, ref_b = nn.Parameter(w_a0.clone()), nn.Parameter(w_b0.clone())
    opt_ab = heavyball.AdamW([pa, pb], lr=5e-2, betas=(0.9, 0.99))
    opt_ra = heavyball.AdamW([ref_a], lr=5e-2, betas=(0.9, 0.99))
    opt_rb = heavyball.AdamW([ref_b], lr=5e-2, betas=(0.9, 0.99))
    g1a, g1b = torch.randn_like(w_a0), torch.randn_like(w_b0)
    pa.grad, pb.grad = g1a.clone(), g1b.clone()
    ref_a.grad, ref_b.grad = g1a.clone(), g1b.clone()
    opt_ab.step()
    opt_ra.step()
    opt_rb.step()
    opt_ab.zero_grad(set_to_none=True)
    # Asymmetric step_in_backward: only pa steps (step=2); pb stays at step=1.
    with heavyball.step_in_backward(opt_ab):
        (pa * g1a).sum().backward()
    ref_a.grad = g1a.clone()
    opt_ra.step()
    # Subsequent opt.step() with both grads must use step=3 for pa and step=2 for pb (NOT shared step=3!).
    g3a, g3b = torch.randn_like(w_a0), torch.randn_like(w_b0)
    pa.grad, pb.grad = g3a.clone(), g3b.clone()
    ref_a.grad, ref_b.grad = g3a.clone(), g3b.clone()
    opt_ab.step()
    opt_ra.step()
    opt_rb.step()
    clock_gap = max((pa - ref_a).abs().max().item(), (pb - ref_b).abs().max().item())
    check(
        "step_in_backward asymmetric step preserves independent per-leaf clocks for subsequent opt.step()",
        clock_gap <= 1e-6,
        f"gap={clock_gap:.2e}",
    )

    # (c) TrueGrad handles empty 0-token microbatches (e.g. inactive MoE experts) cleanly without amax crash.
    lin_e = nn.Linear(8, 6, device=DEVICE)
    emb_e = nn.Embedding(16, 8, device=DEVICE)
    conv_e = nn.Conv1d(8, 4, 3, padding=1, device=DEVICE)
    m_empty = nn.ModuleDict({"lin": lin_e, "emb": emb_e, "conv": conv_e})
    with heavyball.observe(m_empty, truegrad=True, snat=None):
        x0 = torch.empty(0, 8, device=DEVICE)
        idx0 = torch.empty(0, dtype=torch.long, device=DEVICE)
        c0 = torch.empty(0, 8, 5, device=DEVICE)
        loss_e = lin_e(x0).sum() + emb_e(idx0).sum() + conv_e(c0).sum()
        loss_e.backward()
    empty_ok = all(
        getattr(p, "sum_grad_squared", None) is not None and torch.equal(p.sum_grad_squared, torch.zeros_like(p))
        for p in m_empty.parameters()
    )
    check("TrueGrad handles 0-element microbatches cleanly", empty_ok)

    # (d) PSGDLRA handles empty param group, Adan validates 3-tuple betas cleanly, and NorMuon/Dion3 keep row_ms fp32.
    p_lra = nn.Parameter(torch.randn(8, 6, device=DEVICE))
    opt_lra = heavyball.PSGDLRA([{"params": []}, {"params": [p_lra]}], lr=1e-3)
    opt_lra.init_state()
    p_lra.grad = torch.randn_like(p_lra)
    opt_lra.step()
    adan_rejected = False
    try:
        heavyball.Adan([nn.Parameter(torch.randn(4, device=DEVICE))], lr=1e-3, betas=(0.9, 0.99))  # type: ignore[arg-type]
    except ValueError as err:
        adan_rejected = "invalid betas" in str(err)
    wide_ok = True
    for cls_w in (heavyball.NorMuon, heavyball.Dion3):
        pw = nn.Parameter(torch.randn(16, 2048, device=DEVICE, dtype=torch.float16) * 0.05)
        ow = cls_w([pw], lr=1e-2, storage_dtype="float16")
        pw.grad = torch.randn_like(pw) * 0.05
        ow.step()
        wide_ok &= (
            ow.state[pw]["row_ms"].dtype is torch.float32
            and torch.isfinite(pw).all().item()
            and (ow.state[pw]["row_ms"] > 0).any().item()
        )
    check(
        "PSGDLRA empty group, Adan betas validation, and NorMuon/Dion3 fp32 row_ms under float16",
        bool(torch.isfinite(p_lra).all().item()) and adan_rejected and wide_ok,
    )


def test_dist_realworld() -> None:
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_optimizer_state_dict,
        set_optimizer_state_dict,
    )
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import (
        FullyShardedDataParallel as FSDP1,
        MixedPrecisionPolicy,
        fully_shard,
    )
    from torch.nn.parallel import DistributedDataParallel as DDP

    rank = dist.get_rank()
    world = dist.get_world_size()
    mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("shard",))

    # 1. Legacy FSDP1 loud rejection (both use_orig_params=True and False).
    for use_orig in (True, False):
        m = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 16)).to(DEVICE)
        fsdp1 = FSDP1(m, use_orig_params=use_orig)
        rejected = False
        try:
            heavyball.PSGDKron(fsdp1.parameters(), lr=1e-3)
        except RuntimeError as err:
            rejected = "FSDP1" in str(err) and "FSDP2" in str(err)
        check(f"FSDP1 loud rejection (use_orig_params={use_orig})", rejected)
    dist.barrier()

    # 2. DCP cpu_offload AND lossless full_state_dict=True without init_state(), bit-exact across ALL ranks!
    for label, get_opts, set_opts in (
        ("cpu_offload", StateDictOptions(cpu_offload=True), StateDictOptions(cpu_offload=True)),
        (
            "full+cpu",
            StateDictOptions(full_state_dict=True, cpu_offload=True),
            StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
        ),
    ):
        for cfg_name, make_opt, obs_kw, is_sam in (
            (
                "PSGDKron_mw",
                lambda m: heavyball.PSGDKron(
                    m.parameters(), lr=1e-3, max_size_triangular=64, storage_dtype="bfloat16+8", master_weights=True
                ),
                None,
                False,
            ),
            (
                "PSGDNS4_bf16pdt",
                lambda m: heavyball.PSGDNS4(m.parameters(), lr=1e-3, precond_dtype=torch.bfloat16),
                None,
                False,
            ),
            ("Scion_mw", lambda m: heavyball.Scion(m.parameters(), lr=1e-3, master_weights=True), None, False),
            ("SPlus_mw", lambda m: heavyball.SPlus(m.parameters(), lr=1e-2, master_weights=True), None, False),
            (
                "AdamW_TRUEGRAD",
                lambda m: heavyball.AdamW(m.parameters(), lr=1e-3, second_moment=heavyball.TRUEGRAD),
                {"truegrad": True, "snat": None},
                False,
            ),
            (
                "SGD_SNAT",
                lambda m: heavyball.SGD(heavyball.snat_param_groups(m), lr=1e-3, beta=0.0),
                {"truegrad": False, "snat": 0.1},
                False,
            ),
            (
                "SplitOpt_Muon+AdamW",
                lambda m: heavyball.SplitOpt(
                    [
                        {
                            "params": [p for p in m.parameters() if p.ndim >= 2],
                            "optimizer": heavyball.MuonAdamW,
                            "lr": 1e-3,
                        },
                        {"params": [p for p in m.parameters() if p.ndim < 2], "optimizer": heavyball.AdamW, "lr": 1e-3},
                    ]
                ),
                None,
                False,
            ),
            ("SAM_AdamW", lambda m: heavyball.SAM(heavyball.AdamW(m.parameters(), lr=1e-3), ball=0.05), None, True),
        ):
            dt = torch.bfloat16 if "_mw" in cfg_name else torch.float32
            torch.manual_seed(11)
            m = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 16)).to(DEVICE, dt)
            fully_shard(m[0], mesh=mesh)
            fully_shard(m, mesh=mesh)
            h = heavyball.observe(m, **obs_kw) if obs_kw else None
            opt = make_opt(m)
            x = torch.randn(4, 32, device=DEVICE, dtype=dt)
            if is_sam:

                def cl(o: Any = opt, mod: nn.Module = m, inp: torch.Tensor = x) -> torch.Tensor:
                    o.zero_grad(set_to_none=True)
                    ls = mod(inp).float().square().mean()
                    ls.backward()
                    return ls

                opt.step(cl)
            else:
                m(x).float().square().mean().backward()
                opt.step()
            if cfg_name == "SPlus_mw":
                # Also exercise whole-leaf Modal eval()/train() with uint8 (*shape, 2) param.ecc under FSDP2!
                opt.eval()
                opt.train()
            if h is not None:
                h.remove()
            keys_before = [set(opt.state[p].keys()) for p in m.parameters()]
            sd = get_optimizer_state_dict(m, opt, options=get_opts)
            keys_unmutated = [set(opt.state[p].keys()) for p in m.parameters()] == keys_before

            m2 = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 16)).to(DEVICE, dt)
            fully_shard(m2[0], mesh=mesh)
            fully_shard(m2, mesh=mesh)
            with torch.no_grad():
                for p1, p2 in zip(m.parameters(), m2.parameters()):
                    p2.to_local().copy_(p1.to_local())
            h2 = heavyball.observe(m2, **obs_kw) if obs_kw else None
            opt2 = make_opt(m2)
            # No opt2.init_state() call — verifies automatic DCP _init_optim_state routing!
            set_optimizer_state_dict(m2, opt2, optim_state_dict=sd, options=set_opts)
            exact = keys_unmutated
            for p1, p2 in zip(m.parameters(), m2.parameters()):
                st1, st2 = opt.state[p1], opt2.state[p2]
                if set(st1.keys()) != set(st2.keys()):
                    exact = False
                    break
                for k in st1:
                    t1 = st1[k].to_local() if hasattr(st1[k], "to_local") else st1[k]
                    t2 = st2[k].to_local() if hasattr(st2[k], "to_local") else st2[k]
                    if t1.dtype != t2.dtype or not torch.equal(t1, t2):
                        exact = False
                        break
            if is_sam:

                def cl2(o: Any = opt2, mod: nn.Module = m2, inp: torch.Tensor = x) -> torch.Tensor:
                    o.zero_grad(set_to_none=True)
                    ls = mod(inp).float().square().mean()
                    ls.backward()
                    return ls

                opt2.step(cl2)
            else:
                m2(x).float().square().mean().backward()
                opt2.step()
            if h2 is not None:
                h2.remove()
            exact &= all(torch.isfinite(p.to_local()).all().item() for p in m2.parameters())
            ok_t = torch.tensor([int(exact)], device=DEVICE)
            dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
            check(f"FSDP2 DCP {label} {cfg_name} bit-exact without init_state()", bool(ok_t.item()))
            dist.barrier()

    # 3. LoRA frozen-backbone DCP round-trip without init_state().
    torch.manual_seed(13)
    m_lo = _RealLM(layers=1, d=64, vocab=129, freeze_backbone=True).to(DEVICE, torch.bfloat16)
    fully_shard(m_lo.blocks[0], mesh=mesh)
    fully_shard(m_lo, mesh=mesh)
    opt_lo = heavyball.PSGDKron(m_lo.parameters(), lr=1e-3, max_size_triangular=64, master_weights=True)
    toks_lo = torch.randint(0, 129, (4, 16), device=DEVICE)
    lg = m_lo(toks_lo[:, :-1]).float()
    F.cross_entropy(lg.reshape(-1, lg.shape[-1]), toks_lo[:, 1:].reshape(-1)).backward()
    opt_lo.step()
    opts_cpu = StateDictOptions(cpu_offload=True)
    sd_lo = get_optimizer_state_dict(m_lo, opt_lo, options=opts_cpu)
    m_lo2 = _RealLM(layers=1, d=64, vocab=129, freeze_backbone=True).to(DEVICE, torch.bfloat16)
    fully_shard(m_lo2.blocks[0], mesh=mesh)
    fully_shard(m_lo2, mesh=mesh)
    opt_lo2 = heavyball.PSGDKron(m_lo2.parameters(), lr=1e-3, max_size_triangular=64, master_weights=True)
    set_optimizer_state_dict(m_lo2, opt_lo2, optim_state_dict=sd_lo, options=opts_cpu)
    lg2 = m_lo2(toks_lo[:, :-1]).float()
    F.cross_entropy(lg2.reshape(-1, lg2.shape[-1]), toks_lo[:, 1:].reshape(-1)).backward()
    opt_lo2.step()
    lo_ok = all(torch.isfinite(p.to_local()).all().item() for p in m_lo2.parameters())
    check("FSDP2 DCP LoRA frozen-backbone round-trip without init_state()", lo_ok)
    dist.barrier()

    # 4. FSDP2 MixedPrecisionPolicy + tied weights + odd vocab=513 on PSGDNS4 and PSGDKron.
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for opt_name, make_mp in (
        ("PSGDKron", lambda m: heavyball.PSGDKron(m.parameters(), lr=1e-3, max_size_triangular=128)),
        ("PSGDNS4", lambda m: heavyball.PSGDNS4(m.parameters(), lr=1e-3)),
    ):
        torch.manual_seed(17)
        m_mp = _RealLM(layers=2, d=64, vocab=513, tied=True).to(DEVICE)
        for blk in m_mp.blocks:
            fully_shard(blk, mesh=mesh, mp_policy=mp)
        fully_shard(m_mp, mesh=mesh, mp_policy=mp)
        opt_mp = make_mp(m_mp)
        toks = torch.randint(0, 513, (4, 16), device=DEVICE, generator=torch.Generator(DEVICE).manual_seed(rank))
        for _ in range(3):
            opt_mp.zero_grad(set_to_none=True)
            lg = m_mp(toks[:, :-1]).float()
            F.cross_entropy(lg.reshape(-1, lg.shape[-1]), toks[:, 1:].reshape(-1)).backward()
            opt_mp.step()
        ok_mp = all(torch.isfinite(p.to_local()).all().item() for p in m_mp.parameters())
        check(f"FSDP2 MixedPrecisionPolicy + tied vocab=513 ({opt_name})", ok_mp)
    dist.barrier()

    # 5. PyTorch DDP replica parity for PSGDKron and AdamW(TRUEGRAD).
    for opt_name, make_ddp, obs_kw in (
        ("PSGDKron", lambda m: heavyball.PSGDKron(m.parameters(), lr=1e-3, max_size_triangular=128), None),
        (
            "AdamW_TRUEGRAD",
            lambda m: heavyball.AdamW(m.parameters(), lr=1e-3, second_moment=heavyball.TRUEGRAD),
            {"truegrad": True, "snat": None},
        ),
    ):
        torch.manual_seed(19)
        raw = _RealLM(layers=2, d=64, vocab=129).to(DEVICE)
        ddp = DDP(raw, device_ids=[int(os.environ["LOCAL_RANK"])])
        h = heavyball.observe(raw, **obs_kw) if obs_kw else None
        opt_d = make_ddp(ddp)
        toks = torch.randint(0, 129, (4, 16), device=DEVICE, generator=torch.Generator(DEVICE).manual_seed(rank))
        for _ in range(3):
            opt_d.zero_grad(set_to_none=True)
            lg = ddp(toks[:, :-1])
            F.cross_entropy(lg.reshape(-1, lg.shape[-1]), toks[:, 1:].reshape(-1)).backward()
            opt_d.step()
        if h is not None:
            h.remove()
        max_diff = 0.0
        for p in raw.parameters():
            r0 = p.detach().clone()
            dist.broadcast(r0, src=0)
            max_diff = max(max_diff, (p.detach() - r0).abs().max().item())
        check(f"DDP replica parity ({opt_name})", max_diff <= 1e-6, f"max_diff={max_diff:.2e}")
    dist.barrier()

    # 6. HSDP 2x2 full_state_dict + broadcast_from_rank0 (non-rank0 empty dict) & cross-world 4->1 load without init_state().
    from torch.distributed.checkpoint.state_dict import get_model_state_dict, set_model_state_dict

    if world == 4:
        hsdp_mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("replicate", "shard"))
        for cfg_name, make_opt in (
            (
                "PSGDKron_mw",
                lambda m: heavyball.PSGDKron(
                    m.parameters(), lr=1e-3, max_size_triangular=64, storage_dtype="bfloat16+8", master_weights=True
                ),
            ),
            (
                "SOAP_mw",
                lambda m: heavyball.SOAP(
                    m.parameters(),
                    lr=1e-3,
                    max_precond_dim=64,
                    precondition_frequency=2,
                    storage_dtype="bfloat16+8",
                    master_weights=True,
                ),
            ),
            (
                "SPlus_mw",
                lambda m: heavyball.SPlus(m.parameters(), lr=1e-2, storage_dtype="bfloat16+8", master_weights=True),
            ),
        ):
            torch.manual_seed(23)
            m_h = _RealLM(layers=2, d=64, vocab=129).to(DEVICE, torch.bfloat16)
            for blk in m_h.blocks:
                fully_shard(blk, mesh=hsdp_mesh)
            fully_shard(m_h, mesh=hsdp_mesh)
            o_h = make_opt(m_h)
            toks_h = [
                torch.randint(0, 129, (2, 16), device=DEVICE, generator=torch.Generator(DEVICE).manual_seed(300 + s))
                for s in range(4)
            ]
            for s in range(2):
                o_h.zero_grad(set_to_none=True)
                lg = m_h(toks_h[s][:, :-1]).float()
                F.cross_entropy(lg.reshape(-1, lg.shape[-1]), toks_h[s][:, 1:].reshape(-1)).backward()
                o_h.step()
            save_o = StateDictOptions(full_state_dict=True, cpu_offload=True)
            m_sd = get_model_state_dict(m_h, options=save_o)
            o_sd = get_optimizer_state_dict(m_h, o_h, options=save_o)
            # PyTorch set_model_state_dict mutates its input dict in place (replacing CPU tensors with DTensors).
            m_sd_plain = {k: v.clone() for k, v in m_sd.items()} if rank == 0 else {}
            o_sd_plain = (
                {
                    "state": {
                        k: {sk: (sv.clone() if isinstance(sv, torch.Tensor) else sv) for sk, sv in st.items()}
                        for k, st in o_sd["state"].items()
                    },
                    "param_groups": [dict(g) for g in o_sd["param_groups"]],
                }
                if rank == 0
                else {}
            )

            # Reload into fresh HSDP 2x2 with non-rank-0 empty dicts + broadcast_from_rank0=True
            torch.manual_seed(99)
            m_h2 = _RealLM(layers=2, d=64, vocab=129).to(DEVICE, torch.bfloat16)
            for blk in m_h2.blocks:
                fully_shard(blk, mesh=hsdp_mesh)
            fully_shard(m_h2, mesh=hsdp_mesh)
            o_h2 = make_opt(m_h2)
            load_o = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True)
            set_model_state_dict(m_h2, m_sd if rank == 0 else {}, options=load_o)
            set_optimizer_state_dict(m_h2, o_h2, optim_state_dict=o_sd if rank == 0 else {}, options=load_o)

            for s in range(2, 4):
                for mm, oo in ((m_h, o_h), (m_h2, o_h2)):
                    oo.zero_grad(set_to_none=True)
                    lg = mm(toks_h[s][:, :-1]).float()
                    F.cross_entropy(lg.reshape(-1, lg.shape[-1]), toks_h[s][:, 1:].reshape(-1)).backward()
                    oo.step()
            gap_h = max(
                (p1.full_tensor().float() - p2.full_tensor().float()).abs().max().item()
                for p1, p2 in zip(m_h.parameters(), m_h2.parameters())
            )
            ok_h = torch.tensor([int(gap_h == 0.0)], device=DEVICE)
            dist.all_reduce(ok_h, op=dist.ReduceOp.MIN)
            check(
                f"HSDP2x2 full_state_dict+broadcast_from_rank0 {cfg_name} bit-exact",
                bool(ok_h.item()),
                f"gap={gap_h:.2e}",
            )

            # Cross-world 4->1 (plain non-FSDP nn.Module): every rank enters DCP together with broadcast_from_rank0=True.
            ref_final = get_model_state_dict(m_h, options=save_o)
            m_1 = _RealLM(layers=2, d=64, vocab=129).to(DEVICE, torch.bfloat16)
            o_1 = make_opt(m_1)
            set_model_state_dict(m_1, m_sd_plain, options=load_o)
            set_optimizer_state_dict(m_1, o_1, optim_state_dict=o_sd_plain, options=load_o)
            for s in range(2, 4):
                o_1.zero_grad(set_to_none=True)
                lg = m_1(toks_h[s][:, :-1]).float()
                F.cross_entropy(lg.reshape(-1, lg.shape[-1]), toks_h[s][:, 1:].reshape(-1)).backward()
                o_1.step()
            if rank == 0:
                gap_1 = max(
                    (m_1.state_dict()[k].detach().cpu().float() - ref_final[k].float()).abs().max().item()
                    for k in ref_final
                )
                check(f"cross-world full_state_dict 4->plain {cfg_name}", gap_1 <= 1e-2, f"gap={gap_1:.3e}")
            dist.barrier()

    # 7. FSDP2 + compile(blocks) + act_ckpt + grad_accum(no_sync) + empty 1-D shard + observe(TG+SNAT) (after & before fully_shard).
    from torch.utils.checkpoint import checkpoint

    class _SeamLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(129, 64)
            self.blocks = nn.ModuleList(
                nn.Sequential(nn.RMSNorm(64), nn.Linear(64, 128, bias=False), nn.GELU(), nn.Linear(128, 64, bias=False))
                for _ in range(2)
            )
            self.head = nn.Linear(64, 129, bias=False)
            self.scale = nn.Parameter(torch.ones(1))

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            x = self.embed(idx)
            for blk in self.blocks:
                x = x + checkpoint(blk, x, use_reentrant=False)
            return self.head(x) * self.scale

    # First run a compiled non-observed model so stale hook-free Dynamo cache exists before observe() attaches.
    m_warm = _SeamLM().to(DEVICE, torch.bfloat16)
    for i in range(len(m_warm.blocks)):
        m_warm.blocks[i] = torch.compile(m_warm.blocks[i])
        fully_shard(m_warm.blocks[i], mesh=mesh)
    fully_shard(m_warm, mesh=mesh)
    toks_s = torch.randint(0, 129, (2, 16), device=DEVICE)
    lg_w = m_warm(toks_s[:, :-1]).float()
    F.cross_entropy(lg_w.reshape(-1, 129), toks_s[:, 1:].reshape(-1)).backward()
    del m_warm

    for obs_order in ("after_fsdp", "before_fsdp"):
        torch.manual_seed(29)
        m_s = _SeamLM().to(DEVICE, torch.bfloat16)
        h_s = (
            heavyball.observe(m_s, truegrad=True, snat=0.1, snat_abs_damping=1e-4)
            if obs_order == "before_fsdp"
            else None
        )
        for i in range(len(m_s.blocks)):
            m_s.blocks[i] = torch.compile(m_s.blocks[i])
            fully_shard(m_s.blocks[i], mesh=mesh)
        fully_shard(m_s, mesh=mesh)
        if obs_order == "after_fsdp":
            h_s = heavyball.observe(m_s, truegrad=True, snat=0.1, snat_abs_damping=1e-4)
        assert h_s is not None
        with h_s:
            opt_s = heavyball.AdamW(
                heavyball.snat_param_groups(m_s, truegrad=True),
                lr=1e-3,
                storage_dtype="bfloat16+8",
                master_weights=True,
            )
            for _ in range(2):
                opt_s.zero_grad(set_to_none=True)
                lg = m_s(toks_s[:, :-1]).float()
                F.cross_entropy(lg.reshape(-1, 129), toks_s[:, 1:].reshape(-1)).backward()
                opt_s.step()
        fin_s = torch.tensor(
            [int(all(torch.isfinite(p.to_local()).all().item() for p in m_s.parameters()))], device=DEVICE
        )
        dist.all_reduce(fin_s, op=dist.ReduceOp.MIN)
        check(f"FSDP2+compile(blocks)+act_ckpt+empty_shard+observe(TG+SNAT) ({obs_order})", bool(fin_s.item()))
    dist.barrier()

    # 8. FSDP2 Modal eval() -> torch.no_grad() forward -> train() must reshard stale root/ZeRO-2 buffers!
    for reshard_after in (True, False):
        for cls_name, make_mod in (
            (
                "SFAdamW",
                lambda m: heavyball.SFAdamW(m.parameters(), lr=1e-2, storage_dtype="bfloat16+8", master_weights=True),
            ),
            (
                "SPlus",
                lambda m: heavyball.SPlus(m.parameters(), lr=1e-2, storage_dtype="bfloat16+8", master_weights=True),
            ),
        ):
            torch.manual_seed(31)
            m_ev = _RealLM(layers=1, d=32, vocab=64, tied=True).to(DEVICE, torch.bfloat16)
            for blk in m_ev.blocks:
                fully_shard(blk, mesh=mesh, reshard_after_forward=reshard_after)
            fully_shard(m_ev, mesh=mesh, reshard_after_forward=reshard_after)
            o_ev = make_mod(m_ev)
            toks_ev = torch.randint(0, 64, (2, 8), device=DEVICE)
            for _ in range(3):
                o_ev.zero_grad(set_to_none=True)
                lg = m_ev(toks_ev[:, :-1]).float()
                F.cross_entropy(lg.reshape(-1, 64), toks_ev[:, 1:].reshape(-1)).backward()
                o_ev.step()
            # Standard validation cycle: eval() -> no_grad() forward -> train() -> next training forward!
            o_ev.eval()
            m_ev.eval()
            with torch.no_grad():
                out_eval = m_ev(toks_ev[:, :-1]).float()
            m_ev.train()
            o_ev.train()
            all_dtensor = all(hasattr(p, "to_local") for p in m_ev.parameters())
            out_after_train = m_ev(toks_ev[:, :-1]).float()
            m_ev.reshard()
            for blk in m_ev.blocks:
                blk.reshard()
            out_fresh_train = m_ev(toks_ev[:, :-1]).float()
            diff_fresh = (out_after_train - out_fresh_train).abs().max().item()
            diff_eval = (out_after_train - out_eval).abs().max().item()
            ok_ev = torch.tensor([int(all_dtensor and diff_fresh == 0.0 and diff_eval > 0.0)], device=DEVICE)
            dist.all_reduce(ok_ev, op=dist.ReduceOp.MIN)
            check(
                f"FSDP2 Modal eval()->no_grad()->train() reshards stale buffers ({cls_name}, reshard={reshard_after})",
                bool(ok_ev.item()),
                f"dtensor={all_dtensor} diff_fresh={diff_fresh:.2e} diff_eval={diff_eval:.2e}",
            )
    dist.barrier()

    # 9. FSDP2 Modal (SFAdamW + SPlus) eval() + DCP full_state_dict=True reload -> train() must be bit-exact.
    for cls_name, cls in (("SFAdamW", heavyball.SFAdamW), ("SPlus", heavyball.SPlus)):
        torch.manual_seed(37)
        m_sp1 = nn.Sequential(nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 8)).to(DEVICE, torch.bfloat16)
        fully_shard(m_sp1[0], mesh=mesh)
        fully_shard(m_sp1, mesh=mesh)
        o_sp1 = cls(m_sp1.parameters(), lr=1e-2, storage_dtype="bfloat16+8", master_weights=True)
        xs_sp = [
            torch.randn(
                4, 16, device=DEVICE, dtype=torch.bfloat16, generator=torch.Generator(DEVICE).manual_seed(400 + i)
            )
            for i in range(4)
        ]
        for i in range(2):
            o_sp1.zero_grad(set_to_none=True)
            m_sp1(xs_sp[i]).float().square().mean().backward()
            o_sp1.step()
        o_sp1.eval()
        sp_save = StateDictOptions(full_state_dict=True, cpu_offload=True)
        sp_msd = get_model_state_dict(m_sp1, options=sp_save)
        sp_osd = get_optimizer_state_dict(m_sp1, o_sp1, options=sp_save)
        o_sp1.train()
        for i in range(2, 4):
            o_sp1.zero_grad(set_to_none=True)
            m_sp1(xs_sp[i]).float().square().mean().backward()
            o_sp1.step()
        torch.manual_seed(199)
        m_sp2 = nn.Sequential(nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 8)).to(DEVICE, torch.bfloat16)
        fully_shard(m_sp2[0], mesh=mesh)
        fully_shard(m_sp2, mesh=mesh)
        o_sp2 = cls(m_sp2.parameters(), lr=1e-2, storage_dtype="bfloat16+8", master_weights=True)
        sp_load = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True)
        set_model_state_dict(m_sp2, sp_msd if rank == 0 else {}, options=sp_load)
        set_optimizer_state_dict(m_sp2, o_sp2, optim_state_dict=sp_osd if rank == 0 else {}, options=sp_load)
        o_sp2.train()
        for i in range(2, 4):
            o_sp2.zero_grad(set_to_none=True)
            m_sp2(xs_sp[i]).float().square().mean().backward()
            o_sp2.step()
        sp_gap = max(
            (a.full_tensor().float() - b.full_tensor().float()).abs().max().item()
            for a, b in zip(m_sp1.parameters(), m_sp2.parameters())
        )
        sp_ok = torch.tensor([int(sp_gap == 0.0)], device=DEVICE)
        dist.all_reduce(sp_ok, op=dist.ReduceOp.MIN)
        check(
            f"FSDP2 {cls_name} eval() DCP full_state_dict reload -> train() bit-exact",
            bool(sp_ok.item()),
            f"gap={sp_gap:.2e}",
        )
    dist.barrier()

    # 10. FSDP2 step_in_backward + CosineAnnealingLR matches opt.step() bit-for-bit with zero warnings.
    torch.manual_seed(41)
    m_ref_sb = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 8)).to(DEVICE, torch.bfloat16)
    m_sb = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 8)).to(DEVICE, torch.bfloat16)
    m_sb.load_state_dict(m_ref_sb.state_dict())
    for mod_sb in (m_ref_sb, m_sb):
        fully_shard(mod_sb[0], mesh=mesh)
        fully_shard(mod_sb, mesh=mesh)
    o_ref_sb = heavyball.AdamW(
        m_ref_sb.parameters(), lr=1e-2, storage_dtype="bfloat16+8", master_weights=True, caution=True
    )
    o_sb = heavyball.AdamW(m_sb.parameters(), lr=1e-2, storage_dtype="bfloat16+8", master_weights=True, caution=True)
    sc_ref = torch.optim.lr_scheduler.CosineAnnealingLR(o_ref_sb, T_max=5)
    sc_sb = torch.optim.lr_scheduler.CosineAnnealingLR(o_sb, T_max=5)
    with warnings.catch_warnings(record=True) as sb_caught:
        warnings.simplefilter("always")
        with heavyball.step_in_backward(o_sb):
            for s in range(3):
                x_sb = torch.randn(
                    4,
                    16,
                    device=DEVICE,
                    dtype=torch.bfloat16,
                    generator=torch.Generator(DEVICE).manual_seed(500 + s + rank),
                )
                o_ref_sb.zero_grad(set_to_none=True)
                m_ref_sb(x_sb).float().square().mean().backward()
                o_ref_sb.step()
                sc_ref.step()
                m_sb(x_sb).float().square().mean().backward()
                sc_sb.step()
    sb_warns = [str(w.message) for w in sb_caught if "optimizer.step" in str(w.message)]
    sb_freed = all(p.grad is None for p in m_sb.parameters())
    sb_gap = max(
        (a.full_tensor().float() - b.full_tensor().float()).abs().max().item()
        for a, b in zip(m_ref_sb.parameters(), m_sb.parameters())
    )
    sb_ok = torch.tensor([int(not sb_warns and sb_freed and sb_gap == 0.0)], device=DEVICE)
    dist.all_reduce(sb_ok, op=dist.ReduceOp.MIN)
    check(
        "FSDP2 step_in_backward + CosineAnnealingLR matches opt.step() bit-exact",
        bool(sb_ok.item()),
        f"warns={len(sb_warns)} freed={sb_freed} gap={sb_gap:.2e}",
    )
    dist.barrier()

    # 11. FSDP2 observe(TG+SNAT) + model.zero_grad(set_to_none=True & False) + un-cleared SNAT still raises loudly.
    torch.manual_seed(43)
    m_mz = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 8)).to(DEVICE)
    fully_shard(m_mz[0], mesh=mesh)
    fully_shard(m_mz, mesh=mesh)
    o_mz = heavyball.AdamW(heavyball.snat_param_groups(m_mz, truegrad=True), lr=1e-3)
    x_mz = torch.randn(4, 16, device=DEVICE)
    mz_ok = True
    snat_unzeroed_raised = False
    with heavyball.observe(m_mz, truegrad=True, snat=0.1):
        for set_none in (True, True, False, False, True, False):
            m_mz.zero_grad(set_to_none=set_none)
            m_mz(x_mz).square().mean().backward()
            o_mz.step()
        mz_ok = all(torch.isfinite(p.to_local()).all().item() for p in m_mz.parameters())
        # Without zero_grad(), a second backward MUST still raise loudly on SNAT!
        try:
            m_mz(x_mz).square().mean().backward()
        except RuntimeError as exc:
            snat_unzeroed_raised = "SNAT cannot accumulate" in str(exc)
    mz_flag = torch.tensor([int(mz_ok and snat_unzeroed_raised)], device=DEVICE)
    dist.all_reduce(mz_flag, op=dist.ReduceOp.MIN)
    check(
        "FSDP2 observe(TG+SNAT) + model.zero_grad(True/False) & un-cleared SNAT rejection",
        bool(mz_flag.item()),
        f"finite={mz_ok} unzeroed_raised={snat_unzeroed_raised}",
    )
    dist.barrier()

    # 12. Wave-3 distributed regressions: Scion on 2D FSDP2+TP (_StridedShard) + uneven shard,
    # AllGatherExchange (cross_layer_sharding=False) on mixed 1D+2D mesh, and SPlus init_state()->eval() parity.
    if world == 4:
        from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

        mesh_2d = init_device_mesh("cuda", (2, 2), mesh_dim_names=("dp", "tp"))

        class _Mix2D(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(16, 8)
                self.fc1 = nn.Linear(8, 16, bias=False)
                self.fc2 = nn.Linear(16, 8, bias=False)
                self.odd = nn.Parameter(torch.randn(3, 8))

            def forward(self, idx: torch.Tensor) -> torch.Tensor:
                x = self.emb(idx)
                return self.fc2(F.gelu(self.fc1(x))) + self.odd.sum() * 0.0

        torch.manual_seed(53)
        m_sc = _Mix2D().to(DEVICE)
        parallelize_module(m_sc, mesh_2d["tp"], {"fc1": ColwiseParallel(), "fc2": RowwiseParallel()})
        fully_shard(m_sc.fc1, mesh=mesh_2d["dp"])
        fully_shard(m_sc.fc2, mesh=mesh_2d["dp"])
        fully_shard(m_sc, mesh=mesh_2d["dp"])
        opt_sc = heavyball.Scion(m_sc.parameters(), lr=1e-2, scale=0.5)
        toks_2d = torch.randint(0, 16, (2, 4), device=DEVICE)
        for _ in range(2):
            opt_sc.zero_grad(set_to_none=True)
            m_sc(toks_2d).square().mean().backward()
            opt_sc.step()
        sc_ok = torch.tensor(
            [int(all(torch.isfinite(p.to_local()).all().item() for p in m_sc.parameters()))], device=DEVICE
        )
        dist.all_reduce(sc_ok, op=dist.ReduceOp.MIN)
        check("Scion on 2D FSDP2+TP (_StridedShard) + uneven/empty shard", bool(sc_ok.item()))

        # Mixed 1D world-4 + 1D sub-mesh (dp=2) under cross_layer_sharding=False (AllGatherExchange ordering).
        class _MixedMeshNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.sub = nn.Linear(8, 8, bias=False)
                self.full = nn.Linear(8, 8, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.full(F.gelu(self.sub(x)))

        torch.manual_seed(55)
        m_ag = _MixedMeshNet().to(DEVICE)
        fully_shard(m_ag.sub, mesh=mesh_2d["dp"])
        fully_shard(m_ag.full, mesh=mesh)
        opt_ag = heavyball.SOAP(
            m_ag.parameters(), lr=1e-2, max_precond_dim=16, precondition_frequency=2, cross_layer_sharding=False
        )
        x_ag = torch.randn(4, 8, device=DEVICE)
        for _ in range(2):
            opt_ag.zero_grad(set_to_none=True)
            m_ag(x_ag).square().mean().backward()
            opt_ag.step()
        ag_ok = torch.tensor(
            [int(all(torch.isfinite(p.to_local()).all().item() for p in m_ag.parameters()))], device=DEVICE
        )
        dist.all_reduce(ag_ok, op=dist.ReduceOp.MIN)
        check("AllGatherExchange (cross_layer_sharding=False) on mixed world-4 + sub-mesh", bool(ag_ok.item()))

        # Distributed SPlus init_state() -> eval() -> train() must preserve weights bit-exact.
        torch.manual_seed(57)
        m_sp0 = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 8)).to(DEVICE, torch.bfloat16)
        fully_shard(m_sp0[0], mesh=mesh)
        fully_shard(m_sp0, mesh=mesh)
        snaps_d = [p.to_local().detach().clone() for p in m_sp0.parameters()]
        o_sp0 = heavyball.SPlus(m_sp0.parameters(), lr=1e-2, master_weights=True)
        o_sp0.init_state()
        o_sp0.eval()
        eq_eval = all(torch.equal(p.to_local(), s) for p, s in zip(m_sp0.parameters(), snaps_d))
        o_sp0.train()
        eq_train = all(torch.equal(p.to_local(), s) for p, s in zip(m_sp0.parameters(), snaps_d))
        sp0_d_ok = torch.tensor([int(eq_eval and eq_train)], device=DEVICE)
        dist.all_reduce(sp0_d_ok, op=dist.ReduceOp.MIN)
        check("FSDP2 SPlus init_state()->eval()->train() preserves step==0 weights", bool(sp0_d_ok.item()))
        dist.barrier()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("single", "dist"), default="single")
    args = parser.parse_args()
    started = time.monotonic()
    assert torch.cuda.is_available(), "CUDA required"
    if args.mode == "single":
        for fn in (
            test_single_serialization_and_ergonomics,
            test_single_odd_shapes_tied_lora_scaler_conv3d,
            test_single_wave2_regressions,
        ):
            try:
                fn()
            except Exception as exc:
                traceback.print_exc()
                check(fn.__name__, False, f"{type(exc).__name__}: {exc}")
        passed = sum(RESULTS)
        total = len(RESULTS)
        print(
            f"SUMMARY passed={passed} failed={total - passed} total={total} skipped=0 "
            f"device={torch.cuda.get_device_name()} torch={torch.__version__} mode={heavyball.MODE} "
            f"wall_s={time.monotonic() - started:.3f}",
            flush=True,
        )
        sys.exit(0 if all(RESULTS) else 1)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        test_dist_realworld()
        dist.barrier()
        passed = sum(RESULTS)
        total = len(RESULTS)
        if dist.get_rank() == 0:
            print(
                f"SUMMARY passed={passed} failed={total - passed} total={total} skipped=0 "
                f"device={torch.cuda.get_device_name()} torch={torch.__version__} mode={heavyball.MODE} "
                f"wall_s={time.monotonic() - started:.3f}",
                flush=True,
            )
        rc = 0 if all(RESULTS) else 1
    finally:
        dist.destroy_process_group()
    sys.exit(rc)


if __name__ == "__main__":
    main()
