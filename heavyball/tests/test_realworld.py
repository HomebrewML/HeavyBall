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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("single", "dist"), default="single")
    args = parser.parse_args()
    started = time.monotonic()
    assert torch.cuda.is_available(), "CUDA required"
    if args.mode == "single":
        for fn in (test_single_serialization_and_ergonomics, test_single_odd_shapes_tied_lora_scaler_conv3d):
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
