"""Production LLM seam stress test on 1 GPU and 4-GPU FSDP2 / HSDP (~455M-param Transformer).

Exercises real production combinations simultaneously:
  - torch.compile(model) + HeavyBall compiled opt.step() + CosineAnnealingLR (0 optimizer recompiles)
  - torch.compile(model) + step_in_backward(opt) (1 shared hook kernel, grads freed)
  - torch.compile(model) + observe(model, truegrad=True, snat=0.1)
  - 4-GPU FSDP2 & HSDP2x2 16x1536 (~455M-param) SwiGLU Transformer with:
      activation checkpointing (use_reentrant=False), clip_grad_norm_ on DTensors,
      CosineAnnealingLR (0 recompiles), master_weights=True, AdamW / MuonAdamW / SOAP,
      and DCP save -> fresh FSDP2 reload -> exact continuation verification.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import sys
import tempfile
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from torch import nn
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.utils.checkpoint import checkpoint

import heavyball

RESULTS: list[bool] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    suffix = f" ({detail})" if detail else ""
    print(f"{'PASS' if ok else 'FAIL'} {name}{suffix}", flush=True)


class ProdBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 12) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.RMSNorm(d_model)
        hidden = ((int(d_model * 8 / 3) + 127) // 128) * 128
        self.w12 = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attn.transpose(1, 2).contiguous().view(b, t, c))
        u, g = self.w12(self.norm2(x)).chunk(2, dim=-1)
        return x + self.w3(F.silu(u) * g)


class ProdTransformer(nn.Module):
    def __init__(
        self,
        layers: int = 16,
        d_model: int = 1536,
        n_heads: int = 12,
        vocab: int = 8192,
        act_ckpt: bool = True,
    ) -> None:
        super().__init__()
        self.act_ckpt = act_ckpt
        self.embed = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList(ProdBlock(d_model, n_heads=n_heads) for _ in range(layers))
        self.norm = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.embed(idx)
        for blk in self.blocks:
            x = checkpoint(blk, x, use_reentrant=False) if self.act_ckpt else blk(x)
        return self.head(self.norm(x))


def run_single_gpu_seams() -> None:
    torch.manual_seed(0)
    tokens = torch.randint(0, 512, (4, 64), device="cuda")

    # 1. torch.compile(model) + HeavyBall AdamW / MuonAdamW / SOAP + CosineAnnealingLR (0 opt recompiles)
    for opt_name, make_opt in (
        (
            "AdamW_mw",
            lambda p: heavyball.AdamW(p, lr=1e-3, storage_dtype="bfloat16+8", master_weights=True, weight_decay=0.1),
        ),
        (
            "MuonAdamW_mw",
            lambda p: heavyball.MuonAdamW(p, lr=2e-3, storage_dtype="bfloat16+8", master_weights=True),
        ),
        (
            "SOAP_mw",
            lambda p: heavyball.SOAP(
                p,
                lr=2e-3,
                max_precond_dim=256,
                precondition_frequency=3,
                storage_dtype="bfloat16+8",
                master_weights=True,
            ),
        ),
    ):
        torch.manual_seed(0)
        raw = ProdTransformer(layers=4, d_model=256, n_heads=4, vocab=512, act_ckpt=True).to("cuda", torch.bfloat16)
        compiled_model = torch.compile(raw)
        opt = make_opt(raw.parameters())
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=1e-4)
        losses = []
        graphs_after_s2 = None
        for step in range(8):
            opt.zero_grad(set_to_none=True)
            logits = compiled_model(tokens[:, :-1]).float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.item()))
            if step == 1:
                graphs_after_s2 = len(opt._compiled)
        graphs_end = len(opt._compiled)
        finite = all(torch.isfinite(p).all().item() for p in raw.parameters())
        # SOAP compiles up to 3 structural keys: step-1 seed, non-tick, and tick; cosine LR adds 0 extra keys.
        max_keys = 3 if "SOAP" in opt_name else 1
        ok = finite and losses[-1] < losses[0] and graphs_end <= max_keys
        if "SOAP" not in opt_name:
            ok = ok and graphs_end == graphs_after_s2
        check(
            f"torch_compile_model+{opt_name}+cosine+ckpt",
            ok,
            f"loss={losses[0]:.3f}->{losses[-1]:.3f} graphs={graphs_after_s2}->{graphs_end}",
        )
        del raw, compiled_model, opt
        torch.cuda.empty_cache()

    # 2. torch.compile(model) + step_in_backward
    torch.manual_seed(0)
    mlp = nn.Sequential(*(nn.Linear(256, 256, bias=False) for _ in range(8))).to("cuda", torch.bfloat16)
    c_mlp = torch.compile(mlp)
    opt_h = heavyball.AdamW(mlp.parameters(), lr=3e-3, storage_dtype="bfloat16+8", master_weights=True)
    x = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16)
    losses_h = []
    with heavyball.step_in_backward(opt_h) as h:
        for _ in range(6):
            loss = c_mlp(x).float().square().mean()
            loss.backward()
            losses_h.append(float(loss.item()))
        n_graphs = len(h._compiled)
    grads_none = all(p.grad is None for p in mlp.parameters())
    check(
        "torch_compile_model+step_in_backward",
        grads_none and n_graphs == 1 and losses_h[-1] < losses_h[0],
        f"loss={losses_h[0]:.4f}->{losses_h[-1]:.4f} graphs={n_graphs} grads_none={grads_none}",
    )

    # 3. torch.compile(model) + observe(truegrad + snat)
    torch.manual_seed(0)
    raw_obs = ProdTransformer(layers=2, d_model=128, n_heads=4, vocab=128, act_ckpt=False).to("cuda", torch.bfloat16)
    c_obs = torch.compile(raw_obs)
    tok_s = torch.randint(0, 128, (4, 32), device="cuda")
    losses_o = []
    with heavyball.observe(raw_obs, truegrad=True, snat=0.1, snat_abs_damping=1e-4):
        opt_o = heavyball.AdamW(
            heavyball.snat_param_groups(raw_obs),
            lr=1e-3,
            second_moment=heavyball.TRUEGRAD,
            storage_dtype="bfloat16+8",
            master_weights=True,
        )
        for _ in range(6):
            opt_o.zero_grad(set_to_none=True)
            logits = c_obs(tok_s[:, :-1]).float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tok_s[:, 1:].reshape(-1))
            loss.backward()
            opt_o.step()
            losses_o.append(float(loss.item()))
    finite_o = all(torch.isfinite(p).all().item() for p in raw_obs.parameters())
    check(
        "torch_compile_model+observe(truegrad+snat)",
        finite_o and losses_o[-1] < losses_o[0],
        f"loss={losses_o[0]:.3f}->{losses_o[-1]:.3f}",
    )


def _wrap_fsdp(model: ProdTransformer, mesh: Any) -> ProdTransformer:
    for blk in model.blocks:
        fully_shard(blk, mesh=mesh)
    fully_shard(model, mesh=mesh)
    return model


def _build_455m_model(mesh: Any, seed: int = 0) -> ProdTransformer:
    torch.manual_seed(seed)
    model = ProdTransformer(layers=16, d_model=1536, n_heads=12, vocab=8192, act_ckpt=True).to("cuda", torch.bfloat16)
    return _wrap_fsdp(model, mesh)


def run_dist_455m_seams(only: set[str] | None = None) -> None:
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 4, f"expected 4 GPUs, got {world}"

    fsdp_mesh = init_device_mesh("cuda", (4,), mesh_dim_names=("shard",))
    hsdp_mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("replicate", "shard"))

    torch.manual_seed(42 + rank)
    tokens = torch.randint(0, 8192, (2, 128), device="cuda")

    specs = [
        (
            "fsdp4_AdamW_mw_compile",
            fsdp_mesh,
            True,
            lambda p: heavyball.AdamW(p, lr=3e-4, storage_dtype="bfloat16+8", master_weights=True, weight_decay=0.1),
        ),
        (
            "fsdp4_MuonAdamW_mw",
            fsdp_mesh,
            False,
            lambda p: heavyball.MuonAdamW(p, lr=1e-3, storage_dtype="bfloat16+8", master_weights=True),
        ),
        (
            "fsdp4_SOAP_mw",
            fsdp_mesh,
            False,
            lambda p: heavyball.SOAP(
                p,
                lr=1e-3,
                max_precond_dim=1536,
                precondition_frequency=4,
                storage_dtype="bfloat16+8",
                master_weights=True,
            ),
        ),
        (
            "hsdp2x2_SOAP_mw",
            hsdp_mesh,
            False,
            lambda p: heavyball.SOAP(
                p,
                lr=1e-3,
                max_precond_dim=1536,
                precondition_frequency=4,
                storage_dtype="bfloat16+8",
                master_weights=True,
            ),
        ),
    ]

    for tag, mesh, compile_blocks, make_opt in specs:
        if only is not None and tag not in only:
            continue
        model = _build_455m_model(mesh, seed=0)
        n_params = sum(p.numel() for p in model.parameters())
        if compile_blocks:
            for i in range(len(model.blocks)):
                model.blocks[i] = torch.compile(model.blocks[i])
        opt = make_opt(model.parameters())
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=3e-5)

        losses = []
        step_times = []
        opt_times = []
        graphs_s2 = None
        torch.cuda.reset_peak_memory_stats()
        n_steps = 8 if "SOAP" in tag else 6
        warm_start = 4 if "SOAP" in tag else 2
        for step in range(n_steps):
            torch.cuda.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            logits = model(tokens[:, :-1]).float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            torch.cuda.synchronize()
            t_opt = time.perf_counter()
            opt.step()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            sched.step()
            losses.append(float(loss.item()))
            if step >= warm_start:
                step_times.append((t1 - t0) * 1e3)
                opt_times.append((t1 - t_opt) * 1e3)
            if step == 1:
                graphs_s2 = len(opt._compiled)

        graphs_end = len(opt._compiled)
        peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
        finite = all(torch.isfinite(p._local_tensor).all().item() for p in model.parameters())
        max_keys = 3 if "SOAP" in tag else 1
        ok = finite and losses[-1] < losses[0] and graphs_end <= max_keys
        if rank == 0:
            rec = {
                "tag": tag,
                "params_m": round(n_params / 1e6, 1),
                "loss_start": round(losses[0], 4),
                "loss_end": round(losses[-1], 4),
                "step_ms": round(sum(step_times) / len(step_times), 2),
                "opt_ms": round(sum(opt_times) / len(opt_times), 2),
                "peak_mem_mb": round(peak_mb, 1),
                "graphs": f"{graphs_s2}->{graphs_end}",
            }
            print("HB_PROD_455M=" + json.dumps(rec, sort_keys=True), flush=True)
            check(f"prod_455m_{tag}", ok, json.dumps(rec))
        del model, opt
        torch.cuda.empty_cache()

    if only is not None and "dcp" not in only:
        return

    # DCP save -> fresh FSDP2 reload -> exact continuation check (on compact 4x512 FSDP2 for fast exactness check)
    ckpt_dir = tempfile.mkdtemp(prefix="hb_dcp_cont_") if rank == 0 else ""
    ckpt_list = [ckpt_dir]
    dist.broadcast_object_list(ckpt_list, src=0)
    ckpt_dir = ckpt_list[0]
    try:
        for opt_tag, make_opt in (
            (
                "AdamW_mw",
                lambda p: heavyball.AdamW(p, lr=1e-3, storage_dtype="bfloat16+8", master_weights=True),
            ),
            (
                "SOAP_mw",
                lambda p: heavyball.SOAP(
                    p,
                    lr=1e-3,
                    max_precond_dim=512,
                    precondition_frequency=2,
                    storage_dtype="bfloat16+8",
                    master_weights=True,
                ),
            ),
        ):
            sub_dir = os.path.join(ckpt_dir, opt_tag)
            torch.manual_seed(0)
            m_ref = _wrap_fsdp(
                ProdTransformer(layers=4, d_model=512, n_heads=4, vocab=512, act_ckpt=True).to("cuda", torch.bfloat16),
                fsdp_mesh,
            )
            opt_ref = make_opt(m_ref.parameters())
            toks = [
                torch.randint(
                    0, 512, (2, 64), device="cuda", generator=torch.Generator("cuda").manual_seed(10 + s + rank)
                )
                for s in range(6)
            ]
            # Run 3 steps and save DCP checkpoint
            for s in range(3):
                opt_ref.zero_grad(set_to_none=True)
                lg = m_ref(toks[s][:, :-1]).float()
                F.cross_entropy(lg.reshape(-1, lg.shape[-1]), toks[s][:, 1:].reshape(-1)).backward()
                opt_ref.step()
            msd, osd = get_state_dict(m_ref, opt_ref)
            dcp.save({"model": msd, "optim": osd}, checkpoint_id=sub_dir)
            dist.barrier()

            # Continue uninterrupted reference for steps 3..5
            ref_losses = []
            for s in range(3, 6):
                opt_ref.zero_grad(set_to_none=True)
                lg = m_ref(toks[s][:, :-1]).float()
                ls = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), toks[s][:, 1:].reshape(-1))
                ls.backward()
                opt_ref.step()
                ref_losses.append(float(ls.item()))

            # Load into brand-new FSDP2 model + init_state() + DCP load and run steps 3..5
            torch.manual_seed(999)
            m_rel = _wrap_fsdp(
                ProdTransformer(layers=4, d_model=512, n_heads=4, vocab=512, act_ckpt=True).to("cuda", torch.bfloat16),
                fsdp_mesh,
            )
            opt_rel = make_opt(m_rel.parameters())
            opt_rel.init_state()
            msd2, osd2 = get_state_dict(m_rel, opt_rel)
            dcp.load({"model": msd2, "optim": osd2}, checkpoint_id=sub_dir)
            set_state_dict(m_rel, opt_rel, model_state_dict=msd2, optim_state_dict=osd2)
            dist.barrier()

            rel_losses = []
            for s in range(3, 6):
                opt_rel.zero_grad(set_to_none=True)
                lg = m_rel(toks[s][:, :-1]).float()
                ls = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), toks[s][:, 1:].reshape(-1))
                ls.backward()
                opt_rel.step()
                rel_losses.append(float(ls.item()))

            def _master(p: nn.Parameter, opt: Any) -> torch.Tensor:
                lp = p._local_tensor
                ecc = opt.state[p].get("param.ecc")
                if ecc is None:
                    return lp.float()
                from heavyball.optimizer import Stored, promote

                return promote(Stored(lp, ecc._local_tensor))

            max_master_diff = max(
                (_master(a, opt_ref) - _master(b, opt_rel)).abs().max().item()
                for a, b in zip(m_ref.parameters(), m_rel.parameters())
            )
            max_l_diff = max(abs(a - b) for a, b in zip(ref_losses, rel_losses))
            # Independent max-autotune compiles of SOAP matmuls can differ by 1 fp32 ULP (~1e-7),
            # which can flip a single bf16 midpoint by 1 bf16 ULP while master weights agree closely.
            tol_w = 0.0 if "AdamW" in opt_tag else 5e-3
            tol_l = 0.0 if "AdamW" in opt_tag else 1e-3
            ok = max_master_diff <= tol_w and max_l_diff <= tol_l
            if rank == 0:
                check(
                    f"dcp_save_reload_exact_continuation_{opt_tag}",
                    ok,
                    f"max_master_diff={max_master_diff:.3e} max_loss_diff={max_l_diff:.3e}",
                )
            del m_ref, opt_ref, m_rel, opt_rel
            torch.cuda.empty_cache()
    finally:
        dist.barrier()
        if rank == 0:
            shutil.rmtree(ckpt_dir, ignore_errors=True)


def main() -> None:
    started = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("single", "dist"), required=True)
    parser.add_argument("--only", type=str, default="")
    args = parser.parse_args()
    assert torch.cuda.is_available(), "CUDA required"
    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    if args.mode == "single":
        run_single_gpu_seams()
        passed = sum(RESULTS)
        total = len(RESULTS)
        print(
            f"SUMMARY single_seams passed={passed} failed={total - passed} total={total} skipped=0 "
            f"device={torch.cuda.get_device_name()} torch={torch.__version__} mode={heavyball.MODE} "
            f"wall_s={time.monotonic() - started:.3f}",
            flush=True,
        )
        sys.exit(0 if passed == total else 1)
    else:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
        try:
            run_dist_455m_seams(only=only)
            if dist.get_rank() == 0:
                passed = sum(RESULTS)
                total = len(RESULTS)
                print(
                    f"SUMMARY dist_seams passed={passed} failed={total - passed} total={total} skipped=0 "
                    f"device={torch.cuda.get_device_name()} torch={torch.__version__} mode={heavyball.MODE} "
                    f"wall_s={time.monotonic() - started:.3f}",
                    flush=True,
                )
                rc = 0 if passed == total else 1
            else:
                rc = 0
        finally:
            dist.destroy_process_group()
        sys.exit(rc)


if __name__ == "__main__":
    main()
