"""Long-horizon convergence ablations and streaming backward-hook sweeps for HeavyBall 4.

Tracks:
  --track precision   : Low-LR (3e-4 -> 3e-5) causal LM convergence across fp32, PyTorch bf16,
                        HeavyBall SR codecs (bf16, fp16, bf16+8), and transparent master_weights.
  --track optimizers  : Multi-family optimizer + analytical TrueGrad / SNAT convergence on the same
                        causal LM (loss vs step and wall-clock time).
  --track hooks       : Multi-depth latency & peak-VRAM comparison of step_in_backward vs opt.step().
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

import heavyball


class SwiGLUBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.RMSNorm(d_model)
        hidden = int(d_model * 8 / 3)
        hidden = ((hidden + 63) // 64) * 64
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


class CausalLM(nn.Module):
    def __init__(self, layers: int = 4, d_model: int = 256, vocab: int = 256, seq_len: int = 128) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList(SwiGLUBlock(d_model) for _ in range(layers))
        self.norm = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, t = idx.shape
        pos = torch.arange(t, device=idx.device)
        x = self.embed(idx) + self.pos(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))


def _build_corpus_tables(vocab: int = 256, seed: int = 1234) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic bigram + trigram-modulated transition probabilities with genuine induction motifs."""
    gen = torch.Generator().manual_seed(seed)
    # Zipf-like peaked bigram logits so language-model perplexity is nontrivial (~2.2-5.5 nats)
    logits = torch.randn(vocab, vocab, generator=gen) * 1.6
    # Boost local neighborhoods + frequent function tokens
    idx = torch.arange(vocab)
    logits[idx, (idx + 1) % vocab] += 2.2
    logits[idx, (idx + 7) % vocab] += 1.4
    logits[:, :16] += 1.2
    probs = torch.softmax(logits, dim=-1)
    # Context-dependent shift table for induction / copy motifs
    motif_map = torch.randint(0, vocab, (vocab,), generator=gen)
    return probs, motif_map


def _sample_sequences(
    n_seq: int, seq_len: int, probs: torch.Tensor, motif_map: torch.Tensor, seed: int
) -> torch.Tensor:
    """Generate deterministic autoregressive token sequences with Markov transitions + repeated span induction."""
    gen = torch.Generator().manual_seed(seed)
    vocab = probs.shape[0]
    out = torch.empty((n_seq, seq_len + 1), dtype=torch.long)
    cur = torch.randint(0, vocab, (n_seq,), generator=gen)
    out[:, 0] = cur
    for t in range(1, seq_len + 1):
        # Every 16 tokens, inject a 6-token copy/induction recall from earlier in the same sequence
        if t >= 24 and 0 <= (t % 16) < 6:
            prev = out[:, t - 16]
            use_copy = torch.rand(n_seq, generator=gen) < 0.78
            nxt_markov = torch.multinomial(probs[cur], 1, generator=gen).squeeze(-1)
            nxt_induct = motif_map[prev] if (t % 16) == 0 else out[:, t - 16]
            cur = torch.where(use_copy, nxt_induct, nxt_markov)
        else:
            cur = torch.multinomial(probs[cur], 1, generator=gen).squeeze(-1)
        out[:, t] = cur
    return out


def _state_mem_mb(opt: torch.optim.Optimizer) -> float:
    seen: set[int] = set()
    total = 0

    def walk(obj: Any) -> None:
        nonlocal total
        if isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v)
        elif isinstance(obj, torch.Tensor) and obj.data_ptr() not in seen:
            seen.add(obj.data_ptr())
            total += obj.numel() * obj.element_size()

    for st in opt.state.values():
        walk(st)
    return total / (1024**2)


def _cosine_lr(step: int, total: int, base_lr: float, warmup: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)
    prog = (step - warmup) / max(total - warmup, 1)
    return base_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog)))


@torch.no_grad()
def _eval_loss(model: nn.Module, val_tokens: torch.Tensor, batch: int, opt: torch.optim.Optimizer) -> float:
    was_modal = hasattr(opt, "eval") and hasattr(opt, "train")
    if was_modal:
        opt.eval()
    total_loss = 0.0
    n = 0
    for start in range(0, val_tokens.shape[0], batch):
        chunk = val_tokens[start : start + batch]
        logits = model(chunk[:, :-1]).float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), chunk[:, 1:].reshape(-1))
        total_loss += float(loss.item()) * chunk.shape[0]
        n += chunk.shape[0]
    if was_modal:
        opt.train()
    return total_loss / max(n, 1)


def _run_lm_config(
    track: str,
    name: str,
    model_dtype: torch.dtype,
    make_opt,
    base_lr: float,
    steps: int,
    eval_every: int,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    batch: int,
    *,
    warmup: int = 50,
    min_lr_ratio: float = 0.1,
    observe_kw: dict[str, Any] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = CausalLM().to("cuda", dtype=model_dtype)
    handle = heavyball.observe(model, **observe_kw) if observe_kw else None
    opt = make_opt(model, base_lr)
    n_train = train_data.shape[0]
    param_mem_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024**2)

    curve: list[dict[str, float]] = []
    init_val = _eval_loss(model, val_data, batch, opt)
    curve.append({"step": 0, "val_loss": round(init_val, 5), "train_loss": round(init_val, 5), "wall_s": 0.0})

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    wall_s = 0.0
    compile_s = 0.0
    train_loss_val = init_val
    for step in range(steps):
        lr_now = _cosine_lr(step, steps, base_lr, warmup, min_lr_ratio)
        for group in opt.param_groups:
            group["lr"] = lr_now
        idx = (step * batch) % (n_train - batch)
        chunk = train_data[idx : idx + batch]

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        logits = model(chunk[:, :-1]).float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), chunk[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if step == 0:
            compile_s = dt
        else:
            wall_s += dt
        train_loss_val = float(loss.item())

        if (step + 1) % eval_every == 0 or (step + 1) == steps:
            vloss = _eval_loss(model, val_data, batch, opt)
            curve.append(
                {
                    "step": step + 1,
                    "val_loss": round(vloss, 5),
                    "train_loss": round(train_loss_val, 5),
                    "wall_s": round(wall_s, 3),
                }
            )

    state_mb = _state_mem_mb(opt)
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    finite = all(torch.isfinite(p).all().item() for p in model.parameters()) and all(
        math.isfinite(pt["val_loss"]) for pt in curve
    )
    if handle is not None:
        handle.remove()
    assert finite, f"non-finite state in {track}/{name}"

    rec = {
        "track": track,
        "name": name,
        "dtype": str(model_dtype).replace("torch.", ""),
        "base_lr": base_lr,
        "steps": steps,
        "seed": seed,
        "params": sum(p.numel() for p in model.parameters()),
        "param_mem_mb": round(param_mem_mb, 3),
        "state_mem_mb": round(state_mb, 3),
        "total_mem_mb": round(param_mem_mb + state_mb, 3),
        "peak_mem_mb": round(peak_mb, 2),
        "compile_s": round(compile_s, 2),
        "steady_wall_s": round(wall_s, 3),
        "final_val_loss": curve[-1]["val_loss"],
        "best_val_loss": min(pt["val_loss"] for pt in curve),
        "curve": curve,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "mode": heavyball.MODE,
    }
    print("HB_ABLATION=" + json.dumps(rec, sort_keys=True), flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return rec


def _run_precision_track(args: argparse.Namespace) -> None:
    probs, motif_map = _build_corpus_tables()
    train_data = _sample_sequences(args.train_seqs, 128, probs, motif_map, seed=100).to("cuda")
    val_data = _sample_sequences(256, 128, probs, motif_map, seed=999).to("cuda")

    configs = [
        (
            "fp32_baseline",
            torch.float32,
            lambda m, lr: heavyball.AdamW(m.parameters(), lr=lr, weight_decay=0.1, storage_dtype="float32"),
        ),
        (
            "torch_bf16_fused",
            torch.bfloat16,
            lambda m, lr: torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.1, fused=True),
        ),
        (
            "hb_bf16_sr",
            torch.bfloat16,
            lambda m, lr: heavyball.AdamW(m.parameters(), lr=lr, weight_decay=0.1, storage_dtype="bfloat16"),
        ),
        (
            "hb_fp16_sr",
            torch.bfloat16,
            lambda m, lr: heavyball.AdamW(m.parameters(), lr=lr, weight_decay=0.1, storage_dtype="float16"),
        ),
        (
            "hb_bf16+8_sr",
            torch.bfloat16,
            lambda m, lr: heavyball.AdamW(m.parameters(), lr=lr, weight_decay=0.1, storage_dtype="bfloat16+8"),
        ),
        (
            "hb_bf16+8_mw8",
            torch.bfloat16,
            lambda m, lr: heavyball.AdamW(
                m.parameters(), lr=lr, weight_decay=0.1, storage_dtype="bfloat16+8", master_weights="bfloat16+8"
            ),
        ),
        (
            "hb_bf16+8_mw16",
            torch.bfloat16,
            lambda m, lr: heavyball.AdamW(
                m.parameters(), lr=lr, weight_decay=0.1, storage_dtype="bfloat16+8", master_weights=True
            ),
        ),
    ]
    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    for name, dt, fn in configs:
        if only is not None and name not in only:
            continue
        _run_lm_config(
            "precision",
            name,
            dt,
            fn,
            base_lr=args.lr,
            steps=args.steps,
            eval_every=args.eval_every,
            train_data=train_data,
            val_data=val_data,
            batch=args.batch,
            warmup=50,
            min_lr_ratio=0.1,
            seed=args.seed,
        )


def _run_optimizers_track(args: argparse.Namespace) -> None:
    probs, motif_map = _build_corpus_tables()
    train_data = _sample_sequences(args.train_seqs, 128, probs, motif_map, seed=100).to("cuda")
    val_data = _sample_sequences(256, 128, probs, motif_map, seed=999).to("cuda")

    mw_kw = {"storage_dtype": "bfloat16+8", "master_weights": True, "weight_decay": 0.1}
    configs: list[tuple[str, float, Any, dict[str, Any] | None]] = [
        ("AdamW", 1e-3, lambda m, lr: heavyball.AdamW(m.parameters(), lr=lr, **mw_kw), None),
        ("SFAdamW", 2e-3, lambda m, lr: heavyball.SFAdamW(m.parameters(), lr=lr, **mw_kw), None),
        ("AdEMAMix", 1e-3, lambda m, lr: heavyball.AdEMAMix(m.parameters(), lr=lr, **mw_kw), None),
        ("MuonAdamW", 3e-3, lambda m, lr: heavyball.MuonAdamW(m.parameters(), lr=lr, **mw_kw), None),
        (
            "SOAP",
            2e-3,
            lambda m, lr: heavyball.SOAP(
                m.parameters(), lr=lr, max_precond_dim=1024, precondition_frequency=10, **mw_kw
            ),
            None,
        ),
        (
            "OnlineKLShampoo",
            3e-3,
            lambda m, lr: heavyball.OnlineKLShampoo(m.parameters(), lr=lr, max_precond_dim=1024, **mw_kw),
            None,
        ),
        (
            "PSGDKron",
            1e-3,
            lambda m, lr: heavyball.PSGDKron(m.parameters(), lr=lr, max_size_triangular=1024, **mw_kw),
            None,
        ),
        ("PSGDNS4", 1e-3, lambda m, lr: heavyball.PSGDNS4(m.parameters(), lr=lr, **mw_kw), None),
        (
            "SPlus",
            5e-2,
            lambda m, lr: heavyball.SPlus(m.parameters(), lr=lr, max_dim=1024, inverse_every=10, **mw_kw),
            None,
        ),
        (
            "AdamW+TrueGrad",
            1e-3,
            lambda m, lr: heavyball.AdamW(m.parameters(), lr=lr, second_moment=heavyball.TRUEGRAD, **mw_kw),
            {"truegrad": True, "snat": None},
        ),
        (
            "AdamW+SNAT",
            1e-3,
            lambda m, lr: heavyball.AdamW(heavyball.snat_param_groups(m), lr=lr, **mw_kw),
            {"truegrad": False, "snat": 0.1, "snat_abs_damping": 1e-4},
        ),
    ]
    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    for name, base_lr, fn, obs in configs:
        if only is not None and name not in only:
            continue
        _run_lm_config(
            "optimizers",
            name,
            torch.bfloat16,
            fn,
            base_lr=base_lr,
            steps=args.steps,
            eval_every=args.eval_every,
            train_data=train_data,
            val_data=val_data,
            batch=args.batch,
            warmup=50,
            min_lr_ratio=0.1,
            observe_kw=obs,
            seed=args.seed,
        )


def _run_one_hook_case(layers: int, mode: str) -> None:
    torch.manual_seed(0)
    model = nn.Sequential(*(nn.Linear(1024, 1024, bias=False) for _ in range(layers))).to("cuda", torch.bfloat16)
    opt = heavyball.AdamW(model.parameters(), lr=1e-3, storage_dtype="bfloat16+8", master_weights=True)
    x = torch.randn(16, 1024, device="cuda", dtype=torch.bfloat16)
    handle = heavyball.step_in_backward(opt) if mode == "step_in_backward" else None

    def run_once() -> None:
        model(x).float().square().mean().backward()
        if mode == "standard":
            opt.step()
            opt.zero_grad(set_to_none=True)

    # Warmup compile + cache state allocation
    for _ in range(3):
        run_once()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    samples = []
    for _ in range(5):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        s.record()
        for _ in range(10):
            run_once()
        e.record()
        e.synchronize()
        samples.append(s.elapsed_time(e) / 10.0)
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    compiled_graphs = len(handle._compiled) if handle is not None else len(opt._compiled)
    if handle is not None:
        handle.remove()
    assert all(p.grad is None for p in model.parameters())
    rec = {
        "layers": layers,
        "width": 1024,
        "mode": mode,
        "step_ms_median": round(statistics.median(samples), 4),
        "step_ms_range": [round(min(samples), 4), round(max(samples), 4)],
        "peak_mem_mb": round(peak_mb, 2),
        "compiled_graphs": compiled_graphs,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    print("HB_HOOK_BENCH=" + json.dumps(rec, sort_keys=True), flush=True)


def _run_hooks_track(args: argparse.Namespace) -> None:
    for layers in (8, 16, 32):
        for mode in ("standard", "step_in_backward"):
            _run_one_hook_case(layers, mode)
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=("precision", "optimizers", "hooks"), required=True)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--train-seqs", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", type=str, default="")
    args = parser.parse_args()
    assert torch.cuda.is_available(), "CUDA required"
    if args.track == "precision":
        _run_precision_track(args)
    elif args.track == "optimizers":
        _run_optimizers_track(args)
    else:
        _run_hooks_track(args)


if __name__ == "__main__":
    main()
