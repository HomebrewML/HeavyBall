"""Reproducible single-GPU benchmark for HeavyBall 4 optimizers, storage precisions, master weights,
and PyTorch AdamW baselines.

Usage (one fresh process per configuration, empty TORCHINDUCTOR_CACHE_DIR for cold timings):
    python3 -m heavyball.tests.bench_compare --backend heavyball --optimizer AdamW --layers 4 --width 512
    python3 -m heavyball.tests.bench_compare --backend torch_fused --optimizer AdamW --layers 4 --width 512
"""

import argparse
import inspect
import json
import os
import statistics
import time

import torch
from torch.profiler import ProfilerActivity, profile

from heavyball.tests.bench_model import Model


def _make_optimizer(args: argparse.Namespace, model: torch.nn.Module) -> torch.optim.Optimizer:
    lr = 1e-3 if args.optimizer in ("AdamW", "LaProp", "SGD", "SFAdamW", "AdEMAMix") else 2e-3
    params = list(model.parameters())
    if args.backend == "heavyball":
        import heavyball
        import heavyball.optimizer as hb_opt

        if args.combo_override:
            overrides = json.loads(args.combo_override)
            hb_opt.COMBO.update(overrides)
        cls = getattr(heavyball, args.optimizer)
        mw: bool | str = False
        if args.master_weights == "bfloat16+16":
            mw = True
        elif args.master_weights == "bfloat16+8":
            mw = "bfloat16+8"
        kw: dict[str, object] = {"lr": lr, "storage_dtype": args.storage, "master_weights": mw}
        sig = inspect.signature(cls)
        if args.max_precond_dim is not None and "max_precond_dim" in sig.parameters:
            kw["max_precond_dim"] = args.max_precond_dim
        if args.max_precond_dim is not None and "max_dim" in sig.parameters:
            kw["max_dim"] = args.max_precond_dim
        if args.max_precond_dim is not None and "max_size_triangular" in sig.parameters:
            kw["max_size_triangular"] = args.max_precond_dim
        if args.optimizer in ("PSGDKron", "PSGDPRO", "QSGD", "PSGDNS4", "PSGDQuad", "LATHER"):
            kw.update(max_prob=1.0, min_prob=1.0, flat_start=1e9)
        return cls(params, **kw)
    if args.backend in ("torch_foreach", "torch_fused"):
        if args.optimizer != "AdamW":
            raise ValueError(f"backend={args.backend} only supports --optimizer AdamW")
        return torch.optim.AdamW(
            params,
            lr=lr,
            foreach=(args.backend == "torch_foreach"),
            fused=(args.backend == "torch_fused"),
        )
    raise ValueError(f"unknown backend={args.backend!r}")


def _state_bytes(opt: torch.optim.Optimizer) -> int:
    seen: set[int] = set()
    total = 0

    def walk(obj: object) -> None:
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
    return total


def _timed_ms(fn, warmup: int, repeats: int, samples: int) -> tuple[float, list[float]]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    values: list[float] = []
    for _ in range(samples):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        for _ in range(repeats):
            fn()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) / repeats)
    return statistics.median(values), [min(values), max(values)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("heavyball", "torch_foreach", "torch_fused"), required=True)
    parser.add_argument("--optimizer", required=True)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq", type=int, default=128)
    parser.add_argument("--vocab", type=int, default=4096)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument(
        "--storage", choices=("float32", "bfloat16", "bfloat16+8", "bfloat16+16", "float16"), default="float32"
    )
    parser.add_argument("--master-weights", choices=("none", "bfloat16+8", "bfloat16+16"), default="none")
    parser.add_argument("--max-precond-dim", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--combo-override", type=str, default=None)
    parser.add_argument("--cache-warm", action="store_true")
    parser.add_argument("--skip-opt-only", action="store_true")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    torch.manual_seed(0)
    model = Model(args.layers, args.width, vocab=args.vocab).to("cuda", dtype)
    tokens = torch.randint(0, args.vocab, (args.batch, args.seq), device="cuda")
    opt = _make_optimizer(args, model)

    def train_step() -> None:
        model(tokens).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    train_step()
    torch.cuda.synchronize()
    cold_step1_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    train_step()
    torch.cuda.synchronize()
    cold_step2_s = time.perf_counter() - t1

    state_mem_mb = _state_bytes(opt) / (1024**2)

    torch.cuda.reset_peak_memory_stats()
    train_ms_median, train_ms_range = _timed_ms(train_step, args.warmup, args.repeats, args.samples)
    peak_mem_mb = torch.cuda.max_memory_allocated() / (1024**2)

    opt_ms_median = None
    opt_ms_range = None
    cuda_kernels_one_step = None
    if not args.skip_opt_only:
        model(tokens).backward()
        grads = [p.grad.detach().clone() if p.grad is not None else None for p in model.parameters()]

        def restore_grads() -> None:
            for p, g in zip(model.parameters(), grads):
                p.grad = g

        def opt_step() -> None:
            opt.step()

        restore_grads()
        opt_ms_median, opt_ms_range = _timed_ms(opt_step, args.warmup, args.repeats, args.samples)

        restore_grads()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            opt.step()
            torch.cuda.synchronize()
        cuda_kernels_one_step = sum(
            1
            for event in prof.events()
            if event.device_type == torch.autograd.DeviceType.CUDA and not event.name.startswith("Optimizer.step")
        )

    assert all(torch.isfinite(p).all().item() for p in model.parameters()), "non-finite parameters"
    mode = "max-autotune-no-cudagraphs"
    result = {
        "backend": args.backend,
        "optimizer": args.optimizer,
        "storage": args.storage,
        "master_weights": args.master_weights,
        "layers": args.layers,
        "width": args.width,
        "batch": args.batch,
        "seq": args.seq,
        "dtype": args.dtype,
        "max_precond_dim": args.max_precond_dim,
        "combo_override": args.combo_override,
        "cache_warm": bool(args.cache_warm),
        "cold_step1_s": round(cold_step1_s, 3),
        "cold_step2_s": round(cold_step2_s, 3),
        "train_ms_median": round(train_ms_median, 4),
        "train_ms_range": [round(v, 4) for v in train_ms_range],
        "opt_ms_median": round(opt_ms_median, 4) if opt_ms_median is not None else None,
        "opt_ms_range": [round(v, 4) for v in opt_ms_range] if opt_ms_range is not None else None,
        "peak_mem_mb": round(peak_mem_mb, 2),
        "state_mem_mb": round(state_mem_mb, 2),
        "cuda_kernels_one_step": cuda_kernels_one_step,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "mode": mode,
        "inductor_cache_set": bool(os.environ.get("TORCHINDUCTOR_CACHE_DIR")),
    }
    print("HB_BENCH_COMPARE=" + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
