"""Fresh-process AdamW step timing on 135 leaves of 7 shapes, the workload of the fusion sweep."""

import json
import os
import statistics
import sys
import time

import torch
from torch._inductor import metrics
from torch.profiler import ProfilerActivity, profile

SCALE = int(os.environ.get("HB4_BENCH_SCALE", "1"))
SHAPES = tuple(
    (shape[0] * SCALE, *shape[1:])
    for shape in ((384, 128), (128, 128), (512, 128), (128, 512), (384,), (128,), (512,), (128,), (128,)) * 15
)
LR, BETAS, EPS, WD = 2.5e-3, (0.9, 0.999), 1e-8, 0.01


def make():
    generator = torch.Generator(device="cuda")
    generator.manual_seed(0)
    params = []
    for shape in SHAPES:
        param = torch.nn.Parameter(torch.randn(shape, device="cuda", generator=generator) * 0.1)
        param.grad = torch.randn(shape, device="cuda", generator=generator) * 0.01
        params.append(param)
    return params


def build(kind, params):
    if kind in ("combo", "plain"):
        from heavyball import AdamW

        return AdamW(params, lr=LR, betas=BETAS, eps=EPS, weight_decay=WD, combo_kernels=kind == "combo")
    if kind == "fused":
        return torch.optim.AdamW(params, lr=LR, betas=BETAS, eps=EPS, weight_decay=WD, fused=True)
    if kind == "foreach":
        return torch.optim.AdamW(params, lr=LR, betas=BETAS, eps=EPS, weight_decay=WD, foreach=True)
    raise ValueError(kind)


def main():
    kind = sys.argv[1]
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    params = make()
    opt = build(kind, params)
    metrics.reset()
    start = time.perf_counter()
    opt.step()
    torch.cuda.synchronize()
    first_step_seconds = time.perf_counter() - start
    for _ in range(5):
        opt.step()
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        begin.record()
        host_start = time.perf_counter_ns()
        for _ in range(20):
            opt.step()
        host_end = time.perf_counter_ns()
        end.record()
        end.synchronize()
        samples.append((begin.elapsed_time(end) * 50.0, (host_end - host_start) / 20_000.0))
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        opt.step()
        torch.cuda.synchronize()
    cuda_events = [event for event in prof.events() if event.device_type == torch.autograd.DeviceType.CUDA]
    assert all(torch.isfinite(param).all().item() for param in params)
    durations = sorted(((event.device_time_total, event.name[:48]) for event in cuda_events), reverse=True)
    result = {
        "gpu_kernel_us": sum(duration for duration, name in durations if not name.startswith("Optimizer.step")),
        "top_kernels_us": [[round(duration, 1), name] for duration, name in durations[:6]],
        "kind": kind,
        "scale": SCALE,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "leaves": len(SHAPES),
        "total_numel": sum(param.numel() for param in params),
        "first_step_seconds": first_step_seconds,
        "generated_kernels": int(metrics.generated_kernel_count),
        "cuda_events_one_step": len(cuda_events),
        "device_us_median": statistics.median(sample[0] for sample in samples),
        "device_us_range": [min(sample[0] for sample in samples), max(sample[0] for sample in samples)],
        "host_us_median": statistics.median(sample[1] for sample in samples),
    }
    print("HB4_BENCH=" + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
