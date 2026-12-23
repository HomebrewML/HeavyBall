"""Benchmark TrueGrad and SNAT backward latency and peak VRAM on CUDA.

Run in fresh processes for before/after comparisons:
    python3 -m heavyball.tests.bench_stats --case transformer --mode both
"""

import argparse
import inspect
import json
import statistics
import time

import torch
from torch import nn

import heavyball


class TransformerStack(nn.Module):
    def __init__(self, layers: int, width: int, vocab: int = 2048):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.RMSNorm(width),
                nn.Linear(width, 4 * width),
                nn.GELU(),
                nn.Linear(4 * width, width),
            )
            for _ in range(layers)
        )
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, tokens):
        x = self.embed(tokens)
        for blk in self.blocks:
            x = x + blk(x)
        return self.head(x).float().square().mean()


class TiedHeadModel(nn.Module):
    def __init__(self, vocab: int = 4096, width: int = 512):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.proj = nn.Linear(width, vocab, bias=False)
        self.proj.weight = self.embed.weight

    def forward(self, tokens):
        return self.proj(self.embed(tokens).tanh()).float().square().mean()


class ConvStack(nn.Module):
    def __init__(self, layers: int = 4, channels: int = 32):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv2d(channels, channels, 3, padding=1) for _ in range(layers))

    def forward(self, x):
        for conv in self.convs:
            x = torch.relu(conv(x))
        return x.float().square().mean()


class DualNormModel(nn.Module):
    def __init__(self, width: int = 128, layers: int = 6):
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(layers))
        self.lins = nn.ModuleList(nn.Linear(width, width) for _ in range(layers))

    def forward(self, x):
        for norm, lin in zip(self.norms, self.lins):
            x = x + lin(norm(x))
        return x.float().square().mean()


def _make_handle(model: nn.Module, mode: str, granularity: str | None) -> heavyball.StatsHandle:
    producers = []
    tg_kw: dict[str, object] = {}
    sn_kw: dict[str, object] = {}
    if granularity is not None and "granularity" in inspect.signature(heavyball.TrueGrad).parameters:
        tg_kw["granularity"] = granularity
        sn_kw["granularity"] = granularity
    if mode in ("truegrad", "both"):
        producers.append(heavyball.TrueGrad(**tg_kw))
    if mode in ("snat", "both"):
        producers.append(heavyball.SNAT(0.1, **sn_kw))
    return heavyball.attach(model, producers)


def _build(case: str, dtype: torch.dtype):
    torch.manual_seed(0)
    if case == "transformer":
        model = TransformerStack(layers=4, width=256).to("cuda", dtype)
        x = torch.randint(0, 2048, (8, 32), device="cuda")
        return model, x
    if case == "tied":
        model = TiedHeadModel(vocab=4096, width=256).to("cuda", dtype)
        x = torch.randint(0, 4096, (8, 32), device="cuda")
        return model, x
    if case == "conv2d":
        model = ConvStack(layers=4, channels=32).to("cuda", dtype)
        x = torch.randn(4, 32, 16, 16, device="cuda", dtype=dtype)
        return model, x
    if case == "dual":
        model = DualNormModel(width=128, layers=6).to("cuda", dtype)
        x = torch.randn(32, 16, 128, device="cuda", dtype=dtype)
        return model, x
    raise ValueError(f"unknown case={case!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("transformer", "tied", "conv2d", "dual"), required=True)
    parser.add_argument("--mode", choices=("truegrad", "snat", "both"), default="both")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--granularity", choices=("example", "token"), default=None)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()

    assert torch.cuda.is_available()
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    model, x = _build(args.case, dtype)
    handle = _make_handle(model, args.mode, args.granularity)

    def clear_stats():
        model.zero_grad(set_to_none=True)
        for p in model.parameters():
            for attr in ("sum_grad_squared", "snat"):
                if hasattr(p, attr):
                    setattr(p, attr, None)

    def run_once():
        clear_stats()
        model(x).backward()

    t0 = time.perf_counter()
    run_once()
    torch.cuda.synchronize()
    cold_s = time.perf_counter() - t0

    for _ in range(args.warmup):
        run_once()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    times: list[float] = []
    for _ in range(args.samples):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        for _ in range(args.repeats):
            run_once()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / args.repeats)
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    handle.remove()

    print(
        "BENCH_STATS="
        + json.dumps(
            {
                "case": args.case,
                "mode": args.mode,
                "dtype": args.dtype,
                "granularity": args.granularity,
                "cold_s": round(cold_s, 3),
                "bwd_ms_median": round(statistics.median(times), 4),
                "bwd_ms_range": [round(min(times), 4), round(max(times), 4)],
                "peak_mem_mb": round(peak_mb, 2),
                "device": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
