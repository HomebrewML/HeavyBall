"""Cross-layer sharding benchmark on 4 GPUs: compare `cross_layer_sharding="shard"`, `"world"`,
and `False` under HSDP 2x2, FSDP 4, and replicated for MuonAdamW and SOAP."""

import argparse
import json
import os
import time

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

import heavyball


class Stack(torch.nn.Module):
    def __init__(self, layers, side):
        super().__init__()
        self.layers = torch.nn.ModuleList(torch.nn.Linear(side, side, bias=False) for _ in range(layers))

    def forward(self, x):
        for layer in self.layers:
            x = torch.tanh(layer(x))
        return x.float().square().mean()


def timed(fn, iterations):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iterations * 1e3


def timed_setting(opt_name, mesh_shape, sharded, args):
    torch.manual_seed(0)
    model = Stack(args.layers, args.side).to("cuda", torch.bfloat16)
    if mesh_shape:
        names = ("replicate", "shard") if len(mesh_shape) == 2 else ("shard",)
        fully_shard(model, mesh=init_device_mesh("cuda", mesh_shape, mesh_dim_names=names))
    opt = getattr(heavyball, opt_name)(model.parameters(), lr=1e-3, cross_layer_sharding=sharded)
    x = torch.randn(8, args.side, device="cuda", dtype=torch.bfloat16)

    def step():
        model(x).backward()
        opt.step()
        opt.zero_grad()

    def optimizer_only():
        for p in model.parameters():
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        opt.step()

    step()
    total = timed(step, args.iterations)
    optimizer = timed(optimizer_only, args.iterations)
    mem_mb = torch.cuda.max_memory_allocated() / 1024**2
    torch.cuda.reset_peak_memory_stats()
    return total, optimizer, mem_mb


def timed_snat(mesh_shape, distributed, args):
    torch.manual_seed(0)
    model = Stack(args.layers, args.side).to("cuda", torch.bfloat16)
    names = ("replicate", "shard") if len(mesh_shape) == 2 else ("shard",)
    fully_shard(model, mesh=init_device_mesh("cuda", mesh_shape, mesh_dim_names=names))
    x = torch.randn(8, args.side, device="cuda", dtype=torch.bfloat16)
    handle = heavyball.attach(model, [heavyball.SNAT(0.1, distributed=distributed)])

    def bwd_once():
        handle.solve_counts.clear()
        model.zero_grad(set_to_none=True)
        for p in model.parameters():
            if hasattr(p, "snat"):
                delattr(p, "snat")
        model(x).backward()

    bwd_once()
    solves_r0 = sum(handle.solve_counts.values())
    total_t = torch.tensor([solves_r0], dtype=torch.int64, device="cuda")
    dist.all_reduce(total_t, op=dist.ReduceOp.SUM)
    total_solves = int(total_t.item())
    torch.cuda.reset_peak_memory_stats()
    bwd_ms = timed(bwd_once, args.iterations)
    mem_mb = torch.cuda.max_memory_allocated() / 1024**2
    handle.remove()
    return bwd_ms, solves_r0, total_solves, mem_mb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=16)
    parser.add_argument("--side", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--optimizers", nargs="+", default=["MuonAdamW", "SOAP"])
    parser.add_argument("--settings", nargs="+", default=["hsdp2x2", "fsdp4", "replicated"])
    parser.add_argument("--sharded", choices=["shard", "world", "false", "all"], default="all")
    parser.add_argument("--mode", choices=["optimizer", "snat", "both"], default="optimizer")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    mesh_map = {"hsdp2x2": (2, 2), "fsdp4": (4,), "replicated": ()}
    if args.mode in ("optimizer", "both"):
        mode_map: dict[str, bool | str] = {"shard": "shard", "world": "world", "false": False}
        modes: list[bool | str] = ["shard", "world", False] if args.sharded == "all" else [mode_map[args.sharded]]
        for opt_name in args.optimizers:
            for setting_name in args.settings:
                for sharded in modes:
                    total, opt_ms, mem_mb = timed_setting(opt_name, mesh_map[setting_name], sharded, args)
                    torch.cuda.empty_cache()
                    if rank == 0:
                        if args.json:
                            print(
                                "BENCH_DIST_JSON="
                                + json.dumps(
                                    {
                                        "kind": "optimizer",
                                        "optimizer": opt_name,
                                        "setting": setting_name,
                                        "cross_layer_sharding": sharded,
                                        "layers": args.layers,
                                        "side": args.side,
                                        "world": dist.get_world_size(),
                                        "step_ms": round(total, 4),
                                        "optimizer_ms": round(opt_ms, 4),
                                        "peak_mem_mb": round(mem_mb, 2),
                                        "device": torch.cuda.get_device_name(),
                                        "torch": torch.__version__,
                                        "cuda": torch.version.cuda,
                                        "mode": heavyball.MODE,
                                    },
                                    sort_keys=True,
                                ),
                                flush=True,
                            )
                        else:
                            print(
                                f"BENCH_DIST optimizer={opt_name} setting={setting_name} cross_layer_sharding={sharded} "
                                f"layers={args.layers} side={args.side} world={dist.get_world_size()} "
                                f"step_ms={total:.2f} optimizer_ms={opt_ms:.2f} peak_mem_mb={mem_mb:.1f} "
                                f"device={torch.cuda.get_device_name()} torch={torch.__version__} cuda={torch.version.cuda} mode={heavyball.MODE}",
                                flush=True,
                            )
    if args.mode in ("snat", "both"):
        for setting_name in ("hsdp2x2", "fsdp4"):
            if setting_name not in args.settings:
                continue
            for distributed in ("global", "local"):
                bwd_ms, solves_r0, total_solves, mem_mb = timed_snat(mesh_map[setting_name], distributed, args)
                torch.cuda.empty_cache()
                if rank == 0:
                    if args.json:
                        print(
                            "BENCH_DIST_JSON="
                            + json.dumps(
                                {
                                    "kind": "snat",
                                    "distributed": distributed,
                                    "setting": setting_name,
                                    "layers": args.layers,
                                    "side": args.side,
                                    "world": dist.get_world_size(),
                                    "bwd_ms": round(bwd_ms, 4),
                                    "solves_rank0": solves_r0,
                                    "total_solves": total_solves,
                                    "peak_mem_mb": round(mem_mb, 2),
                                    "device": torch.cuda.get_device_name(),
                                    "torch": torch.__version__,
                                    "cuda": torch.version.cuda,
                                    "mode": heavyball.MODE,
                                },
                                sort_keys=True,
                            ),
                            flush=True,
                        )
                    else:
                        print(
                            f"BENCH_SNAT_DIST distributed={distributed} setting={setting_name} "
                            f"layers={args.layers} side={args.side} world={dist.get_world_size()} "
                            f"bwd_ms={bwd_ms:.2f} solves_rank0={solves_r0} total_solves={total_solves} "
                            f"peak_mem_mb={mem_mb:.1f} device={torch.cuda.get_device_name()} "
                            f"torch={torch.__version__} cuda={torch.version.cuda} mode={heavyball.MODE}",
                            flush=True,
                        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
