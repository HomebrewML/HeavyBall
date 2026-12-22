"""World-4 gate for heavyball.sharding: HSDP 2x2, FSDP 4, replication, empty owners, mixed dtypes, and AllGatherExchange."""

import os
import sys
import time

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

import heavyball
from heavyball.optimizer import compile_step
from heavyball.sharding import AllGatherExchange, Exchange, layout, owners

SHAPES = [(5, 3), (8, 4), (7, 7), (2, 9), (1, 6)]
RESULTS = []


class _LeafModule(torch.nn.Module):
    def __init__(self, shape, dtype):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(shape, dtype=dtype))

    def forward(self):
        return self.weight.float().sum()


class Leaves(torch.nn.Module):
    def __init__(self, shapes=SHAPES, dtypes=None):
        super().__init__()
        dtypes = dtypes or [torch.float32] * len(shapes)
        self.items = torch.nn.ModuleList([_LeafModule(shape, dt) for shape, dt in zip(shapes, dtypes)])

    def forward(self):
        return torch.stack([item() for item in self.items])


def check(name, ok):
    flag = torch.tensor([int(bool(ok))], device="cuda")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    RESULTS.append(bool(flag.item()))
    if dist.get_rank() == 0:
        print("PASS" if flag.item() else "FAIL", name, flush=True)


def local(t):
    return t.to_local() if isinstance(t, DTensor) else t


def setting(name, mesh_shape, shapes=SHAPES, dtypes=None, use_all_gather=False):
    torch.manual_seed(0)
    model = Leaves(shapes, dtypes).cuda()
    if mesh_shape:
        names = ("replicate", "shard") if len(mesh_shape) == 2 else ("shard",)
        mesh = init_device_mesh("cuda", mesh_shape, mesh_dim_names=names)
        if dtypes and len(set(dtypes)) > 1:
            for item in model.items:
                fully_shard(item, mesh=mesh)
        else:
            fully_shard(model, mesh=mesh)
    torch.manual_seed(1)
    (model() * torch.randn(len(shapes), device="cuda")).sum().backward()
    params = list(model.parameters())
    layouts = [layout(p) for p in params]
    grads = [local(p.grad) for p in params]
    gdtypes = [g.dtype for g in grads]
    fulls = [p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad for p in params]
    rank = dist.get_rank()
    if use_all_gather:
        exchange = AllGatherExchange(layouts)
        assigned = [rank] * len(params)
    else:
        costs = [r * c * min(r, c) for r, c in shapes]
        assigned = owners(costs, dist.get_world_size())
        table = torch.tensor(assigned, device="cuda")
        gathered = [torch.empty_like(table) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, table)
        loads = [sum(c for c, o in zip(costs, assigned) if o == r) for r in range(dist.get_world_size())]
        check(
            f"{name} owners",
            all(torch.equal(gathered[0], t) for t in gathered)
            and max(loads) <= sum(costs) / dist.get_world_size() + max(costs),
        )
        exchange = Exchange(layouts, assigned)

    def expect_gather(out):
        return all(
            (o is None) if owner != rank else (o is not None and torch.equal(o, full))
            for o, owner, full in zip(out, assigned, fulls)
        )

    def expect_scatter(out):
        return all(torch.equal(o, (2 * full + 1)[slice(*lay.rows)]) for o, lay, full in zip(out, layouts, fulls))

    got = exchange.gather(grads, gdtypes)
    check(f"{name} gather", expect_gather(got))
    updates = [None if g is None else 2 * g + 1 for g in got]
    check(f"{name} scatter", expect_scatter(exchange.scatter(updates, grads, gdtypes)))

    def step(grads):
        got = exchange.gather(grads, gdtypes)
        return exchange.scatter([None if g is None else 2 * g + 1 for g in got], grads, gdtypes)

    compiled = compile_step(step, combo=True)
    ok = False
    try:
        ok = expect_scatter(compiled(grads)) and expect_scatter(compiled(grads))
    except Exception as error:
        if rank == 0:
            print("compile error", type(error).__name__, str(error).splitlines()[0][:300], flush=True)
    check(f"{name} compiled fullgraph", ok)


def main():
    started = time.monotonic()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    for name, mesh_shape in (("hsdp2x2", (2, 2)), ("fsdp4", (4,)), ("replicated", ())):
        setting(name, mesh_shape)
    # Fewer leaves than ranks (empty owner ranks) in bf16.
    setting("empty_owner_bf16_fsdp4", (4,), shapes=[(5, 4), (3, 6)], dtypes=[torch.bfloat16, torch.bfloat16])
    # Mixed-dtype leaves in one exchange group.
    setting(
        "mixed_dtype_hsdp2x2",
        (2, 2),
        shapes=[(5, 4), (6, 3), (2, 7)],
        dtypes=[torch.bfloat16, torch.float32, torch.float64],
    )
    # AllGatherExchange (cross_layer_sharding=False) under uneven/empty shards.
    setting("all_gather_fsdp4", (4,), use_all_gather=True)
    setting("all_gather_hsdp2x2", (2, 2), use_all_gather=True)
    dist.barrier()
    if dist.get_rank() == 0:
        print(
            f"SUMMARY passed={sum(RESULTS)} failed={len(RESULTS) - sum(RESULTS)} total={len(RESULTS)} "
            f"skipped=0 device={torch.cuda.get_device_name()} torch={torch.__version__} mode={heavyball.MODE} "
            f"wall_s={time.monotonic() - started:.3f}",
            flush=True,
        )
    dist.destroy_process_group()
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
