"""FSDP2/HSDP observation publication, failure recovery and immediate compiled updates."""

import copy
import faulthandler
import os
import sys
import time

import torch
import torch.distributed as dist
from torch import nn
from torch._dynamo.utils import counters
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

import heavyball
from heavyball.tests.test_observe import reference_snat
from heavyball.tests.test_observe_lifecycle import DAMPING, LR, close, samples


def matches(actual, expected, count):
    try:
        close(actual, expected, count)
    except AssertionError:
        return False
    return True


def main():
    started = time.monotonic()
    faulthandler.dump_traceback_later(900, exit=True)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    mesh_shape = tuple(int(n) for n in sys.argv[1].split("x"))
    names = ("replicate", "shard") if len(mesh_shape) == 2 else ("shard",)
    model = nn.Sequential(
        nn.Linear(3, 4, bias=False, device="cuda", dtype=torch.float64),
        nn.Tanh(),
        nn.Linear(4, 4, bias=False, device="cuda", dtype=torch.float64),
    )
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.arange(1, param.numel() + 1, device="cuda", dtype=torch.float64).view_as(param) / 16)
    reference = copy.deepcopy(model)
    fully_shard(model, mesh=init_device_mesh("cuda", mesh_shape, mesh_dim_names=names))
    observer = heavyball.observe(model, truegrad=True, snat=DAMPING, distributed="local", loss_reduction="sum")
    optimizer = heavyball.SGD(model.parameters(), lr=LR, beta=0.0, weight_decay=0, gradient=heavyball.SNAT_KEY)
    results = []

    def check(name, ok):
        flag = torch.tensor(int(bool(ok)), device="cuda")
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        results.append(bool(flag.item()))
        if rank == 0:
            print("PASS" if flag.item() else "FAIL", name, flush=True)

    x = torch.ones((3, 3), device="cuda", dtype=torch.float64)
    try:
        (model(x) * 0).sum().backward()
    except torch.linalg.LinAlgError as error:
        check("zero backward completes", False)
        if rank == 0:
            print(f"ERROR {type(error).__name__}: {error}", flush=True)
    else:
        check("zero backward completes", True)
    optimizer.zero_grad()
    for step in range(2):
        before = {name: param.full_tensor().detach().clone() for name, param in model.named_parameters()}
        torch.manual_seed(100 + 10 * rank + step)
        x = torch.randn((3, 3), device="cuda", dtype=torch.float64)
        weights = torch.randn((3, 4), device="cuda", dtype=torch.float64)
        expected_direction = {}
        expected_statistic = {}
        for name, gradients in samples(reference, x, weights).items():
            direction = reference_snat(gradients, DAMPING)
            statistic = gradients.square().sum(0)
            for value in (direction, statistic):
                dist.all_reduce(value, op=dist.ReduceOp.AVG)
            expected_direction[name] = direction
            expected_statistic[name] = statistic
        (model(x) * weights).sum().backward()
        prev_snat = {name: param.snat.to_local().clone() for name, param in model.named_parameters()}
        # A second SNAT backward without zero_grad() must fail loudly on every rank and preserve previous .snat.
        accum_rejected = False
        try:
            (model(x) * weights).sum().backward()
        except RuntimeError:
            accum_rejected = True
        snat_preserved = all(
            torch.equal(param.snat.to_local(), prev_snat[name]) for name, param in model.named_parameters()
        )
        check(f"step {step}: SNAT rejects second backward without zero_grad()", accum_rejected and snat_preserved)
        captured = counters["stats"]["unique_graphs"]
        optimizer.step()
        captured = counters["stats"]["unique_graphs"] - captured
        for param in model.parameters():
            assert param.grad.to_local().is_cuda
        check(
            f"step {step}: SNAT equals averaged per-rank oracle",
            all(
                matches(param.snat.full_tensor(), expected_direction[name], len(x))
                for name, param in model.named_parameters()
            ),
        )
        check(
            f"step {step}: TrueGrad equals averaged per-rank oracle",
            all(
                matches(param.sum_grad_squared.full_tensor(), expected_statistic[name], len(x))
                for name, param in model.named_parameters()
            ),
        )
        check(f"step {step}: one compiled update, allowing graph reuse", captured == 1 if step == 0 else captured <= 1)
        with torch.no_grad():
            for name, param in reference.named_parameters():
                param.add_(expected_direction[name], alpha=-LR)
        actual = {name: param.full_tensor() for name, param in model.named_parameters()}
        check(
            f"step {step}: parameters match the SNAT SGD oracle",
            all(matches(actual[name], param, len(x)) for name, param in reference.named_parameters()),
        )
        check(
            f"step {step}: every parameter moves",
            all(not torch.equal(actual[name], old) for name, old in before.items()),
        )
        optimizer.zero_grad()
    observer.remove()

    # TrueGrad-only observer accumulates cleanly across 2 microbatches without zero_grad().
    tg_obs = heavyball.observe(model, truegrad=True, snat=None, distributed="local", loss_reduction="sum")
    expected_tg = {name: torch.zeros_like(param) for name, param in reference.named_parameters()}
    for microbatch in range(2):
        torch.manual_seed(300 + 10 * rank + microbatch)
        x = torch.randn((3, 3), device="cuda", dtype=torch.float64)
        weights = torch.randn((3, 4), device="cuda", dtype=torch.float64)
        for name, gradients in samples(reference, x, weights).items():
            stat = gradients.square().sum(0)
            dist.all_reduce(stat, op=dist.ReduceOp.AVG)
            expected_tg[name].add_(stat)
        (model(x) * weights).sum().backward()
    check(
        "TrueGrad accumulates cleanly across 2 microbatches",
        all(
            matches(param.sum_grad_squared.full_tensor(), expected_tg[name], len(x))
            for name, param in model.named_parameters()
        ),
    )
    tg_obs.remove()
    optimizer.zero_grad()
    dist.barrier()
    if rank == 0:
        print(
            f"SUMMARY passed={sum(results)} failed={len(results) - sum(results)} total={len(results)} skipped=0 "
            f"mesh={mesh_shape} device={torch.cuda.get_device_name()} torch={torch.__version__} mode={heavyball.MODE} "
            f"wall_s={time.monotonic() - started:.3f}",
            flush=True,
        )
    dist.destroy_process_group()
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
