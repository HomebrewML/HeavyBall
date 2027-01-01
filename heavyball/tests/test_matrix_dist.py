"""World-4 distributed gate for one optimizer (`--optimizer <name>`): HSDP 2x2, FSDP 4 and plain
replication step identically to one process on the gathered model with a mid-run add_param_group,
empty shards, zero graph breaks, and DCP round trip. `--reshard save <dir>` / `--reshard load <dir>`
verify checkpoint resharding across world size changes (including owner-only whole-leaf state and
optional `--storage bfloat16+8`)."""

import faulthandler
import inspect
import os
import shutil
import sys
import time
from functools import partial

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch._dynamo.utils import counters
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

import heavyball

RESULTS = []
HYPER = dict(lr=0.05, betas=(0.8, 0.9), eps=1e-6, weight_decay=0.1)
OPTIMIZER = sys.argv[sys.argv.index("--optimizer") + 1] if "--optimizer" in sys.argv else "MuonAdamW"
STORAGE = sys.argv[sys.argv.index("--storage") + 1] if "--storage" in sys.argv else "float32"
MASTER_WEIGHTS = sys.argv[sys.argv.index("--master-weights") + 1] if "--master-weights" in sys.argv else False
if MASTER_WEIGHTS == "true":
    MASTER_WEIGHTS = True
elif MASTER_WEIGHTS == "false":
    MASTER_WEIGHTS = False


def check(name, ok):
    flag = torch.tensor([int(bool(ok))], device="cuda")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    RESULTS.append(bool(flag.item()))
    if dist.get_rank() == 0:
        print("PASS" if flag.item() else "FAIL", name, flush=True)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(6, 5)
        self.b = torch.nn.Linear(5, 7)
        self.c = torch.nn.Linear(7, 1)
        self.e = torch.nn.Parameter(torch.randn(3, 4, 2))

    def forward(self, x):
        return self.c(torch.tanh(self.b(torch.tanh(self.a(x))))).sum() + (self.e * self.e).sum()


def full(t):
    return t.full_tensor() if isinstance(t, DTensor) else t


def report(label, model, single, tol=1e-9):
    """Compare every rank's gathered parameters against rank 0's single-process reference."""
    ref_list = [None]
    if dist.get_rank() == 0:
        ref_list[0] = {key: p.detach().cpu() for key, p in single.named_parameters()}
    dist.broadcast_object_list(ref_list, src=0)
    ref_params = ref_list[0]
    gaps = {
        key: (full(p) - ref_params[key].to(device="cuda", dtype=p.dtype)).abs().max().item()
        for key, p in model.named_parameters()
    }
    everyone = [None] * dist.get_world_size()
    dist.all_gather_object(everyone, {key: gap for key, gap in gaps.items() if not gap <= tol})
    bad = {key: max(found.get(key, 0.0) for found in everyone) for key in {key for found in everyone for key in found}}
    if bad and dist.get_rank() == 0:
        print("GAPS", label, bad, flush=True)
    return bad


def groups(module):
    return [{"params": [p for name, p in module.named_parameters() if name != "e"]}, {"params": [module.e]}]


def batch(seed, dtype=torch.float64):
    torch.manual_seed(seed)
    return torch.randn(8, 6, device="cuda", dtype=dtype)


PRESETS = {
    "SOAP_kl": partial(heavyball.SOAP, kl=True),
    "SOAP_trms": partial(heavyball.SOAP, transport_rms=True),
    "SOAP_kl_trms_pinv": partial(heavyball.SOAP, kl=True, transport_rms=True, kl_pinv=True),
    "SOLP_trms": partial(heavyball.SOLP, transport_rms=True),
    "SOAPNAdam_trms": partial(heavyball.SOAPNAdam, transport_rms=True),
    "SOAPAdEMAMix_trms": partial(heavyball.SOAPAdEMAMix, transport_rms=True),
    "KLShampoo_pinv": partial(heavyball.KLShampoo, kl_pinv=True),
}


def build(mesh_shape, dtype=torch.float64):
    torch.manual_seed(0)
    model = Net().to("cuda", dtype)
    single = Net().to("cuda", dtype) if dist.get_rank() == 0 else None
    if single is not None:
        single.load_state_dict(model.state_dict())
    if mesh_shape:
        names = ("replicate", "shard") if len(mesh_shape) == 2 else ("shard",)
        fully_shard(model, mesh=init_device_mesh("cuda", mesh_shape, mesh_dim_names=names))
    cls = PRESETS[OPTIMIZER] if OPTIMIZER in PRESETS else getattr(heavyball, OPTIMIZER)
    sig = inspect.signature(cls)
    if (
        any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        and isinstance(cls, type)
        and issubclass(cls, heavyball.PSGDKron)
    ):
        sig = inspect.signature(heavyball.PSGDKron)
    hyper = {key: value for key, value in HYPER.items() if key in sig.parameters}
    if (
        "betas" in sig.parameters
        and isinstance(sig.parameters["betas"].default, tuple)
        and len(sig.parameters["betas"].default) == 3
    ):
        hyper["betas"] = (0.8, 0.9, 0.99)
    hyper["storage_dtype"] = STORAGE
    if MASTER_WEIGHTS:
        hyper["master_weights"] = MASTER_WEIGHTS
    return model, single, cls, hyper


def alone(fn):
    import heavyball.optimizer
    import heavyball.sharding

    saved = heavyball.sharding.world, heavyball.sharding.rank, heavyball.optimizer.world, heavyball.optimizer.rank
    heavyball.sharding.world = heavyball.optimizer.world = lambda: 1
    heavyball.sharding.rank = heavyball.optimizer.rank = lambda: 0
    try:
        return fn()
    finally:
        heavyball.sharding.world, heavyball.sharding.rank, heavyball.optimizer.world, heavyball.optimizer.rank = saved


def setting(name, mesh_shape):
    counters.clear()
    model, single, cls, hyper = build(mesh_shape)
    opt = cls(groups(model)[:1], **hyper)
    ref = alone(lambda: cls(groups(single)[:1], **hyper)) if single is not None else None
    initial = {key: full(p).detach().clone() for key, p in model.named_parameters()}
    matched, skipped = True, True
    for step in range(4):
        if step == 2:
            opt.add_param_group(groups(model)[1])
            if ref is not None:
                alone(lambda: ref.add_param_group(groups(single)[1]))
        x = batch(100 + step)
        model(x).backward()
        if single is not None:
            single(x).backward()
        omitted = ("b.weight",) if step == 0 else ("a.weight",) if step == 2 else ()
        before = {key: full(p).detach().clone() for key, p in model.named_parameters() if key in omitted}
        for key, param in model.named_parameters():
            if key in omitted:
                param.grad = None
            elif param.grad is not None:
                grad = param.grad.to_local() if isinstance(param.grad, DTensor) else param.grad
                assert grad.is_cuda
        if single is not None:
            for key, param in single.named_parameters():
                if key in omitted:
                    param.grad = None
        captured = counters["stats"]["unique_graphs"]
        opt.step()
        captured = counters["stats"]["unique_graphs"] - captured
        if ref is not None:
            alone(ref.step)
        check(f"{name} step {step + 1} captures at most one graph", captured <= 1)
        unchanged = [torch.equal(full(p), before[key]) for key, p in model.named_parameters() if key in before]
        skipped = all(unchanged) and skipped
        model.zero_grad()
        if single is not None:
            single.zero_grad()
        bad = report(f"{name} step {step + 1}", model, single)
        matched = not bad and matched
    check(f"{name} zero graph breaks", len(counters["graph_break"]) == 0)
    check(f"{name} delayed gradients and a mid-run group match one process at every step", matched)
    check(f"{name} absent gradients leave parameters unchanged", skipped)
    changed = [not torch.equal(full(p), initial[key]) for key, p in model.named_parameters() if p.ndim >= 2]
    check(f"{name} optimizer writes every matrix parameter", all(changed))
    shard_state = all(
        isinstance(opt.state[p][k], DTensor) == isinstance(p, DTensor)
        for group in opt.param_groups
        for p in group["params"]
        if not any(fn.whole for fn in opt.chains[opt.route(p, group)])
        for k in opt.state[p]
        if opt.state[p][k].ndim == p.ndim
    )
    check(f"{name} elementwise state carries the parameter placements", shard_state)
    if isinstance(opt, heavyball.elementwise.Modal):
        before_eval = {key: full(p).detach().clone() for key, p in model.named_parameters()}
        opt.eval()
        if ref is not None:
            alone(ref.eval)
        eval_changed = any(not torch.equal(full(p), before_eval[key]) for key, p in model.named_parameters())
        bad_eval = report(f"{name} eval()", model, single)
        opt.train()
        if ref is not None:
            alone(ref.train)
        bad_train = report(f"{name} train() restore", model, single)
        restore_gap = max((full(p) - before_eval[key]).abs().max().item() for key, p in model.named_parameters())
        check(
            f"{name} Modal eval()/train() matches one process and restores",
            eval_changed and not bad_eval and not bad_train and restore_gap <= 1e-12,
        )
    path = f"/tmp/heavyball_{OPTIMIZER}_{STORAGE}_dcp_{name}_{os.environ['MASTER_PORT']}"
    if dist.get_rank() == 0:
        shutil.rmtree(path, ignore_errors=True)
    dist.barrier()
    dcp.save({"optimizer": get_optimizer_state_dict(model, opt)}, checkpoint_id=path)
    before_dcp = {key: full(p).detach().clone() for key, p in model.named_parameters()}
    restored = cls(groups(model), **{**hyper, "lr": 0.5})
    restored.init_state()
    state = {"optimizer": get_optimizer_state_dict(model, restored)}
    dcp.load(state, checkpoint_id=path)
    set_optimizer_state_dict(model, restored, optim_state_dict=state["optimizer"])
    check(
        f"{name} init_state before dcp leaves parameters unchanged",
        all(torch.equal(full(p), before_dcp[key]) for key, p in model.named_parameters()),
    )
    x = batch(200)
    model(x).backward()
    if single is not None:
        single(x).backward()
    restored.step()
    if ref is not None:
        alone(ref.step)
    bad = report(f"{name} after the round trip", model, single)
    check(f"{name} dcp round trip then one step matches", not bad and restored.param_groups[0]["lr"] == HYPER["lr"])
    dist.barrier()
    if dist.get_rank() == 0:
        shutil.rmtree(path, ignore_errors=True)


def reshard(stage, path):
    world = dist.get_world_size()
    rank = dist.get_rank()
    dtype = torch.bfloat16 if MASTER_WEIGHTS else (torch.float32 if STORAGE == "bfloat16+8" else torch.float64)
    tol = 2e-2 if MASTER_WEIGHTS else (2e-3 if STORAGE == "bfloat16+8" else 1e-9)
    model, single, cls, hyper = build((world,), dtype=dtype)
    if (STORAGE == "bfloat16+8" or MASTER_WEIGHTS) and "precondition_frequency" in inspect.signature(cls).parameters:
        # Avoid pure-fp32 5-D null-space eigh discontinuity on rank-3 e=(3,4,2) while still seeding
        # and resharding all state tensors (left, right, qleft, qright, exp_avg, rms, and .ecc).
        hyper["precondition_frequency"] = 100
    opt = cls(groups(model), **hyper)
    if stage == "save":
        ref = alone(lambda: cls(groups(single), **hyper)) if single is not None else None
        for step in range(4):
            x = batch(100 + step, dtype=dtype)
            model(x).backward()
            if single is not None:
                single(x).backward()
            opt.step()
            if ref is not None:
                alone(ref.step)
            model.zero_grad()
            if single is not None:
                single.zero_grad()
            bad = report(f"world {world} step {step + 1}", model, single, tol=tol)
        check(f"world {world} ({STORAGE}): four steps match one process", not bad)
        if rank == 0:
            shutil.rmtree(path, ignore_errors=True)
        dist.barrier()
        dcp.save(
            {"model": get_model_state_dict(model), "optimizer": get_optimizer_state_dict(model, opt)},
            checkpoint_id=path,
        )
        if single is not None:
            single(batch(200, dtype=dtype)).backward()
            alone(ref.step)
            torch.save(
                {"world": world, "parameters": {key: value.cpu() for key, value in single.named_parameters()}},
                f"{path}/reference.pt",
            )
        return
    opt.init_state()
    state = {"model": get_model_state_dict(model), "optimizer": get_optimizer_state_dict(model, opt)}
    dcp.load(state, checkpoint_id=path)
    set_model_state_dict(model, state["model"])
    set_optimizer_state_dict(model, opt, optim_state_dict=state["optimizer"])
    # Verify restored clocks, owner-only whole-leaf state, and DTensor elementwise state BEFORE stepping.
    steps_ok = all(int(opt.state[p]["step"].item()) == 4 for g in opt.param_groups for p in g["params"])
    elem_dt_ok = all(
        isinstance(opt.state[p][k], DTensor) == isinstance(p, DTensor)
        for g in opt.param_groups
        for p in g["params"]
        if not any(fn.whole for fn in opt.chains[opt.route(p, g)])
        for k in opt.state[p]
        if opt.state[p][k].ndim == p.ndim
    )
    from heavyball.optimizer import _whole_split, chain_storage_keys

    owner_only_ok = True
    for g in opt.param_groups:
        for p in g["params"]:
            chain = opt.chains[opt.route(p, g)]
            split = _whole_split(chain)
            if split > 0:
                key_maps = chain_storage_keys(chain, g, p)
                whole_keys = {sk for km in key_maps[:split] for _, sk in km}
                tail_keys = {sk for km in key_maps[split:] for _, sk in km}
                present_whole = [k for k in opt.state[p] if k in whole_keys or k.removesuffix(".ecc") in whole_keys]
                present_tail = [k for k in opt.state[p] if k in tail_keys or k.removesuffix(".ecc") in tail_keys]
                if opt._owners[id(p)] == rank:
                    owner_only_ok = owner_only_ok and bool(present_whole)
                else:
                    owner_only_ok = owner_only_ok and not present_whole
                owner_only_ok = owner_only_ok and all(
                    isinstance(opt.state[p][k], DTensor) == isinstance(p, DTensor)
                    for k in present_tail
                    if opt.state[p][k].ndim == p.ndim
                )
    check(f"loaded at world {world} ({STORAGE}): restored step==4", steps_ok)
    check(f"loaded at world {world} ({STORAGE}): elementwise state has world-{world} DTensor placements", elem_dt_ok)
    check(f"loaded at world {world} ({STORAGE}): whole-leaf state resident only on owner rank", owner_only_ok)
    if STORAGE == "bfloat16+8" or MASTER_WEIGHTS:
        has_ecc = torch.tensor(
            [int(any(k.endswith(".ecc") for g in opt.param_groups for p in g["params"] for k in opt.state[p]))],
            device="cuda",
        )
        dist.all_reduce(has_ecc, op=dist.ReduceOp.MAX)
        expected_mw_dt = torch.uint8 if MASTER_WEIGHTS in (True, "bfloat16+16") else torch.int8
        ecc_ok = True
        for g in opt.param_groups:
            for p in g["params"]:
                if MASTER_WEIGHTS:
                    ecc_ok &= "param.ecc" in opt.state[p] and opt.state[p]["param.ecc"].dtype is expected_mw_dt
                    if expected_mw_dt is torch.uint8:
                        ecc_ok &= opt.state[p]["param.ecc"].shape == (*p.shape, 2)
                    ecc_ok &= isinstance(opt.state[p]["param.ecc"], DTensor) == isinstance(p, DTensor)
                if STORAGE == "bfloat16+8":
                    for k, v in opt.state[p].items():
                        if k == "param.ecc":
                            continue
                        if k.endswith(".ecc"):
                            ecc_ok &= v.dtype is torch.int8
                        elif v.dtype is torch.bfloat16:
                            ecc_ok &= k + ".ecc" in opt.state[p] and opt.state[p][k + ".ecc"].dtype is torch.int8
        check(
            f"loaded at world {world} ({STORAGE}, mw={MASTER_WEIGHTS}): .ecc tensors restored",
            bool(has_ecc.item()) and ecc_ok,
        )
    model(batch(200, dtype=dtype)).backward()
    opt.step()
    reference = torch.load(f"{path}/reference.pt")
    gaps = {
        key: (full(p) - reference["parameters"][key].to(device="cuda", dtype=p.dtype)).abs().max().item()
        for key, p in model.named_parameters()
    }
    bad = {key: gap for key, gap in gaps.items() if not gap <= tol}
    if bad and rank == 0:
        print("GAPS", f"loaded at world {world}", bad, flush=True)
    check(
        f"saved at world {reference['world']}, loaded at world {world} ({STORAGE}): step 5 matches one process", not bad
    )
    dist.barrier()
    if rank == 0:
        shutil.rmtree(path, ignore_errors=True)


def main():
    started = time.monotonic()
    faulthandler.dump_traceback_later(1800, exit=True)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    if "--reshard" in sys.argv:
        stage, path = sys.argv[sys.argv.index("--reshard") + 1 : sys.argv.index("--reshard") + 3]
        reshard(stage, os.path.abspath(path))
    else:
        meshes = (
            (("fsdp4", (4,)),) if "--smoke" in sys.argv else (("hsdp2x2", (2, 2)), ("fsdp4", (4,)), ("replicated", ()))
        )
        for name, mesh_shape in meshes:
            setting(name, mesh_shape)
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
