"""Run with torchrun --standalone --nproc-per-node=4 tests/check_hb4_distributed.py."""

import os
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Replicate, Shard

import heavyball as hb
from heavyball import compiler


def full(value):
    return value.full_tensor() if isinstance(value, DTensor) else value


def shard(value):
    return value.to_local() if isinstance(value, DTensor) else value


class Model(torch.nn.Module):
    def __init__(self, columns):
        super().__init__()
        generator = torch.Generator(device="cuda").manual_seed(71)
        self.weight = torch.nn.Parameter(torch.randn(3, columns, generator=generator, device="cuda", dtype=torch.float64) / 10)
        self.offset = torch.nn.Parameter(torch.tensor([0.1], device="cuda", dtype=torch.float64))

    def forward(self, x):
        return x @ self.weight.T + self.offset


def check(mesh, recipe, columns, rank, foreign_mesh=None):
    model, reference = Model(columns), Model(columns)
    fully_shard(model, mesh=mesh)
    model.set_gradient_divide_factor(4.0)
    optimizer = hb.Optimizer(model, recipe, lr=0.01, weight_decay=0.02)
    local = hb.Optimizer(reference, recipe, lr=0.01, weight_decay=0.02)
    identities = [(id(p), p.to_local().data_ptr()) for p in model.parameters()]
    graphs = []
    backend = compiler.heavyball_backend

    def counted(graph, inputs, **kwargs):
        graphs.append(graph)
        return backend(graph, inputs, **kwargs)

    compiler.heavyball_backend = counted
    from heavyball.distributed import bind_phase

    optimizer._phase = bind_phase(optimizer)
    try:
        for step in range(3):
            optimizer.zero_grad()
            local.zero_grad()
            for source in range(4):
                generator = torch.Generator(device="cuda").manual_seed(100 + source + 4 * step)
                data = torch.randn(4, columns, generator=generator, device="cuda", dtype=torch.float64) / 3
                if source == rank:
                    model(data).pow(4).sum().div(4).backward()
                reference(data).pow(4).sum().div(16).backward()
            gradients = [(p.grad, p.grad.to_local().clone()) for p in model.parameters()]
            for p, q in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(p.grad.full_tensor(), q.grad, rtol=1e-12, atol=1e-13)
            optimizer.step()
            compiler.heavyball_backend = backend
            local.step()
            compiler.heavyball_backend = counted
            for p, q, (identity, pointer), (gradient, saved) in zip(
                    model.parameters(), reference.parameters(), identities, gradients):
                torch.testing.assert_close(p.full_tensor(), q, rtol=1e-10, atol=1e-12)
                assert id(p) == identity and p.to_local().data_ptr() == pointer
                assert p.grad is gradient
                torch.testing.assert_close(p.grad.to_local(), saved, rtol=0, atol=0)
                for key, value in optimizer.state[p].items():
                    torch.testing.assert_close(full(value), local.state[q][key],
                                               rtol=1e-9 if value.is_floating_point() else 0,
                                               atol=1e-11 if value.is_floating_point() else 0)
            assert bool(optimizer.last_step_accepted)
        assert len(graphs) == 1, len(graphs)

        before = [(p.to_local().clone(), {key: shard(value).clone() for key, value in optimizer.state[p].items()})
                  for p in model.parameters()]
        if rank == 0:
            model.weight.grad.to_local().fill_(float("inf"))
        optimizer.step()
        assert not bool(optimizer.last_step_accepted)
        assert float(optimizer._last_found_inf) == 1
        for p, (saved, state) in zip(model.parameters(), before):
            torch.testing.assert_close(p.to_local(), saved, rtol=0, atol=0)
            for key in state:
                torch.testing.assert_close(shard(optimizer.state[p][key]), state[key], rtol=0, atol=0)

        optimizer.zero_grad(set_to_none=True)
        optimizer.step()
        assert bool(optimizer.last_step_accepted)
        for p, (saved, state) in zip(model.parameters(), before):
            assert p.grad is None
            torch.testing.assert_close(p.to_local(), saved, rtol=0, atol=0)
            for key in state:
                torch.testing.assert_close(shard(optimizer.state[p][key]), state[key], rtol=0, atol=0)
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        optimizer.step()
        assert bool(optimizer.last_step_accepted)
        for p, (_, state) in zip(model.parameters(), before):
            assert int(optimizer.state[p]["@updates"]) == int(state["@updates"]) + 1
        assert len(graphs) == 1, len(graphs)
        if all(optimizer._shard_local):
            assert optimizer.explain()["placement"]["strategy"] == "shard_local"
            assert all("all_gather" not in str(node.target) for node in graphs[0].graph.nodes)
            for p, schema in zip(model.parameters(), optimizer._schemas):
                for key, spec in schema.items():
                    if spec.shape == "parameter":
                        value = optimizer.state[p][key]
                        assert isinstance(value, DTensor) and value.placements == p.placements
                        assert value.to_local().numel() == p.to_local().numel()
        else:
            assert optimizer.explain()["placement"]["strategy"] == "replicated_compute"

        # Logical checkpoints restore both full and model-sharded state without changing the recipe.
        checkpoint = optimizer.state_dict()
        optimizer.load_state_dict(checkpoint)
        full_checkpoint = {**checkpoint, "state": {
            index: {key: full(value).clone() for key, value in state.items()}
            for index, state in checkpoint["state"].items()}}
        optimizer.load_state_dict(full_checkpoint)
        optimizer.zero_grad(set_to_none=True)
        optimizer.step()
        for p, saved in zip(model.parameters(), full_checkpoint["state"].values()):
            for key, value in saved.items():
                torch.testing.assert_close(full(optimizer.state[p][key]), value, rtol=0, atol=0)
        if foreign_mesh is not None:
            checkpoint = optimizer.state_dict()
            key = checkpoint["param_groups"][0]["params"][0]
            path = next(path for path, spec in optimizer._schemas[0].items() if spec.shape == "parameter")
            source = DTensor.from_local(full_checkpoint["state"][key][path].clone(), mesh, [Replicate()] * mesh.ndim)
            placements = tuple(Shard(1) if isinstance(placement, Shard) else placement
                               for placement in optimizer._parameters[0].placements)
            alternate = source.redistribute(placements=placements)
            for case in ("missing", "placements", "meta"):
                invalid = {**checkpoint, "state": {index: dict(state) for index, state in checkpoint["state"].items()}}
                if rank == 0:
                    if case == "missing":
                        invalid = None
                    elif case == "placements":
                        invalid["state"][key][path] = alternate
                    else:
                        invalid["state"][key][path] = torch.empty_like(full_checkpoint["state"][key][path], device="meta")
                with patch.object(DTensor, "redistribute", side_effect=AssertionError("transfer preceded checkpoint agreement")):
                    try:
                        optimizer.load_state_dict(invalid)
                    except ValueError as error:
                        assert "checkpoint" in str(error)
                    else:
                        raise AssertionError("rank-local invalid checkpoint was accepted")
                for p, saved in zip(model.parameters(), full_checkpoint["state"].values()):
                    for name, value in saved.items():
                        torch.testing.assert_close(full(optimizer.state[p][name]), value, rtol=0, atol=0)
            optimizer.load_state_dict(checkpoint)
            foreign = {**full_checkpoint, "state": {
                index: dict(state) for index, state in full_checkpoint["state"].items()}}
            first = next(iter(foreign["state"].values()))
            first["@updates"] = DTensor.from_local(first["@updates"].clone(), foreign_mesh,
                                                   [Replicate()] * foreign_mesh.ndim)
            with patch.object(DTensor, "full_tensor", side_effect=AssertionError("foreign mesh was gathered")):
                try:
                    optimizer.load_state_dict(foreign)
                except ValueError as error:
                    assert "current mesh" in str(error)
                else:
                    raise AssertionError("foreign-mesh scalar checkpoint was accepted")
            for p, saved in zip(model.parameters(), full_checkpoint["state"].values()):
                for key, value in saved.items():
                    torch.testing.assert_close(full(optimizer.state[p][key]), value, rtol=0, atol=0)
        print(rank, "native distributed phase PASS", mesh.shape, columns, recipe.describe(), flush=True)
    finally:
        compiler.heavyball_backend = backend


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        shape = (4,) if os.environ.get("HB4_MESH") == "fsdp" else (2, 2)
        mesh = init_device_mesh("cuda", shape, mesh_dim_names=("shard",) if len(shape) == 1 else ("replicate", "shard"))
        foreign_mesh = init_device_mesh("cuda", (2, 2) if len(shape) == 1 else (4,))
        check(mesh, hb.adamw(), 5, rank, foreign_mesh=foreign_mesh)

        @hb.transform(state={"m": hb.Vector(initial=1), "count": hb.Scalar(initial=2**53 + 1, dtype=torch.int64)},
                      shard_local=True)
        def external(direction, state):
            value = 0.5 * state["m"] + direction
            return value, {"m": value, "count": state["count"] + 1}

        check(mesh, external(), 5, rank)
        check(mesh, hb.chain(hb.momentum(beta=0.7), hb.rms(beta=0.8)), 5, rank)
        check(mesh, hb.graft(hb.momentum(beta=0.7), hb.rms(beta=0.8)), 5, rank)
        check(mesh, hb.soap(axes=(0,), refresh=hb.Every(2)), 5, rank)
        check(mesh, hb.soap(refresh=hb.Every(2)), 3, rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
