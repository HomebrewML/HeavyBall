"""Four-rank occurrence-owner acceptance; HB4_MESH=fsdp selects FSDP over HSDP.

check(mesh, owner_mesh) accepts CPU meshes for isolated admission-shim diagnostics.
The GPU main also retains real fully_shard/backward SOAP and extension checks.
"""

import copy
import json
import math
import os
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from check_hb4_occurrences import decode_scaled, encode_scaled, norm_policy, wide
from check_hb4_reductions import compare as compare_numpy
from check_hb4_reductions import full
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

import heavyball as hb
from heavyball import compiler


def shard(value):
    return value.to_local() if isinstance(value, DTensor) else value


class Model(torch.nn.Module):
    def __init__(self, rows, offset):
        super().__init__()
        generator = torch.Generator(device="cuda").manual_seed(17)
        self.weights = torch.nn.ParameterList([
            torch.nn.Parameter(torch.randn(row, 5, generator=generator, device="cuda", dtype=torch.float64) / 10)
            for row in rows
        ])
        self.offset = torch.nn.Parameter(torch.tensor([0.1], device="cuda", dtype=torch.float64)) if offset else None

    def forward(self, x):
        loss = sum((x @ weight.T).sin().square().sum() for weight in self.weights)
        return loss if self.offset is None else loss + self.offset.square().sum()


@hb.transform(state={"m": hb.Vector(), "count": hb.Scalar(initial=2**53 + 1, dtype=torch.int64)})
def external(direction, state):
    mean = 0.7 * state["m"] + direction
    result = (mean @ mean.T) @ mean if mean.ndim == 2 else mean
    return result, {"m": mean, "count": state["count"] + 1}


def snapshot(optimizer):
    return [(shard(p).clone(), {key: shard(value).clone() for key, value in optimizer.state[p].items()})
            for p in optimizer._parameters]


def unchanged(optimizer, saved):
    for p, (parameter, state) in zip(optimizer._parameters, saved):
        torch.testing.assert_close(shard(p), parameter, rtol=0, atol=0)
        assert set(optimizer.state[p]) == set(state)
        for key, value in state.items():
            torch.testing.assert_close(shard(optimizer.state[p][key]), value, rtol=0, atol=0)


def compare_model(optimizer, reference):
    plan = optimizer._owner_plan
    for actual, expected in zip(optimizer.explain()["parameters"], reference.explain()["parameters"]):
        assert actual["logical_state_bytes"] == expected["logical_state_bytes"]
    for i, (p, q) in enumerate(zip(optimizer._parameters, reference._parameters)):
        torch.testing.assert_close(p.full_tensor(), q, rtol=1e-10, atol=1e-12)
        assert set(optimizer.state[p]) == {key for key in reference.state[q]
            if plan["homes"].get((i, key), plan["rank"]) == plan["rank"]}
        for key, expected in reference.state[q].items():
            owner = plan["homes"].get((i, key))
            if owner is None:
                value = optimizer.state[p][key]
                value = value.full_tensor() if isinstance(value, DTensor) else value
            else:
                value = optimizer.state[p][key].clone() if plan["rank"] == owner else torch.empty_like(expected)
                dist.broadcast(value, src=plan["ranks"][owner], group=optimizer.execution.mesh.get_group())
            torch.testing.assert_close(value, expected, rtol=1e-9 if expected.is_floating_point() else 0,
                                       atol=1e-11 if expected.is_floating_point() else 0)


def check_model(mesh, execution_mesh, rank, rows=(4, 3, 2, 1), offset=True, custom=False):
    model, reference_model = Model(rows, offset), Model(rows, offset)
    fully_shard(model, mesh=mesh)
    model.set_gradient_divide_factor(4.0)
    recipe = external() if custom else hb.soap(refresh=hb.Every(2))
    optimizer = (hb.Optimizer(model, recipe, lr=0.01, weight_decay=0.02, execution=hb.Shard(execution_mesh))
                 if custom else hb.SOAP(model, lr=0.01, weight_decay=0.02, refresh=hb.Every(2),
                                        execution=hb.Shard(execution_mesh)))
    reference = hb.Optimizer(reference_model, recipe, lr=0.01, weight_decay=0.02)
    identities = [(id(p), shard(p).data_ptr()) for p in model.parameters()]
    graphs, backend = [], compiler.heavyball_backend

    def counted(graph, inputs, **kwargs):
        graphs.append(graph)
        return backend(graph, inputs, **kwargs)

    compiler.heavyball_backend = counted
    from heavyball.distributed import bind_phase

    optimizer._phase = bind_phase(optimizer)
    try:
        for step in range(3):
            optimizer.zero_grad()
            reference.zero_grad()
            for source in range(4):
                generator = torch.Generator(device="cuda").manual_seed(100 + 4 * step + source)
                data = torch.randn(4, 5, generator=generator, device="cuda", dtype=torch.float64) / 3
                if source == rank:
                    model(data).div(4).backward()
                reference_model(data).div(16).backward()
            gradients = [(p.grad, shard(p.grad).clone()) for p in model.parameters()]
            for p, q in zip(model.parameters(), reference_model.parameters()):
                global_gradient = p.grad.full_tensor()
                torch.testing.assert_close(global_gradient, q.grad, rtol=1e-12, atol=1e-13)
                # Isolate placement from SOAP's sensitivity to tiny gradient differences.
                q.grad = global_gradient.clone()
            optimizer.step()
            compiler.heavyball_backend = backend
            reference.step()
            compiler.heavyball_backend = counted
            assert bool(optimizer.last_step_accepted)
            compare_model(optimizer, reference)
            for p, (identity, pointer), (gradient, saved) in zip(model.parameters(), identities, gradients):
                assert id(p) == identity and shard(p).data_ptr() == pointer and p.grad is gradient
                torch.testing.assert_close(shard(p.grad), saved, rtol=0, atol=0)
        assert len(graphs) == 1, len(graphs)
        plan = optimizer._owner_plan
        for (i, path), owner in plan["homes"].items():
            assert (path in optimizer.state[optimizer._parameters[i]]) == (owner == plan["rank"])

        saved = snapshot(optimizer)
        bad_rank = 2 if mesh.ndim == 2 else 0
        if rank == bad_rank:
            assert shard(model.weights[0].grad).numel()
            shard(model.weights[0].grad).fill_(float("inf"))
        optimizer.step()
        assert not bool(optimizer.last_step_accepted) and float(optimizer._last_found_inf) == 1
        unchanged(optimizer, saved)
        optimizer.zero_grad(set_to_none=True)
        optimizer.step()
        assert bool(optimizer.last_step_accepted)
        unchanged(optimizer, saved)
        for p, q in zip(optimizer._parameters, reference._parameters):
            p.grad, q.grad = torch.zeros_like(p), torch.zeros_like(q)
        optimizer.step()
        compiler.heavyball_backend = backend
        reference.step()
        compiler.heavyball_backend = counted
        compare_model(optimizer, reference)
        assert len(graphs) == 1, len(graphs)

        checkpoint = optimizer.state_dict()
        optimizer.load_state_dict(checkpoint)
        saved = snapshot(optimizer)
        wrong = {**checkpoint, "heavyball_execution": {**checkpoint["heavyball_execution"], "occurrences": ()}}
        try:
            optimizer.load_state_dict(wrong)
        except ValueError as error:
            assert "same explicit mesh" in str(error)
        else:
            raise AssertionError("changed owner checkpoint mapping was accepted")
        unchanged(optimizer, saved)
        coupled, path = next((i, path) for (i, path) in plan["homes"]
                             if optimizer._schemas[i][path].shape == "parameter")
        parameter = optimizer._parameters[coupled]
        spec = optimizer._schemas[coupled][path]
        value = distribute_tensor(torch.zeros(spec.shape_for(parameter), dtype=spec.dtype_for(parameter), device=parameter.device),
                                  mesh, parameter.placements)
        invalid = {**checkpoint, "state": {key: dict(fields) for key, fields in checkpoint["state"].items()}}
        keys = [key for group in checkpoint["param_groups"] for key in group["params"]]
        if plan["rank"] == plan["homes"][(coupled, path)]:
            invalid["state"][keys[coupled]][path] = value
        with patch.object(DTensor, "full_tensor", side_effect=AssertionError("owner checkpoint attempted a collective")):
            try:
                optimizer.load_state_dict(invalid)
            except ValueError as error:
                assert "owner-local histories" in str(error)
            else:
                raise AssertionError("owner-local DTensor checkpoint field was accepted")
        unchanged(optimizer, saved)
        optimizer.load_state_dict(checkpoint)
        optimizer.zero_grad(set_to_none=True)
        optimizer.step()
        unchanged(optimizer, saved)

        old_owners = dict(optimizer._owners)
        extra = torch.nn.Parameter(distribute_tensor(torch.ones(2, 5, device="cuda", dtype=torch.float64),
                                                    mesh, model.weights[0].placements))
        extra_reference = torch.nn.Parameter(torch.ones(2, 5, device="cuda", dtype=torch.float64))
        optimizer.add_param_group({"params": [extra]})
        reference.add_param_group({"params": [extra_reference]})
        assert all(optimizer._owners[name] == owner for name, owner in old_owners.items())
        unchanged(optimizer, saved)
        optimizer.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        extra.grad, extra_reference.grad = torch.ones_like(extra), torch.ones_like(extra_reference)
        optimizer.step()
        compiler.heavyball_backend = backend
        reference.step()
        compiler.heavyball_backend = counted
        compare_model(optimizer, reference)
        assert optimizer.explain()["placement"]["strategy"] == "owners"
        print(rank, "native owner PASS", mesh.shape, execution_mesh.shape, rows, custom, flush=True)
    finally:
        compiler.heavyball_backend = backend
        optimizer.close()
        reference.close()


COUNT_START = 2 ** 53 + 1


@hb.transform(state={"a": hb.Vector(), "count": hb.Scalar(initial=COUNT_START, dtype=torch.int64)})
def coordinates(direction, state, *, ready=True, allowed=True):
    """A public extension whose weighted sum depends on logical coordinate order."""
    a = .5 * state["a"] + direction
    weights = torch.arange(1, a.numel() + 1, dtype=a.dtype, device=a.device).reshape_as(a)
    return hb.Proposal(direction=a + (a * weights).sum(),
                       state={"a": a, "count": state["count"] + 1}, ready=ready, valid=allowed)


def owned_homes(fields, paths, mesh):
    """Find unique residence from actual state, independently of the planner."""
    present = [None] * mesh.size()
    dist.all_gather_object(present, {path: path in fields for path in paths}, group=mesh.get_group())
    ranks = dist.get_process_group_ranks(mesh.get_group())
    homes = {}
    for path in paths:
        holders = [rank for rank, record in zip(ranks, present) if record[path]]
        assert len(holders) == 1, (path, holders)
        homes[path] = holders[0]
    return homes


def owned_value(fields, path, shape, dtype, device, mesh, homes):
    if dist.get_rank() == homes[path]:
        assert path in fields and not isinstance(fields[path], DTensor)
        assert tuple(fields[path].shape) == tuple(shape) and fields[path].dtype == dtype
        value = fields[path].clone()
    else:
        assert path not in fields
        value = torch.empty(shape, dtype=dtype, device=device)
    dist.broadcast(value, src=homes[path], group=mesh.get_group())
    return value


def check(mesh, owner_mesh):
    shapes = ((1, 5), (5, 3))
    placements = ((Shard(0),), (Shard(1),)) if mesh.ndim == 1 else (
        (Replicate(), Shard(0)), (Shard(0), Shard(1)))
    parameters = [torch.nn.Parameter(distribute_tensor(
        torch.linspace(-.2, .3, math.prod(shape), dtype=dtype, device=mesh.device_type).reshape(shape), mesh, placement))
        for shape, dtype, placement in zip(shapes, (torch.float32, torch.float64), placements)]
    expected = [full(p).detach().cpu().double().numpy().copy() for p in parameters]
    histories = [{"m": np.zeros_like(p), "a": np.zeros_like(p), "n": np.zeros_like(p),
                  "initialized": False, "updates": 0} for p in expected]
    identities = [(id(p), shard(p).data_ptr()) for p in parameters]
    controls = [{name: torch.tensor(True, device=p.device) for name in ("ready", "allowed")} for p in parameters]
    rates = (.003, .007)
    recipe = hb.chain(hb.clip_norm(maximum=.4),
                      hb.map_parameters(hb.chain(hb.sgd(beta=.5), coordinates(), hb.sgd(beta=.25))))
    graphs, errors = [], []
    backend = compiler.heavyball_backend

    def counted(graph, inputs, **kwargs):
        result = backend(graph, inputs, **kwargs)
        graphs.append(graph)
        return result

    with patch.object(compiler, "heavyball_backend", counted):
        optimizer = hb.Optimizer([{"params": [p], "lr": rate, f"recipe/1/{i}/1": control}
                                  for i, (p, rate, control) in enumerate(zip(parameters, rates, controls))], recipe,
                                 execution=hb.Shard(owner_mesh), parameter_policy=norm_policy)
    paths = tuple(f"recipe/1/{i}/1/{name}" for i in range(2) for name in ("a", "count"))
    homes = owned_homes(optimizer.state[parameters[0]], paths, owner_mesh)
    for i in range(2):
        assert homes[f"recipe/1/{i}/1/a"] == homes[f"recipe/1/{i}/1/count"]
    activity = ((True, False), (True, True), (False, True), (False, False),
                (True, True), (True, True), (True, False), (True, True))
    readiness = ((False, True), (True, True), (True, True), (True, True),
                 (True, False), (True, True), (True, True), (True, True))
    domain_updates, rebound_graphs = 0, None
    try:
        for step, (active, ready) in enumerate(zip(activity, readiness)):
            # Checkpoint loading replaces the runtime control cells in the groups.
            controls = [group[f"recipe/1/{i}/1"] for i, group in enumerate(optimizer.param_groups)]
            gradients = [np.sin(np.arange(p.size) + step + i).reshape(p.shape).astype(
                np.float32 if parameter.dtype == torch.float32 else np.float64).astype(np.float64)
                for i, (p, parameter) in enumerate(zip(expected, parameters))]
            for p, gradient, use, flag, control, placement in zip(parameters, gradients, active, ready, controls, placements):
                control["ready"].fill_(flag)
                p.grad = distribute_tensor(torch.as_tensor(gradient, dtype=p.dtype, device=p.device), mesh, placement) if use else None
            saved_gradients = [None if p.grad is None else (id(p.grad), shard(p.grad).clone()) for p in parameters]
            previous = [full(p).detach().double().clone() for p in parameters]
            norm = np.sqrt(sum(float((gradient * gradient).sum()) for gradient, use in zip(gradients, active) if use))
            coefficient = min(1., .4 / norm) if norm else 1.
            optimizer.step()
            assert bool(optimizer.last_step_accepted) and not bool(optimizer.last_numerical_failure)
            fields = optimizer.state[parameters[0]]
            domain_updates += any(use and flag for use, flag in zip(active, ready))
            for i, (p, raw, use, flag, target, history, rate) in enumerate(
                    zip(parameters, gradients, active, ready, expected, histories, rates)):
                update = np.zeros_like(target)
                if use:
                    history["initialized"] = True
                if use and flag:
                    m = .5 * history["m"] + coefficient * raw
                    a = .5 * history["a"] + m
                    direction = a + np.sum(a * np.arange(1, a.size + 1).reshape(a.shape))
                    n = .25 * history["n"] + direction
                    update = -rate * (np.linalg.norm(target) + 1) * n
                    target += update
                    history.update(m=m, a=a, n=n, updates=history["updates"] + 1)
                    if p.dtype == torch.float32:
                        target[:] = target.astype(np.float32)
                        for key in ("m", "a", "n"):
                            history[key] = history[key].astype(np.float32).astype(np.float64)
                compare_numpy(p, target)
                error, limit = compare_numpy(full(p).double() - previous[i], update, p.dtype)
                errors.append({"step": step, "member": i, "visible_update_error": error, "limit": limit})
                prefix = f"recipe/1/{i}"
                for suffix, expected_history in (("0/m", history["m"]), ("2/m", history["n"])):
                    value = fields[f"{prefix}/{suffix}"]
                    assert isinstance(value, DTensor) and value.placements == p.placements
                    assert value.dtype == p.dtype and shard(value).shape == shard(p).shape
                    compare_numpy(value, expected_history)
                a = owned_value(fields, f"{prefix}/1/a", p.shape, p.dtype, p.device, owner_mesh, homes)
                compare_numpy(a, history["a"])
                count = owned_value(fields, f"{prefix}/1/count", (), torch.int64, p.device, owner_mesh, homes)
                assert int(count) == (COUNT_START + history["updates"] if history["initialized"] else 0)
                assert int(fields[f"{prefix}/@updates"]) == history["updates"]
                assert bool(fields[f"{prefix}/@initialized"]) == history["initialized"]
                assert (id(p), shard(p).data_ptr()) == identities[i]
                assert p.grad is None if not use else id(p.grad) == saved_gradients[i][0] and torch.equal(shard(p.grad), saved_gradients[i][1])
            assert int(fields["@updates"]) == domain_updates
            assert not optimizer.state[parameters[1]]
            if step == 1:
                saved = snapshot(optimizer)
                checkpoint = copy.deepcopy(optimizer.state_dict())
                for state in optimizer.state.values():
                    for value in state.values():
                        shard(value).zero_()
                optimizer.load_state_dict(checkpoint)
                unchanged(optimizer, saved)
            if step == 2:
                saved = snapshot(optimizer)
                parameters[0].grad = torch.zeros_like(parameters[0])
                if dist.get_rank() == 0:
                    assert shard(parameters[0].grad).numel()
                    shard(parameters[0].grad).fill_(float("inf"))
                optimizer.step()
                assert not bool(optimizer.last_step_accepted) and not bool(optimizer.last_numerical_failure)
                unchanged(optimizer, saved)
                shard(parameters[0].grad).zero_()
                controls[0]["allowed"].fill_(False)
                optimizer.step()
                assert not bool(optimizer.last_step_accepted) and bool(optimizer.last_numerical_failure)
                unchanged(optimizer, saved)
                controls[0]["allowed"].fill_(True)
                parameters[0].grad = None
            if step == 5:
                assert len(graphs) == 1, len(graphs)
                saved = snapshot(optimizer)
                checkpoint = copy.deepcopy(optimizer.state_dict())
                state_ids = [{key: (id(value), shard(value).data_ptr()) for key, value in state.items()}
                             for state in optimizer.state.values()]
                with patch.object(compiler, "heavyball_backend", counted):
                    optimizer.rebind()
                unchanged(optimizer, saved)
                assert optimizer.state_dict()["heavyball_execution"] == checkpoint["heavyball_execution"]
                assert owned_homes(optimizer.state[parameters[0]], paths, owner_mesh) == homes
                assert state_ids == [{key: (id(value), shard(value).data_ptr()) for key, value in state.items()}
                                     for state in optimizer.state.values()]
                optimizer.load_state_dict(checkpoint)
                unchanged(optimizer, saved)
            if step == 6:
                rebound_graphs = len(graphs)
        assert 1 <= len(graphs) <= 2 and len(graphs) == rebound_graphs, len(graphs)
        print(json.dumps({"rank": dist.get_rank(), "owner_occurrences": True, "successful_graphs": len(graphs),
                          "history_homes": homes, "member_updates": [h["updates"] for h in histories],
                          "cold_ready_false": True, "checkpoint_continuation": True, "rebind_continuation": True,
                          "updates": errors}), flush=True)
    finally:
        optimizer.close()


def check_encoding(mesh, owner_mesh, size):
    placement = (Shard(0),) * mesh.ndim
    parameter = torch.nn.Parameter(distribute_tensor(
        torch.arange(1, size + 1, dtype=torch.float32, device=mesh.device_type), mesh, placement))
    codec = hb.Codec(encode_scaled, decode_scaled,
                     {"scale": hb.Scalar(), "correction": hb.Vector(dtype=torch.float64)})
    graphs, backend = [], compiler.heavyball_backend

    def counted(graph, inputs, **kwargs):
        result = backend(graph, inputs, **kwargs)
        graphs.append(graph)
        return result

    with patch.object(compiler, "heavyball_backend", counted):
        optimizer = hb.Optimizer([parameter], wide(), lr=.01, parameter_encoding=codec,
                                 parameter_policy=norm_policy, execution=hb.Shard(owner_mesh))
    fields = optimizer.state[parameter]
    paths = ("@parameter/@scale", "@parameter/@correction")
    homes = owned_homes(fields, paths, owner_mesh)
    assert homes[paths[0]] == homes[paths[1]]
    expected = full(parameter).detach().cpu().double().numpy().copy()
    identity = id(parameter), shard(parameter).data_ptr()
    try:
        for step in range(5):
            gradient = (np.sin(np.arange(size) + step).astype(np.float32).astype(np.float64)
                        if step < 3 else np.zeros(size))
            parameter.grad = distribute_tensor(torch.as_tensor(gradient, dtype=parameter.dtype, device=parameter.device),
                                                mesh, placement)
            saved_gradient = id(parameter.grad), shard(parameter.grad).clone()
            previous = expected.copy()
            update = -.01 * (np.linalg.norm(previous) + 1) * gradient
            expected += update
            optimizer.step()
            assert bool(optimizer.last_step_accepted) and not bool(optimizer.last_numerical_failure)
            scale = max(1., np.linalg.norm(expected))
            primary = (expected / scale).astype(np.float32).astype(np.float64)
            correction = expected - primary * scale
            fields = optimizer.state[parameter]
            actual_scale = owned_value(fields, paths[0], (), torch.float64, parameter.device, owner_mesh, homes)
            actual_correction = owned_value(fields, paths[1], parameter.shape, torch.float64,
                                            parameter.device, owner_mesh, homes)
            compare_numpy(parameter, primary)
            compare_numpy(actual_scale, np.asarray(scale))
            compare_numpy(actual_correction, correction)
            reconstructed = full(parameter).double() * actual_scale + actual_correction
            compare_numpy(reconstructed, expected)
            compare_numpy(reconstructed - torch.as_tensor(previous, device=parameter.device), update)
            assert (id(parameter), shard(parameter).data_ptr()) == identity
            assert id(parameter.grad) == saved_gradient[0] and torch.equal(shard(parameter.grad), saved_gradient[1])
            if step == 1:
                saved = snapshot(optimizer)
                checkpoint = copy.deepcopy(optimizer.state_dict())
                for value in fields.values():
                    shard(value).zero_()
                optimizer.load_state_dict(checkpoint)
                unchanged(optimizer, saved)
            if step == 2:
                saved = snapshot(optimizer)
                if dist.get_rank() == 0:
                    shard(parameter.grad).fill_(float("inf"))
                optimizer.step()
                assert not bool(optimizer.last_step_accepted)
                unchanged(optimizer, saved)
            if step == 3:
                version = parameter._version
                if dist.get_rank() == 0:
                    shard(parameter).data[0] += 1.
                assert parameter._version == version
                expected = full(parameter).detach().cpu().double().numpy().copy()
        assert len(graphs) == 1, len(graphs)
        print(json.dumps({"rank": dist.get_rank(), "owner_policy_and_codec": True, "size": size,
                          "successful_graphs": len(graphs), "history_homes": homes}), flush=True)
    finally:
        optimizer.close()


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        mode = os.environ.get("HB4_MESH", "hsdp")
        mesh = init_device_mesh("cuda", (4,) if mode == "fsdp" else (2, 2),
                                mesh_dim_names=("shard",) if mode == "fsdp" else ("replicate", "shard"))
        execution_mesh = mesh if mode == "fsdp" else mesh["shard"] if mode == "subgroup" else init_device_mesh("cuda", (4,))
        if mode != "subgroup":
            check(mesh, execution_mesh)
            for size in (1, 5):
                check_encoding(mesh, execution_mesh, size)
        check_model(mesh, execution_mesh, rank)
        check_model(mesh, execution_mesh, rank, rows=(3,), offset=False)
        check_model(mesh, execution_mesh, rank, custom=True)
        if mode != "fsdp":
            model = Model((4,), False)
            fully_shard(model, mesh=mesh)
            try:
                hb.SOAP(model, execution=hb.Shard(mesh["replicate"]))
            except ValueError as error:
                assert "does not cover" in str(error)
            else:
                raise AssertionError("incomplete owner mesh coverage was accepted")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
