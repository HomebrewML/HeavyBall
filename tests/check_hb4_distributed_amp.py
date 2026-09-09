"""Four-GPU HSDP GradScaler regression, including recovery after global rejection."""

import os

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

import heavyball as hb


def check(mesh, rank, explicit):
    model = torch.nn.Linear(2, 2, bias=False, device="cuda", dtype=torch.float64)
    with torch.no_grad():
        model.weight.fill_(0.2)
    fully_shard(model, mesh=mesh)
    model.set_gradient_divide_factor(4.0)
    optimizer = hb.AdamW(model, lr=0.01)
    reference = torch.nn.Parameter(model.weight.full_tensor().detach().clone())
    ordinary = torch.optim.AdamW([reference], lr=0.01, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", init_scale=8.0, growth_interval=1)
    identity, pointer = id(model.weight), model.weight.to_local().data_ptr()
    for step, reject in enumerate((False, True, False)):
        optimizer.zero_grad()
        data = torch.tensor([[1., 2.], [3., -1.]], device="cuda", dtype=torch.float64) * (rank + step + 1) / 4
        scale = scaler.get_scale()
        scaler.scale(model(data).square().sum()).backward()
        parameter, gradient = model.weight, model.weight.grad
        if not reject:
            reference.grad = gradient.full_tensor().detach() / scale
        if reject and rank == 0:
            gradient.to_local().fill_(float("inf"))
        if explicit:
            scaler.unscale_(optimizer)
        saved_gradient = gradient.to_local().clone()
        gradient_pointer = gradient.to_local().data_ptr()
        before = parameter.to_local().clone()
        state = {key: (value.to_local() if isinstance(value, DTensor) else value).clone()
                 for key, value in optimizer.state[parameter].items()}
        scaler.step(optimizer)
        scaler.update()
        assert scaler.get_scale() == scale * (0.5 if reject else 2.0)
        assert bool(optimizer.last_step_accepted) != reject
        assert float(optimizer._last_found_inf) == float(reject)
        assert id(model.weight) == identity and parameter.to_local().data_ptr() == pointer
        assert parameter.grad is gradient and gradient.to_local().data_ptr() == gradient_pointer
        torch.testing.assert_close(gradient.to_local(), saved_gradient, rtol=0, atol=0)
        if reject:
            torch.testing.assert_close(parameter.to_local(), before, rtol=0, atol=0)
            for key in state:
                value = optimizer.state[parameter][key]
                torch.testing.assert_close(value.to_local() if isinstance(value, DTensor) else value,
                                           state[key], rtol=0, atol=0)
        else:
            ordinary.step()
            torch.testing.assert_close(parameter.full_tensor(), reference, rtol=1e-12, atol=1e-12)
    print(rank, "distributed AMP, explicit_unscale=", explicit, "PASS", flush=True)


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("replicate", "shard"))
        check(mesh, rank, False)
        check(mesh, rank, True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
