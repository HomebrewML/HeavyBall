"""CUDA SAM phases, failed-closure recovery and native observation backends."""

import argparse
import copy
import math
import os
import sys
import time

import torch
import torch.distributed as dist
from torch import nn
from torch._dynamo.utils import counters
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from torch.func import grad, vmap

import heavyball
from heavyball.tests.test_observe import reference_snat

DAMPING = 0.125
BALL = 0.0625
LR = 0.015625
MESH = None


def full(value):
    return value.full_tensor() if isinstance(value, DTensor) else value


def require(condition, message):
    flag = torch.as_tensor(condition, device="cuda", dtype=torch.int32)
    if dist.is_initialized():
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    assert flag.item(), message


def close(actual, expected):
    actual = full(actual)
    assert actual.is_cuda and expected.is_cuda
    # S=3, damping=1/8 bounds the damped Gram condition number by 25. Small fp64
    # inputs avoid overflow; the factor covers the two losses, solve, lift and update.
    bound = 128 * torch.finfo(torch.float64).eps * (3 + expected.numel()) * 25
    require(torch.linalg.vector_norm(actual - expected) <= bound * torch.linalg.vector_norm(expected), "oracle")


def model():
    net = nn.Linear(3, 8, bias=False, device="cuda", dtype=torch.float64)
    with torch.no_grad():
        net.weight.copy_((torch.arange(24, device="cuda", dtype=torch.float64).reshape(8, 3) - 9) / 64)
    if MESH is not None:
        fully_shard(net, mesh=MESH)
    return net


def inputs():
    rank = dist.get_rank() if dist.is_initialized() else 0
    x = torch.tensor([[1, -0.5, 0.25], [-0.25, 0.75, 1], [0.5, 0.25, -0.75]], device="cuda", dtype=torch.float64)
    return x + rank / 16


def average(value):
    if dist.is_initialized():
        dist.all_reduce(value, op=dist.ReduceOp.AVG)
    return value


def same_state(left, right):
    if isinstance(left, torch.Tensor):
        require(torch.equal(full(left), full(right)), "optimizer state changed")
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            same_state(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            same_state(a, b)
    else:
        assert left == right


def _expected_perturb(original, first, ball, adaptive, normalizer, eps=1e-12):
    raw_dir = first * (original.square() if adaptive else 1)
    if normalizer is None:
        return original + ball * raw_dir
    norm_vec = first * original.abs() if adaptive else first
    denom = torch.linalg.vector_norm(norm_vec)
    if normalizer == "rms":
        denom = denom / math.sqrt(original.numel())
    return original + raw_dir * (ball / (denom + eps))


def backend(adaptive, gradient, truegrad, normalizer="global"):
    from truegrad.functional import einsum
    from truegrad.optim import TGAdamW

    net, x = model(), inputs()
    original = full(net.weight).detach().clone()
    control = nn.Parameter(original.clone())
    (control @ x.T).square().sum().mul(0.5).backward()
    first = average(control.grad.clone())
    perturbed = _expected_perturb(original, first, BALL, adaptive, normalizer)
    control = nn.Parameter(perturbed.clone())
    # The TrueGrad package supplies the second-pass statistic independently of observe().
    einsum("bi,oi->bo", x, control).square().sum().mul(0.5).backward()
    second, statistic = average(control.grad.clone()), average(control.sum_grad_squared.clone())
    sample_gradients = vmap(grad(lambda p, row: (p @ row).square().sum() / 2), in_dims=(None, 0))(perturbed, x)
    direction = average(reference_snat(sample_gradients, DAMPING))
    selected = second if gradient is None else direction
    options = dict(lr=LR, weight_decay=0.03125)
    if truegrad:
        options.update(betas=(0.5, 0.75), eps=1e-8)
        inner = heavyball.AdamW(
            net.parameters(), **options, gradient=gradient, second_moment=heavyball.TRUEGRAD, graft=True
        )
        reference = TGAdamW([control], **{**options, "betas": (0.5, 0.75, 0.75)}, graft=True)
    else:
        inner = heavyball.SGD(net.parameters(), **options, beta=0.0, gradient=gradient)
        reference = torch.optim.SGD([control], **options, foreach=False)
    with torch.no_grad():
        control.copy_(original)
    control.grad.copy_(selected)
    control.sum_grad_squared = statistic
    reference.step()
    observer = heavyball.observe(net, truegrad=True, snat=DAMPING, distributed="local", loss_reduction="sum")
    sam = heavyball.SAM(inner, ball=BALL, adaptive=adaptive, normalizer=normalizer)
    calls, captures = [], []

    def closure():
        if calls:
            close(net.weight, perturbed)
            require(counters["stats"]["unique_graphs"] - captures[0] == 1, "perturb must be one graph")
        loss = net(x).square().sum() / 2
        loss.backward()
        assert net.weight.grad.to_local().is_cuda if isinstance(net.weight.grad, DTensor) else net.weight.grad.is_cuda
        calls.append(loss.detach())
        if len(calls) == 2:
            close(net.weight.snat, direction)
            close(net.weight.sum_grad_squared, statistic)
        captures.append(counters["stats"]["unique_graphs"])
        return loss

    returned = sam.step(closure)
    require(len(calls) == 2 and torch.equal(returned.detach(), calls[1]), "two closure calls and second loss")
    require(counters["stats"]["unique_graphs"] - captures[1] == 2, "restore and inner step must each be one graph")
    close(net.weight, control)
    require(not torch.equal(full(net.weight), original), "optimizer must update")
    observer.remove()


def failure(warm, after_backward):
    net, x = model(), inputs()
    observer = heavyball.observe(net, truegrad=True, snat=DAMPING, distributed="local", loss_reduction="sum")
    inner = heavyball.SGD(net.parameters(), lr=LR, beta=0.5, gradient=heavyball.SNAT_KEY)
    sam = heavyball.SAM(inner, ball=BALL)

    def loss():
        value = net(x).square().sum() / 2
        value.backward()
        return value

    if warm:
        sam.step(loss)
        sam.zero_grad()
    original = full(net.weight).detach().clone()
    state = copy.deepcopy(inner.state_dict())
    calls = 0

    def closure():
        nonlocal calls
        calls += 1
        if calls == 1:
            return loss()
        require(not torch.equal(full(net.weight), original), "failure must occur after perturbation")
        if after_backward:
            loss()
            require(getattr(net.weight, "snat", None) is not None, "second observation must exist before abort")
        raise RuntimeError("deliberate second closure failure")

    try:
        sam.step(closure)
    except RuntimeError as error:
        assert str(error) == "deliberate second closure failure"
    else:
        raise AssertionError("closure did not fail")
    require(torch.equal(full(net.weight), original), "failed closure must restore exactly")
    require(net.weight.grad is None, "aborted gradient must be cleared")
    for name in ("snat", "sum_grad_squared"):
        require(getattr(net.weight, name, None) is None, "aborted observation must be cleared")
    same_state(state, inner.state_dict())
    sam.step(loss)
    require(not torch.equal(full(net.weight), original), "recovery must update")
    observer.remove()


def phases():
    params = [nn.Parameter(torch.full((3,), value, device="cuda", dtype=torch.float64)) for value in (0.5, -0.25)]
    inner = heavyball.SGD([{"params": [p], "lr": LR} for p in params], beta=0.0)
    sam = heavyball.SAM(inner, ball=BALL)
    sam.param_groups[1]["adaptive"] = False
    for iteration in range(3):
        sam.zero_grad()
        sam.param_groups[0]["ball"] = BALL * (iteration + 1)
        original = [p.detach().clone() for p in params]
        grads = [2 * old for old in original]
        norm_vecs = [
            g * old.abs() if group["adaptive"] else g for old, g, group in zip(original, grads, sam.param_groups)
        ]
        g_norm = math.sqrt(sum(v.square().sum().item() for v in norm_vecs)) + 1e-12
        target = [
            old - LR * 2 * (old + (group["ball"] / g_norm) * g * (old.square() if group["adaptive"] else 1))
            for old, g, group in zip(original, grads, sam.param_groups)
        ]
        captures = []

        def closure(captures=captures, iteration=iteration):
            if captures:
                require(counters["stats"]["unique_graphs"] - captures[0] == (0 if iteration else 1), "perturb capture")
            value = sum(p.square().sum() for p in params)
            value.backward()
            captures.append(counters["stats"]["unique_graphs"])
            return value

        sam.step(closure)
        require(counters["stats"]["unique_graphs"] - captures[1] == (0 if iteration else 2), "restore/base capture")
        for actual, expected, old in zip(params, target, original):
            close(actual, expected)
            require(not torch.equal(actual, old), "live phase update")


def normalizers_and_sync():
    # Invalid normalizer raises ValueError.
    p_bad = nn.Parameter(torch.ones(2, device="cuda", dtype=torch.float64))
    try:
        heavyball.SAM(heavyball.SGD([p_bad], lr=LR, beta=0.0), ball=BALL, normalizer="bogus")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid SAM normalizer did not raise ValueError")

    # Multi-leaf model: global vs leaf vs rms vs None vs custom callable + mid-run inner.add_param_group sync.
    def make_two_layer():
        net = nn.Sequential(
            nn.Linear(3, 8, bias=False, device="cuda", dtype=torch.float64),
            nn.Linear(8, 4, bias=False, device="cuda", dtype=torch.float64),
        )
        with torch.no_grad():
            net[0].weight.copy_((torch.arange(24, device="cuda", dtype=torch.float64).reshape(8, 3) - 9) / 32)
            net[1].weight.copy_((torch.arange(32, device="cuda", dtype=torch.float64).reshape(4, 8) - 11) / 32)
        if MESH is not None:
            for layer in net:
                fully_shard(layer, mesh=MESH)
        return net

    x = inputs()

    def custom_sign(entries, eps):
        return [g.sign() for _, g, _, _ in entries]

    for norm_spec in ("global", "leaf", "rms", None, custom_sign):
        net = make_two_layer()
        originals = [full(p).detach().clone() for p in net.parameters()]
        controls = [nn.Parameter(o.clone()) for o in originals]
        ((x @ controls[0].T) @ controls[1].T).square().sum().mul(0.5).backward()
        firsts = [average(c.grad.clone()) for c in controls]
        if norm_spec == "global":
            g_norm = torch.sqrt(sum((g * o.abs()).square().sum() for o, g in zip(originals, firsts))) + 1e-12
            pert = [o + (BALL / g_norm) * g * o.square() for o, g in zip(originals, firsts)]
        elif norm_spec == "leaf":
            pert = [_expected_perturb(o, g, BALL, True, "leaf") for o, g in zip(originals, firsts)]
        elif norm_spec == "rms":
            pert = [_expected_perturb(o, g, BALL, True, "rms") for o, g in zip(originals, firsts)]
        elif norm_spec is None:
            pert = [o + BALL * g * o.square() for o, g in zip(originals, firsts)]
        else:
            pert = [o + BALL * g.sign() for o, g in zip(originals, firsts)]
        c_pert = [nn.Parameter(p.clone()) for p in pert]
        ((x @ c_pert[0].T) @ c_pert[1].T).square().sum().mul(0.5).backward()
        seconds = [average(c.grad.clone()) for c in c_pert]
        expected = [o - LR * g2 for o, g2 in zip(originals, seconds)]

        # Start with only layer 0, then add layer 1 via inner.add_param_group to verify SAM._sync_groups().
        inner = heavyball.SGD([{"params": [net[0].weight], "lr": LR}], beta=0.0, weight_decay=0.0)
        sam = heavyball.SAM(inner, ball=BALL, adaptive=True, normalizer=norm_spec)
        inner.add_param_group({"params": [net[1].weight], "lr": LR})

        def closure(net=net):
            loss = net(x).square().sum() / 2
            loss.backward()
            return loss

        sam.step(closure)
        for actual, exp in zip(net.parameters(), expected):
            close(actual, exp)


def main():
    global MESH
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh")
    args = parser.parse_args()
    started = time.monotonic()
    if args.mesh:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
        shape = tuple(map(int, args.mesh.split("x")))
        MESH = init_device_mesh("cuda", shape, mesh_dim_names=("shard",) if len(shape) == 1 else ("replicate", "shard"))
    cases = [("phases", phases)] if MESH is None else []
    cases.append(("normalizers_and_sync", normalizers_and_sync))
    cases += [
        (f"failure warm={w} after_backward={b}", lambda w=w, b=b: failure(w, b))
        for w in (False, True)
        for b in (False, True)
    ]
    cases += [
        (
            f"backend adaptive={a} gradient={'snat' if g is not None else 'grad'} truegrad={t}",
            lambda a=a, g=g, t=t: backend(a, g, t),
        )
        for a in (False, True)
        for g in (None, heavyball.SNAT_KEY)
        for t in (False, True)
    ]
    cases += [
        (f"backend normalizer={norm}", lambda norm=norm: backend(True, None, False, normalizer=norm))
        for norm in ("leaf", "rms", None)
    ]
    results = []
    for name, case in cases:
        try:
            case()
        except Exception as error:
            results.append(False)
            print(f"FAIL {name}: {type(error).__name__}: {error}", flush=True)
        else:
            results.append(True)
            print(f"PASS {name}", flush=True)
    print(
        f"SUMMARY passed={sum(results)} failed={len(results) - sum(results)} total={len(results)} skipped=0 "
        f"mesh={args.mesh} device={torch.cuda.get_device_name()} torch={torch.__version__} mode={heavyball.MODE} "
        f"wall_s={time.monotonic() - started:.3f}",
        flush=True,
    )
    if dist.is_initialized():
        dist.destroy_process_group()
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
