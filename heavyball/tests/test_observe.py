"""Observe gate: the TrueGrad statistic against the truegrad package, the SNAT direction against the
reference formula on per-sample gradients from torch.func, the backends inside AdamW and SGD against
truegrad.optim.TGAdamW and the reference snat step, accumulation and clearing, and the averaged and
sharded statistics under FSDP2 and HSDP (--mesh 4, --mesh 2x2)."""

import os
import sys

import torch
import torch.distributed as dist
from torch import nn

import heavyball
import heavyball.sharding
from heavyball import observe

RESULTS = []
DEVICE = "cuda"


def check(name, ok):
    RESULTS.append(bool(ok))
    print("PASS" if ok else "FAIL", name)


def close(a, b, tol=1e-11):
    assert a.is_cuda and b.is_cuda
    return torch.allclose(a.double(), b.double(), rtol=tol, atol=tol)


def build(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Embedding(11, 6), nn.LayerNorm(6), nn.Linear(6, 5), nn.RMSNorm(5), nn.Linear(5, 3)).to(
        DEVICE, torch.float64
    )


def tokens(seed=1, batch=4, length=7):
    torch.manual_seed(seed)
    return torch.randint(0, 11, (batch, length), device=DEVICE)


def weights(tok):
    return torch.linspace(-1.0, 1.0, tok.numel() * 3, device=DEVICE, dtype=torch.float64).view(*tok.shape, 3)


def loss(output, tok):
    return (output * weights(tok)).sum()


def reference_stats(model, tok):
    """The truegrad package on the same weights. Linear and LayerNorm come from truegrad.nn; the
    embedding goes through truegrad.functional.gather (GatherFn), because the package's own
    Embedding uses simple_wrap, whose backward adds the squared weight where the squared gradient
    is meant (functional.py, WrapFn.backward: `a` instead of `a.grad`); RMSNorm, which the package
    predates, is checked against MulFn's formula by hand."""
    from truegrad import nn as tnn
    from truegrad.functional import gather

    ref = nn.Sequential(nn.Embedding(11, 6), tnn.LayerNorm(6), tnn.Linear(6, 5), nn.Identity(), tnn.Linear(5, 3)).to(
        DEVICE, torch.float64
    )
    with torch.no_grad():
        for index in (0, 1, 2, 4):
            for name, value in model[index].named_parameters(recurse=False):
                getattr(ref[index], name).copy_(value)
    x = gather(tok.reshape(-1)[:, None].expand(-1, 6), ref[0].weight).view(*tok.shape, 6)
    x = ref[2](ref[1](x))
    rms = model[3]
    x = torch.nn.functional.rms_norm(x, rms.normalized_shape, eps=rms.eps) * rms.weight.detach()
    loss(ref[4](x), tok).backward()
    return {
        f"{index}.{name}": value.sum_grad_squared
        for index in (0, 1, 2, 4)
        for name, value in ref[index].named_parameters(recurse=False)
    }


def per_sample_gradients(model, tok):
    from torch.func import functional_call, grad, vmap

    def sample_loss(p, t, w):
        return (functional_call(model, p, (t.view(1, 1),)).view(3) * w).sum()

    return vmap(grad(sample_loss), in_dims=(None, 0, 0))(
        dict(model.named_parameters()), tok.reshape(-1), weights(tok).reshape(-1, 3)
    )


def reference_snat(samples, damping):
    """_fetch/snat-muon/reference.py:91: K_ij = <g_i, g_j>, alpha = solve(K + damping tr(K)/S I, 1), sum_i alpha_i g_i."""
    flat = samples.flatten(1)
    gram = flat @ flat.T
    S = flat.shape[0]
    regularized = gram + (damping * gram.trace() / S) * torch.eye(S, dtype=flat.dtype, device=flat.device)
    alpha = torch.linalg.solve(regularized, torch.ones(S, dtype=flat.dtype, device=flat.device))
    return (samples * alpha.view(S, *(1,) * (samples.ndim - 1))).sum(0)


def statistics_against_package():
    model, tok = build(), tokens()
    handle = observe(model, loss_reduction="sum")
    loss(model(tok), tok).backward()
    batch = tok.shape[0]
    for key, expected in reference_stats(build(), tok).items():
        actual = model.get_parameter(key).sum_grad_squared
        # truegrad's MulFn/AddFn multiply by batch size; EinsumFn/GatherFn do not.
        # HeavyBall's exact per-site definition s = sum_s a_s^2 matches truegrad directly on
        # weight/embedding Gather/Einsum and truegrad / B on AddFn/MulFn.
        ref = expected / batch if key in ("1.weight", "1.bias", "2.bias", "4.bias") else expected
        check(f"sum_grad_squared {key} equals exact per-site truegrad", actual is not None and close(actual, ref))
    # Cross-check every parameter independently against torch.func vmap(grad).
    samples = per_sample_gradients(build(), tok)
    for name, param in model.named_parameters():
        check(
            f"sum_grad_squared {name} equals vmap(grad)^2 sum",
            close(param.sum_grad_squared, samples[name].square().sum(0)),
        )
    probe = build()
    probe_out = probe[3](probe[2](probe[1](probe[0](tok))))
    probe_out.retain_grad()
    loss(probe[4](probe_out), tok).backward()
    normalized = torch.nn.functional.rms_norm(
        probe[2](probe[1](probe[0](tok))), model[3].normalized_shape, eps=model[3].eps
    ).detach()
    expected = (probe_out.grad * normalized).square().reshape(-1, 5).sum(0)
    check("sum_grad_squared 3.weight equals exact RMSNorm formula", close(model[3].weight.sum_grad_squared, expected))
    handle.remove()
    return model


def direction_against_reference():
    model, tok = build(), tokens(3)
    handle = observe(model, truegrad=False, snat=1e-4, loss_reduction="sum")
    loss(model(tok), tok).backward()
    handle.remove()
    samples = per_sample_gradients(model, tok)
    for name, param in model.named_parameters():
        if name == "0.weight":
            check("snat excludes nn.Embedding (0.weight.snat is None)", getattr(param, "snat", None) is None)
        else:
            check(
                f"snat {name} equals the reference formula",
                close(param.snat, reference_snat(samples[name], 1e-4), 1e-9),
            )
    return model


def accumulation(model):
    tok = tokens(2)
    first = {name: p.sum_grad_squared.clone() for name, p in model.named_parameters()}
    handle = observe(model, loss_reduction="sum")
    out = model(tok)
    loss(out, tok).backward(retain_graph=True)
    second = {name: p.sum_grad_squared.clone() for name, p in model.named_parameters()}
    loss(out, tok).backward()
    third = {name: p.sum_grad_squared.clone() for name, p in model.named_parameters()}
    check("two backward passes add up", all(close(third[n] - second[n], second[n] - first[n]) for n in first))
    linear = model[2]
    x = torch.randn(3, 6, device=DEVICE, dtype=torch.float64)
    before = linear.weight.sum_grad_squared.clone()
    (linear(x).sum() + linear(x * 2).sum()).backward()
    twice = linear.weight.sum_grad_squared - before
    check(
        "two uses in one forward add per use",
        close(
            twice,
            torch.ones(5, 1, device=DEVICE, dtype=torch.float64) @ (x.square() + (2 * x).square()).sum(0, keepdim=True),
        ),
    )
    handle.remove()
    handle = observe(model, truegrad=False, snat=1e-3, loss_reduction="sum")
    y = torch.randn(4, 6, device=DEVICE, dtype=torch.float64)
    for p in model.parameters():
        p.snat = None
    (linear(y).sum() + linear(y * 3).square().sum()).backward()
    from torch.func import grad, vmap

    bias = linear.bias.detach()

    def use_loss(w, row):
        return (
            torch.nn.functional.linear(row, w, bias).sum() + torch.nn.functional.linear(row * 3, w, bias).square().sum()
        )

    samples = vmap(grad(use_loss), in_dims=(None, 0))(linear.weight.detach(), y)
    check("two uses in one forward share one Gram", close(linear.weight.snat, reference_snat(samples, 1e-3), 1e-9))
    handle.remove()


def backends_against_references():
    from truegrad.optim import TGAdamW

    model, twin = build(), build()
    handle = observe(model, loss_reduction="sum")
    hyper = dict(lr=0.05, betas=(0.8, 0.9), eps=1e-6, weight_decay=0.02)
    ours = heavyball.AdamW(model.parameters(), second_moment=heavyball.TRUEGRAD, graft=True, **hyper)
    theirs = TGAdamW(
        twin.parameters(), lr=hyper["lr"], betas=(0.8, 0.9, 0.9), eps=hyper["eps"], weight_decay=0.0, graft=True
    )
    for step in range(3):
        t = tokens(50 + step)
        loss(model(t), t).backward()
        ours.step()
        with torch.no_grad():
            for p, q in zip(model.parameters(), twin.parameters()):
                q.grad = p.grad.clone()
                q.sum_grad_squared = p.sum_grad_squared.clone()
                q.mul_(1 - hyper["lr"] * hyper["weight_decay"])
        theirs.step()
        ours.zero_grad()
        theirs.zero_grad()
    check(
        "AdamW second_moment=TRUEGRAD equals truegrad.optim.TGAdamW (graft, decay applied alike)",
        all(close(p, q, 1e-9) for p, q in zip(model.parameters(), twin.parameters())),
    )
    handle.remove()
    from truegrad.optim import TGLaProp, TGRMSProp

    for ours_cls, theirs_cls, ours_kw, theirs_kw in (
        (heavyball.LaProp, TGLaProp, dict(betas=(0.8, 0.9)), dict(betas=(0.8, 0.9))),
        (heavyball.RMSprop, TGRMSProp, dict(betas=(0.5, 0.9)), dict(betas=(0.9, 0.9))),
    ):
        model, twin = build(), build()
        handle = observe(model, loss_reduction="sum")
        ours = ours_cls(
            model.parameters(),
            lr=0.05,
            eps=1e-6,
            weight_decay=0.02,
            second_moment=heavyball.TRUEGRAD,
            graft=True,
            **ours_kw,
        )
        theirs = theirs_cls(twin.parameters(), lr=0.05, eps=1e-6, weight_decay=0.0, graft=True, **theirs_kw)
        for step in range(3):
            t = tokens(70 + step)
            loss(model(t), t).backward()
            ours.step()
            with torch.no_grad():
                for p, q in zip(model.parameters(), twin.parameters()):
                    q.grad = p.grad.clone()
                    q.sum_grad_squared = p.sum_grad_squared.clone()
                    q.mul_(1 - 0.05 * 0.02)
            theirs.step()
            ours.zero_grad()
            theirs.zero_grad()
        check(
            f"{ours_cls.__name__} second_moment=TRUEGRAD equals truegrad.optim.{theirs_cls.__name__}",
            all(close(p, q, 1e-9) for p, q in zip(model.parameters(), twin.parameters())),
        )
        handle.remove()
    model, twin = build(), build()
    handle = observe(model, truegrad=False, snat=1e-4, loss_reduction="sum")
    # Unrouted Embedding with gradient=SNAT_KEY must raise ValueError loudly.
    bad_opt = heavyball.SGD(model.parameters(), lr=0.1, beta=0.0, weight_decay=0.03, gradient=heavyball.SNAT_KEY)
    t0 = tokens(60)
    loss(model(t0), t0).backward()
    missing_raised = False
    try:
        bad_opt.step()
    except ValueError:
        missing_raised = True
    bad_opt.zero_grad()
    check("SGD gradient=SNAT_KEY raises ValueError on unrouted nn.Embedding", missing_raised)

    opt = heavyball.SGD(heavyball.snat_param_groups(model), lr=0.1, beta=0.0, weight_decay=0.03)
    for step in range(2):
        t = tokens(60 + step)
        loss(model(t), t).backward()
        samples = per_sample_gradients(twin, t)
        opt.step()
        opt.zero_grad()
        with torch.no_grad():
            for name, q in twin.named_parameters():
                direction = samples[name].sum(0) if name == "0.weight" else reference_snat(samples[name], 1e-4)
                q.copy_(q * (1 - 0.1 * 0.03) - 0.1 * direction)
    check(
        "SGD snat_param_groups equals the reference snat/raw step",
        all(close(p, q, 1e-9) for p, q in zip(model.parameters(), twin.parameters())),
    )
    handle.remove()
    model, twin = build(), build()
    handle = observe(model, truegrad=False, snat=1e-4, loss_reduction="sum")
    ours = heavyball.SUDSAdamW(heavyball.snat_param_groups(model), lr=0.05, weight_decay=0.02)
    theirs = heavyball.SUDSAdamW(twin.parameters(), lr=0.05, weight_decay=0.02)
    for step in range(3):
        t = tokens(70 + step)
        loss(model(t), t).backward()
        samples = per_sample_gradients(twin, t)
        for name, q in twin.named_parameters():
            q.grad = samples[name].sum(0) if name == "0.weight" else reference_snat(samples[name], 1e-4)
        ours.step()
        theirs.step()
        ours.zero_grad()
        theirs.zero_grad()
    # The directions agree to 1e-11; SUDS's Householder reflection of the three-element output bias
    # amplifies that to 5e-9, while seeding the whole leaves from the raw gradient moves them by lr.
    gaps = {name: (p - q).abs().max().item() for (name, p), q in zip(model.named_parameters(), twin.parameters())}
    if max(gaps.values()) > 1e-7:
        print("GAPS", gaps)
    check(
        "SUDSAdamW snat_param_groups equals SUDSAdamW fed the reference direction, whole leaves seeded from it",
        max(gaps.values()) <= 1e-7,
    )
    handle.remove()


def convolutions():
    """Conv1d and Conv2d against exact per-site truegrad (ConvNdFn / B) and dense Linear equivalence."""
    from truegrad import nn as tnn

    torch.manual_seed(11)
    for dim, ours_cls, theirs_cls, shape in (
        (1, nn.Conv1d, tnn.Conv1d, (3, 4, 9)),
        (2, nn.Conv2d, tnn.Conv2d, (3, 4, 7, 6)),
    ):
        mine = ours_cls(4, 5, 3, stride=2, padding=1).to(DEVICE, torch.float64)
        theirs = theirs_cls(4, 5, 3, stride=2, padding=1).to(DEVICE, torch.float64)
        theirs.load_state_dict(mine.state_dict())
        x = torch.randn(shape, device=DEVICE, dtype=torch.float64)
        handle = observe(mine, truegrad=True, snat=1e-4, loss_reduction="sum")
        out = mine(x)
        weights = torch.linspace(-1, 1, out.numel(), device=DEVICE, dtype=torch.float64).view_as(out)
        (out * weights).sum().backward()
        (theirs(x) * weights).sum().backward()
        batch = shape[0]
        check(
            f"conv{dim}d weight statistic equals exact per-site truegrad",
            close(mine.weight.sum_grad_squared, theirs.weight.sum_grad_squared / batch),
        )
        check(
            f"conv{dim}d bias statistic equals exact per-site truegrad",
            close(mine.bias.sum_grad_squared, theirs.bias.sum_grad_squared / batch),
        )
        handle.remove()
    conv = nn.Conv2d(4, 5, (7, 6)).to(DEVICE, torch.float64)
    dense = nn.Linear(4 * 7 * 6, 5).to(DEVICE, torch.float64)
    with torch.no_grad():
        dense.weight.copy_(conv.weight.flatten(1))
        dense.bias.copy_(conv.bias)
    x = torch.randn(3, 4, 7, 6, device=DEVICE, dtype=torch.float64)
    weights = torch.linspace(-1, 1, 15, device=DEVICE, dtype=torch.float64)
    handles = (
        observe(conv, truegrad=True, snat=1e-4, loss_reduction="sum"),
        observe(dense, truegrad=True, snat=1e-4, loss_reduction="sum"),
    )
    (conv(x).view(3, 5) * weights.view(3, 5)).sum().backward()
    (dense(x.flatten(1)) * weights.view(3, 5)).sum().backward()
    check(
        "conv2d truegrad and snat equal dense Linear exactly (no batch factor bug)",
        close(conv.weight.sum_grad_squared.flatten(1), dense.weight.sum_grad_squared)
        and close(conv.bias.sum_grad_squared, dense.bias.sum_grad_squared)
        and close(conv.weight.snat.flatten(1), dense.weight.snat)
        and close(conv.bias.snat, dense.bias.snat),
    )
    for handle in handles:
        handle.remove()


def clearing(model):
    opt = heavyball.AdamW(model.parameters())
    opt.zero_grad(set_to_none=False)
    zeroed = all(p.sum_grad_squared is not None and not p.sum_grad_squared.any() for p in model.parameters())
    opt.zero_grad(set_to_none=True)
    cleared = all(p.sum_grad_squared is None and p.grad is None for p in model.parameters())
    check("zero_grad clears the observations", zeroed and cleared)
    handle = observe(model, loss_reduction="sum")
    handle.remove()
    tok = tokens(4)
    loss(model(tok), tok).backward()
    check("remove stops capture", all(getattr(p, "sum_grad_squared", None) is None for p in model.parameters()))


def mesh_rows(mesh_shape):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    # Compute single-process references before init_process_group so no collectives run on singles.
    singles = [build(7) for _ in range(world)]
    for r, single in enumerate(singles):
        observe(single, truegrad=True, snat=1e-4, distributed="local", loss_reduction="sum")
        t = tokens(10 + r)
        loss(single(t), t).backward()
    dist.init_process_group("nccl")
    model = build(7)
    names = ("replicate", "shard") if len(mesh_shape) == 2 else ("shard",)
    fully_shard(model, mesh=init_device_mesh("cuda", mesh_shape, mesh_dim_names=names))
    observe(model, truegrad=True, snat=1e-4, distributed="local", loss_reduction="sum")
    tok = tokens(10 + rank)
    loss(model(tok), tok).backward()
    ok = True
    for (name, sharded), *replicas in zip(model.named_parameters(), *(single.parameters() for single in singles)):
        rows = slice(*heavyball.sharding.layout(sharded).rows)
        tg_val = sharded.sum_grad_squared
        tg_exp = sum(q.sum_grad_squared for q in replicas) / world
        ok &= tg_val.placements == sharded.placements and close(tg_val.to_local(), tg_exp[rows], 1e-9)
        if name == "0.weight":
            ok &= getattr(sharded, "snat", None) is None
        else:
            sn_val = sharded.snat
            sn_exp = sum(q.snat for q in replicas) / world
            ok &= sn_val.placements == sharded.placements and close(sn_val.to_local(), sn_exp[rows], 1e-9)
    flag = torch.tensor([int(ok)], device=DEVICE)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    if rank == 0:
        check(
            f"mesh {mesh_shape}: statistic and direction are the average over every rank, sharded like the parameter",
            bool(flag.item()),
        )
        print(f"SUMMARY passed={sum(RESULTS)} failed={len(RESULTS) - sum(RESULTS)} total={len(RESULTS)}")
    dist.destroy_process_group()
    sys.exit(0 if flag.item() else 1)


def main():
    if "--mesh" in sys.argv:
        mesh_rows(tuple(int(n) for n in sys.argv[sys.argv.index("--mesh") + 1].split("x")))
    model = statistics_against_package()
    accumulation(model)
    direction_against_reference()
    convolutions()
    backends_against_references()
    clearing(model)
    print(f"SUMMARY passed={sum(RESULTS)} failed={len(RESULTS) - sum(RESULTS)} total={len(RESULTS)}")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
