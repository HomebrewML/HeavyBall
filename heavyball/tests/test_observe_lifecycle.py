"""CUDA regressions for backward-scoped SNAT/TrueGrad, tied uses, and checkpointing (reentrant, non-reentrant, nested)."""

import sys
import time

import torch
from torch import nn
from torch._dynamo.utils import counters
from torch.func import functional_call, grad, vmap
from torch.utils.checkpoint import checkpoint

import heavyball
from heavyball.tests.test_observe import reference_snat

DAMPING = 0.125
LR = 0.03125


def linear():
    model = nn.Linear(2, 2, bias=False, device="cuda", dtype=torch.float64)
    with torch.no_grad():
        model.weight.copy_(model.weight.new_tensor([[0.5, -0.25], [0.25, 0.5]]))
    return model


def inputs():
    x = torch.tensor([[1.0, 0.25], [-0.5, 1.0], [0.75, -0.25]], device="cuda", dtype=torch.float64)
    w = x.new_tensor([[1.0, 0.5], [-1.0, 0.25], [0.25, -0.75]])
    return x, w


def samples(model, x, weights):
    def loss(params, row, weight):
        return (functional_call(model, params, (row.unsqueeze(0),))[0] * weight).sum()

    return vmap(grad(loss), in_dims=(None, 0, 0))(dict(model.named_parameters()), x, weights)


def close(actual, expected, count):
    assert actual is not None and actual.is_cuda and expected.is_cuda
    bound = 64 * torch.finfo(torch.float64).eps * (count + expected.numel()) * (1 + count / DAMPING)
    error = torch.linalg.vector_norm(actual - expected)
    scale = torch.linalg.vector_norm(expected)
    assert error <= bound * scale, f"relative error exceeds {bound:g}"


def directions(model, x, weights):
    return {name: reference_snat(value, DAMPING) for name, value in samples(model, x, weights).items()}


def step(model, optimizer, expected, count):
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    for name, param in model.named_parameters():
        assert param.is_cuda and param.grad is not None and param.grad.is_cuda
        close(param.snat, expected[name], count)
    optimizer.step()
    for name, param in model.named_parameters():
        close(param, before[name] - LR * expected[name], count)
        assert not torch.equal(param, before[name])


def setup(model, *, truegrad=True):
    observer = heavyball.observe(model, truegrad=truegrad, snat=DAMPING, loss_reduction="sum")
    optimizer = heavyball.SGD(model.parameters(), lr=LR, beta=0.0, weight_decay=0.0, gradient=heavyball.SNAT_KEY)
    return observer, optimizer


def zero():
    model = linear()
    observer, optimizer = setup(model)
    x, _ = inputs()
    (model(x) * 0).sum().backward()
    before = model.weight.detach().clone()
    assert model.weight.grad.is_cuda
    assert torch.equal(model.weight.snat, torch.zeros_like(model.weight))
    assert torch.equal(model.weight.sum_grad_squared, torch.zeros_like(model.weight))
    optimizer.step()
    assert torch.equal(model.weight, before)
    observer.remove()


def cancellation():
    model = linear()
    observer, optimizer = setup(model)
    x, weights = inputs()
    ((model(x) - model(x)) * weights).sum().backward()
    before = model.weight.detach().clone()
    assert model.weight.grad.is_cuda and not model.weight.grad.any()
    assert torch.equal(model.weight.snat, torch.zeros_like(model.weight))
    assert model.weight.sum_grad_squared.any()
    optimizer.step()
    assert torch.equal(model.weight, before)
    observer.remove()


def repeated():
    # TrueGrad accumulates additively across repeated backwards; SNAT rejects un-cleared accumulation loudly.
    model = linear()
    x, weights = inputs()
    observer = heavyball.observe(model, truegrad=True, snat=None, loss_reduction="sum")
    loss = (model(x) * weights).sum()
    loss.backward(retain_graph=True)
    statistic = model.weight.sum_grad_squared.clone()
    loss.backward()
    close(model.weight.sum_grad_squared, 2 * statistic, len(x))
    observer.remove()

    model2 = linear()
    expected = directions(model2, x, weights)
    observer2, optimizer2 = setup(model2)
    loss2 = (model2(x) * weights).sum()
    loss2.backward(retain_graph=True)
    prev_snat = model2.weight.snat.clone()
    raised = False
    try:
        loss2.backward()
    except RuntimeError:
        raised = True
    assert raised, "SNAT must reject a second backward without zero_grad()"
    assert torch.equal(model2.weight.snat, prev_snat)
    optimizer2.zero_grad()
    (model2(x) * weights).sum().backward()
    step(model2, optimizer2, expected, len(x))
    observer2.remove()


def unused_forward():
    model = linear()
    x, weights = inputs()
    expected = directions(model, x, weights)
    observer, optimizer = setup(model)
    unused = model(2 * x)
    (model(x) * weights).sum().backward()
    step(model, optimizer, expected, len(x))
    assert unused.requires_grad
    observer.remove()


def separate_backwards():
    model = linear()
    x, weights = inputs()
    # TrueGrad accumulates across separate forwards/backwards.
    observer_tg = heavyball.observe(model, truegrad=True, snat=None, loss_reduction="sum")
    a, b = model(x), model(2 * x)
    (a * weights).sum().backward()
    first_tg = model.weight.sum_grad_squared.clone()
    (b * weights).sum().backward()
    close(model.weight.sum_grad_squared, first_tg * 5, len(x))
    observer_tg.remove()

    # SNAT rejects a second backward without zero_grad(), and succeeds cleanly after zero_grad().
    model2 = linear()
    first, second = directions(model2, x, weights), directions(model2, 2 * x, weights)
    observer, optimizer = setup(model2)
    a2, b2 = model2(x), model2(2 * x)
    (a2 * weights).sum().backward()
    close(model2.weight.snat, first["weight"], len(x))
    raised = False
    try:
        (b2 * weights).sum().backward()
    except RuntimeError:
        raised = True
    assert raised, "SNAT must reject separate backward without zero_grad()"
    assert torch.allclose(model2.weight.snat, first["weight"])
    optimizer.zero_grad()
    (model2(2 * x) * weights).sum().backward()
    step(model2, optimizer, second, len(x))
    observer.remove()


def rank_deficient():
    model = linear()
    x, weights = inputs()
    x, weights = x[:1].expand(3, -1), weights[:1].expand(3, -1)
    expected = directions(model, x, weights)
    observer, optimizer = setup(model)
    (model(x) * weights).sum().backward()
    step(model, optimizer, expected, len(x))
    observer.remove()


class Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(3, 2, device="cuda", dtype=torch.float64)
        self.output = nn.Linear(2, 3, bias=False, device="cuda", dtype=torch.float64)
        self.output.weight = self.embedding.weight
        with torch.no_grad():
            self.embedding.weight.copy_(self.embedding.weight.new_tensor([[0.5, -0.25], [0.25, 0.5], [-0.5, 0.75]]))

    def forward(self, tokens):
        return self.output(self.embedding(tokens).tanh())


def tied():
    from truegrad.functional import einsum, gather
    from truegrad.optim import TGAdamW

    # 1. Tied Linear + Linear shares one cross-Gram across both uses.
    class TiedLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Linear(3, 3, bias=False, device="cuda", dtype=torch.float64)
            self.second = nn.Linear(3, 3, bias=False, device="cuda", dtype=torch.float64)
            self.second.weight = self.first.weight
            with torch.no_grad():
                self.first.weight.copy_(
                    self.first.weight.new_tensor([[0.5, -0.25, 0.1], [0.25, 0.5, -0.2], [-0.5, 0.75, 0.3]])
                )

        def forward(self, x):
            return self.second(self.first(x).tanh())

    tlin = TiedLinear()
    x = torch.tensor(
        [[1.0, -0.5, 0.25], [0.5, 0.25, -1.0], [-0.25, 1.0, 0.5], [0.75, -0.25, 0.5]],
        device="cuda",
        dtype=torch.float64,
    )
    w_lin = torch.tensor(
        [[1.0, 0.5, -0.5], [-0.25, 1.0, 0.5], [0.5, -1.0, 0.25], [0.25, 0.5, 1.0]], device="cuda", dtype=torch.float64
    )
    expected_lin = directions(tlin, x, w_lin)["first.weight"]
    obs_lin, opt_lin = setup(tlin)
    (tlin(x) * w_lin).sum().backward()
    step(tlin, opt_lin, {"first.weight": expected_lin}, len(x))
    obs_lin.remove()

    # 2. Tied Embedding + Linear: TrueGrad captures both uses; SNAT excludes it and routes to gradient=None.
    model = Tied()
    tokens = torch.tensor([0, 1, 2, 0], device="cuda")
    weights = model.embedding.weight.new_tensor([[1, 0.5, -0.5], [-0.25, 1, 0.5], [0.5, -1, 0.25], [0.25, 0.5, 1]])
    control_param = nn.Parameter(model.embedding.weight.detach().clone())
    embedded = gather(tokens[:, None].expand(-1, 2), control_param).tanh()
    (einsum("bi,oi->bo", embedded, control_param) * weights).sum().backward()
    observer = heavyball.observe(model, truegrad=True, snat=DAMPING, loss_reduction="sum")
    param = model.embedding.weight
    pgs = heavyball.snat_param_groups(model)
    obs_pgs = observer.param_groups()
    for groups in (pgs, obs_pgs):
        snat_ids = {id(p) for g in groups if g.get("gradient") == heavyball.SNAT_KEY for p in g["params"]}
        none_ids = {id(p) for g in groups if g.get("gradient") is None for p in g["params"]}
        assert id(param) not in snat_ids and id(param) in none_ids
    optimizer = heavyball.AdamW(
        pgs,
        lr=LR,
        betas=(0.5, 0.5),
        eps=1e-8,
        weight_decay=0,
        second_moment=heavyball.TRUEGRAD,
        graft=True,
    )
    control = TGAdamW([control_param], lr=LR, betas=(0.5, 0.5, 0.5), eps=1e-8, weight_decay=0, graft=True)
    (model(tokens) * weights).sum().backward()
    assert param.grad.is_cuda
    assert getattr(param, "snat", None) is None
    close(param.sum_grad_squared, control_param.sum_grad_squared, len(tokens))
    before = param.detach().clone()
    optimizer.step()
    control.step()
    close(param, control_param, len(tokens))
    assert not torch.equal(param, before)
    observer.remove()


def failed_backward():
    model = linear()
    x, weights = inputs()
    expected = directions(model, x, weights)
    observer, optimizer = setup(model)
    out = model(x)

    def fail(gradient):
        raise RuntimeError("deliberate backward failure")

    hook = out.register_hook(fail)
    try:
        (out * weights).sum().backward()
    except RuntimeError as error:
        assert str(error) == "deliberate backward failure"
    else:
        raise AssertionError("backward did not execute the failing hook")
    assert getattr(model.weight, "snat", None) is None
    assert getattr(model.weight, "sum_grad_squared", None) is None
    hook.remove()
    (model(x) * weights).sum().backward()
    step(model, optimizer, expected, len(x))
    observer.remove()


def remove_before_backward():
    model = linear()
    observer, _ = setup(model)
    x, weights = inputs()
    out = model(x)
    observer.remove()
    (out * weights).sum().backward()
    assert model.weight.grad.is_cuda
    assert getattr(model.weight, "snat", None) is None
    assert getattr(model.weight, "sum_grad_squared", None) is None


def failed_accumulation():
    # TrueGrad preserves previous stat on a failing backward and accumulates cleanly on retry.
    model = linear()
    x, weights = inputs()
    observer = heavyball.observe(model, truegrad=True, snat=None, loss_reduction="sum")
    (model(x) * weights).sum().backward()
    previous = model.weight.sum_grad_squared.clone()
    out = model(x)

    def fail(gradient):
        raise RuntimeError("deliberate accumulation failure")

    out.register_hook(fail)
    try:
        (out * weights).sum().backward()
    except RuntimeError as error:
        assert str(error) == "deliberate accumulation failure"
    else:
        raise AssertionError("backward did not execute the failing hook")
    assert torch.equal(model.weight.sum_grad_squared, previous)
    (model(x) * weights).sum().backward()
    close(model.weight.sum_grad_squared, 2 * previous, len(x))
    observer.remove()


def remove_during_backward():
    model = linear()
    observer, _ = setup(model)
    x, weights = inputs()
    out = model(x)
    out.register_hook(lambda gradient: observer.remove())
    (out * weights).sum().backward(retain_graph=True)
    (out * weights).sum().backward()
    assert model.weight.grad.is_cuda
    assert getattr(model.weight, "snat", None) is None
    assert getattr(model.weight, "sum_grad_squared", None) is None


def finalization_failure():
    first, second = linear(), linear()
    model = nn.ModuleList([first, second])
    observer, _ = setup(model)
    x, _ = inputs()
    out = second(torch.cat((first(x[:2]), first(x))))
    try:
        out.sum().backward()
    except ValueError as error:
        assert "different sample counts" in str(error)
    else:
        raise AssertionError("incompatible sample axes were accepted")
    for param in model.parameters():
        assert getattr(param, "snat", None) is None
        assert getattr(param, "sum_grad_squared", None) is None
    observer.remove()


def near_cancellation():
    for coefficients in ((1, -(1 - 2.0**-30)), (1, -0.5 + 2.0**-31, -0.5 + 2.0**-31)):
        for ordered in (coefficients, coefficients[::-1]):
            model = nn.Linear(1, 1, bias=False, device="cuda", dtype=torch.float64)
            observer, optimizer = setup(model)
            x = torch.ones((1, 1), device="cuda", dtype=torch.float64)
            sum(coefficient * model(x).sum() for coefficient in ordered).backward()
            assert torch.equal(model.weight.grad, torch.full_like(model.weight, 2.0**-30))
            expected = {"weight": torch.full_like(model.weight, 2.0**30 / (1 + DAMPING))}
            step(model, optimizer, expected, 1)
            observer.remove()


def scaled_gradients():
    for exponent in (-600, 600):
        for uses in (1, 2):
            model = nn.Linear(1, 1, bias=False, device="cuda", dtype=torch.float64)
            observer, optimizer = setup(model, truegrad=False)
            x = torch.ones((3, 1), device="cuda", dtype=torch.float64)
            sum(model(x).sum() for _ in range(uses)).mul(2.0**exponent).backward()
            assert model.weight.grad.is_cuda
            expected = len(x) * 2.0**-exponent / (uses * (len(x) + DAMPING))
            assert (model.weight.snat / expected - 1).abs().max() <= 64 * torch.finfo(torch.float64).eps
            before = model.weight.detach().clone()
            optimizer.step()
            target = before - LR * expected
            assert ((model.weight - target) / target).abs().max() <= 64 * torch.finfo(torch.float64).eps
            if exponent < 0:
                assert not torch.equal(model.weight, before)
            observer.remove()


def balanced_factors():
    model = nn.Linear(1, 1, bias=False, device="cuda", dtype=torch.float64)
    observer, optimizer = setup(model, truegrad=False)
    x = torch.tensor([[2.0**600], [2.0**-600]], device="cuda", dtype=torch.float64)
    weights = x.flip(0)
    (model(x) * weights).sum().backward()
    expected = {"weight": torch.full_like(model.weight, len(x) / (len(x) + DAMPING))}
    step(model, optimizer, expected, 2)
    observer.remove()


def zero_rows():
    model = nn.Linear(1, 1, bias=False, device="cuda", dtype=torch.float64)
    x = torch.tensor([[1.0], [0.0], [2.0]], device="cuda", dtype=torch.float64)
    weights = torch.ones_like(x)
    expected = directions(model, x, weights)
    observer, optimizer = setup(model)
    (model(x) * weights).sum().backward()
    step(model, optimizer, expected, len(x))
    observer.remove()


def opposed_samples():
    model = nn.Linear(1, 1, bias=False, device="cuda", dtype=torch.float64)
    x = torch.tensor([[1.0], [-1.0]], device="cuda", dtype=torch.float64)
    observer, optimizer = setup(model)
    model(x).sum().backward()
    assert model.weight.grad.is_cuda and not model.weight.grad.any()
    bound = 64 * torch.finfo(torch.float64).eps * (len(x) + 1) * (1 + len(x) / DAMPING)
    assert model.weight.snat.abs().max() <= bound
    assert model.weight.sum_grad_squared.any()
    before = model.weight.detach().clone()
    optimizer.step()
    assert (model.weight - before).abs().max() <= LR * bound + torch.finfo(torch.float64).eps * before.abs().max()
    observer.remove()


def shared_blocks():
    model = nn.Linear(180000, 2, bias=False, device="cuda", dtype=torch.float64)
    x = torch.arange(3 * 180000, device="cuda", dtype=torch.float64).remainder(7).reshape(3, -1) / 8
    weights = x.new_tensor([[1, 0.5], [-0.25, 1], [0.5, -0.75]])

    def loss(params, row, weight):
        first = functional_call(model, params, (row.unsqueeze(0),))[0]
        second = functional_call(model, params, ((row / 2).unsqueeze(0),))[0]
        return (first * weight + second * weight.flip(0)).sum()

    gradients = vmap(grad(loss), in_dims=(None, 0, 0))(dict(model.named_parameters()), x, weights)
    expected = {name: reference_snat(value, DAMPING) for name, value in gradients.items()}
    observer, optimizer = setup(model)
    (model(x) * weights + model(x / 2) * weights.flip(1)).sum().backward()
    step(model, optimizer, expected, len(x))
    observer.remove()


def diverse_shapes():
    model = nn.ModuleList(nn.Linear(width, 1, bias=False, device="cuda", dtype=torch.float64) for width in range(1, 19))
    expected = {
        f"{index}.weight": torch.full_like(layer.weight, 1 / (layer.in_features * (1 + DAMPING)))
        for index, layer in enumerate(model)
    }
    observer, optimizer = setup(model)
    for iteration in range(20):
        captured = counters["stats"]["unique_graphs"]
        sum(
            layer(torch.ones((1, layer.in_features), device="cuda", dtype=torch.float64)).sum() for layer in model
        ).backward()
        step(model, optimizer, expected, 1)
        if iteration:
            assert counters["stats"]["unique_graphs"] == captured
        optimizer.zero_grad()
    observer.remove()


class Checkpointed(nn.Module):
    def __init__(self, mode="off"):
        super().__init__()
        self.projection = linear()
        self.mode = mode

    def forward(self, x):
        if self.mode == "reentrant":
            a = checkpoint(self.projection, x, use_reentrant=True)
        elif self.mode == "non_reentrant":
            a = checkpoint(self.projection, x, use_reentrant=False)
        elif self.mode == "nested_reentrant":

            def inner(t):
                return checkpoint(self.projection, t, use_reentrant=True)

            a = checkpoint(inner, x, use_reentrant=True)
        else:
            a = self.projection(x)
        return a + self.projection(2 * x).square()


def reentrant():
    model = Checkpointed("off")
    x, weights = inputs()
    expected = directions(model, x, weights)
    model.mode = "reentrant"
    observer, optimizer = setup(model)
    (model(x.requires_grad_()) * weights).sum().backward()
    step(model, optimizer, expected, len(x))
    observer.remove()


def non_reentrant():
    model = Checkpointed("off")
    x, weights = inputs()
    expected = directions(model, x, weights)
    model.mode = "non_reentrant"
    observer, optimizer = setup(model)
    (model(x.requires_grad_()) * weights).sum().backward()
    step(model, optimizer, expected, len(x))
    observer.remove()


def nested_reentrant():
    model = Checkpointed("off")
    x, weights = inputs()
    expected = directions(model, x, weights)
    model.mode = "nested_reentrant"
    observer, optimizer = setup(model)
    (model(x.requires_grad_()) * weights).sum().backward()
    step(model, optimizer, expected, len(x))
    observer.remove()


def main():
    started = time.monotonic()
    results = []
    for case in (
        zero,
        cancellation,
        repeated,
        unused_forward,
        separate_backwards,
        rank_deficient,
        tied,
        failed_backward,
        failed_accumulation,
        remove_before_backward,
        remove_during_backward,
        finalization_failure,
        near_cancellation,
        scaled_gradients,
        balanced_factors,
        zero_rows,
        opposed_samples,
        shared_blocks,
        diverse_shapes,
        reentrant,
        non_reentrant,
        nested_reentrant,
    ):
        try:
            case()
        except Exception as error:
            results.append(False)
            print(f"FAIL {case.__name__}: {type(error).__name__}: {error}", flush=True)
        else:
            results.append(True)
            print(f"PASS {case.__name__}", flush=True)
    print(
        f"SUMMARY passed={sum(results)} failed={len(results) - sum(results)} total={len(results)} skipped=0 "
        f"device={torch.cuda.get_device_name()} torch={torch.__version__} mode={heavyball.MODE} "
        f"wall_s={time.monotonic() - started:.3f}",
        flush=True,
    )
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
