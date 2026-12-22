"""One compiled step across live parameter groups, zero graph breaks, checked against torch's SGD on CUDA."""

import sys
import time

import torch
from torch._dynamo.utils import counters

import heavyball


def main():
    started = time.monotonic()
    counters.clear()
    params = [
        torch.nn.Parameter(torch.full(shape, 0.5 + i * 0.25, device="cuda", dtype=torch.float64))
        for i, shape in enumerate(((3, 5), (3, 5), (7,)))
    ]
    reference = [torch.nn.Parameter(p.detach().clone()) for p in params]
    opt = heavyball.SGD([{"params": [p], "lr": 2.0 ** (-i - 4)} for i, p in enumerate(params)], beta=0.5)
    control = torch.optim.SGD(
        [{"params": [p], "lr": 2.0 ** (-i - 4)} for i, p in enumerate(reference)], momentum=0.5, foreach=False
    )
    results = []

    def check(name, ok):
        results.append(bool(ok))
        print("PASS" if ok else "FAIL", name, flush=True)

    for step, expected_graphs in enumerate((1, 0, None, None, None)):
        if step == 1:
            opt.param_groups[0]["lr"] = control.param_groups[0]["lr"] = 0.03125
            opt.param_groups[1]["beta"] = control.param_groups[1]["momentum"] = 0.25
        if step == 4:
            params.append(torch.nn.Parameter(torch.full((11,), 0.75, device="cuda", dtype=torch.float64)))
            reference.append(torch.nn.Parameter(params[-1].detach().clone()))
            opt.add_param_group({"params": [params[-1]], "lr": 0.03125})
            control.add_param_group({"params": [reference[-1]], "lr": 0.03125})
        before = [p.detach().clone() for p in params]
        for i, (param, other) in enumerate(zip(params, reference)):
            assert param.is_cuda and other.is_cuda
            if step == 2 and i == 1:
                param.grad = other.grad = None
                continue
            for p in (param, other):
                if p.grad is None:
                    p.grad = torch.empty_like(p)
                p.grad.fill_(0.25 + i * 0.125)
                assert p.grad.is_cuda
        captured = counters["stats"]["unique_graphs"]
        opt.step()
        captured = counters["stats"]["unique_graphs"] - captured
        control.step()
        check(
            f"step {step}: captured={captured} expected={expected_graphs if expected_graphs is not None else 'at most 1'}",
            captured <= 1 if expected_graphs is None else captured == expected_graphs,
        )
        check(f"step {step}: parameters equal torch SGD", all(torch.equal(p, q) for p, q in zip(params, reference)))
        check(
            f"step {step}: active parameters move and absent gradients skip",
            all(torch.equal(p, old) == (p.grad is None) for p, old in zip(params, before)),
        )
    check("zero graph breaks across full step test", len(counters["graph_break"]) == 0)
    print(
        f"SUMMARY passed={sum(results)} failed={len(results) - sum(results)} total={len(results)} skipped=0 "
        f"device={torch.cuda.get_device_name()} torch={torch.__version__} mode={heavyball.MODE} "
        f"wall_s={time.monotonic() - started:.3f}",
        flush=True,
    )
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
