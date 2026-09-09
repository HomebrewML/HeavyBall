import argparse
from math import prod
from statistics import median
from time import perf_counter

import torch

import heavyball

DEFAULT_SHAPES = ((2048, 2048),) * 32


def parse_shape(text: str) -> tuple[int, ...]:
    try:
        shape = tuple(map(int, text.lower().replace("x", " ").split()))
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"invalid shape: {text!r}") from e
    if not shape:
        raise argparse.ArgumentTypeError(f"invalid shape: {text!r}")
    return shape


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--optimizer", default="AdamW")
    parser.add_argument("--library", choices=("heavyball", "torch"), default="heavyball")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float32")
    parser.add_argument("--shape", action="append", type=parse_shape)
    parser.add_argument("--fused", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--windows", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    shapes = DEFAULT_SHAPES if args.shape is None else tuple(args.shape)
    torch_dtype = getattr(torch, args.dtype)
    kwargs = {}
    if args.fused is not None and args.library == "torch":
        kwargs["fused"] = args.fused

    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    params = []
    for dims in shapes:
        param = torch.nn.Parameter(torch.randn(dims, device="cuda", dtype=torch_dtype, generator=gen))
        param.grad = torch.randn(dims, device="cuda", dtype=torch_dtype, generator=gen)
        params.append(param)

    module = heavyball if args.library == "heavyball" else torch.optim
    step = getattr(module, args.optimizer)(params, **kwargs).step
    for _ in range(args.warmup):
        step()

    times = []
    for _ in range(args.windows):
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(args.steps):
            step()
        torch.cuda.synchronize()
        times.append((perf_counter() - start) / args.steps)

    print(f"{len(shapes)} tensors, {sum(prod(s) for s in shapes)} total params")
    print(f"Median Time: {median(times) * 1e6:.3f} us")


if __name__ == "__main__":
    main()
