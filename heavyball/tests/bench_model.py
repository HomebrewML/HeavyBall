"""Compile time and warm step latency on a transformer-shaped model (`--layers`, `--width`), one GPU."""

import argparse
import time

import torch

import heavyball


class Block(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1, self.norm2 = torch.nn.RMSNorm(width), torch.nn.RMSNorm(width)
        self.qkv, self.out = torch.nn.Linear(width, 3 * width, bias=False), torch.nn.Linear(width, width, bias=False)
        self.up, self.down = torch.nn.Linear(width, 4 * width), torch.nn.Linear(4 * width, width)

    def forward(self, x):
        q, k, v = self.qkv(self.norm1(x)).chunk(3, -1)
        x = x + self.out(torch.nn.functional.scaled_dot_product_attention(q, k, v))
        return x + self.down(torch.nn.functional.gelu(self.up(self.norm2(x))))


class Model(torch.nn.Module):
    def __init__(self, layers, width, vocab=4096):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, width)
        self.blocks = torch.nn.ModuleList(Block(width) for _ in range(layers))
        self.head = torch.nn.Linear(width, vocab, bias=False)

    def forward(self, tokens):
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x)
        return self.head(x).float().logsumexp(-1).mean()


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return time.perf_counter() - start


def measure(name, args):
    torch.manual_seed(0)
    model = Model(args.layers, args.width).to("cuda", torch.bfloat16)
    tokens = torch.randint(0, 4096, (4, 128), device="cuda")
    optimizer = getattr(heavyball, name)(model.parameters(), lr=1e-4)

    def step():
        model(tokens).backward()
        optimizer.step()
        optimizer.zero_grad()

    first = timed(step)
    second = timed(step)
    steady = sum(timed(step) for _ in range(args.iterations)) / args.iterations
    leaves, shapes = sum(1 for _ in model.parameters()), len({tuple(p.shape) for p in model.parameters()})
    return (
        f"BENCH_MODEL optimizer={name} leaves={leaves} shapes={shapes} "
        f"first_step_s={first:.2f} second_step_s={second:.2f} step_ms={steady * 1e3:.2f} "
        f"device={torch.cuda.get_device_name()} torch={torch.__version__} cuda={torch.version.cuda} mode={heavyball.MODE}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--optimizers", nargs="+", default=["AdamW", "MuonAdamW", "SOAP", "PSGDKron", "Shampoo"])
    args = parser.parse_args()
    for name in args.optimizers:
        print(measure(name, args), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
