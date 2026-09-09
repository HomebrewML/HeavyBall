"""Counter-based numerical randomness; callers persist logical clocks."""

import math

import torch


def _mulhilo(multiplier, value):
    # Split at 16 bits so no signed int64 intermediate overflows.
    low = (value & 0xffff) * multiplier
    high = (value >> 16) * multiplier + (low >> 16)
    return high >> 16, ((high & 0xffff) << 16) | (low & 0xffff)


def philox(coordinates, clock, seed):
    """Philox4x32-10 words for nonnegative int64 coordinates and event clocks.

    The 64-bit seed is structural. Slicing coordinates preserves the stream;
    executing a rejected proposal never advances any random state here.
    Algorithm: Random123, https://github.com/DEShawResearch/random123.
    """
    coordinates = coordinates.contiguous()
    if coordinates.numel() == 0:
        return tuple(coordinates.clone() for _ in range(4))
    mask = 0xffffffff
    a, b = coordinates & mask, coordinates >> 32
    c, d = (clock & mask).expand_as(coordinates).clone(), (clock >> 32).expand_as(coordinates).clone()
    key0, key1 = seed & mask, (seed >> 32) & mask

    for _ in range(10):
        high0, low0 = _mulhilo(0xD2511F53, a)
        high1, low1 = _mulhilo(0xCD9E8D57, c)
        a, b, c, d = high1 ^ b ^ key0, low1, high0 ^ d ^ key1, low0
        key0, key1 = (key0 + 0x9E3779B9) & mask, (key1 + 0xBB67AE85) & mask
    return a, b, c, d


def normal(coordinates, clock, seed, *, dtype):
    """One normal sample per logical coordinate using Box–Muller."""
    a, b, _, _ = philox(coordinates, clock, seed)
    radial = (a.to(torch.float64) + 1) * (2. ** -32)
    angle = b.to(torch.float64) * (2. ** -32 * 2 * math.pi)
    return ((-2 * radial.log()).sqrt() * angle.cos()).to(dtype)


def domain_seed(names, seed):
    """Stable FNV-1a key over length-delimited logical names and a user seed."""
    value = 0xcbf29ce484222325 ^ seed
    for name in names:
        for byte in (str(len(name)) + ":" + name).encode():
            value = ((value ^ byte) * 0x100000001b3) & 0xffffffffffffffff
    return value
