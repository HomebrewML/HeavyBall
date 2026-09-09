"""Range-safe tensor mathematics shared by HeavyBall 4 recipes and producers."""

import torch

from .compiler import fma


def compute_dtype(dtype):
    return torch.float64 if dtype == torch.float64 else torch.float32


def ldexp(value, exponent):
    """Scale by an integral power of two; floating exponents must be exact integers."""
    # Native ldexp takes int32; shifts beyond this range already overflow or
    # underflow every finite nonzero FP64 value. Clamp before the integer cast.
    return torch.ldexp(value, exponent.clamp(-4096, 4096).to(torch.int32))


def hypot(a, b):
    """Euclidean pair norm without square-first overflow or zero division.

    Like math.hypot, infinity dominates NaN. Inputs retain their declared compute
    dtype; callers promote narrow storage at the beginning of a numerical phase.
    """
    scale = torch.maximum(a.abs(), b.abs())
    divisor = torch.where((scale > 0) & torch.isfinite(scale), scale, torch.ones_like(scale))
    result = divisor * torch.sqrt((a / divisor).square() + (b / divisor).square())
    return torch.where(torch.isinf(a) | torch.isinf(b), torch.full_like(result, float("inf")), result)


def norm(value, dim=None, keepdim=False):
    """Scaled L2 reduction over only the specified mathematical axes.

    NaN propagates, including when another entry is infinite. Empty domains and
    all-zero domains have zero norm. No global compiler or matmul policy changes.
    """
    if dim is None:
        value, dim = value.reshape(-1), (0,)
    elif isinstance(dim, int):
        dim = (dim,)
    if any(value.shape[d] == 0 for d in dim):
        return value.sum(dim=dim, keepdim=keepdim)
    scale = value.abs().amax(dim=dim, keepdim=True)
    divisor = torch.where((scale > 0) & torch.isfinite(scale), scale, torch.ones_like(scale))
    result = divisor * (value / divisor).square().sum(dim=dim, keepdim=True).sqrt()
    return result if keepdim else result.squeeze(dim)


def scale(value, coefficient):
    """Scalar coefficients preserve tensor precision, including scalar tensors."""
    return value * torch.as_tensor(coefficient, dtype=value.dtype, device=value.device)


def add_scaled(value, coefficient, addend):
    """Explicit compiled FMA; the eager primitive uses separate multiply/add."""
    if value.dtype != addend.dtype:
        return scale(value, coefficient) + addend
    return fma(value, torch.as_tensor(coefficient, dtype=value.dtype, device=value.device), addend)


def divide_by_sum(value, a, b):
    """Divide by a positive sum without materializing an overflowing denominator."""
    peak = torch.maximum(a, b)
    mantissa, exponent = torch.frexp(value)
    scale, power = torch.frexp(peak)
    return ldexp(mantissa / (scale * (a / peak + b / peak)), exponent - power)


def weighted_scale(value, *coefficients):
    """Apply factored scalar weights without narrowing them before multiplication."""
    mantissa, exponent = torch.frexp(value)
    for coefficient in coefficients:
        part, power = torch.frexp(coefficient)
        mantissa = mantissa * part.to(value.dtype)
        exponent = exponent + power
    return ldexp(mantissa, exponent)


def blend(previous, value, beta, fraction=None, new_weight=None):
    dtype = torch.promote_types(previous.dtype, value.dtype)
    previous, value = previous.to(dtype), value.to(dtype)
    fraction = torch.ones_like(beta) if fraction is None else fraction
    new_weight = 1 - beta if new_weight is None else new_weight
    old_weight = beta * fraction
    # Difference form keeps fixed points; bounded products handle opposite signs.
    correction = torch.where(new_weight <= old_weight,
                             weighted_scale(value - previous, new_weight),
                             weighted_scale(previous - value, beta, fraction))
    interpolated = torch.where(new_weight <= old_weight, previous, value) + correction
    expanded = weighted_scale(previous, beta, fraction) + weighted_scale(value, new_weight)
    return torch.where(torch.signbit(previous) == torch.signbit(value), interpolated, expanded)


def normalized_mean(previous, value, previous_mass, beta):
    current = mass(previous_mass, beta)
    return blend(previous, value, beta, previous_mass / current, (1 - beta) / current), current


def normalized_rms(previous, value, previous_mass, beta):
    current = mass(previous_mass, beta)
    dtype = torch.promote_types(previous.dtype, value.dtype)
    previous, value = previous.to(dtype), value.to(dtype)
    old = weighted_scale(previous, beta.sqrt(), (previous_mass / current).sqrt())
    new = weighted_scale(value, ((1 - beta) / current).sqrt())
    # A normalized RMS is bounded by its largest input, including at finfo.max.
    result = hypot(old, new).clamp_max(torch.maximum(previous.abs(), value.abs()))
    return result, current


def ema(previous, value, beta):
    """Raw EMA with a fixed-point-preserving, opposite-sign-safe blend."""
    return blend(previous, value, beta)


def mass(previous, beta):
    return torch.lerp(previous, torch.ones_like(previous), 1 - beta)


def rms_ema(previous, root_square_sum, beta):
    dtype = torch.promote_types(previous.dtype, root_square_sum.dtype)
    previous, root_square_sum = previous.to(dtype), root_square_sum.to(dtype)
    result = hypot(weighted_scale(previous, beta.sqrt()), weighted_scale(root_square_sum, (1 - beta).sqrt()))
    return result.clamp_max(torch.maximum(previous.abs(), root_square_sum.abs()))


def diagonal_transport(rms, overlap):
    """Transport retained diagonal history, not current observations."""
    return norm(overlap * rms.unsqueeze(-2), dim=-1)


def unit_and_scale(value):
    """Unit direction and factored norm, even when the norm exceeds the dtype."""
    scale = value.abs().amax() if value.numel() else value.new_zeros(())
    divisor = torch.where(scale > 0, scale, torch.ones_like(scale))
    scaled = value / divisor
    root = norm(scaled)
    safe_root = torch.where(root > 0, root, torch.ones_like(root))
    return scaled / safe_root, scale, root
