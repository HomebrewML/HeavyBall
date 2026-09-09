"""Whole-atom statistics and bounded coordinate tiles for factor contractions."""

import functools
import linecache

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton
from triton.language.extra import libdevice


@triton.jit
def _frexp(value):
    special = (value == 0) | libdevice.isinf(value) | libdevice.isnan(value)
    power = tl.where(special, 0, libdevice.ilogb(tl.where(special, 1., value)) + 1)
    return libdevice.ldexp(value, -power), power


@triton.jit
def _add(total, correction, value):
    updated = total + value
    finite = (tl.abs(total) < float('inf')) & (tl.abs(value) < float('inf')) & (tl.abs(updated) < float('inf'))
    error = tl.where(tl.abs(total) >= tl.abs(value), (total - updated) + value, (value - updated) + total)
    return updated, tl.where(finite, correction + error, 0.)


@triton.jit
def _factors(X, D, Basis, site, row, column, mask, KIND: tl.constexpr, OUT: tl.constexpr, IN: tl.constexpr, DT: tl.constexpr):
    if KIND == 0:
        left = tl.load(D + site * OUT + row, mask, 0).to(DT)
        right = tl.load(X + site * IN + column, mask, 0).to(DT)
    elif KIND == 2:
        left = tl.load(D + site * OUT + row, mask, 0).to(DT)
        right = tl.full(row.shape, 1, DT)
    else:
        token = tl.load(X + site)
        right = tl.load(D + site * IN + column, mask, 0).to(DT)
        if KIND == 3:
            left = tl.load(Basis + token * OUT + row, mask, 0).to(DT)
        else:
            left = tl.full(row.shape, 1, DT)
            right = tl.where(token == row, right, 0.)
    return left, right


@triton.jit
def _atom_parts(X, D, Offsets, Bases, Scales, atom, row, column, mask,
                Kinds: tl.constexpr, OUT: tl.constexpr, IN: tl.constexpr, DT: tl.constexpr):
    # ponytail: common exponents can erase very distant cancelling terms;
    # exponent-separated accumulation is needed for that stronger range contract.
    exponent = tl.full(row.shape, -8192, tl.int32)
    for use in tl.static_range(len(Kinds)):
        begin, end = tl.load(Offsets[use] + atom), tl.load(Offsets[use] + atom + 1)
        for site in range(begin, end):
            left, right = _factors(X[use], D[use], Bases[use], site, row, column, mask, Kinds[use], OUT, IN, DT)
            _, le = _frexp(left)
            _, re = _frexp(right)
            exponent = tl.maximum(exponent, tl.where((left != 0) & (right != 0), le + re, -8192))
    exponent = tl.where(exponent == -8192, 0, exponent)
    value = tl.full(row.shape, 0, DT)
    correction = tl.full(row.shape, 0, DT)
    for use in tl.static_range(len(Kinds)):
        begin, end = tl.load(Offsets[use] + atom), tl.load(Offsets[use] + atom + 1)
        for site in range(begin, end):
            left, right = _factors(X[use], D[use], Bases[use], site, row, column, mask, Kinds[use], OUT, IN, DT)
            left, le = _frexp(left)
            right, re = _frexp(right)
            # Keep the rounded product and its explicit FMA residual separate.
            product = left * right
            residual = tl.where(tl.abs(product) < float("inf"), tl.fma(left, right, -product), 0.)
            value, correction = _add(value, correction, libdevice.ldexp(product, le + re - exponent))
            value, correction = _add(value, correction, libdevice.ldexp(residual, le + re - exponent))
    value, power = _frexp(value + correction)
    exponent += power
    for index in tl.static_range(len(Scales)):
        divisor, power = _frexp(tl.load(Scales[index]))
        value, shift = _frexp(value / divisor.to(DT))
        exponent += shift - power
    return value, exponent


@triton.jit
def _statistic(X, D, Offsets, Bases, Scales, Result, Start, Weights, Kinds: tl.constexpr,
               B: tl.constexpr, OUT: tl.constexpr, IN: tl.constexpr,
               VECTOR: tl.constexpr, MODE: tl.constexpr, BLOCK: tl.constexpr):
    DT: tl.constexpr = Result.dtype.element_ty
    if MODE == 5:
        atom = tl.program_id(0)
        total = tl.full((), 0, DT)
        correction = tl.full((), 0, DT)
        for start in range(tl.cdiv(OUT * IN, BLOCK)):
            coordinate = start.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            row = coordinate if VECTOR else coordinate // IN
            column = 0 if VECTOR else coordinate % IN
            mask = coordinate < OUT * IN
            value, power = _atom_parts(X, D, Offsets, Bases, Scales, atom, row, column, mask, Kinds, OUT, IN, DT)
            weight, shift = _frexp(tl.load(Weights + coordinate, mask, 0))
            product = value * weight
            residual = tl.where(tl.abs(product) < float("inf"), tl.fma(value, weight, -product), 0.)
            # Preserve the existing coordinate-tile grouping before accumulation.
            tile = tl.sum(tl.where(mask, libdevice.ldexp(product, power + shift), 0.), 0)
            error = tl.sum(tl.where(mask, libdevice.ldexp(residual, power + shift), 0.), 0)
            total, correction = _add(total, correction, tile)
            total, correction = _add(total, correction, error)
        tl.store(Result + atom, total + correction)
    else:
        coordinate = (tl.load(Start) if MODE == 2 else tl.program_id(0) * BLOCK) + tl.arange(0, BLOCK)
        row = coordinate if VECTOR else coordinate // IN
        column = 0 if VECTOR else coordinate % IN
        mask = coordinate < OUT * IN
        if MODE == 2:
            atom = tl.program_id(0)
            value, power = _atom_parts(X, D, Offsets, Bases, Scales, atom, row, column, mask, Kinds, OUT, IN, DT)
            value = libdevice.ldexp(value, power)
            tl.store(Result + atom * BLOCK + tl.arange(0, BLOCK), tl.where(mask, value, 0.))
        else:
            total = tl.full((BLOCK,), 0, DT)
            correction = tl.full((BLOCK,), 0, DT)
            for atom in range(B):
                value, power = _atom_parts(X, D, Offsets, Bases, Scales, atom, row, column, mask, Kinds, OUT, IN, DT)
                if MODE == 3:
                    coefficient, shift = _frexp(tl.load(Weights + atom))
                    product = value * coefficient
                    residual = tl.where(tl.abs(product) < float("inf"), tl.fma(value, coefficient, -product), 0.)
                    total, correction = _add(total, correction, libdevice.ldexp(product, power + shift))
                    total, correction = _add(total, correction, libdevice.ldexp(residual, power + shift))
                else:
                    value = libdevice.ldexp(value, power)
                    if MODE == 1:
                        total = tl.maximum(total, tl.abs(value))
                    else:
                        total = libdevice.hypot(total, value)
            if MODE == 3:
                total += correction
            tl.store(Result + coordinate, total, mask)


@functools.lru_cache(None)
def _launcher(uses, scales, kernel):
    groups = [[f'{prefix}{i}' for i in range(count)] for prefix, count in (('X', uses), ('D', uses), ('O', uses), ('Q', uses), ('S', scales))]
    tensors = [name for group in groups for name in group]
    constants = ('Kinds', 'B', 'OUT', 'IN', 'VECTOR', 'MODE', 'BLOCK')
    parameters = tensors + ['Result', 'Start', 'Weights'] + [f'{name}: tl.constexpr' for name in constants]
    tuples = ['(' + ', '.join(group) + (',' if group else '') + ')' for group in groups]
    source = f"def _launch({', '.join(parameters)}):\n    _statistic({', '.join(tuples + ['Result', 'Start', 'Weights', *constants])})\n"
    filename = f'{__file__}.launch_{uses}_{scales}'
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = {'__name__': __name__, 'tl': tl, '_statistic': kernel}
    exec(compile(source, filename, 'exec'), namespace)
    return triton.jit(namespace['_launch'])


@triton_op('heavyball::factor_statistic', mutates_args={})
def factor_statistic(x: list[torch.Tensor], d: list[torch.Tensor], offsets: list[torch.Tensor],
                     bases: list[torch.Tensor], scales: list[torch.Tensor], prototype: torch.Tensor,
                     kinds: list[int], capacity: int, shape: list[int], peak: bool,
                     coefficients: torch.Tensor | None = None) -> torch.Tensor:
    result = torch.empty(shape, dtype=prototype.dtype, device=prototype.device)
    if not result.numel() or not capacity or not x:
        return torch.zeros_like(result)
    if coefficients is not None:
        coefficients = coefficients.resolve_neg().contiguous()
    out, inner = (shape[0], 1) if len(shape) == 1 else shape
    # The local binding exposes cached-factory dependencies to AOT discovery.
    kernel = _launcher(len(x), len(scales), _statistic)
    wrap_triton(kernel)[(triton.cdiv(result.numel(), 128),)](
        *x, *d, *offsets, *bases, *scales, result, prototype, prototype if coefficients is None else coefficients,
        tuple(kinds), capacity, out, inner, len(shape) == 1, int(peak) if coefficients is None else 3,
        128, enable_fp_fusion=False, enable_reflect_ftz=False)
    return result


@triton_op('heavyball::factor_tile', mutates_args={})
def factor_tile(x: list[torch.Tensor], d: list[torch.Tensor], offsets: list[torch.Tensor],
                bases: list[torch.Tensor], scales: list[torch.Tensor], prototype: torch.Tensor,
                kinds: list[int], capacity: int, shape: list[int], start: torch.Tensor) -> torch.Tensor:
    result = torch.empty((capacity, 128), dtype=prototype.dtype, device=prototype.device)
    if not capacity or not x or not all(shape):
        return torch.zeros_like(result)
    out, inner = (shape[0], 1) if len(shape) == 1 else shape
    kernel = _launcher(len(x), len(scales), _statistic)
    wrap_triton(kernel)[(capacity,)](
        *x, *d, *offsets, *bases, *scales, result, start, prototype,
        tuple(kinds), capacity, out, inner, len(shape) == 1, 2,
        128, enable_fp_fusion=False, enable_reflect_ftz=False)
    return result


@triton_op('heavyball::factor_matvec', mutates_args={})
def factor_matvec(x: list[torch.Tensor], d: list[torch.Tensor], offsets: list[torch.Tensor],
                  bases: list[torch.Tensor], scales: list[torch.Tensor], prototype: torch.Tensor,
                  kinds: list[int], capacity: int, shape: list[int], vector: torch.Tensor) -> torch.Tensor:
    result = torch.empty(capacity, dtype=prototype.dtype, device=prototype.device)
    if not capacity or not x or not all(shape):
        return torch.zeros_like(result)
    vector = vector.resolve_neg().contiguous()
    out, inner = (shape[0], 1) if len(shape) == 1 else shape
    kernel = _launcher(len(x), len(scales), _statistic)
    wrap_triton(kernel)[(capacity,)](
        *x, *d, *offsets, *bases, *scales, result, prototype, vector,
        tuple(kinds), capacity, out, inner, len(shape) == 1, 5,
        128, enable_fp_fusion=False, enable_reflect_ftz=False)
    return result
