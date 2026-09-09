"""Native observation actions on activation/adjoint factors inside the phase."""

import math

import torch

from . import numerics
from .factor_kernels import factor_matvec, factor_statistic, factor_tile
from .observations import (
    Contributions,
    DenseContributions,
    FramedContributions,
    LinearContributions,
    _DenseValues,
    _EmbeddingFactors,
    _ScaledContributions,
)
from .registration import AdjointContributions, IdentifiedContributions, MaskedContributions


def _balance(left, right):
    normal = math.frexp(torch.finfo(left.dtype).tiny)[1]
    maximum = math.frexp(torch.finfo(left.dtype).max)[1]

    def bounds(value):
        value = value.abs()
        peak = value.amax(-1, keepdim=True)
        least = torch.where(value != 0, value, float("inf")).amin(-1, keepdim=True)
        high, low = torch.frexp(peak)[1], torch.frexp(least)[1]
        return (torch.minimum(low, torch.full_like(low, normal)) - low,
                maximum - high, high, peak)

    lo_l, hi_l, exp_l, peak_l = bounds(left)
    lo_r, hi_r, exp_r, peak_r = bounds(right)
    # Reciprocal power-of-two shifts balance products without losing small components.
    shift = torch.div(exp_r - exp_l, 2, rounding_mode="floor").clamp(
        torch.maximum(lo_l, -hi_r), torch.minimum(hi_l, -lo_r))
    zero = ((peak_l == 0) & torch.isfinite(peak_r)) | ((peak_r == 0) & torch.isfinite(peak_l))
    return (torch.where(zero, 0., numerics.ldexp(left, shift)),
            torch.where(zero, 0., numerics.ldexp(right, -shift)))


class _Factors(Contributions):
    def __init__(self, entries, shape, valid, prototype, scales=(), dtype=None, rank_one=False):
        self.dtype = dtype or numerics.compute_dtype(prototype.dtype)
        if self.dtype not in (torch.float32, torch.float64):
            raise ValueError("contribution arithmetic requires float32 or float64")
        # No-op casts introduce duplicate aliased inputs in captured SNAT branches.
        self.entries = tuple(tuple(value.to(self.dtype) if isinstance(value, torch.Tensor)
                                   and value.is_floating_point() and value.dtype != self.dtype else value for value in entry)
                             for entry in entries)
        self.shape, self.valid, self.capacity = shape, valid, valid.numel()
        self.prototype = torch.empty(0, dtype=prototype.dtype, device=prototype.device)
        self.scales = tuple(scales)
        self.rank_one = rank_one

    def in_precision(self, dtype):
        return _Factors(self.entries, self.shape, self.valid, self.prototype, self.scales, dtype, self.rank_one)

    def _statistic(self, peak, coefficients=None):
        return factor_statistic([e[1] for e in self.entries], [e[2] for e in self.entries],
                                [e[4] for e in self.entries], [e[5] for e in self.entries],
                                [scale.resolve_neg().contiguous() for scale in self.scales],
                                self.prototype.new_empty(0, dtype=self.dtype if coefficients is None else coefficients.dtype),
                                [e[0] for e in self.entries], self.capacity, list(self.shape), peak, coefficients)

    def _atom_tile(self, start, dtype):
        return factor_tile([e[1] for e in self.entries], [e[2] for e in self.entries],
                           [e[4] for e in self.entries], [e[5] for e in self.entries],
                           [scale.resolve_neg().contiguous() for scale in self.scales],
                           self.prototype.new_empty(0, dtype=dtype),
                           [e[0] for e in self.entries], self.capacity, list(self.shape), start)

    def root_square_sum(self):
        if self.rank_one and self.capacity and math.prod(self.shape):
            entry = self.entries[0]
            left, right, _ = self._tile(entry, 0, self.capacity, self.dtype)
            if entry[0] == 2:
                return numerics.norm(right, dim=0)
            factors = (left, right) if entry[0] in (0, 3) else (right,)
            power = 0.25 if len(factors) == 2 else 0.5
            low, high = torch.finfo(self.dtype).tiny ** power, (torch.finfo(self.dtype).max / self.capacity) ** power / 2
            safe = torch.stack([((value == 0) | ((value.abs() >= low) & (value.abs() <= high))).all()
                                for value in factors]).all()

            def analytical(left, right):
                square = (left.square().T @ right.square() if entry[0] in (0, 3) else
                          right.new_zeros(self.shape).index_add(0, left, right.square()))
                return square.sqrt()

            # Squared GEMM is safe only within this range; preserve the scaled
            # statistic kernel for extreme coordinates instead of discarding them.
            return torch.cond(safe, analytical, lambda left, right: self._statistic(False), (left, right))
        return self._statistic(False)

    def max_abs(self):
        peak = self._statistic(True)
        return peak.amax() if math.prod(self.shape) else peak.new_zeros(())

    def normalization_scale(self):
        scale = self.prototype.new_zeros((), dtype=self.dtype)
        if not math.prod(self.shape):
            return scale
        for entry in self.entries:
            for start in range(0, len(entry[2]), 256):
                left, right, _ = self._tile(entry, start, start + 256, self.dtype)
                peak = right.abs().amax(-1)
                if entry[0] in (0, 3):
                    peak = peak * left.abs().amax(-1)
                scale = torch.maximum(scale, peak.amax())
        return scale

    def sum(self):
        return self.rmatvec(self.valid.to(self.dtype))

    def _operand(self, value, shape):
        if tuple(value.shape) != tuple(shape):
            raise ValueError(f"factor action expects operand shape {tuple(shape)}, got {tuple(value.shape)}")
        if value.device != self.prototype.device or not value.is_floating_point():
            raise ValueError("factor action requires a floating operand on the factor device")
        return value.to(torch.promote_types(self.dtype, value.dtype))

    def matvec(self, vector):
        vector = self._operand(vector, self.shape)
        result = vector.new_zeros(self.capacity)
        if not math.prod(self.shape):
            return result
        if not self.rank_one:
            return factor_matvec([e[1] for e in self.entries], [e[2] for e in self.entries],
                                 [e[4] for e in self.entries], [e[5] for e in self.entries],
                                 [scale.resolve_neg().contiguous() for scale in self.scales],
                                 self.prototype.new_empty(0, dtype=vector.dtype),
                                 [e[0] for e in self.entries], self.capacity, list(self.shape), vector)
        for entry in self.entries:
            for start in range(0, len(entry[2]), 256):
                left, right, atoms = self._tile(entry, start, start + 256, vector.dtype)
                if entry[0] in (0, 3):
                    value = ((left @ vector) * right).sum(-1)
                elif entry[0] == 2:
                    value = right @ vector
                else:
                    value = (vector[left] * right).sum(-1)
                result = result.index_add(0, atoms, value)
        return result

    def rmatvec(self, coefficients):
        coefficients = self._operand(coefficients, (self.capacity,))
        result = coefficients.new_zeros(self.shape)
        if not math.prod(self.shape):
            return result
        if self.rank_one:
            entry = self.entries[0]
            left, right, _ = self._tile(entry, 0, self.capacity, coefficients.dtype)
            weighted = coefficients[:, None] * right
            if entry[0] in (0, 3):
                return left.T @ weighted
            if entry[0] == 2:
                return weighted.sum(0)
            return result.index_add(0, left, weighted)
        return self._statistic(False, coefficients)

    def scaled(self, scale):
        if scale.ndim != 0 or scale.device != self.prototype.device or not scale.is_floating_point():
            raise ValueError("factor scaling requires a floating scalar on the factor device")
        return _Factors(self.entries, self.shape, self.valid, self.prototype, (*self.scales, scale), self.dtype, self.rank_one)

    def masked(self, active):
        entries = []
        for kind, x, d, atoms, offsets, basis in self.entries:
            if kind == 0:
                x = torch.where(active, x, torch.zeros_like(x))
            d = torch.where(active, d, torch.zeros_like(d))
            if kind == 3:
                basis = torch.where(active, basis, torch.zeros_like(basis))
            entries.append((kind, x, d, atoms, offsets, basis))
        scales = tuple(torch.where(active, scale, torch.ones_like(scale)) for scale in self.scales)
        return _Factors(entries, self.shape, self.valid & active, self.prototype, scales, self.dtype, self.rank_one)

    def in_frame(self, *bases, axes=None):
        axes = tuple(range(len(self.shape))) if axes is None else tuple(a % len(self.shape) for a in axes)
        entries = []
        for kind, x, d, atoms, offsets, output_basis in self.entries:
            for axis, basis in zip(axes, bases):
                basis = basis.to(self.dtype)
                if kind == 0:
                    if x.shape[-1] and d.shape[-1]:
                        x, d = _balance(x, d)
                    if axis == 0:
                        d = d @ basis
                    else:
                        x = x @ basis
                elif kind == 2 or axis == 1:
                    d = d @ basis
                else:
                    output_basis = output_basis @ basis if kind == 3 else basis
                    kind = 3
            entries.append((kind, x.contiguous(), d.contiguous(), atoms, offsets, output_basis.contiguous()))
        return _Factors(entries, self.shape, self.valid, self.prototype, self.scales, self.dtype, self.rank_one)

    def _tile(self, entry, start, stop, dtype):
        kind, x, d, atoms, _, basis = entry
        right = (x[start:stop] if kind == 0 else d[start:stop]).to(dtype)
        left = (d[start:stop].to(dtype) if kind == 0 else
                basis[x[start:stop]].to(dtype) if kind == 3 else x[start:stop])
        if kind in (0, 3):
            left, right = _balance(left, right)
            for scale in self.scales:
                scale = scale.to(dtype)
                root = scale.abs().sqrt()
                left, right = left / root, right / torch.copysign(root, scale)
        else:
            for scale in self.scales:
                right = right / scale.to(dtype)
        return left, right, atoms[start:stop]

    def gram(self):
        result = self.prototype.new_zeros(self.capacity * self.capacity, dtype=self.dtype)
        if not math.prod(self.shape):
            return result.reshape(self.capacity, self.capacity)
        if self.rank_one:
            entry = self.entries[0]
            left, right, _ = self._tile(entry, 0, self.capacity, self.dtype)
            gram = right @ right.T
            if entry[0] in (0, 3):
                return gram * (left @ left.T)
            if entry[0] == 1:
                return gram * (left[:, None] == left[None, :])
            return gram
        # Complete each weighted example before multiplying Gram entries. The
        # runtime coordinate loop bounds workspace without retaining dense rows.
        start = torch.zeros((), dtype=torch.int64, device=self.prototype.device)
        def condition(start, gram):
            return start < math.prod(self.shape)

        def body(start, gram):
            values = self._atom_tile(start, self.dtype)
            return start + 128, gram + values @ values.T

        return torch.while_loop(condition, body, (start, result.reshape(self.capacity, self.capacity)))[1]



def _leaf_entries(source, rows, atoms, capacity, dtype=None):
    kind = type(source)
    leaf = source
    if kind not in (LinearContributions, _EmbeddingFactors, AdjointContributions):
        return None
    dtype = dtype or numerics.compute_dtype(source.prototype.dtype)
    uses = ((None, leaf.adjoint),) if kind is AdjointContributions else leaf.uses
    valid = source.valid
    if rows is not None:
        valid = valid.index_select(0, rows)
    entries = []
    for x, d in uses:
        sites = math.prod(d.shape[1:-1])
        d = d if rows is None else d.index_select(0, rows)
        d = torch.where(valid[:, None, None], d.reshape(len(valid), sites, d.shape[-1]).to(dtype), 0.)
        ids = atoms[:, None].expand(-1, sites).reshape(-1).clone()
        offsets = torch.searchsorted(atoms, torch.arange(capacity + 1, device=d.device)) * sites
        basis = d.new_empty((0,))
        if kind is LinearContributions:
            x = x if rows is None else x.index_select(0, rows)
            x = torch.where(valid[:, None, None], x.reshape(len(valid), sites, x.shape[-1]).to(leaf.activation_dtype).to(dtype), 0.)
            x, code = x.reshape(len(valid) * sites, source.shape[1]).contiguous(), 0
        elif kind is _EmbeddingFactors:
            x = x if rows is None else x.index_select(0, rows)
            x = x.reshape(-1).to(torch.int64).clone()
            valid_sites = valid[:, None].expand(-1, sites).reshape(-1)
            x = torch.where(valid_sites, x, torch.zeros_like(x))
            if leaf.padding_idx is not None:
                d = torch.where((x != leaf.padding_idx).reshape(len(valid), sites, 1), d, 0.)
            code = 1
        else:
            x, code = d.new_empty((0,)), 2
        entries.append((code, x, d.reshape(len(valid) * sites, d.shape[-1]).contiguous(), ids, offsets, basis))
    return entries


def prepare(source, dtype=None):
    """Lower declared operators; dense composition only merges explicitly supplied rows."""
    if dtype is not None and dtype not in (torch.float32, torch.float64):
        raise ValueError("contribution arithmetic requires float32 or float64")
    if isinstance(source, (_Factors, _DenseValues)):
        return source if dtype is None else source.in_precision(dtype)
    if type(source) is DenseContributions:
        return source.in_precision(dtype or numerics.compute_dtype(source.prototype.dtype))
    kind = type(source)
    rank_one = False
    if kind in (MaskedContributions, FramedContributions, _ScaledContributions):
        inner = prepare(source.source, dtype)
        if isinstance(inner, _DenseValues):
            rows = inner._rows()
            if kind is MaskedContributions:
                rows = torch.where(source.active, rows, torch.zeros_like(rows))
            elif kind is FramedContributions:
                for axis, basis in zip(source.axes, source.bases):
                    axis = axis % len(source.shape) + 1
                    rows = (rows.movedim(axis, -1) @ basis.to(rows.dtype)).movedim(-1, axis)
            else:
                rows = rows / source.scale
            return _DenseValues(rows, source.valid)
        if not isinstance(inner, _Factors):
            method = {MaskedContributions: "masked", FramedContributions: "in_frame",
                      _ScaledContributions: "scaled"}[kind]
            if getattr(type(inner), method) is getattr(Contributions, method):
                raise NotImplementedError(f"{type(inner).__name__} must implement {method} natively")
            if kind is MaskedContributions:
                return inner.masked(source.active)
            if kind is FramedContributions:
                return inner.in_frame(*source.bases, axes=source.axes)
            return inner.scaled(source.scale)
        if kind is MaskedContributions:
            return inner.masked(source.active)
        if kind is FramedContributions:
            result = inner.in_frame(*source.bases, axes=source.axes)
        else:
            result = inner.scaled(source.scale)
        result.valid = source.valid.clone()
        return result
    if kind is IdentifiedContributions:
        rank_one = source.single_rows and len(source.groups) == 1
        if all(type(child) is DenseContributions for child, _, _ in source.groups):
            rows = source.prototype.new_zeros((source.capacity, *source.shape),
                                              dtype=dtype or numerics.compute_dtype(source.prototype.dtype))
            for child, indices, atoms in source.groups:
                rows = rows.index_add(0, atoms, child._rows().to(rows.dtype).index_select(0, indices))
            return _DenseValues(rows, source.valid)
        entries = []
        for child, rows, atoms in source.groups:
            selected = _leaf_entries(child, rows, atoms, source.capacity, dtype)
            if selected is None:
                raise NotImplementedError("identity composition requires native factor leaves or explicit dense observations")
            entries.extend(selected)
    else:
        if kind not in (LinearContributions, _EmbeddingFactors, AdjointContributions):
            if dtype is None:
                return source
            if kind.in_precision is not Contributions.in_precision:
                return source.in_precision(dtype)
            if dtype == numerics.compute_dtype(source.prototype.dtype):
                return source
            raise NotImplementedError(f"{kind.__name__} must implement in_precision({dtype})")
        atoms = torch.arange(source.capacity, dtype=torch.int64, device=source.prototype.device)
        entries = _leaf_entries(source, None, atoms, source.capacity, dtype)
        rank_one = True
    rank_one = rank_one and len(entries) == 1 and len(entries[0][2]) == source.capacity
    return _Factors(entries, source.shape, source.valid.clone(), source.prototype, dtype=dtype, rank_one=rank_one)
