"""Typed backward-observation producers (`TrueGrad`, `SNAT`, and custom `StatProducer` implementations)
attached to a model with `attach(...)` or the convenience wrapper `observe(...)`.

A backward pass keeps one capture however many autograd tasks run it. A forward made inside a
backward is a recomputation (reentrant checkpointing): its backward task joins the running capture so
recomputation neither duplicates an observation nor splits a parameter's uses. The capture publishes
once its last task has ended via `torch.autograd.graph.queue_callback`; a backward that raises never
runs that callback, so it publishes nothing and leaves the next backward clean.

When `scaler` (a `torch.amp.GradScaler`) is passed and enabled, output gradients are unscaled in the
wide compute dtype before squaring (degree 2 for TrueGrad) and before building SNAT Grams and lifts
(degree 2 Gram, degree 1 lift, before damping). Non-finite Grams guard `linalg.solve` so AMP overflow
never crashes backward and `GradScaler.step()` skips cleanly."""

from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol
from weakref import WeakValueDictionary

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.tensor import DTensor, Partial
from torch.nn import functional as F

from .optimizer import SNAT_KEY, TRUEGRAD, StatKey, compile_step, local, wide
from .sharding import Exchange, exchange_tensors, layout, owners, rank, world

_SOLVER_CACHE = 64
Granularity = Literal["example", "token"]
LossReduction = Literal["mean", "sum"]
SNATDistributed = Literal["global", "local"]


@dataclass(slots=True)
class CaptureContext:
    """Per-attachment state shared across producer calls during backward capture and finalization."""

    scaler: torch.amp.GradScaler | None
    loss_reduction: LossReduction
    param_order: dict[nn.Parameter, int]
    solvers: OrderedDict[Any, Any] = field(default_factory=OrderedDict)
    solve_counts: dict[nn.Parameter, int] = field(default_factory=dict)


class StatProducer(Protocol):
    """Protocol for backward-scoped parameter statistics consumed via `@transform(..., reads=(key,))`."""

    key: StatKey
    module_types: tuple[type[nn.Module], ...]

    def capture(self, module: nn.Module, args: tuple[Any, ...], output: Tensor) -> Any: ...

    def consume(
        self,
        module: nn.Module,
        leaves: Mapping[str, nn.Parameter],
        saved: Any,
        grad_output: Tensor,
        ctx: CaptureContext,
    ) -> Iterable[tuple[nn.Parameter, Any]]: ...

    def finalize(
        self, leaf_records: Mapping[nn.Parameter, list[Any]], ctx: CaptureContext
    ) -> dict[nn.Parameter, Tensor]: ...


def _unscale(d: Tensor, dtype: torch.dtype, scaler: torch.amp.GradScaler | None) -> Tensor:
    d = d.to(dtype)
    if scaler is None or not scaler.is_enabled():
        return d
    scale = getattr(scaler, "_scale", None)
    if scale is not None:
        return d * scale.to(device=d.device, dtype=dtype).reciprocal()
    return d * (1.0 / scaler.get_scale())


def _gram_self(x: Tensor) -> Tensor:
    return x @ x.mT


def _nonzero(scale: Tensor) -> Tensor:
    return torch.where(scale == 0, torch.ones_like(scale), scale)


def _gather_counts(local_count: int, device: torch.device) -> list[int]:
    if not dist.is_initialized() or world() == 1:
        return [local_count]
    tensor = torch.tensor([local_count], dtype=torch.int64, device=device)
    gathered = [torch.empty_like(tensor) for _ in range(world())]
    dist.all_gather(gathered, tensor)
    return [int(g.item()) for g in gathered]


def _reduce_sum(param: nn.Parameter, value: Tensor) -> Tensor:
    if isinstance(param, DTensor):
        mesh = param.device_mesh
        return DTensor.from_local(value, mesh, [Partial("sum")] * mesh.ndim, run_check=False).redistribute(
            mesh, param.placements
        )
    if dist.is_initialized() and world() > 1:
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value


def _reduce_avg(param: nn.Parameter, value: Tensor) -> Tensor:
    if isinstance(param, DTensor):
        mesh = param.device_mesh
        return DTensor.from_local(value, mesh, [Partial("avg")] * mesh.ndim, run_check=False).redistribute(
            mesh, param.placements
        )
    if dist.is_initialized() and world() > 1:
        dist.all_reduce(value, op=dist.ReduceOp.AVG)
    return value


def _conv_unfold(module: nn.Conv1d | nn.Conv2d, x: Tensor) -> Tensor:
    if module.groups != 1 or isinstance(module.padding, str):
        raise ValueError("stats producers support convolutions with groups=1 and integer padding")
    lead = (1,) * (4 - x.ndim)
    spec = x.unsqueeze(2) if x.ndim == 3 else x
    return F.unfold(
        spec,
        lead + tuple(module.kernel_size),
        lead + tuple(module.dilation),
        (0,) * len(lead) + tuple(module.padding),
        lead + tuple(module.stride),
    )


def _linear_truegrad(
    weight: nn.Parameter,
    bias: nn.Parameter | None,
    x: Tensor,
    d: Tensor,
    granularity: Granularity,
    scaler: torch.amp.GradScaler | None,
) -> Iterable[tuple[nn.Parameter, tuple[Tensor, int]]]:
    dtype = wide(weight.dtype)
    if granularity == "token":
        X = x.reshape(-1, weight.shape[1]).to(dtype)
        D = _unscale(d.reshape(-1, weight.shape[0]), dtype, scaler)
        n = int(D.shape[0])
        yield weight, (D.square().T @ X.square(), n)
        if bias is not None:
            yield bias, (D.square().sum(0) * d.shape[0], n)
        return
    # Per-example: retain cross-position terms inside each example before squaring.
    batch = int(x.shape[0])
    X = x.reshape(batch, -1, weight.shape[1]).to(dtype)
    D = _unscale(d.reshape(batch, -1, weight.shape[0]), dtype, scaler)
    if X.shape[1] == 1:
        yield weight, (D.squeeze(1).square().T @ X.squeeze(1).square(), batch)
        if bias is not None:
            yield bias, (D.squeeze(1).square().sum(0), batch)
        return
    chunk = max(1, (1 << 24) // max(weight.shape[0] * weight.shape[1], 1))
    acc = torch.zeros(weight.shape, dtype=dtype, device=weight.device)
    for start in range(0, batch, chunk):
        gb = torch.bmm(D[start : start + chunk].transpose(1, 2), X[start : start + chunk])
        acc.add_(gb.square().sum(0))
    yield weight, (acc, batch)
    if bias is not None:
        yield bias, (D.sum(1).square().sum(0), batch)


def _embedding_truegrad(
    weight: nn.Parameter,
    x: Tensor,
    d: Tensor,
    granularity: Granularity,
    scaler: torch.amp.GradScaler | None,
) -> Iterable[tuple[nn.Parameter, tuple[Tensor, int]]]:
    dtype = wide(weight.dtype)
    if granularity == "token":
        I = x.reshape(-1)
        D = _unscale(d.reshape(-1, weight.shape[1]), dtype, scaler)
        out = torch.zeros(weight.shape, dtype=dtype, device=D.device).index_add_(0, I, D.square())
        yield weight, (out, int(D.shape[0]))
        return
    batch = int(x.shape[0])
    I = x.reshape(batch, -1)
    D = _unscale(d.reshape(batch, -1, weight.shape[1]), dtype, scaler)
    acc = torch.zeros(weight.shape, dtype=dtype, device=D.device)
    buf = torch.zeros(weight.shape, dtype=dtype, device=D.device)
    for b in range(batch):
        buf.zero_()
        buf.index_add_(0, I[b], D[b])
        acc.add_(buf.square())
    yield weight, (acc, batch)


def _norm_truegrad(
    module: nn.LayerNorm | nn.RMSNorm,
    weight: nn.Parameter | None,
    bias: nn.Parameter | None,
    x: Tensor,
    d: Tensor,
    granularity: Granularity,
    scaler: torch.amp.GradScaler | None,
) -> Iterable[tuple[nn.Parameter, tuple[Tensor, int]]]:
    if weight is None:
        return
    dtype, width = wide(weight.dtype), weight.numel()
    xw = x.to(dtype)
    normed = (
        F.layer_norm(xw, module.normalized_shape, eps=module.eps)
        if isinstance(module, nn.LayerNorm)
        else F.rms_norm(xw, module.normalized_shape, eps=module.eps)
    )
    if granularity == "token":
        N = normed.reshape(-1, width)
        D = _unscale(d.reshape(-1, width), dtype, scaler)
        batch, count = d.shape[0], int(D.shape[0])
        yield weight, ((D * N).square().sum(0).view(weight.shape) * batch, count)
        if bias is not None:
            yield bias, (D.square().sum(0).view(bias.shape) * batch, count)
        return
    batch = int(x.shape[0])
    N = normed.reshape(batch, -1, width)
    D = _unscale(d.reshape(batch, -1, width), dtype, scaler)
    yield weight, ((D * N).sum(1).square().sum(0).view(weight.shape), batch)
    if bias is not None:
        yield bias, (D.sum(1).square().sum(0).view(bias.shape), batch)


def _conv_truegrad(
    module: nn.Conv1d | nn.Conv2d,
    weight: nn.Parameter,
    bias: nn.Parameter | None,
    x: Tensor,
    d: Tensor,
    granularity: Granularity,
    scaler: torch.amp.GradScaler | None,
) -> Iterable[tuple[nn.Parameter, tuple[Tensor, int]]]:
    dtype = wide(weight.dtype)
    batch = int(d.shape[0])
    patches = _conv_unfold(module, x)
    positions = int(patches.shape[2])
    chunk = max(1, (1 << 20) // max(positions * int(patches.shape[1]), 1))
    if granularity == "token":
        acc = torch.zeros((weight.shape[0], patches.shape[1]), dtype=dtype, device=weight.device)
        b_acc = torch.zeros((weight.shape[0],), dtype=dtype, device=weight.device) if bias is not None else None
        for start in range(0, batch, chunk):
            stop = min(batch, start + chunk)
            X = patches[start:stop].transpose(1, 2).reshape(-1, patches.shape[1]).to(dtype)
            D = _unscale(d[start:stop].flatten(2).transpose(1, 2).reshape(-1, weight.shape[0]), dtype, scaler)
            acc.add_(D.square().T @ X.square())
            if b_acc is not None:
                b_acc.add_(D.square().sum(0))
        yield weight, ((acc * batch).view(weight.shape), batch * positions)
        if bias is not None and b_acc is not None:
            yield bias, (b_acc * batch, batch * positions)
        return
    acc = torch.zeros((weight.shape[0], patches.shape[1]), dtype=dtype, device=weight.device)
    b_acc = torch.zeros((weight.shape[0],), dtype=dtype, device=weight.device) if bias is not None else None
    for start in range(0, batch, chunk):
        stop = min(batch, start + chunk)
        X = patches[start:stop].transpose(1, 2).to(dtype)
        D = _unscale(d[start:stop].flatten(2).transpose(1, 2), dtype, scaler)
        gb = torch.bmm(D.transpose(1, 2), X)
        acc.add_(gb.square().sum(0))
        if b_acc is not None:
            b_acc.add_(D.sum(1).square().sum(0))
    yield weight, (acc.view(weight.shape), batch)
    if bias is not None and b_acc is not None:
        yield bias, (b_acc, batch)


class TrueGrad:
    """Per-example or per-token sum of squared gradients (`param.sum_grad_squared`)."""

    key: StatKey = TRUEGRAD
    module_types = (nn.Linear, nn.Embedding, nn.LayerNorm, nn.RMSNorm, nn.Conv1d, nn.Conv2d)

    def __init__(
        self,
        *,
        granularity: Granularity = "example",
        distributed: SNATDistributed = "global",
        loss_reduction: LossReduction | None = None,
    ) -> None:
        if granularity not in ("example", "token"):
            raise ValueError(f"invalid granularity={granularity!r}")
        if distributed not in ("global", "local"):
            raise ValueError(f"invalid distributed={distributed!r}")
        if loss_reduction is not None and loss_reduction not in ("mean", "sum"):
            raise ValueError(f"invalid loss_reduction={loss_reduction!r}")
        self.granularity = granularity
        self.distributed = distributed
        self.loss_reduction = loss_reduction

    def capture(self, module: nn.Module, args: tuple[Any, ...], output: Tensor) -> Tensor:
        return args[0]

    def consume(
        self,
        module: nn.Module,
        leaves: Mapping[str, nn.Parameter],
        saved: Tensor,
        grad_output: Tensor,
        ctx: CaptureContext,
    ) -> Iterable[tuple[nn.Parameter, tuple[Tensor, int]]]:
        if isinstance(module, nn.Linear):
            return _linear_truegrad(
                leaves["weight"], leaves.get("bias"), saved, grad_output, self.granularity, ctx.scaler
            )
        if isinstance(module, nn.Embedding):
            return _embedding_truegrad(leaves["weight"], saved, grad_output, self.granularity, ctx.scaler)
        if isinstance(module, (nn.LayerNorm, nn.RMSNorm)):
            return _norm_truegrad(
                module, leaves.get("weight"), leaves.get("bias"), saved, grad_output, self.granularity, ctx.scaler
            )
        if isinstance(module, (nn.Conv1d, nn.Conv2d)):
            return _conv_truegrad(
                module, leaves["weight"], leaves.get("bias"), saved, grad_output, self.granularity, ctx.scaler
            )
        return ()

    def finalize(
        self, leaf_records: Mapping[nn.Parameter, list[tuple[Tensor, int]]], ctx: CaptureContext
    ) -> dict[nn.Parameter, Tensor]:
        reduction = self.loss_reduction or ctx.loss_reduction
        out: dict[nn.Parameter, Tensor] = {}
        ordered = sorted(leaf_records, key=lambda p: ctx.param_order[p])
        for leaf in ordered:
            recs = leaf_records[leaf]
            total = recs[0][0] if len(recs) == 1 else sum((r[0] for r in recs[1:]), recs[0][0])
            if self.distributed == "local":
                out[leaf] = _reduce_avg(leaf, total)
                continue
            if reduction == "mean" and dist.is_initialized() and world() > 1:
                counts = _gather_counts(recs[0][1], total.device)
                total_n = sum(counts)
                scale = (counts[rank()] / total_n) ** 2 if total_n > 0 else 0.0
                total = total * scale
            out[leaf] = _reduce_sum(leaf, total)
        return out


# ---- SNAT factor math (supports both token 2D factors and example 3D (B, T, C) factors)


def _balanced(factor: tuple[Any, ...]) -> tuple[tuple[Any, ...], Tensor]:
    kind = factor[0]
    if kind == "outer":
        X, D = factor[1], factor[2]
        if X.ndim == 3:
            xs = X.abs().amax(dim=(1, 2), keepdim=True)
            ds = D.abs().amax(dim=(1, 2), keepdim=True)
            products = xs * ds
            scale = products.amax()
            return (kind, X / _nonzero(xs), (D / _nonzero(ds)) * (products / _nonzero(scale))), scale
        xs = X.abs().amax(1, keepdim=True)
        ds = D.abs().amax(1, keepdim=True)
        # Only maxima from the same sample bound an actual outer-product coordinate.
        products = xs * ds
        scale = products.amax()
        return (kind, X / _nonzero(xs), (D / _nonzero(ds)) * (products / _nonzero(scale))), scale
    scale = factor[-1].abs().amax()
    return (*factor[:-1], factor[-1] / _nonzero(scale)), scale


def _gram(factors: Sequence[tuple[Any, ...]]) -> Tensor:
    kind = factors[0][0]
    if kind == "outer":
        X, D = ((factors[0][i] if len(factors) == 1 else torch.cat([f[i] for f in factors])) for i in (1, 2))
        if X.ndim == 3:
            B, T, _ = X.shape
            k_pos = _gram_self(X.reshape(B * T, X.shape[-1])) * _gram_self(D.reshape(B * T, D.shape[-1]))
            return k_pos.view(B, T, B, T).sum(dim=(1, 3))
        return _gram_self(X) * _gram_self(D)
    if kind == "single":
        Fs = factors[0][1] if len(factors) == 1 else torch.cat([f[1] for f in factors])
        return _gram_self(Fs)
    I, D = ((factors[0][i] if len(factors) == 1 else torch.cat([f[i] for f in factors])) for i in (1, 2))
    if D.ndim == 3:
        B, T, _ = D.shape
        If, Df = I.reshape(B * T), D.reshape(B * T, D.shape[-1])
        k_pos = (If[:, None] == If[None, :]).to(D.dtype) * _gram_self(Df)
        return k_pos.view(B, T, B, T).sum(dim=(1, 3))
    return (I[:, None] == I[None, :]).to(D.dtype) * _gram_self(D)


def _lift(factors: Sequence[tuple[Any, ...]], alpha: Tensor, shape: tuple[int, ...]) -> Tensor:
    kind = factors[0][0]
    if kind == "outer":
        X, D = ((factors[0][i] if len(factors) == 1 else torch.cat([f[i] for f in factors])) for i in (1, 2))
        if X.ndim == 3:
            B, T, _ = X.shape
            return ((D * alpha[:, None, None]).reshape(B * T, D.shape[-1]).T @ X.reshape(B * T, X.shape[-1])).view(
                shape
            )
        return ((D * alpha[:, None]).T @ X).view(shape)
    if kind == "single":
        Fs = factors[0][1] if len(factors) == 1 else torch.cat([f[1] for f in factors])
        return (alpha @ Fs).view(shape)
    I, D = ((factors[0][i] if len(factors) == 1 else torch.cat([f[i] for f in factors])) for i in (1, 2))
    if D.ndim == 3:
        B, T, _ = D.shape
        return torch.zeros(shape, dtype=D.dtype, device=D.device).index_add_(
            0, I.reshape(B * T), (D * alpha[:, None, None]).reshape(B * T, D.shape[-1])
        )
    return torch.zeros(shape, dtype=D.dtype, device=D.device).index_add_(0, I, D * alpha[:, None])


def _samples(factors: Sequence[tuple[Any, ...]], coordinates: Tensor, width: int) -> Tensor:
    samples: Tensor | int = 0
    for factor in factors:
        if factor[0] == "outer":
            X, D = factor[1], factor[2]
            if X.ndim == 3:
                value = (X[:, :, coordinates % width] * D[:, :, coordinates // width]).sum(1)
            else:
                value = X[:, coordinates % width] * D[:, coordinates // width]
        elif factor[0] == "single":
            value = factor[1][:, coordinates]
        else:
            I, D = factor[1], factor[2]
            if D.ndim == 3:
                value = torch.where(I[:, :, None] == coordinates // width, D[:, :, coordinates % width], 0).sum(1)
            else:
                value = torch.where(I[:, None] == coordinates // width, D[:, coordinates % width], 0)
        samples = samples + value
    # Sum contributions before multiplying; summing Gram cross-terms loses small residuals.
    return samples


def snat_direction(factors: Sequence[tuple[Any, ...]], shape: tuple[int, ...], damping: float) -> Tensor:
    S = factors[0][-1].shape[0]
    if len(factors) == 1:
        factor, scale = _balanced(factors[0])
        K = _gram([factor])
    else:
        # Loop captures must not alias, including repeated uses of the same activation.
        factors = [(*factor[:1], *(value.clone() for value in factor[1:])) for factor in factors]
        size = 1
        for dimension in shape:
            size *= dimension
        width = size // shape[0]
        block = min(size, max(1, 2**20 // S))
        K = factors[0][-1].new_zeros((S, S))
        scale = K.new_zeros(())

        def samples(start: Tensor) -> tuple[Tensor, Tensor]:
            coordinates = torch.arange(block, device=K.device) + start
            values = _samples(factors, coordinates.clamp_max(size - 1), width)
            return coordinates, torch.where(coordinates[None, :] < size, values, 0)

        def accumulate(start: Tensor, current: Tensor, cur_scale: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            _, G = samples(start)
            next_scale = torch.maximum(cur_scale, G.abs().amax())
            normalized = G / _nonzero(next_scale)
            next_gram = current * (cur_scale / _nonzero(next_scale)).square() + _gram_self(normalized)
            return start + block, next_gram, next_scale

        # A structured loop keeps the compiler from materializing every coordinate block together.
        _, K, scale = torch.while_loop(
            lambda start, current, cur_scale: start < size,
            accumulate,
            (torch.zeros((), dtype=torch.int64, device=K.device), K, scale),
        )
    # Guard non-finite Grams (e.g. AMP fp16 overflow) so `linalg.solve` never aborts backward.
    finite = torch.isfinite(K).all() & torch.isfinite(scale)
    safe_K = torch.where(finite, K, torch.zeros_like(K))
    safe_scale = torch.where(finite, scale, torch.ones_like(scale))
    # The zero direction is an explicit extension: relative damping vanishes at an all-zero G.
    ridge = torch.where((safe_scale == 0) | (~finite), torch.ones_like(safe_scale), damping * safe_K.trace() / S)
    alpha = torch.linalg.solve(safe_K + ridge * torch.eye(S, dtype=K.dtype, device=K.device), K.new_ones(S))
    if len(factors) == 1:
        out = _lift([factor], alpha, shape) / _nonzero(safe_scale)
    else:
        update = K.new_empty(((size + block - 1) // block * block,))

        def write(start: Tensor, current: Tensor) -> tuple[Tensor, Tensor]:
            coordinates, G = samples(start)
            return start + block, current.index_copy(
                0, coordinates, (alpha @ (G / _nonzero(safe_scale))) / _nonzero(safe_scale)
            )

        _, update = torch.while_loop(
            lambda start, current: start < size,
            write,
            (torch.zeros((), dtype=torch.int64, device=K.device), update),
        )
        out = update[:size].view(shape)
    return torch.where(finite, out, torch.full_like(out, float("nan")))


def _snat_factors(
    module: nn.Module,
    leaves: Mapping[str, nn.Parameter],
    x: Tensor,
    d: Tensor,
    granularity: Granularity,
    scaler: torch.amp.GradScaler | None,
) -> Iterable[tuple[nn.Parameter, tuple[Any, ...]]]:
    if isinstance(module, nn.Linear):
        weight, bias = leaves["weight"], leaves.get("bias")
        dtype = wide(weight.dtype)
        if granularity == "token":
            X = x.reshape(-1, weight.shape[1]).to(dtype)
            D = _unscale(d.reshape(-1, weight.shape[0]), dtype, scaler)
            yield weight, ("outer", X, D)
            if bias is not None:
                yield bias, ("single", D)
            return
        batch = int(x.shape[0])
        X = x.reshape(batch, -1, weight.shape[1]).to(dtype)
        D = _unscale(d.reshape(batch, -1, weight.shape[0]), dtype, scaler)
        yield weight, ("outer", X.squeeze(1), D.squeeze(1)) if X.shape[1] == 1 else ("outer", X, D)
        if bias is not None:
            yield bias, ("single", D.sum(1))
        return
    if isinstance(module, nn.Embedding):
        weight = leaves["weight"]
        dtype = wide(weight.dtype)
        if granularity == "token":
            yield weight, ("gather", x.reshape(-1), _unscale(d.reshape(-1, weight.shape[1]), dtype, scaler))
            return
        batch = int(x.shape[0])
        I = x.reshape(batch, -1)
        D = _unscale(d.reshape(batch, -1, weight.shape[1]), dtype, scaler)
        yield weight, ("gather", I.squeeze(1), D.squeeze(1)) if I.shape[1] == 1 else ("gather", I, D)
        return
    if isinstance(module, (nn.LayerNorm, nn.RMSNorm)):
        weight, bias = leaves.get("weight"), leaves.get("bias")
        if weight is None:
            return
        dtype, width = wide(weight.dtype), weight.numel()
        xw = x.to(dtype)
        normed = (
            F.layer_norm(xw, module.normalized_shape, eps=module.eps)
            if isinstance(module, nn.LayerNorm)
            else F.rms_norm(xw, module.normalized_shape, eps=module.eps)
        )
        if granularity == "token":
            N = normed.reshape(-1, width)
            D = _unscale(d.reshape(-1, width), dtype, scaler)
            yield weight, ("single", D * N)
            if bias is not None:
                yield bias, ("single", D)
            return
        batch = int(x.shape[0])
        N = normed.reshape(batch, -1, width)
        D = _unscale(d.reshape(batch, -1, width), dtype, scaler)
        yield weight, ("single", (D * N).sum(1))
        if bias is not None:
            yield bias, ("single", D.sum(1))
        return
    if isinstance(module, (nn.Conv1d, nn.Conv2d)):
        weight, bias = leaves["weight"], leaves.get("bias")
        dtype = wide(weight.dtype)
        patches = _conv_unfold(module, x)
        if granularity == "token":
            X = patches.transpose(1, 2).reshape(-1, patches.shape[1]).to(dtype)
            D = _unscale(d.flatten(2).transpose(1, 2).reshape(-1, weight.shape[0]), dtype, scaler)
            yield weight, ("outer", X, D)
            if bias is not None:
                yield bias, ("single", D)
            return
        batch = int(d.shape[0])
        X = patches.transpose(1, 2).to(dtype)
        D = _unscale(d.flatten(2).transpose(1, 2), dtype, scaler)
        yield weight, ("outer", X.squeeze(1), D.squeeze(1)) if X.shape[1] == 1 else ("outer", X, D)
        if bias is not None:
            yield bias, ("single", D.sum(1))


class SNAT:
    """Sample-space damped natural-gradient direction (`param.snat`).

    Under DP/FSDP2/HSDP, `distributed="global"` (default) gathers compact per-sample factors to one
    cost-balanced owner rank per layer using `sharding.exchange_tensors`, forms the exact cross-rank
    Gram, solves once per layer, and scatters the resulting direction back via `sharding.Exchange`."""

    key: StatKey = SNAT_KEY
    module_types = (nn.Linear, nn.Embedding, nn.LayerNorm, nn.RMSNorm, nn.Conv1d, nn.Conv2d)

    def __init__(
        self,
        damping: float,
        *,
        granularity: Granularity = "example",
        max_samples: int | None = None,
        distributed: SNATDistributed = "global",
        loss_reduction: LossReduction | None = None,
    ) -> None:
        if damping <= 0:
            raise ValueError(f"invalid damping={damping!r}: must be positive")
        if granularity not in ("example", "token"):
            raise ValueError(f"invalid granularity={granularity!r}")
        if distributed not in ("global", "local"):
            raise ValueError(f"invalid distributed={distributed!r}")
        if max_samples is not None and max_samples < 1:
            raise ValueError(f"invalid max_samples={max_samples!r}: must be >= 1")
        if loss_reduction is not None and loss_reduction not in ("mean", "sum"):
            raise ValueError(f"invalid loss_reduction={loss_reduction!r}")
        self.damping = float(damping)
        self.granularity = granularity
        self.max_samples = None if max_samples is None else int(max_samples)
        self.distributed = distributed
        self.loss_reduction = loss_reduction

    def capture(self, module: nn.Module, args: tuple[Any, ...], output: Tensor) -> Tensor:
        return args[0]

    def consume(
        self,
        module: nn.Module,
        leaves: Mapping[str, nn.Parameter],
        saved: Tensor,
        grad_output: Tensor,
        ctx: CaptureContext,
    ) -> Iterable[tuple[nn.Parameter, tuple[Any, ...]]]:
        return _snat_factors(module, leaves, saved, grad_output, self.granularity, ctx.scaler)

    def _solve(self, leaf: nn.Parameter, factors: Sequence[tuple[Any, ...]], ctx: CaptureContext) -> Tensor:
        counts = {f[-1].shape[0] for f in factors}
        if len(counts) != 1:
            raise ValueError(
                f"the uses of a parameter of shape {tuple(leaf.shape)} see different sample counts {sorted(counts)}"
            )
        sample_count = next(iter(counts))
        if self.max_samples is not None and sample_count > self.max_samples:
            raise ValueError(
                f"SNAT sample count {sample_count} exceeds max_samples={self.max_samples} for shape {tuple(leaf.shape)}"
            )
        shape = tuple(leaf.shape)
        key = (
            shape,
            self.damping,
            tuple(
                (f[0], tuple((t.shape, t.dtype, t.device, t.stride(), t.requires_grad) for t in f[1:])) for f in factors
            ),
        )
        solve = ctx.solvers.get(key)
        if solve is None:
            solve = ctx.solvers[key] = compile_step(snat_direction)
            if len(ctx.solvers) > _SOLVER_CACHE:
                ctx.solvers.popitem(last=False)
        else:
            ctx.solvers.move_to_end(key)
        ctx.solve_counts[leaf] = ctx.solve_counts.get(leaf, 0) + 1
        return solve(factors, shape, self.damping)

    def finalize(
        self, leaf_records: Mapping[nn.Parameter, list[tuple[Any, ...]]], ctx: CaptureContext
    ) -> dict[nn.Parameter, Tensor]:
        if self.distributed == "local" or not dist.is_initialized() or world() == 1:
            out: dict[nn.Parameter, Tensor] = {}
            for leaf in sorted(leaf_records, key=lambda p: ctx.param_order[p]):
                val = self._solve(leaf, leaf_records[leaf], ctx)
                out[leaf] = _reduce_avg(leaf, val) if (dist.is_initialized() and world() > 1) else val
            return out
        return self._finalize_global(leaf_records, ctx)

    def _finalize_global(
        self, leaf_records: Mapping[nn.Parameter, list[tuple[Any, ...]]], ctx: CaptureContext
    ) -> dict[nn.Parameter, Tensor]:
        my_rank, w = rank(), world()
        reduction = self.loss_reduction or ctx.loss_reduction
        local_meta = [
            (
                ctx.param_order[leaf],
                tuple((f[0], tuple((tuple(t.shape), t.dtype) for t in f[1:])) for f in leaf_records[leaf]),
            )
            for leaf in sorted(leaf_records, key=lambda p: ctx.param_order[p])
        ]
        all_meta: list[list[tuple[int, Any]]] = [None] * w  # type: ignore[list-item]
        dist.all_gather_object(all_meta, local_meta)
        by_order = {ctx.param_order[p]: p for p in leaf_records}
        # Only parameters observed on all ranks participate in global exact cross-rank SNAT.
        all_ids = [idx for idx, _ in local_meta]
        meta_by_rank = [dict(entries) for entries in all_meta]
        shared_ids = sorted(i for i in all_ids if all(i in m for m in meta_by_rank))
        if not shared_ids:
            return {}
        # Validate global sample counts and capacities identically across all ranks before allocating.
        costs = []
        global_counts: dict[int, list[int]] = {}
        for pid in shared_ids:
            leaf = by_order[pid]
            counts = []
            for r in range(w):
                use_counts = {specs[-1][0][0] for _, specs in meta_by_rank[r][pid]}
                if len(use_counts) != 1:
                    raise ValueError(
                        f"the uses of a parameter of shape {tuple(leaf.shape)} on rank {r} see different sample counts {sorted(use_counts)}"
                    )
                counts.append(next(iter(use_counts)))
            total_s = sum(counts)
            if self.max_samples is not None and total_s > self.max_samples:
                raise ValueError(
                    f"SNAT global sample count {total_s} exceeds max_samples={self.max_samples} for shape {tuple(leaf.shape)}"
                )
            global_counts[pid] = counts
            costs.append(total_s * total_s + total_s * leaf.numel())
        owner_list = owners(costs, w)
        owner_of = dict(zip(shared_ids, owner_list))
        device = next(iter(by_order.values())).device
        group = dist.group.WORLD.group_name

        # Determine every dtype present across all ranks' factor tensors in deterministic order.
        all_dtypes = sorted(
            {dt for r in range(w) for pid in shared_ids for _, specs in meta_by_rank[r][pid] for _, dt in specs},
            key=str,
        )
        received: dict[object, Tensor] = {}
        for dt in all_dtypes:
            send_b: list[list[tuple[object, Tensor]]] = [[] for _ in range(w)]
            recv_b: list[list[tuple[object, tuple[int, ...]]]] = [[] for _ in range(w)]
            for pid in shared_ids:
                dst = owner_of[pid]
                if dst != my_rank:
                    leaf = by_order[pid]
                    total_s = sum(global_counts[pid])
                    scale = (global_counts[pid][my_rank] / total_s) if (reduction == "mean" and total_s > 0) else 1.0
                    for u_idx, factor in enumerate(leaf_records[leaf]):
                        for t_idx, tensor in enumerate(factor[1:]):
                            if tensor.dtype == dt:
                                send_t = tensor * scale if (t_idx == len(factor) - 2 and scale != 1.0) else tensor
                                send_b[dst].append(((pid, u_idx, t_idx), send_t))
                else:
                    for src in range(w):
                        if src == my_rank:
                            continue
                        for u_idx, (_, specs) in enumerate(meta_by_rank[src][pid]):
                            for t_idx, (shp, t_dt) in enumerate(specs):
                                if t_dt == dt:
                                    recv_b[src].append(((src, pid, u_idx, t_idx), shp))
            received.update(exchange_tensors(send_b, recv_b, dt, group, device))

        # Owner solves each shared layer once from concatenated global factors.
        ordered_leaves = [by_order[pid] for pid in shared_ids]
        full_updates: list[Tensor | None] = []
        update_dtypes: list[torch.dtype] = []
        layouts = [layout(leaf) for leaf in ordered_leaves]
        for pid, leaf in zip(shared_ids, ordered_leaves):
            update_dtypes.append(wide(leaf.dtype))
            if owner_of[pid] != my_rank:
                full_updates.append(None)
                continue
            counts = global_counts[pid]
            total_s = sum(counts)
            my_scale = (counts[my_rank] / total_s) if (reduction == "mean" and total_s > 0) else 1.0
            n_uses = len(meta_by_rank[my_rank][pid])
            global_factors: list[tuple[Any, ...]] = []
            for u_idx in range(n_uses):
                kind = meta_by_rank[my_rank][pid][u_idx][0]
                n_tensors = len(meta_by_rank[my_rank][pid][u_idx][1])
                pieces_per_t: list[list[Tensor]] = [[] for _ in range(n_tensors)]
                for r in range(w):
                    for t_idx in range(n_tensors):
                        if r == my_rank:
                            t = leaf_records[leaf][u_idx][1 + t_idx]
                            if t_idx == n_tensors - 1 and my_scale != 1.0:
                                t = t * my_scale
                        else:
                            t = received[(r, pid, u_idx, t_idx)]
                        pieces_per_t[t_idx].append(t)
                cat_tensors = []
                for ts in pieces_per_t:
                    if ((ts[0].ndim == 3) or (kind == "gather" and ts[0].ndim == 2)) and len(
                        {t.shape[1] for t in ts}
                    ) > 1:
                        max_t = max(t.shape[1] for t in ts)
                        padded = [
                            t
                            if t.shape[1] == max_t
                            else torch.cat([t, t.new_zeros((t.shape[0], max_t - t.shape[1], *t.shape[2:]))], dim=1)
                            for t in ts
                        ]
                        cat_tensors.append(torch.cat(padded, dim=0))
                    else:
                        cat_tensors.append(torch.cat(ts, dim=0))
                global_factors.append((kind, *cat_tensors))
            full_updates.append(self._solve(leaf, global_factors, ctx))

        # Scatter solved directions back to holders via the shared Exchange machinery.
        exchange = Exchange(layouts, owner_list)
        locals_list = [local(leaf) for leaf in ordered_leaves]
        shards = exchange.scatter(full_updates, locals_list, update_dtypes)
        return {
            leaf: (
                DTensor.from_local(shard, leaf.device_mesh, leaf.placements, run_check=False)
                if isinstance(leaf, DTensor)
                else shard
            )
            for leaf, shard in zip(ordered_leaves, shards)
        }


class _Backward:
    """One backward pass's observations across every autograd task running it."""

    def __init__(self) -> None:
        self.records: dict[int, dict[nn.Parameter, list[Any]]] = {}
        self.live: set[int] = set()


class StatsHandle:
    """Removable handle returned by `attach(...)` / `observe(...)`."""

    def __init__(
        self,
        model: nn.Module,
        producers: Sequence[StatProducer],
        *,
        scaler: torch.amp.GradScaler | None = None,
        loss_reduction: LossReduction = "mean",
    ) -> None:
        if loss_reduction not in ("mean", "sum"):
            raise ValueError(f"invalid loss_reduction={loss_reduction!r}")
        if not producers:
            raise ValueError("attach requires at least one StatProducer")
        self.producers = tuple(producers)
        param_order = {p: i for i, (_, p) in enumerate(model.named_parameters())}
        self.ctx = CaptureContext(scaler=scaler, loss_reduction=loss_reduction, param_order=param_order)
        self.pending: WeakValueDictionary[int, _Backward] = WeakValueDictionary()
        self.handles: list[Any] = []
        for module in model.modules():
            matched = [prod for prod in self.producers if isinstance(module, prod.module_types)]
            if matched:
                self.handles.append(
                    module.register_forward_hook(self._forward(matched, dict(module.named_parameters(recurse=False))))
                )

    @property
    def solve_counts(self) -> dict[nn.Parameter, int]:
        return self.ctx.solve_counts

    def _forward(self, matched: Sequence[StatProducer], leaves: dict[str, nn.Parameter]) -> Any:
        def hook(module: nn.Module, args: tuple[Any, ...], output: Tensor) -> None:
            if not isinstance(output, Tensor) or not output.requires_grad:
                return
            saved = [prod.capture(module, args, output) for prod in matched]
            parent = torch._C._current_graph_task_id()
            if parent >= 0:
                self._capture(parent)
            output.register_hook(lambda d: self._backward(matched, module, leaves, saved, d, parent))

        return hook

    def _capture(self, task: int, parent: int = -1) -> _Backward:
        owner = task if parent < 0 else parent
        capture = self.pending.get(owner)
        if capture is None:
            capture = next((c for c in self.pending.values() if c.live), None)
        if capture is None:
            capture = _Backward()
        self.pending[owner] = capture
        if task not in capture.live:
            capture.live.add(task)
            self.pending[task] = capture
            torch.autograd.graph.queue_callback(lambda: self._ended(capture, task))
        return capture

    def _backward(
        self,
        matched: Sequence[StatProducer],
        module: nn.Module,
        leaves: Mapping[str, nn.Parameter],
        saved: Sequence[Any],
        grad_output: Tensor,
        parent: int,
    ) -> None:
        if not self.handles:
            return
        capture = self._capture(torch._C._current_graph_task_id(), parent)
        with torch.no_grad():
            for prod, item in zip(matched, saved):
                bucket = capture.records.setdefault(id(prod), {})
                for leaf, payload in prod.consume(module, leaves, item, grad_output, self.ctx):
                    bucket.setdefault(leaf, []).append(payload)

    def _ended(self, capture: _Backward, task: int) -> None:
        capture.live.discard(task)
        if not capture.live:
            # FSDP may queue its finalizer from a later hook on this same output.
            torch.autograd.graph.queue_callback(lambda: self._finish(capture))

    @torch.no_grad()
    def _finish(self, capture: _Backward) -> None:
        if not self.handles:
            return
        ready: list[tuple[nn.Parameter, str, Tensor]] = []
        for prod in self.producers:
            records = capture.records.get(id(prod))
            if not records:
                continue
            for leaf, value in prod.finalize(records, self.ctx).items():
                have = getattr(leaf, prod.key.name, None)
                ready.append((leaf, prod.key.name, value if have is None else have + value))
        # Publishing after all producers finish ensures a later failure never leaves partial stats.
        if self.handles:
            for leaf, name, value in ready:
                setattr(leaf, name, value)

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def __enter__(self) -> "StatsHandle":
        return self

    def __exit__(self, *args: Any) -> None:
        self.remove()


def attach(
    model: nn.Module,
    producers: Sequence[StatProducer],
    *,
    scaler: torch.amp.GradScaler | None = None,
    loss_reduction: LossReduction = "mean",
) -> StatsHandle:
    """Attach typed backward-observation producers to `model` and return a removable handle."""
    return StatsHandle(model, producers, scaler=scaler, loss_reduction=loss_reduction)


def observe(
    model: nn.Module,
    *,
    truegrad: bool = True,
    snat: float | None = None,
    granularity: Granularity = "example",
    distributed: SNATDistributed = "global",
    loss_reduction: LossReduction = "mean",
    max_samples: int | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> StatsHandle:
    """Convenience wrapper around `attach(...)` for `TrueGrad` and/or `SNAT`."""
    producers: list[StatProducer] = []
    if truegrad:
        producers.append(TrueGrad(granularity=granularity, distributed=distributed, loss_reduction=loss_reduction))
    if snat is not None:
        producers.append(
            SNAT(
                snat,
                granularity=granularity,
                max_samples=max_samples,
                distributed=distributed,
                loss_reduction=loss_reduction,
            )
        )
    if not producers:
        raise ValueError("observe requires at least one of truegrad=True or snat=damping")
    return attach(model, producers, scaler=scaler, loss_reduction=loss_reduction)
