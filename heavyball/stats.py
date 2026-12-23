"""Opinionated, factored, extensible backward-observation plugins (`TrueGrad`, `SNAT`, and custom
`StatProducer` implementations) attached with `attach(...)` or `observe(...)`.

For declared atomic sites `s = 1..S` with gradient contributions `a_s` summing to `g = sum_s a_s`:
- `TrueGrad` computes `sum_s a_s ** 2` directly via factored kernels (`D^2.T @ X^2`, cuDNN
  `conv{1,2,3}d_weight(x^2, d^2)`, `index_add_`, and elementwise norm squares).
- `SNAT` solves the damped sample-space Gram `(K + damping * tr(K) / S * I)^-1 1` (or the exact
  dual `(J^T J + damping * tr(J^T J) / S * I)^-1 (J^T 1)` when `N < S` or tied `N <= min(S, 256)`)
  directly from compact factors and factored cross-Grams, with zero `F.unfold` and zero
  parameter-space `while_loop`.

A backward pass keeps one capture across autograd tasks (including reentrant checkpointing).
Observations are skipped inside `pause_observation()` (e.g. SAM's perturbation pass). Failed
backwards never execute the completion callback, so nothing is published. Enabled `GradScaler`
scales are removed in wide compute dtype before squaring or Gram construction/damping."""

import itertools
import math
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol
from weakref import WeakValueDictionary

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.tensor import DTensor, Partial
from torch.nn import functional as F, grad as nn_grad

from .optimizer import (
    StatKey,
    compile_step,
    local,
    observation_paused,
    set_param_stat,
    wide,
)
from .sharding import Exchange, exchange_tensors, layout, owners, rank, world

TRUEGRAD = StatKey("sum_grad_squared", sharded=True)
SNAT_KEY = StatKey("snat", sharded=True)

_SOLVER_CACHE = 64
_EXCHANGE_CACHE = 64
LossReduction = Literal["mean", "sum"]
SNATDistributed = Literal["global", "local"]
ModuleHandler = Callable[
    [nn.Module, Mapping[str, nn.Parameter], Any, Tensor, torch.amp.GradScaler | None], Iterable[Any]
]


@dataclass(slots=True)
class CaptureContext:
    """Per-attachment state shared across producer calls during backward capture and finalization."""

    scaler: torch.amp.GradScaler | None
    loss_reduction: LossReduction
    param_order: dict[nn.Parameter, int]
    solvers: OrderedDict[Any, Any] = field(default_factory=OrderedDict)
    exchanges: OrderedDict[Any, tuple[list[Any], Exchange]] = field(default_factory=OrderedDict)
    solve_counts: dict[nn.Parameter, int] = field(default_factory=dict)


class StatProducer(Protocol):
    """Protocol for backward-scoped parameter statistics consumed via `@transform(..., reads=(key,))`."""

    key: StatKey

    @property
    def module_types(self) -> tuple[type[nn.Module], ...]: ...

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


def _lookup_handler(handlers: Mapping[type[nn.Module], ModuleHandler], module: nn.Module) -> ModuleHandler | None:
    fn = handlers.get(type(module))
    if fn is not None:
        return fn
    for cls in reversed(tuple(handlers)):
        if isinstance(module, cls):
            return handlers[cls]
    return None


def _gather_counts_batch(local_counts: Sequence[int], device: torch.device) -> list[list[int]]:
    if not dist.is_initialized() or world() == 1:
        return [list(local_counts)]
    tensor = torch.tensor(local_counts, dtype=torch.int64, device=device)
    gathered = [torch.empty_like(tensor) for _ in range(world())]
    dist.all_gather(gathered, tensor)
    return [g.tolist() for g in gathered]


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


def _conv_spec(module: nn.Conv1d | nn.Conv2d | nn.Conv3d) -> tuple[Any, ...]:
    dim = len(module.kernel_size)
    kernel_size = tuple(int(k) for k in module.kernel_size)
    stride = tuple(int(s) for s in module.stride)
    dilation = tuple(int(d) for d in module.dilation)
    groups = int(module.groups)
    padding_mode = str(module.padding_mode)
    if isinstance(module.padding, str):
        if module.padding == "valid":
            padding: tuple[int, ...] = (0,) * dim
            asym_pad: tuple[int, ...] = ()
        elif module.padding == "same":
            if any(s != 1 for s in stride):
                raise ValueError("padding='same' is only supported with stride=1")
            pairs: list[int] = []
            for k, d in zip(kernel_size, dilation):
                total = max(d * (k - 1), 0)
                left = total // 2
                pairs.extend((left, total - left))
            # F.pad expects spatial dims in reverse order: (W_l, W_r, H_l, H_r, ...).
            rev: list[int] = []
            for i in range(dim - 1, -1, -1):
                rev.extend((pairs[2 * i], pairs[2 * i + 1]))
            padding = (0,) * dim
            asym_pad = tuple(rev)
        else:
            raise ValueError(f"unsupported conv padding={module.padding!r}")
    else:
        pad_t = tuple(int(p) for p in module.padding)
        if padding_mode != "zeros":
            rev = []
            for i in range(dim - 1, -1, -1):
                rev.extend((pad_t[i], pad_t[i]))
            padding = (0,) * dim
            asym_pad = tuple(rev)
        else:
            padding = pad_t
            asym_pad = ()
    return (dim, kernel_size, stride, padding, dilation, groups, padding_mode, asym_pad)


def _pad_conv_input(x: Tensor, spec: tuple[Any, ...]) -> tuple[Tensor, tuple[int, ...]]:
    dim, _, _, padding, _, _, padding_mode, asym_pad = spec
    if asym_pad:
        mode = "constant" if padding_mode == "zeros" else padding_mode
        return F.pad(x, asym_pad, mode=mode), (0,) * dim
    return x, padding


def _pad_conv_full(x: Tensor, spec: tuple[Any, ...]) -> Tensor:
    dim, _, _, padding, _, _, padding_mode, asym_pad = spec
    if asym_pad:
        mode = "constant" if padding_mode == "zeros" else padding_mode
        return F.pad(x, asym_pad, mode=mode)
    if any(p > 0 for p in padding):
        rev: list[int] = []
        for i in range(dim - 1, -1, -1):
            rev.extend((padding[i], padding[i]))
        return F.pad(x, tuple(rev), mode="constant")
    return x


def _conv_weight_grad(x: Tensor, weight_shape: tuple[int, ...], d: Tensor, spec: tuple[Any, ...]) -> Tensor:
    dim, _, stride, _, dilation, groups, _, _ = spec
    x_pad, pad = _pad_conv_input(x, spec)
    fn = (nn_grad.conv1d_weight, nn_grad.conv2d_weight, nn_grad.conv3d_weight)[dim - 1]
    return fn(x_pad, weight_shape, d, stride=stride, padding=pad, dilation=dilation, groups=groups)


def _batchnorm_normed(
    module: nn.BatchNorm1d | nn.BatchNorm2d | nn.BatchNorm3d, x: Tensor, dtype: torch.dtype
) -> Tensor:
    xw = x.to(dtype)
    use_batch = module.training or not module.track_running_stats
    rm = None if (use_batch or module.running_mean is None) else module.running_mean.to(dtype)
    rv = None if (use_batch or module.running_var is None) else module.running_var.to(dtype)
    return F.batch_norm(xw, rm, rv, None, None, training=use_batch, momentum=0.0, eps=module.eps)


# ---- Built-in fast TrueGrad handlers: exact s = sum_s a_s ** 2 with zero loops or unfold


def _tg_linear(module, leaves, x, d, scaler):
    weight, bias = leaves["weight"], leaves.get("bias")
    dtype = wide(weight.dtype)
    X = x.reshape(-1, weight.shape[1]).to(dtype)
    D = _unscale(d.reshape(-1, weight.shape[0]), dtype, scaler)
    n = int(D.shape[0])
    d_sq = D.square()
    yield weight, (d_sq.T @ X.square(), n)
    if bias is not None:
        yield bias, (d_sq.sum(0), n)


def _tg_conv(module, leaves, x, d, scaler):
    weight, bias = leaves["weight"], leaves.get("bias")
    dtype = wide(weight.dtype)
    spec = _conv_spec(module)
    xw = x.to(dtype)
    dw = _unscale(d, dtype, scaler)
    d_sq = dw.square()
    n = int(dw.shape[0] * math.prod(dw.shape[2:]))
    yield weight, (_conv_weight_grad(xw.square(), tuple(weight.shape), d_sq, spec), n)
    if bias is not None:
        yield bias, (d_sq.sum(dim=(0, *range(2, d_sq.ndim))), n)


def _tg_embedding(module, leaves, x, d, scaler):
    weight = leaves["weight"]
    dtype = wide(weight.dtype)
    idx = x.reshape(-1)
    D = _unscale(d.reshape(-1, weight.shape[1]), dtype, scaler)
    out = torch.zeros(weight.shape, dtype=dtype, device=D.device).index_add_(0, idx, D.square())
    if module.padding_idx is not None:
        out[module.padding_idx].zero_()
    yield weight, (out, int(D.shape[0]))


def _tg_norm(module, leaves, x, d, scaler):
    weight, bias = leaves.get("weight"), leaves.get("bias")
    if weight is None and bias is None:
        return
    ref = weight if weight is not None else bias
    dtype = wide(ref.dtype)
    xw = x.to(dtype)
    normed = (
        F.layer_norm(xw, module.normalized_shape, eps=module.eps)
        if isinstance(module, nn.LayerNorm)
        else F.rms_norm(xw, module.normalized_shape, eps=module.eps)
    )
    dw = _unscale(d, dtype, scaler)
    lead_dims = tuple(range(dw.ndim - len(module.normalized_shape)))
    n = int(math.prod(dw.shape[: len(lead_dims)]))
    if weight is not None:
        yield weight, ((dw * normed).square().sum(dim=lead_dims), n)
    if bias is not None:
        yield bias, (dw.square().sum(dim=lead_dims), n)


def _tg_groupnorm(module, leaves, x, d, scaler):
    weight, bias = leaves.get("weight"), leaves.get("bias")
    if weight is None and bias is None:
        return
    ref = weight if weight is not None else bias
    dtype = wide(ref.dtype)
    normed = F.group_norm(x.to(dtype), module.num_groups, None, None, eps=module.eps)
    dw = _unscale(d, dtype, scaler)
    reduce_dims = (0, *range(2, dw.ndim))
    n = int(dw.shape[0] * math.prod(dw.shape[2:]))
    if weight is not None:
        yield weight, ((dw * normed).square().sum(dim=reduce_dims), n)
    if bias is not None:
        yield bias, (dw.square().sum(dim=reduce_dims), n)


def _tg_batchnorm(module, leaves, x, d, scaler):
    weight, bias = leaves.get("weight"), leaves.get("bias")
    if weight is None and bias is None:
        return
    ref = weight if weight is not None else bias
    dtype = wide(ref.dtype)
    normed = _batchnorm_normed(module, x, dtype)
    dw = _unscale(d, dtype, scaler)
    reduce_dims = (0, *range(2, dw.ndim))
    n = int(dw.shape[0] * math.prod(dw.shape[2:]))
    if weight is not None:
        yield weight, ((dw * normed).square().sum(dim=reduce_dims), n)
    if bias is not None:
        yield bias, (dw.square().sum(dim=reduce_dims), n)


class TrueGrad:
    """Fast factored per-site sum of squared gradients (`param.sum_grad_squared`).

    Extensible via `TrueGrad.register(module_cls, handler)` or per-instance `handlers=` / `.register()`.
    Each handler has signature `(module, leaves, saved, grad_output, scaler) -> Iterable[(param, (stat, count))]`."""

    key: StatKey = TRUEGRAD
    _DEFAULT_HANDLERS: dict[type[nn.Module], ModuleHandler] = {
        nn.Linear: _tg_linear,
        nn.Conv1d: _tg_conv,
        nn.Conv2d: _tg_conv,
        nn.Conv3d: _tg_conv,
        nn.Embedding: _tg_embedding,
        nn.LayerNorm: _tg_norm,
        nn.RMSNorm: _tg_norm,
        nn.GroupNorm: _tg_groupnorm,
        nn.BatchNorm1d: _tg_batchnorm,
        nn.BatchNorm2d: _tg_batchnorm,
        nn.BatchNorm3d: _tg_batchnorm,
    }

    def __init__(
        self,
        *,
        distributed: SNATDistributed = "global",
        loss_reduction: LossReduction | None = None,
        handlers: Mapping[type[nn.Module], ModuleHandler] | None = None,
    ) -> None:
        if distributed not in ("global", "local"):
            raise ValueError(f"invalid distributed={distributed!r}")
        if loss_reduction is not None and loss_reduction not in ("mean", "sum"):
            raise ValueError(f"invalid loss_reduction={loss_reduction!r}")
        self.distributed = distributed
        self.loss_reduction = loss_reduction
        self._handlers: dict[type[nn.Module], ModuleHandler] = dict(self._DEFAULT_HANDLERS)
        if handlers:
            self._handlers.update(handlers)

    @classmethod
    def register_default(cls, module_type: type[nn.Module], handler: ModuleHandler) -> None:
        cls._DEFAULT_HANDLERS[module_type] = handler

    def register(self, module_type: type[nn.Module], handler: ModuleHandler) -> None:
        self._handlers[module_type] = handler

    @property
    def module_types(self) -> tuple[type[nn.Module], ...]:
        return tuple(self._handlers)

    def capture(self, module: nn.Module, args: tuple[Any, ...], output: Tensor) -> Tensor:
        return args[0].detach()

    def consume(
        self,
        module: nn.Module,
        leaves: Mapping[str, nn.Parameter],
        saved: Tensor,
        grad_output: Tensor,
        ctx: CaptureContext,
    ) -> Iterable[tuple[nn.Parameter, tuple[Tensor, int]]]:
        handler = _lookup_handler(self._handlers, module)
        if handler is None:
            return ()
        return handler(module, leaves, saved, grad_output, ctx.scaler)

    def finalize(
        self, leaf_records: Mapping[nn.Parameter, list[tuple[Tensor, int]]], ctx: CaptureContext
    ) -> dict[nn.Parameter, Tensor]:
        reduction = self.loss_reduction or ctx.loss_reduction
        ordered = sorted(leaf_records, key=lambda p: ctx.param_order[p])
        if not ordered:
            return {}
        out: dict[nn.Parameter, Tensor] = {}
        need_counts = self.distributed == "global" and reduction == "mean" and dist.is_initialized() and world() > 1
        all_counts: list[list[int]] | None = None
        if need_counts:
            local_counts = [leaf_records[leaf][0][1] for leaf in ordered]
            device = leaf_records[ordered[0]][0][0].device
            all_counts = _gather_counts_batch(local_counts, device)
            my_r = rank()
        for idx, leaf in enumerate(ordered):
            recs = leaf_records[leaf]
            total = recs[0][0] if len(recs) == 1 else sum((r[0] for r in recs[1:]), recs[0][0])
            if self.distributed == "local":
                out[leaf] = _reduce_avg(leaf, total)
                continue
            if all_counts is not None:
                total_n = sum(rc[idx] for rc in all_counts)
                scale = (all_counts[my_r][idx] / total_n) ** 2 if total_n > 0 else 0.0
                total = total * scale
            out[leaf] = _reduce_sum(leaf, total)
        return out


# ---- Fast factored / dual / cross-Gram SNAT solver (zero F.unfold, zero while_loop)


def _factor_split(factor: tuple[Any, ...]) -> tuple[str, tuple[Tensor, ...], Any]:
    kind = factor[0]
    if kind == "conv":
        return kind, (factor[1], factor[2]), factor[3]
    return kind, factor[1:], None


def _factor_join(kind: str, tensors: Sequence[Tensor], meta: Any) -> tuple[Any, ...]:
    if kind == "conv":
        return (kind, tensors[0], tensors[1], meta)
    return (kind, *tensors)


def _factor_sample_count(factor: tuple[Any, ...]) -> int:
    kind = factor[0]
    if kind == "conv":
        d = factor[2]
        return int(d.shape[0] * math.prod(d.shape[2:]))
    return int(factor[-1].shape[0])


def _factor_scale(factor: tuple[Any, ...]) -> Tensor:
    kind = factor[0]
    if kind == "outer":
        X, D = factor[1], factor[2]
        return (X.abs().amax(1) * D.abs().amax(1)).amax()
    if kind == "conv":
        X, D = factor[1], factor[2]
        xs = X.abs().amax(dim=tuple(range(1, X.ndim)))
        ds = D.abs().amax(dim=1)
        return (xs.view((xs.shape[0],) + (1,) * (ds.ndim - 1)) * ds).amax()
    return factor[-1].abs().amax()


def _balance_factor(factor: tuple[Any, ...], shared_scale: Tensor | None = None) -> tuple[tuple[Any, ...], Tensor]:
    kind = factor[0]
    if kind == "outer":
        X, D = factor[1], factor[2]
        xs = X.abs().amax(1, keepdim=True)
        ds = D.abs().amax(1, keepdim=True)
        # Only maxima from the same sample bound an actual outer-product coordinate.
        products = xs * ds
        scale = products.amax() if shared_scale is None else shared_scale
        return (kind, X / _nonzero(xs), (D / _nonzero(ds)) * (products / _nonzero(scale))), scale
    if kind == "conv":
        X, D, spec = factor[1], factor[2], factor[3]
        xs = X.abs().amax(dim=tuple(range(1, X.ndim)), keepdim=True)
        ds = D.abs().amax(dim=1, keepdim=True)
        products = xs * ds
        scale = products.amax() if shared_scale is None else shared_scale
        return (kind, X / _nonzero(xs), (D / _nonzero(ds)) * (products / _nonzero(scale)), spec), scale
    scale = factor[-1].abs().amax() if shared_scale is None else shared_scale
    return (*factor[:-1], factor[-1] / _nonzero(scale)), scale


def _conv_kernel_gram(x1: Tensor, d1: Tensor, x2: Tensor, d2: Tensor, spec: tuple[Any, ...]) -> Tensor:
    """Exact conv Gram `K_{s1, s2}` without materializing `F.unfold` patches."""
    dim, kernel_size, stride, _, dilation, groups, _, _ = spec
    x1_pad = _pad_conv_full(x1, spec)
    x2_pad = x1_pad if x2 is x1 else _pad_conv_full(x2, spec)
    out1 = d1.shape[2:]
    out2 = d2.shape[2:]
    b1, c_out = d1.shape[0], d1.shape[1]
    b2 = d2.shape[0]
    c_in = x1.shape[1]
    s1 = b1 * math.prod(out1)
    s2 = b2 * math.prod(out2)
    perm_d = (0, *range(2, 2 + dim), 1)
    if groups == 1:
        D1 = d1.permute(perm_d).reshape(s1, c_out)
        D2 = D1 if d2 is d1 else d2.permute(perm_d).reshape(s2, c_out)
        K_x = x1.new_zeros((s1, s2))
        for offsets in itertools.product(*(range(k) for k in kernel_size)):
            sl1 = tuple(
                slice(o * dil, o * dil + sz * st, st) for o, sz, st, dil in zip(offsets, out1, stride, dilation)
            )
            sl2 = tuple(
                slice(o * dil, o * dil + sz * st, st) for o, sz, st, dil in zip(offsets, out2, stride, dilation)
            )
            p1 = x1_pad[(slice(None), slice(None), *sl1)].permute(perm_d).reshape(s1, c_in)
            p2 = (
                p1
                if (x2 is x1 and out2 == out1)
                else x2_pad[(slice(None), slice(None), *sl2)].permute(perm_d).reshape(s2, c_in)
            )
            K_x = K_x + (p1 @ p2.mT)
        return (D1 @ D2.mT) * K_x
    c_out_g = c_out // groups
    c_in_g = c_in // groups
    perm_g = (1, 0, *range(3, 3 + dim), 2)
    D1 = d1.view(b1, groups, c_out_g, *out1).permute(perm_g).reshape(groups, s1, c_out_g)
    D2 = D1 if d2 is d1 else d2.view(b2, groups, c_out_g, *out2).permute(perm_g).reshape(groups, s2, c_out_g)
    K_x = x1.new_zeros((groups, s1, s2))
    for offsets in itertools.product(*(range(k) for k in kernel_size)):
        sl1 = tuple(slice(o * dil, o * dil + sz * st, st) for o, sz, st, dil in zip(offsets, out1, stride, dilation))
        sl2 = tuple(slice(o * dil, o * dil + sz * st, st) for o, sz, st, dil in zip(offsets, out2, stride, dilation))
        p1 = (
            x1_pad[(slice(None), slice(None), *sl1)]
            .view(b1, groups, c_in_g, *out1)
            .permute(perm_g)
            .reshape(groups, s1, c_in_g)
        )
        p2 = (
            p1
            if (x2 is x1 and out2 == out1)
            else x2_pad[(slice(None), slice(None), *sl2)]
            .view(b2, groups, c_in_g, *out2)
            .permute(perm_g)
            .reshape(groups, s2, c_in_g)
        )
        K_x = K_x + torch.bmm(p1, p2.mT)
    return (torch.bmm(D1, D2.mT) * K_x).sum(0)


def _gram_pair(f1: tuple[Any, ...], f2: tuple[Any, ...]) -> Tensor:
    k1, k2 = f1[0], f2[0]
    if k1 == "outer" and k2 == "outer":
        return (f1[1] @ f2[1].mT) * (f1[2] @ f2[2].mT)
    if k1 == "single" and k2 == "single":
        return f1[1] @ f2[1].mT
    if k1 == "gather" and k2 == "gather":
        return (f1[1][:, None] == f2[1][None, :]).to(f1[2].dtype) * (f1[2] @ f2[2].mT)
    if k1 == "gather" and k2 == "outer":
        # J1[s, r, c] = 1_{r == I1[s]} D1[s, c]; J2[t, r, c] = D2[t, r] X2[t, c].
        return f2[2].T[f1[1]] * (f1[2] @ f2[1].mT)
    if k1 == "outer" and k2 == "gather":
        return _gram_pair(f2, f1).mT
    if k1 == "conv" and k2 == "conv":
        if f1[3] != f2[3]:
            raise ValueError("cannot form SNAT cross-Gram between conv uses with different geometry")
        return _conv_kernel_gram(f1[1], f1[2], f2[1], f2[2], f1[3])
    raise ValueError(f"unsupported SNAT cross-Gram factor pair ({k1!r}, {k2!r})")


def _lift_factor(factor: tuple[Any, ...], alpha: Tensor, shape: tuple[int, ...]) -> Tensor:
    kind = factor[0]
    if kind == "outer":
        X, D = factor[1], factor[2]
        return ((D * alpha[:, None]).T @ X).view(shape)
    if kind == "single":
        return (alpha @ factor[1]).view(shape)
    if kind == "gather":
        I, D = factor[1], factor[2]
        return torch.zeros(shape, dtype=D.dtype, device=D.device).index_add_(0, I, D * alpha[:, None])
    if kind == "conv":
        X, D, spec = factor[1], factor[2], factor[3]
        d_weighted = D * alpha.view(D.shape[0], 1, *D.shape[2:])
        return _conv_weight_grad(X, shape, d_weighted, spec)
    raise ValueError(f"unknown SNAT factor kind {kind!r}")


def _materialize_factor(factor: tuple[Any, ...], shape: tuple[int, ...]) -> Tensor:
    kind = factor[0]
    if kind == "single":
        return factor[1]
    if kind == "outer":
        X, D = factor[1], factor[2]
        return (D[:, :, None] * X[:, None, :]).reshape(X.shape[0], -1)
    if kind == "gather":
        I, D = factor[1], factor[2]
        S = I.shape[0]
        rows = torch.zeros((S, *shape), dtype=D.dtype, device=D.device)
        batch_idx = torch.arange(S, device=D.device)
        rows[batch_idx, I] = D
        return rows.reshape(S, -1)
    if kind == "conv":
        X, D, spec = factor[1], factor[2], factor[3]
        dim, kernel_size, stride, _, dilation, groups, _, _ = spec
        x_pad = _pad_conv_full(X, spec)
        out_sp = D.shape[2:]
        B, c_out = D.shape[0], D.shape[1]
        c_in = X.shape[1]
        c_out_g = c_out // groups
        c_in_g = c_in // groups
        S = B * math.prod(out_sp)
        perm_d = (0, *range(2, 2 + dim), 1)
        D_flat = D.permute(perm_d).reshape(S, groups, c_out_g)
        patches = []
        for offsets in itertools.product(*(range(k) for k in kernel_size)):
            sl = tuple(
                slice(o * dil, o * dil + sz * st, st) for o, sz, st, dil in zip(offsets, out_sp, stride, dilation)
            )
            patches.append(x_pad[(slice(None), slice(None), *sl)].permute(perm_d).reshape(S, groups, c_in_g))
        # (S, groups, c_in_g, k_vol)
        X_patch = torch.stack(patches, dim=-1)
        return (D_flat[:, :, :, None, None] * X_patch[:, :, None, :, :]).reshape(S, -1)
    raise ValueError(f"unknown SNAT factor kind {kind!r}")


def _dual_solve(J: Tensor, shape: tuple[int, ...], damping: float) -> Tensor:
    S, N = J.shape
    scale = J.abs().amax()
    Js = J / _nonzero(scale)
    M = Js.mT @ Js
    finite = torch.isfinite(M).all() & torch.isfinite(scale)
    safe_M = torch.where(finite, M, torch.zeros_like(M))
    safe_scale = torch.where(finite, scale, torch.ones_like(scale))
    rhs = torch.where(finite, Js.sum(0), torch.zeros((N,), dtype=M.dtype, device=M.device))
    # Divide trace(M) by S (not N) since tr(J^T J) == tr(J J^T) in the primal damping formula.
    ridge = torch.where((safe_scale == 0) | (~finite), torch.ones_like(safe_scale), damping * safe_M.trace() / S)
    eye = torch.eye(N, dtype=M.dtype, device=M.device)
    out = torch.linalg.solve(safe_M + ridge * eye, rhs) / _nonzero(safe_scale)
    return torch.where(finite, out.view(shape), torch.full(shape, float("nan"), dtype=M.dtype, device=M.device))


def snat_direction(factors: Sequence[tuple[Any, ...]], shape: tuple[int, ...], damping: float) -> Tensor:
    S = _factor_sample_count(factors[0])
    N = math.prod(shape)
    if len(factors) == 1:
        f0 = factors[0]
        if f0[0] == "single" and N < S:
            return _dual_solve(f0[1], shape, damping)
        balanced, scale = _balance_factor(f0)
        K = _gram_pair(balanced, balanced)
        scaled_factors = [balanced]
    elif N <= 256 and N <= S:
        # Small tied parameters: sum J across uses before squaring so near-cancellation stays exact.
        J = _materialize_factor(factors[0], shape)
        for f in factors[1:]:
            J = J + _materialize_factor(f, shape)
        return _dual_solve(J, shape, damping)
    else:
        scale = _factor_scale(factors[0])
        for f in factors[1:]:
            scale = torch.maximum(scale, _factor_scale(f))
        scaled_factors = [_balance_factor(f, scale)[0] for f in factors]
        K = _gram_pair(scaled_factors[0], scaled_factors[0])
        for u in range(1, len(scaled_factors)):
            K = K + _gram_pair(scaled_factors[u], scaled_factors[u])
        for u in range(len(scaled_factors)):
            for v in range(u + 1, len(scaled_factors)):
                cross = _gram_pair(scaled_factors[u], scaled_factors[v])
                K = K + cross + cross.mT
    # Guard non-finite Grams (e.g. AMP fp16 overflow) so `linalg.solve` never aborts backward.
    finite = torch.isfinite(K).all() & torch.isfinite(scale)
    safe_K = torch.where(finite, K, torch.zeros_like(K))
    safe_scale = torch.where(finite, scale, torch.ones_like(scale))
    # The zero direction is an explicit extension: relative damping vanishes at an all-zero G.
    ridge = torch.where((safe_scale == 0) | (~finite), torch.ones_like(safe_scale), damping * safe_K.trace() / S)
    alpha = torch.linalg.solve(safe_K + ridge * torch.eye(S, dtype=K.dtype, device=K.device), K.new_ones(S))
    out = _lift_factor(scaled_factors[0], alpha, shape)
    for f in scaled_factors[1:]:
        out = out + _lift_factor(f, alpha, shape)
    out = out / _nonzero(safe_scale)
    return torch.where(finite, out, torch.full_like(out, float("nan")))


# ---- Built-in fast SNAT factor handlers


def _snat_linear(module, leaves, x, d, scaler):
    weight, bias = leaves["weight"], leaves.get("bias")
    dtype = wide(weight.dtype)
    X = x.reshape(-1, weight.shape[1]).to(dtype)
    D = _unscale(d.reshape(-1, weight.shape[0]), dtype, scaler)
    yield weight, ("outer", X, D)
    if bias is not None:
        yield bias, ("single", D)


def _snat_conv(module, leaves, x, d, scaler):
    weight, bias = leaves["weight"], leaves.get("bias")
    dtype = wide(weight.dtype)
    spec = _conv_spec(module)
    xw = x.to(dtype)
    dw = _unscale(d, dtype, scaler)
    yield weight, ("conv", xw, dw, spec)
    if bias is not None:
        dim = spec[0]
        d_flat = dw.permute(0, *range(2, 2 + dim), 1).reshape(-1, weight.shape[0])
        yield bias, ("single", d_flat)


def _snat_embedding(module, leaves, x, d, scaler):
    weight = leaves["weight"]
    dtype = wide(weight.dtype)
    idx = x.reshape(-1)
    D = _unscale(d.reshape(-1, weight.shape[1]), dtype, scaler)
    if module.padding_idx is not None:
        D = torch.where((idx == module.padding_idx)[:, None], torch.zeros_like(D), D)
    yield weight, ("gather", idx, D)


def _snat_norm(module, leaves, x, d, scaler):
    weight, bias = leaves.get("weight"), leaves.get("bias")
    if weight is None and bias is None:
        return
    ref = weight if weight is not None else bias
    dtype, width = wide(ref.dtype), ref.numel()
    xw = x.to(dtype)
    normed = (
        F.layer_norm(xw, module.normalized_shape, eps=module.eps)
        if isinstance(module, nn.LayerNorm)
        else F.rms_norm(xw, module.normalized_shape, eps=module.eps)
    )
    N = normed.reshape(-1, width)
    D = _unscale(d.reshape(-1, width), dtype, scaler)
    if weight is not None:
        yield weight, ("single", D * N)
    if bias is not None:
        yield bias, ("single", D)


def _snat_groupnorm(module, leaves, x, d, scaler):
    weight, bias = leaves.get("weight"), leaves.get("bias")
    if weight is None and bias is None:
        return
    ref = weight if weight is not None else bias
    dtype = wide(ref.dtype)
    normed = F.group_norm(x.to(dtype), module.num_groups, None, None, eps=module.eps)
    dw = _unscale(d, dtype, scaler)
    perm = (0, *range(2, dw.ndim), 1)
    channels = ref.numel()
    N = normed.permute(perm).reshape(-1, channels)
    D = dw.permute(perm).reshape(-1, channels)
    if weight is not None:
        yield weight, ("single", D * N)
    if bias is not None:
        yield bias, ("single", D)


def _snat_batchnorm(module, leaves, x, d, scaler):
    weight, bias = leaves.get("weight"), leaves.get("bias")
    if weight is None and bias is None:
        return
    ref = weight if weight is not None else bias
    dtype = wide(ref.dtype)
    normed = _batchnorm_normed(module, x, dtype)
    dw = _unscale(d, dtype, scaler)
    perm = (0, *range(2, dw.ndim), 1)
    channels = ref.numel()
    N = normed.permute(perm).reshape(-1, channels)
    D = dw.permute(perm).reshape(-1, channels)
    if weight is not None:
        yield weight, ("single", D * N)
    if bias is not None:
        yield bias, ("single", D)


class SNAT:
    """Fast factored sample-space damped natural-gradient direction (`param.snat`).

    Uses primal factored Grams, exact dual solves when `N < S` (or tied `N <= min(S, 256)`), and
    owner-sharded single-solve cross-rank exchange via `sharding.exchange_tensors` / `Exchange`.
    Extensible via `SNAT.register_default(module_cls, handler)` or per-instance `handlers=` / `.register()`."""

    key: StatKey = SNAT_KEY
    _DEFAULT_HANDLERS: dict[type[nn.Module], ModuleHandler] = {
        nn.Linear: _snat_linear,
        nn.Conv1d: _snat_conv,
        nn.Conv2d: _snat_conv,
        nn.Conv3d: _snat_conv,
        nn.Embedding: _snat_embedding,
        nn.LayerNorm: _snat_norm,
        nn.RMSNorm: _snat_norm,
        nn.GroupNorm: _snat_groupnorm,
        nn.BatchNorm1d: _snat_batchnorm,
        nn.BatchNorm2d: _snat_batchnorm,
        nn.BatchNorm3d: _snat_batchnorm,
    }

    def __init__(
        self,
        damping: float,
        *,
        max_samples: int | None = None,
        distributed: SNATDistributed = "global",
        loss_reduction: LossReduction | None = None,
        handlers: Mapping[type[nn.Module], ModuleHandler] | None = None,
    ) -> None:
        if damping <= 0:
            raise ValueError(f"invalid damping={damping!r}: must be positive")
        if distributed not in ("global", "local"):
            raise ValueError(f"invalid distributed={distributed!r}")
        if max_samples is not None and max_samples < 1:
            raise ValueError(f"invalid max_samples={max_samples!r}: must be >= 1")
        if loss_reduction is not None and loss_reduction not in ("mean", "sum"):
            raise ValueError(f"invalid loss_reduction={loss_reduction!r}")
        self.damping = float(damping)
        self.max_samples = None if max_samples is None else int(max_samples)
        self.distributed = distributed
        self.loss_reduction = loss_reduction
        self._handlers: dict[type[nn.Module], ModuleHandler] = dict(self._DEFAULT_HANDLERS)
        if handlers:
            self._handlers.update(handlers)

    @classmethod
    def register_default(cls, module_type: type[nn.Module], handler: ModuleHandler) -> None:
        cls._DEFAULT_HANDLERS[module_type] = handler

    def register(self, module_type: type[nn.Module], handler: ModuleHandler) -> None:
        self._handlers[module_type] = handler

    @property
    def module_types(self) -> tuple[type[nn.Module], ...]:
        return tuple(self._handlers)

    def capture(self, module: nn.Module, args: tuple[Any, ...], output: Tensor) -> Tensor:
        return args[0].detach()

    def consume(
        self,
        module: nn.Module,
        leaves: Mapping[str, nn.Parameter],
        saved: Tensor,
        grad_output: Tensor,
        ctx: CaptureContext,
    ) -> Iterable[tuple[nn.Parameter, tuple[Any, ...]]]:
        handler = _lookup_handler(self._handlers, module)
        if handler is None:
            return ()
        return handler(module, leaves, saved, grad_output, ctx.scaler)

    def _solve(self, leaf: nn.Parameter, factors: Sequence[tuple[Any, ...]], ctx: CaptureContext) -> Tensor:
        counts = {_factor_sample_count(f) for f in factors}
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
        spec_key = []
        for f in factors:
            kind, tensors, meta = _factor_split(f)
            spec_key.append(
                (kind, meta, tuple((t.shape, t.dtype, t.device, t.stride(), t.requires_grad) for t in tensors))
            )
        key = (shape, self.damping, tuple(spec_key))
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
        local_meta = []
        for leaf in sorted(leaf_records, key=lambda p: ctx.param_order[p]):
            entries = []
            for f in leaf_records[leaf]:
                kind, tensors, meta = _factor_split(f)
                entries.append((kind, meta, tuple((tuple(t.shape), t.dtype) for t in tensors)))
            local_meta.append((ctx.param_order[leaf], tuple(entries)))
        all_meta: list[list[tuple[int, Any]]] = [None] * w  # type: ignore[list-item]
        dist.all_gather_object(all_meta, local_meta)
        by_order = {ctx.param_order[p]: p for p in leaf_records}
        meta_by_rank = [dict(entries) for entries in all_meta]
        id_sets = [set(m) for m in meta_by_rank]
        union_ids = set().union(*id_sets)
        if not union_ids:
            return {}
        if any(s != union_ids for s in id_sets):
            missing = sorted(union_ids - set().intersection(*id_sets))
            raise ValueError(f"global SNAT observed mismatched parameter sets across ranks (missing ids: {missing})")
        shared_ids = sorted(union_ids)
        costs = []
        global_counts: dict[int, list[int]] = {}
        for pid in shared_ids:
            leaf = by_order[pid]
            counts = []
            for r in range(w):
                use_counts = set()
                for kind, _meta, specs in meta_by_rank[r][pid]:
                    if kind == "conv":
                        d_shape = specs[1][0]
                        use_counts.add(int(d_shape[0] * math.prod(d_shape[2:])))
                    else:
                        use_counts.add(int(specs[-1][0][0]))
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

        # Validate matching conv spatial shapes across ranks before exchanging payloads.
        for pid in shared_ids:
            leaf = by_order[pid]
            n_uses = len(meta_by_rank[my_rank][pid])
            for u_idx in range(n_uses):
                kind0, meta0, specs0 = meta_by_rank[0][pid][u_idx]
                for r in range(1, w):
                    kindr, metar, specsr = meta_by_rank[r][pid][u_idx]
                    if kindr != kind0 or metar != meta0:
                        raise ValueError(
                            f"global SNAT rank {r} factor mismatch for shape {tuple(leaf.shape)} use {u_idx}"
                        )
                    if kind0 == "conv" and (
                        specs0[0][0][1:] != specsr[0][0][1:] or specs0[1][0][1:] != specsr[1][0][1:]
                    ):
                        raise ValueError(
                            f"global SNAT conv spatial shapes must match across ranks for shape {tuple(leaf.shape)}"
                        )

        all_dtypes = sorted(
            {dt for r in range(w) for pid in shared_ids for _, _, specs in meta_by_rank[r][pid] for _, dt in specs},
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
                        _, tensors, _ = _factor_split(factor)
                        for t_idx, tensor in enumerate(tensors):
                            if tensor.dtype == dt:
                                send_t = tensor * scale if (t_idx == len(tensors) - 1 and scale != 1.0) else tensor
                                send_b[dst].append(((pid, u_idx, t_idx), send_t))
                else:
                    for src in range(w):
                        if src == my_rank:
                            continue
                        for u_idx, (_, _, specs) in enumerate(meta_by_rank[src][pid]):
                            for t_idx, (shp, t_dt) in enumerate(specs):
                                if t_dt == dt:
                                    recv_b[src].append(((src, pid, u_idx, t_idx), shp))
            received.update(exchange_tensors(send_b, recv_b, dt, group, device))

        ordered_leaves = [by_order[pid] for pid in shared_ids]
        ex_key = (tuple(shared_ids), tuple(owner_list))
        cached_ex = ctx.exchanges.get(ex_key)
        if cached_ex is not None:
            ctx.exchanges.move_to_end(ex_key)
            layouts, exchange = cached_ex
        else:
            layouts = [layout(leaf) for leaf in ordered_leaves]
            exchange = Exchange(layouts, owner_list)
            ctx.exchanges[ex_key] = (layouts, exchange)
            if len(ctx.exchanges) > _EXCHANGE_CACHE:
                ctx.exchanges.popitem(last=False)

        full_updates: list[Tensor | None] = []
        update_dtypes: list[torch.dtype] = []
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
                kind, meta, specs0 = meta_by_rank[my_rank][pid][u_idx]
                n_tensors = len(specs0)
                pieces_per_t: list[list[Tensor]] = [[] for _ in range(n_tensors)]
                my_tensors = _factor_split(leaf_records[leaf][u_idx])[1]
                for r in range(w):
                    for t_idx in range(n_tensors):
                        if r == my_rank:
                            t = my_tensors[t_idx]
                            if t_idx == n_tensors - 1 and my_scale != 1.0:
                                t = t * my_scale
                        else:
                            t = received[(r, pid, u_idx, t_idx)]
                        pieces_per_t[t_idx].append(t)
                cat_tensors = [torch.cat(ts, dim=0) for ts in pieces_per_t]
                global_factors.append(_factor_join(kind, cat_tensors, meta))
            full_updates.append(self._solve(leaf, global_factors, ctx))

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
            if observation_paused() or not isinstance(output, Tensor) or not output.requires_grad:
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
        if not self.handles or observation_paused():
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
        ready: list[tuple[nn.Parameter, StatKey, Tensor]] = []
        for prod in self.producers:
            records = capture.records.get(id(prod))
            if not records:
                continue
            for leaf, value in prod.finalize(records, self.ctx).items():
                have = getattr(leaf, prod.key.name, None)
                ready.append((leaf, prod.key, value if have is None else have + value))
        # Publishing after all producers finish ensures a later failure never leaves partial stats.
        if self.handles:
            for leaf, key, value in ready:
                set_param_stat(leaf, key, value)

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
    distributed: SNATDistributed = "global",
    loss_reduction: LossReduction = "mean",
    max_samples: int | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> StatsHandle:
    """Convenience wrapper around `attach(...)` for `TrueGrad` and/or `SNAT`."""
    producers: list[StatProducer] = []
    if truegrad:
        producers.append(TrueGrad(distributed=distributed, loss_reduction=loss_reduction))
    if snat is not None:
        producers.append(
            SNAT(
                snat,
                max_samples=max_samples,
                distributed=distributed,
                loss_reduction=loss_reduction,
            )
        )
    if not producers:
        raise ValueError("observe requires at least one of truegrad=True or snat=damping")
    return attach(model, producers, scaler=scaler, loss_reduction=loss_reduction)
