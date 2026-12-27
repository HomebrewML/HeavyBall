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
from weakref import WeakValueDictionary, ref as _weakref

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.tensor import DTensor, Partial
from torch.nn import functional as F, grad as nn_grad

from .optimizer import (
    StatKey,
    _contiguous_stride,
    compile_step,
    local,
    observation_paused,
    set_param_stat,
    wide,
)
from .sharding import Exchange, _flat_group_name, exchange_tensors, layout, owners, rank, world

TRUEGRAD = StatKey("sum_grad_squared", sharded=True)
SNAT_KEY = StatKey("snat", sharded=True)

_SOLVER_CACHE = 64
_EXCHANGE_CACHE = 64
_SNAT_BATCH_BUDGET = 12 * 1024 * 1024
_DUAL_MAX_N = 1024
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
    process_group: dist.ProcessGroup | None = None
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


def _resolve_pg(
    leaves: Sequence[nn.Parameter], explicit_pg: dist.ProcessGroup | None
) -> tuple[dist.ProcessGroup | None, int, int, tuple[int, ...], str | None]:
    """Resolve `(pg, group_world, group_rank, global_members, group_name)` scoped to `explicit_pg` or
    the leaves' shared `DeviceMesh` sub-mesh, falling back to `WORLD` only for non-DTensor/full-world models."""
    if explicit_pg is not None:
        members = tuple(int(r) for r in dist.get_process_group_ranks(explicit_pg))
        return explicit_pg, len(members), dist.get_rank(explicit_pg), members, explicit_pg.group_name
    if not dist.is_initialized() or world() == 1:
        return None, 1, 0, (0,), None
    meshes: dict[tuple[int, ...], Any] = {}
    for leaf in leaves:
        if isinstance(leaf, DTensor):
            mr = tuple(int(r) for r in leaf.device_mesh.mesh.flatten().tolist())
            meshes.setdefault(mr, leaf.device_mesh)
    if len(meshes) == 1:
        mr, mesh = next(iter(meshes.items()))
        if sorted(mr) != list(range(world())):
            pg = mesh.get_group(0) if mesh.ndim == 1 else mesh._flatten().get_group()
            return pg, len(mr), dist.get_rank(pg), mr, _flat_group_name(mesh)
    w = world()
    return dist.group.WORLD, w, rank(), tuple(range(w)), dist.group.WORLD.group_name


def _gather_counts_gpu(
    local_counts: Sequence[int], device: torch.device, pg: dist.ProcessGroup | None = None
) -> Tensor:
    """All-gather per-leaf sample counts on GPU without a CUDA-to-CPU sync."""
    tensor = torch.tensor(local_counts, dtype=torch.int64, device=device)
    if not dist.is_initialized():
        return tensor.unsqueeze(0)
    w = dist.get_world_size(pg) if pg is not None else world()
    if w == 1:
        return tensor.unsqueeze(0)
    gathered = [torch.empty_like(tensor) for _ in range(w)]
    dist.all_gather(gathered, tensor, group=pg)
    return torch.stack(gathered, dim=0)


def _reduce_sum(param: nn.Parameter, value: Tensor, pg: dist.ProcessGroup | None = None) -> Tensor:
    if isinstance(param, DTensor):
        mesh = param.device_mesh
        return DTensor.from_local(value, mesh, [Partial("sum")] * mesh.ndim, run_check=False).redistribute(
            mesh, param.placements
        )
    if dist.is_initialized() and (dist.get_world_size(pg) if pg is not None else world()) > 1:
        dist.all_reduce(value, op=dist.ReduceOp.SUM, group=pg)
    return value


def _reduce_avg(param: nn.Parameter, value: Tensor, pg: dist.ProcessGroup | None = None) -> Tensor:
    if isinstance(param, DTensor):
        mesh = param.device_mesh
        return DTensor.from_local(value, mesh, [Partial("avg")] * mesh.ndim, run_check=False).redistribute(
            mesh, param.placements
        )
    if dist.is_initialized() and (dist.get_world_size(pg) if pg is not None else world()) > 1:
        dist.all_reduce(value, op=dist.ReduceOp.AVG, group=pg)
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


# ---- Shared built-in module factor extractors (consumed by both TrueGrad and SNAT)


def _extract_linear(module, leaves, x, d, scaler):
    weight, bias = leaves.get("weight"), leaves.get("bias")
    w_need = weight is not None and weight.requires_grad
    b_need = bias is not None and bias.requires_grad
    if not w_need and not b_need:
        return
    ref = weight if w_need else bias
    dtype = wide(ref.dtype)
    D = _unscale(d.reshape(-1, module.out_features), dtype, scaler)
    if w_need:
        X = x.reshape(-1, module.in_features).to(dtype)
        yield weight, ("outer", X, D)
    if b_need:
        yield bias, ("single", D)


def _extract_conv(module, leaves, x, d, scaler):
    weight, bias = leaves.get("weight"), leaves.get("bias")
    w_need = weight is not None and weight.requires_grad
    b_need = bias is not None and bias.requires_grad
    if not w_need and not b_need:
        return
    ref = weight if w_need else bias
    dtype = wide(ref.dtype)
    spec = _conv_spec(module)
    dim = spec[0]
    if x.ndim == dim + 1:
        x = x.unsqueeze(0)
        d = d.unsqueeze(0)
    dw = _unscale(d, dtype, scaler)
    if w_need:
        yield weight, ("conv", x.to(dtype), dw, spec)
    if b_need:
        d_flat = dw.permute(0, *range(2, 2 + dim), 1).reshape(-1, module.out_channels)
        yield bias, ("single", d_flat)


def _extract_embedding(module, leaves, x, d, scaler):
    weight = leaves.get("weight")
    if weight is None or not weight.requires_grad:
        return
    dtype = wide(weight.dtype)
    idx = x.reshape(-1)
    D = _unscale(d.reshape(-1, weight.shape[1]), dtype, scaler)
    if module.padding_idx is not None:
        D = torch.where((idx == module.padding_idx)[:, None], torch.zeros_like(D), D)
    yield weight, ("gather", idx, D)


def _extract_norm(module, leaves, x, d, scaler):
    weight, bias = leaves.get("weight"), leaves.get("bias")
    w_need = weight is not None and weight.requires_grad
    b_need = bias is not None and bias.requires_grad
    if not w_need and not b_need:
        return
    ref = weight if w_need else bias
    dtype, width = wide(ref.dtype), ref.numel()
    D = _unscale(d.reshape(-1, width), dtype, scaler)
    if w_need:
        xw = x.to(dtype)
        normed = (
            F.layer_norm(xw, module.normalized_shape, eps=module.eps)
            if isinstance(module, nn.LayerNorm)
            else F.rms_norm(xw, module.normalized_shape, eps=module.eps)
        )
        yield weight, ("single", D * normed.reshape(-1, width))
    if b_need:
        yield bias, ("single", D)


def _extract_channel_norm(module, leaves, x, d, scaler, *, batch_norm: bool):
    weight, bias = leaves.get("weight"), leaves.get("bias")
    w_need = weight is not None and weight.requires_grad
    b_need = bias is not None and bias.requires_grad
    if not w_need and not b_need:
        return
    ref = weight if w_need else bias
    dtype = wide(ref.dtype)
    dw = _unscale(d, dtype, scaler)
    perm = (0, *range(2, dw.ndim), 1)
    channels = ref.numel()
    D = dw.permute(perm).reshape(-1, channels)
    if w_need:
        normed = (
            _batchnorm_normed(module, x, dtype)
            if batch_norm
            else F.group_norm(x.to(dtype), module.num_groups, None, None, eps=module.eps)
        )
        yield weight, ("single", D * normed.permute(perm).reshape(-1, channels))
    if b_need:
        yield bias, ("single", D)


def _extract_groupnorm(module, leaves, x, d, scaler):
    return _extract_channel_norm(module, leaves, x, d, scaler, batch_norm=False)


def _extract_batchnorm(module, leaves, x, d, scaler):
    return _extract_channel_norm(module, leaves, x, d, scaler, batch_norm=True)


_SHARED_FACTOR_HANDLERS: dict[type[nn.Module], ModuleHandler] = {
    nn.Linear: _extract_linear,
    nn.Conv1d: _extract_conv,
    nn.Conv2d: _extract_conv,
    nn.Conv3d: _extract_conv,
    nn.LayerNorm: _extract_norm,
    nn.RMSNorm: _extract_norm,
    nn.GroupNorm: _extract_groupnorm,
    nn.BatchNorm1d: _extract_batchnorm,
    nn.BatchNorm2d: _extract_batchnorm,
    nn.BatchNorm3d: _extract_batchnorm,
}
_DEFAULT_FACTOR_HANDLERS: dict[type[nn.Module], ModuleHandler] = {
    **_SHARED_FACTOR_HANDLERS,
    nn.Embedding: _extract_embedding,
}


def _factor_sum_squares(factor: tuple[Any, ...], shape: tuple[int, ...]) -> tuple[Tensor, int]:
    """Compute exact per-site `sum_s a_s ** 2` and sample count directly from a compact factor."""
    kind = factor[0]
    if kind == "outer":
        X, D = factor[1], factor[2]
        if D.numel() == 0 or X.numel() == 0:
            return torch.zeros(shape, dtype=D.dtype, device=D.device), 0
        sd = _nonzero(D.abs().amax())
        sx = _nonzero(X.abs().amax())
        # Keep (sd * sx) paired before squaring so balanced extreme scales (e.g. 1e20 * 1e-20) stay finite.
        return ((D / sd).square().T @ (X / sx).square()) * (sd * sx).square(), int(D.shape[0])
    if kind == "conv":
        X, D, spec = factor[1], factor[2], factor[3]
        if D.numel() == 0 or X.numel() == 0:
            return torch.zeros(shape, dtype=D.dtype, device=D.device), 0
        sd = _nonzero(D.abs().amax())
        sx = _nonzero(X.abs().amax())
        sq = _conv_weight_grad((X / sx).square(), shape, (D / sd).square(), spec) * (sd * sx).square()
        return sq, int(D.shape[0] * math.prod(D.shape[2:]))
    if kind == "gather":
        idx, D = factor[1], factor[2]
        if D.numel() == 0 or idx.numel() == 0:
            return torch.zeros(shape, dtype=D.dtype, device=D.device), 0
        sd = _nonzero(D.abs().amax())
        out = torch.zeros(shape, dtype=D.dtype, device=D.device).index_add_(0, idx, (D / sd).square()) * sd.square()
        return out, int(D.shape[0])
    if kind == "single":
        D = factor[1]
        if D.numel() == 0:
            return torch.zeros(shape, dtype=D.dtype, device=D.device), 0
        sd = _nonzero(D.abs().amax())
        return ((D / sd).square().sum(0) * sd.square()).view(shape), int(D.shape[0])
    raise ValueError(f"unknown factor kind {kind!r}")


def _wrap_factor_for_truegrad(handler: ModuleHandler) -> ModuleHandler:
    def wrapped(module, leaves, x, d, scaler):
        for param, factor in handler(module, leaves, x, d, scaler):
            yield param, _factor_sum_squares(factor, tuple(param.shape))

    return wrapped


class TrueGrad:
    """Fast factored per-site sum of squared gradients (`param.sum_grad_squared`).

    Extensible via `TrueGrad.register_default(module_cls, handler)` or per-instance `handlers=` / `.register()`.
    Each handler has signature `(module, leaves, saved, grad_output, scaler) -> Iterable[(param, (stat, count))]`."""

    key: StatKey = TRUEGRAD
    accumulates: bool = True
    _BUILTIN_HANDLERS: dict[type[nn.Module], ModuleHandler] = {
        cls: _wrap_factor_for_truegrad(fn) for cls, fn in _DEFAULT_FACTOR_HANDLERS.items()
    }
    _DEFAULT_HANDLERS: dict[type[nn.Module], ModuleHandler] = dict(_BUILTIN_HANDLERS)

    def __init__(
        self,
        *,
        distributed: SNATDistributed = "global",
        loss_reduction: LossReduction | None = None,
        process_group: dist.ProcessGroup | None = None,
        handlers: Mapping[type[nn.Module], ModuleHandler] | None = None,
    ) -> None:
        if distributed not in ("global", "local"):
            raise ValueError(f"invalid distributed={distributed!r}")
        if loss_reduction is not None and loss_reduction not in ("mean", "sum"):
            raise ValueError(f"invalid loss_reduction={loss_reduction!r}")
        self.distributed = distributed
        self.loss_reduction = loss_reduction
        self.process_group = process_group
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

    def _uses_shared_factors(self, module: nn.Module) -> bool:
        handler = _lookup_handler(self._handlers, module)
        return handler is not None and handler is _lookup_handler(self._BUILTIN_HANDLERS, module)

    def consume_factors(
        self, extracted: Sequence[tuple[nn.Parameter, tuple[Any, ...]]]
    ) -> Iterable[tuple[nn.Parameter, tuple[Tensor, int]]]:
        for param, factor in extracted:
            yield param, _factor_sum_squares(factor, tuple(param.shape))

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
        pg, g_world, g_rank, _, _ = _resolve_pg(ordered, self.process_group or ctx.process_group)
        out: dict[nn.Parameter, Tensor] = {}
        need_counts = self.distributed == "global" and reduction == "mean" and g_world > 1
        scales_gpu: Tensor | None = None
        if need_counts:
            local_counts = [sum(r[1] for r in leaf_records[leaf]) for leaf in ordered]
            device = leaf_records[ordered[0]][0][0].device
            gathered = _gather_counts_gpu(local_counts, device, pg)
            total_n = gathered.sum(0)
            my_n = gathered[g_rank]
            scales_gpu = torch.where(
                total_n > 0, (my_n.to(torch.float64) / total_n.clamp_min(1).to(torch.float64)).square(), 0.0
            )
        for idx, leaf in enumerate(ordered):
            recs = leaf_records[leaf]
            total = recs[0][0] if len(recs) == 1 else sum((r[0] for r in recs[1:]), recs[0][0])
            if self.distributed == "local":
                out[leaf] = _reduce_avg(leaf, total, pg)
                continue
            if scales_gpu is not None:
                total = total * scales_gpu[idx].to(total.dtype)
            out[leaf] = _reduce_sum(leaf, total, pg)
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
    """Exact conv Gram `K_{s1, s2}` packing kernel offsets into budgeted chunks so `(S, S)` is written
    once instead of `k_vol` times (9x-27x less Gram memory traffic for 3x3 / 3x3x3 convs)."""
    dim, kernel_size, stride, _, dilation, groups, _, _ = spec
    x1_pad = _pad_conv_full(x1, spec)
    x2_pad = x1_pad if x2 is x1 else _pad_conv_full(x2, spec)
    out1, out2 = d1.shape[2:], d2.shape[2:]
    b1, c_out = d1.shape[0], d1.shape[1]
    b2, c_in = d2.shape[0], x1.shape[1]
    s1, s2 = b1 * math.prod(out1), b2 * math.prod(out2)
    same_x = x2 is x1 and out2 == out1
    if groups == 1:
        perm = (0, *range(2, 2 + dim), 1)
        D1 = d1.permute(perm).reshape(s1, c_out)
        D2 = D1 if d2 is d1 else d2.permute(perm).reshape(s2, c_out)
        x1_cl = x1_pad.permute(perm).contiguous()
        x2_cl = x1_cl if x2 is x1 else x2_pad.permute(perm).contiguous()
        lead: tuple[slice, ...] = (slice(None),)
        p1_shape, p2_shape = (s1, c_in), (s2, c_in)
    else:
        c_out_g, c_in_g = c_out // groups, c_in // groups
        perm = (1, 0, *range(3, 3 + dim), 2)
        D1 = d1.view(b1, groups, c_out_g, *out1).permute(perm).reshape(groups, s1, c_out_g)
        D2 = D1 if d2 is d1 else d2.view(b2, groups, c_out_g, *out2).permute(perm).reshape(groups, s2, c_out_g)
        x1_cl = x1_pad.view(b1, groups, c_in_g, *x1_pad.shape[2:]).permute(perm).contiguous()
        x2_cl = x1_cl if x2 is x1 else x2_pad.view(b2, groups, c_in_g, *x2_pad.shape[2:]).permute(perm).contiguous()
        lead = (slice(None), slice(None))
        p1_shape, p2_shape = (groups, s1, c_in_g), (groups, s2, c_in_g)
    all_offsets = tuple(itertools.product(*(range(k) for k in kernel_size)))
    elem = x1.element_size()
    per_off_bytes = (s1 if same_x else (s1 + s2)) * c_in * elem
    chunk_k = max(1, min(len(all_offsets), _SNAT_BATCH_BUDGET // max(per_off_bytes, 1)))
    K_x: Tensor | None = None
    for start in range(0, len(all_offsets), chunk_k):
        p1_parts: list[Tensor] = []
        p2_parts: list[Tensor] = []
        for offsets in all_offsets[start : start + chunk_k]:
            sl1 = (
                *lead,
                *(slice(o * dil, o * dil + sz * st, st) for o, sz, st, dil in zip(offsets, out1, stride, dilation)),
                slice(None),
            )
            p1_parts.append(x1_cl[sl1].reshape(p1_shape))
            if not same_x:
                sl2 = (
                    *lead,
                    *(slice(o * dil, o * dil + sz * st, st) for o, sz, st, dil in zip(offsets, out2, stride, dilation)),
                    slice(None),
                )
                p2_parts.append(x2_cl[sl2].reshape(p2_shape))
        p1 = p1_parts[0] if len(p1_parts) == 1 else torch.cat(p1_parts, dim=-1)
        p2 = p1 if same_x else (p2_parts[0] if len(p2_parts) == 1 else torch.cat(p2_parts, dim=-1))
        term = p1 @ p2.mT
        K_x = term if K_x is None else K_x + term
    assert K_x is not None
    gram = (D1 @ D2.mT) * K_x
    return gram if groups == 1 else gram.sum(0)


def _gram_pair(f1: tuple[Any, ...], f2: tuple[Any, ...]) -> Tensor:
    k1, k2 = f1[0], f2[0]
    if k1 == "outer" and k2 == "outer":
        return (f1[1] @ f2[1].mT) * (f1[2] @ f2[2].mT)
    if k1 == "single" and k2 == "single":
        return f1[1] @ f2[1].mT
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


def _damped_solve_batch(
    A: Tensor, rhs: Tensor, scale: Tensor, S: int, damping: float, abs_damping: float = 0.0
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Solve `(s^2 * A + (damping * tr(s^2 * A) / S + abs_damping) * I) x = s * rhs` via Cholesky
    with overflow/underflow-free rescaling `s_eff = max(s, sqrt(abs_damping))`. Returns
    `(sol, inv_gamma, s_eff, ok)` where the true solution is `(sol * inv_gamma) / s_eff`."""
    K = A.shape[-1]
    finite = torch.isfinite(A).flatten(1).all(1) & torch.isfinite(scale)
    safe_A = torch.where(finite[:, None, None], A, torch.zeros_like(A))
    safe_A = 0.5 * (safe_A + safe_A.mT)
    safe_scale = torch.where(finite, scale, torch.ones_like(scale))
    s_64 = safe_scale.to(torch.float64)
    if abs_damping > 0.0:
        abs_sqrt = math.sqrt(abs_damping)
        s_eff_64 = torch.maximum(s_64, s_64.new_full((), abs_sqrt))
        inv_gamma_64 = torch.where(s_eff_64 > 0, s_64 / s_eff_64, torch.zeros_like(s_64))
        inv_gamma_sq = (inv_gamma_64 * inv_gamma_64).to(A.dtype)
        abs_ratio = torch.where(s_eff_64 > 0, abs_sqrt / s_eff_64, torch.zeros_like(s_64))
        abs_ridge = (abs_ratio * abs_ratio).to(A.dtype)
        A_eff = safe_A * inv_gamma_sq[:, None, None]
    else:
        s_eff_64 = s_64
        inv_gamma_64 = torch.where(s_64 > 0, torch.ones_like(s_64), torch.zeros_like(s_64))
        abs_ridge = torch.zeros_like(safe_scale)
        A_eff = safe_A
    trace = A_eff.diagonal(dim1=-2, dim2=-1).sum(-1)
    # Divide trace by S (not K) because tr(J^T J) == tr(J J^T) in the primal damping definition.
    raw_ridge = (damping * trace / S if damping > 0.0 else torch.zeros_like(trace)) + abs_ridge
    ok_sys = finite & (safe_scale > 0) & (raw_ridge > 0)
    A_sys = torch.where(ok_sys[:, None, None], A_eff, torch.zeros_like(A_eff))
    rhs_sys = torch.where(ok_sys[:, None], rhs, torch.zeros_like(rhs))
    ridge = torch.where(ok_sys, raw_ridge, torch.ones_like(raw_ridge))
    eye = torch.eye(K, dtype=A.dtype, device=A.device).unsqueeze(0)
    L, info = torch.linalg.cholesky_ex(A_sys + ridge[:, None, None] * eye)
    sol = torch.cholesky_solve(rhs_sys.unsqueeze(-1), L).squeeze(-1)
    return sol, inv_gamma_64.to(A.dtype), s_eff_64.to(A.dtype), finite & (info == 0)


def _dual_solve_single_batch(
    J_b: Tensor, damping: float, abs_damping: float = 0.0, outer_scale: Tensor | None = None
) -> Tensor:
    S = J_b.shape[1]
    scale = J_b.abs().amax(dim=(1, 2))
    Js = J_b / _nonzero(scale[:, None, None])
    total_scale = scale if outer_scale is None else scale * outer_scale
    sol, inv_g, s_eff, finite = _damped_solve_batch(
        torch.bmm(Js.mT, Js), Js.sum(1), total_scale, S, damping, abs_damping
    )
    out = (sol * inv_g[:, None]) / _nonzero(s_eff[:, None])
    return torch.where(finite[:, None], out, torch.full_like(out, float("nan")))


def _dual_solve(
    J: Tensor, shape: tuple[int, ...], damping: float, abs_damping: float = 0.0, outer_scale: Tensor | None = None
) -> Tensor:
    osc = None if outer_scale is None else outer_scale.reshape(1)
    return _dual_solve_single_batch(J.unsqueeze(0), damping, abs_damping, osc).view(shape)


def _dual_solve_outer_batch(X_b: Tensor, D_b: Tensor, damping: float, abs_damping: float = 0.0) -> Tensor:
    xs = X_b.abs().amax(dim=2, keepdim=True)
    ds = D_b.abs().amax(dim=2, keepdim=True)
    products = xs * ds
    scale = products.amax(dim=(1, 2))
    Xb = X_b / _nonzero(xs)
    Db = (D_b / _nonzero(ds)) * (products / _nonzero(scale[:, None, None]))
    J_b = (Db[:, :, :, None] * Xb[:, :, None, :]).reshape(X_b.shape[0], X_b.shape[1], -1)
    out = _dual_solve_single_batch(J_b, damping, abs_damping, outer_scale=scale)
    return torch.where(torch.isfinite(scale)[:, None], out, torch.full_like(out, float("nan")))


def _outer_solve_batch(X_b: Tensor, D_b: Tensor, damping: float, abs_damping: float = 0.0) -> Tensor:
    xs = X_b.abs().amax(dim=2, keepdim=True)
    ds = D_b.abs().amax(dim=2, keepdim=True)
    products = xs * ds
    scale = products.amax(dim=(1, 2))
    Xb = X_b / _nonzero(xs)
    Db = (D_b / _nonzero(ds)) * (products / _nonzero(scale[:, None, None]))
    K = torch.bmm(Xb, Xb.mT) * torch.bmm(Db, Db.mT)
    alpha, inv_g, s_eff, finite = _damped_solve_batch(
        K, K.new_ones(K.shape[:2]), scale, K.shape[1], damping, abs_damping
    )
    out = (torch.bmm((Db * alpha[:, :, None]).mT, Xb) * inv_g[:, None, None]) / _nonzero(s_eff)[:, None, None]
    return torch.where(finite[:, None, None], out, torch.full_like(out, float("nan")))


def _single_primal_solve_batch(J_b: Tensor, damping: float, abs_damping: float = 0.0) -> Tensor:
    scale = J_b.abs().amax(dim=(1, 2))
    Jb = J_b / _nonzero(scale[:, None, None])
    K = torch.bmm(Jb, Jb.mT)
    alpha, inv_g, s_eff, finite = _damped_solve_batch(
        K, K.new_ones(K.shape[:2]), scale, K.shape[1], damping, abs_damping
    )
    out = (torch.bmm(alpha[:, None, :], Jb).squeeze(1) * inv_g[:, None]) / _nonzero(s_eff)[:, None]
    return torch.where(finite[:, None], out, torch.full_like(out, float("nan")))


def _build_primal_gram(
    factors: Sequence[tuple[Any, ...]], shape: tuple[int, ...]
) -> tuple[list[tuple[Any, ...]], Tensor, Tensor]:
    if len(factors) == 1:
        balanced, scale = _balance_factor(factors[0])
        return [balanced], _gram_pair(balanced, balanced), scale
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
    return scaled_factors, K, scale


def snat_direction(
    factors: Sequence[tuple[Any, ...]], shape: tuple[int, ...], damping: float, abs_damping: float = 0.0
) -> Tensor:
    S = _factor_sample_count(factors[0])
    N = math.prod(shape)
    if len(factors) == 1:
        f0 = factors[0]
        if f0[0] == "single" and N < S:
            return _dual_solve(f0[1], shape, damping, abs_damping)
        if f0[0] in ("outer", "conv") and N < S and N <= _DUAL_MAX_N:
            balanced, scale = _balance_factor(f0)
            out = _dual_solve(_materialize_factor(balanced, shape), shape, damping, abs_damping, outer_scale=scale)
            return torch.where(torch.isfinite(scale), out, torch.full_like(out, float("nan")))
        scaled_factors, K, scale = _build_primal_gram(factors, shape)
    elif N <= 256 and N <= S:
        # Small tied parameters: sum J across uses before squaring so near-cancellation stays exact.
        J = _materialize_factor(factors[0], shape)
        for f in factors[1:]:
            J = J + _materialize_factor(f, shape)
        return _dual_solve(J, shape, damping, abs_damping)
    else:
        scaled_factors, K, scale = _build_primal_gram(factors, shape)
    alpha_b, inv_g_b, s_eff_b, finite_b = _damped_solve_batch(
        K.unsqueeze(0), K.new_ones((1, S)), scale.reshape(1), S, damping, abs_damping
    )
    alpha, inv_g, s_eff, finite = alpha_b[0], inv_g_b[0], s_eff_b[0], finite_b[0]
    out = _lift_factor(scaled_factors[0], alpha, shape)
    for f in scaled_factors[1:]:
        out = out + _lift_factor(f, alpha, shape)
    out = (out * inv_g) / _nonzero(s_eff)
    return torch.where(finite, out, torch.full_like(out, float("nan")))


class SNAT:
    """Fast factored sample-space damped natural-gradient direction (`param.snat`).

    Uses primal factored Grams, exact dual solves when `N < S` (or tied `N <= min(S, 256)`), and
    owner-sharded single-solve cross-rank exchange via `sharding.exchange_tensors` / `Exchange`.
    Supports both relative (`damping * tr(K) / S`) and absolute (`abs_damping`) regularization.
    Excludes `nn.Embedding` by design (use `snat_param_groups(model)` to split embeddings cleanly).
    Extensible via `SNAT.register_default(module_cls, handler)` or per-instance `handlers=` / `.register()`."""

    key: StatKey = SNAT_KEY
    accumulates: bool = False
    _BUILTIN_HANDLERS: dict[type[nn.Module], ModuleHandler] = dict(_SHARED_FACTOR_HANDLERS)
    _DEFAULT_HANDLERS: dict[type[nn.Module], ModuleHandler] = dict(_BUILTIN_HANDLERS)

    def __init__(
        self,
        damping: float = 1e-2,
        *,
        abs_damping: float = 0.0,
        max_samples: int | None = None,
        distributed: SNATDistributed = "global",
        loss_reduction: LossReduction | None = None,
        process_group: dist.ProcessGroup | None = None,
        handlers: Mapping[type[nn.Module], ModuleHandler] | None = None,
    ) -> None:
        if not math.isfinite(damping) or damping < 0.0:
            raise ValueError(f"invalid damping={damping!r}: must be finite and >= 0")
        if not math.isfinite(abs_damping) or abs_damping < 0.0:
            raise ValueError(f"invalid abs_damping={abs_damping!r}: must be finite and >= 0")
        if damping == 0.0 and abs_damping == 0.0:
            raise ValueError("SNAT requires damping > 0 or abs_damping > 0")
        if distributed not in ("global", "local"):
            raise ValueError(f"invalid distributed={distributed!r}")
        if max_samples is not None and max_samples < 1:
            raise ValueError(f"invalid max_samples={max_samples!r}: must be >= 1")
        if loss_reduction is not None and loss_reduction not in ("mean", "sum"):
            raise ValueError(f"invalid loss_reduction={loss_reduction!r}")
        self.damping = float(damping)
        self.abs_damping = float(abs_damping)
        self.max_samples = None if max_samples is None else int(max_samples)
        self.distributed = distributed
        self.loss_reduction = loss_reduction
        self.process_group = process_group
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

    def _uses_shared_factors(self, module: nn.Module) -> bool:
        handler = _lookup_handler(self._handlers, module)
        return handler is not None and handler is _lookup_handler(self._BUILTIN_HANDLERS, module)

    def consume_factors(
        self, extracted: Sequence[tuple[nn.Parameter, tuple[Any, ...]]]
    ) -> Iterable[tuple[nn.Parameter, tuple[Any, ...]]]:
        return extracted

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

    def _cached_fn(self, key: Any, fn: Callable[..., Any], ctx: CaptureContext) -> Callable[..., Any]:
        compiled = ctx.solvers.get(key)
        if compiled is None:
            compiled = ctx.solvers[key] = compile_step(fn)
            if len(ctx.solvers) > _SOLVER_CACHE:
                ctx.solvers.popitem(last=False)
        else:
            ctx.solvers.move_to_end(key)
        return compiled

    def _validate_factors(self, leaf: nn.Parameter, factors: Sequence[tuple[Any, ...]]) -> int:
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
        return sample_count

    def _solve(self, leaf: nn.Parameter, factors: Sequence[tuple[Any, ...]], ctx: CaptureContext) -> Tensor:
        self._validate_factors(leaf, factors)
        shape = tuple(leaf.shape)
        spec_key = []
        for f in factors:
            kind, tensors, meta = _factor_split(f)
            spec_key.append(
                (kind, meta, tuple((t.shape, t.dtype, t.device, t.stride(), t.requires_grad) for t in tensors))
            )
        key = (shape, self.damping, self.abs_damping, tuple(spec_key))
        solve = self._cached_fn(key, snat_direction, ctx)
        ctx.solve_counts[leaf] = ctx.solve_counts.get(leaf, 0) + 1
        return solve(factors, shape, self.damping, self.abs_damping)

    def _solve_many(
        self, items: Sequence[tuple[nn.Parameter, Sequence[tuple[Any, ...]]]], ctx: CaptureContext
    ) -> dict[nn.Parameter, Tensor]:
        if not items:
            return {}
        counts = [self._validate_factors(leaf, factors) for leaf, factors in items]
        if len(items) == 1:
            leaf, factors = items[0]
            return {leaf: self._solve(leaf, factors, ctx)}
        out: dict[nn.Parameter, Tensor] = {}
        buckets: dict[Any, list[tuple[nn.Parameter, tuple[Any, ...], int]]] = {}
        leftover: list[tuple[nn.Parameter, Sequence[tuple[Any, ...]], int]] = []
        for (leaf, factors), s_count in zip(items, counts):
            shape = tuple(leaf.shape)
            n_el = math.prod(shape)
            if len(factors) == 1 and factors[0][0] in ("single", "outer"):
                f0 = factors[0]
                kind, tensors, _ = _factor_split(f0)
                if kind == "outer" and n_el < s_count and n_el > _DUAL_MAX_N:
                    leftover.append((leaf, factors, s_count))
                else:
                    mode = "dual" if n_el < s_count else "primal"
                    bkey = (
                        mode,
                        kind,
                        shape,
                        s_count,
                        tuple((tuple(t.shape), t.dtype, t.device) for t in tensors),
                    )
                    buckets.setdefault(bkey, []).append((leaf, f0, s_count))
            else:
                leftover.append((leaf, factors, s_count))

        for bkey, group in buckets.items():
            mode, kind, shape, s_count, tspecs = bkey
            if len(group) == 1:
                leaf, f0, _ = group[0]
                leftover.append((leaf, [f0], s_count))
                continue
            dt = tspecs[-1][1]
            dev = tspecs[-1][2]
            elem = torch.empty((), dtype=dt, device="meta").element_size()
            n_el = math.prod(shape)
            in_bytes = sum(
                math.prod(sh) * torch.empty((), dtype=dt_t, device="meta").element_size() for sh, dt_t, _ in tspecs
            )
            if mode == "dual":
                cost_per = (2 * s_count * n_el + 4 * n_el * n_el) * elem + (
                    2 * in_bytes if kind == "outer" else in_bytes
                )
            else:
                cost_per = (6 * s_count * s_count if kind == "outer" else 5 * s_count * s_count) * elem + 2 * in_bytes
            max_chunk = max(1, _SNAT_BATCH_BUDGET // max(cost_per, 1))
            if max_chunk == 1:
                for leaf, f0, _ in group:
                    leftover.append((leaf, [f0], s_count))
                continue
            for start in range(0, len(group), max_chunk):
                chunk = group[start : start + max_chunk]
                if len(chunk) == 1:
                    leaf, f0, _ = chunk[0]
                    leftover.append((leaf, [f0], s_count))
                    continue
                bsz = len(chunk)
                ckey = (mode, kind, bsz, shape, s_count, self.damping, self.abs_damping, dt, dev)
                if kind == "outer":
                    fn = _dual_solve_outer_batch if mode == "dual" else _outer_solve_batch
                    solve_b = self._cached_fn(ckey, fn, ctx)
                    X_b = torch.stack([f[1] for _, f, _ in chunk])
                    D_b = torch.stack([f[2] for _, f, _ in chunk])
                    res_b = solve_b(X_b, D_b, self.damping, self.abs_damping)
                    del X_b, D_b
                else:
                    fn = _dual_solve_single_batch if mode == "dual" else _single_primal_solve_batch
                    solve_b = self._cached_fn(ckey, fn, ctx)
                    J_b = torch.stack([f[1] for _, f, _ in chunk])
                    res_b = solve_b(J_b, self.damping, self.abs_damping)
                    del J_b
                for k, (leaf, _, _) in enumerate(chunk):
                    ctx.solve_counts[leaf] = ctx.solve_counts.get(leaf, 0) + 1
                    out[leaf] = res_b[k].view(shape)

        for leaf, factors, _s_count in leftover:
            out[leaf] = self._solve(leaf, factors, ctx)
        return out

    def finalize(
        self, leaf_records: Mapping[nn.Parameter, list[tuple[Any, ...]]], ctx: CaptureContext
    ) -> dict[nn.Parameter, Tensor]:
        ordered = sorted(leaf_records, key=lambda p: ctx.param_order[p])
        if not ordered:
            return {}
        pg, g_world, _, _, _ = _resolve_pg(ordered, self.process_group or ctx.process_group)
        if self.distributed == "local" or g_world == 1:
            solved = self._solve_many([(leaf, leaf_records[leaf]) for leaf in ordered], ctx)
            return {leaf: (_reduce_avg(leaf, solved[leaf], pg) if g_world > 1 else solved[leaf]) for leaf in ordered}
        return self._finalize_global(leaf_records, ctx)

    def _finalize_global(
        self, leaf_records: Mapping[nn.Parameter, list[tuple[Any, ...]]], ctx: CaptureContext
    ) -> dict[nn.Parameter, Tensor]:
        ordered_local = sorted(leaf_records, key=lambda p: ctx.param_order[p])
        pg, w, my_pos, members, group = _resolve_pg(ordered_local, self.process_group or ctx.process_group)
        assert pg is not None and group is not None
        reduction = self.loss_reduction or ctx.loss_reduction
        local_meta = []
        for leaf in ordered_local:
            entries = []
            for f in leaf_records[leaf]:
                kind, tensors, meta = _factor_split(f)
                entries.append((kind, meta, tuple((tuple(t.shape), t.dtype) for t in tensors)))
            local_meta.append((ctx.param_order[leaf], tuple(entries)))
        all_meta: list[list[tuple[int, Any]]] = [None] * w  # type: ignore[list-item]
        dist.all_gather_object(all_meta, local_meta, group=pg)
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
                        f"the uses of a parameter of shape {tuple(leaf.shape)} on rank {members[r]} see different sample counts {sorted(use_counts)}"
                    )
                counts.append(next(iter(use_counts)))
            total_s = sum(counts)
            if self.max_samples is not None and total_s > self.max_samples:
                raise ValueError(
                    f"SNAT global sample count {total_s} exceeds max_samples={self.max_samples} for shape {tuple(leaf.shape)}"
                )
            global_counts[pid] = counts
            costs.append(total_s * total_s + total_s * leaf.numel())
        owner_pos_list = owners(costs, w)
        owner_pos_of = dict(zip(shared_ids, owner_pos_list))
        owner_global_list = [members[o] for o in owner_pos_list]
        device = next(iter(by_order.values())).device

        # Validate matching use counts and conv spatial shapes across ranks before exchanging payloads.
        for pid in shared_ids:
            leaf = by_order[pid]
            n_uses = len(meta_by_rank[0][pid])
            for r in range(1, w):
                if len(meta_by_rank[r][pid]) != n_uses:
                    raise ValueError(
                        f"global SNAT rank {members[r]} observed {len(meta_by_rank[r][pid])} uses vs {n_uses} on rank {members[0]} for shape {tuple(leaf.shape)}"
                    )
            for u_idx in range(n_uses):
                kind0, meta0, specs0 = meta_by_rank[0][pid][u_idx]
                for r in range(1, w):
                    kindr, metar, specsr = meta_by_rank[r][pid][u_idx]
                    if kindr != kind0 or metar != meta0:
                        raise ValueError(
                            f"global SNAT rank {members[r]} factor mismatch for shape {tuple(leaf.shape)} use {u_idx}"
                        )
                    if kind0 == "conv" and (
                        specs0[0][0][1:] != specsr[0][0][1:] or specs0[1][0][1:] != specsr[1][0][1:]
                    ):
                        raise ValueError(
                            f"global SNAT conv spatial shapes must match across ranks for shape {tuple(leaf.shape)}"
                        )

        # Single-use `"single"` leaves with `N + 1 <= total_s / w` exchange O(N^2) dual sufficient
        # statistics `(J_r^T J_r, J_r^T 1)` instead of shipping O(S_r * N) raw sample rows.
        dual_pids: set[int] = set()
        for pid in shared_ids:
            leaf = by_order[pid]
            if len(meta_by_rank[0][pid]) == 1 and meta_by_rank[0][pid][0][0] == "single":
                n_el = leaf.numel()
                total_s = sum(global_counts[pid])
                if n_el < total_s and (n_el + 1) * w <= total_s:
                    dual_pids.add(pid)
        dual_ordered = sorted(dual_pids)
        dual_scales: dict[int, Tensor] = {}
        dual_local_stats: dict[int, tuple[Tensor, Tensor]] = {}
        if dual_ordered:
            local_scales = []
            scaled_rows: list[Tensor] = []
            for pid in dual_ordered:
                leaf = by_order[pid]
                total_s = sum(global_counts[pid])
                sc = (global_counts[pid][my_pos] / total_s) if (reduction == "mean" and total_s > 0) else 1.0
                D_r = leaf_records[leaf][0][1]
                D_sc = D_r * sc if sc != 1.0 else D_r
                scaled_rows.append(D_sc)
                local_scales.append(
                    D_sc.abs().amax().to(torch.float64)
                    if D_sc.numel()
                    else torch.zeros((), dtype=torch.float64, device=device)
                )
            scale_vec = torch.stack(local_scales)
            dist.all_reduce(scale_vec, op=dist.ReduceOp.MAX, group=pg)
            for pid, D_sc, g_sc_64 in zip(dual_ordered, scaled_rows, scale_vec.unbind(0)):
                g_sc = g_sc_64.to(D_sc.dtype)
                dual_scales[pid] = g_sc
                Ds = D_sc / _nonzero(g_sc)
                dual_local_stats[pid] = (Ds.mT @ Ds, Ds.sum(0))

        all_dtypes = sorted(
            {dt for r in range(w) for pid in shared_ids for _, _, specs in meta_by_rank[r][pid] for _, dt in specs},
            key=str,
        )
        received: dict[object, Tensor] = {}
        for dt in all_dtypes:
            send_b: list[list[tuple[object, Tensor]]] = [[] for _ in range(w)]
            recv_b: list[list[tuple[object, tuple[int, ...]]]] = [[] for _ in range(w)]
            for pid in shared_ids:
                dst = owner_pos_of[pid]
                leaf = by_order[pid]
                if pid in dual_pids:
                    n_el = leaf.numel()
                    t_dt = meta_by_rank[0][pid][0][2][0][1]
                    if t_dt != dt:
                        continue
                    if dst != my_pos:
                        A_r, b_r = dual_local_stats[pid]
                        send_b[dst].append(((pid, "A"), A_r))
                        send_b[dst].append(((pid, "b"), b_r))
                    else:
                        for src in range(w):
                            if src == my_pos:
                                continue
                            recv_b[src].append(((src, pid, "A"), (n_el, n_el)))
                            recv_b[src].append(((src, pid, "b"), (n_el,)))
                    continue
                if dst != my_pos:
                    total_s = sum(global_counts[pid])
                    scale = (global_counts[pid][my_pos] / total_s) if (reduction == "mean" and total_s > 0) else 1.0
                    for u_idx, factor in enumerate(leaf_records[leaf]):
                        _, tensors, _ = _factor_split(factor)
                        for t_idx, tensor in enumerate(tensors):
                            if tensor.dtype == dt:
                                send_t = tensor * scale if (t_idx == len(tensors) - 1 and scale != 1.0) else tensor
                                send_b[dst].append(((pid, u_idx, t_idx), send_t))
                else:
                    for src in range(w):
                        if src == my_pos:
                            continue
                        for u_idx, (_, _, specs) in enumerate(meta_by_rank[src][pid]):
                            for t_idx, (shp, t_dt) in enumerate(specs):
                                if t_dt == dt:
                                    recv_b[src].append(((src, pid, u_idx, t_idx), shp))
            received.update(exchange_tensors(send_b, recv_b, dt, group, device))

        ordered_leaves = [by_order[pid] for pid in shared_ids]
        ex_key = (tuple(shared_ids), tuple(owner_global_list), group, members)
        cached_ex = ctx.exchanges.get(ex_key)
        if cached_ex is not None:
            ctx.exchanges.move_to_end(ex_key)
            layouts, exchange = cached_ex
        else:
            layouts = [layout(leaf) for leaf in ordered_leaves]
            exchange = Exchange(layouts, owner_global_list, group=group, members=members)
            ctx.exchanges[ex_key] = (layouts, exchange)
            if len(ctx.exchanges) > _EXCHANGE_CACHE:
                ctx.exchanges.popitem(last=False)

        owned_items: list[tuple[nn.Parameter, list[tuple[Any, ...]]]] = []
        solved_owned: dict[nn.Parameter, Tensor] = {}
        update_dtypes: list[torch.dtype] = []
        for pid, leaf in zip(shared_ids, ordered_leaves):
            update_dtypes.append(wide(leaf.dtype))
            if owner_pos_of[pid] != my_pos:
                continue
            counts = global_counts[pid]
            total_s = sum(counts)
            if pid in dual_pids:
                A_tot, b_tot = dual_local_stats[pid]
                for r in range(w):
                    if r != my_pos:
                        A_tot = A_tot + received[(r, pid, "A")]
                        b_tot = b_tot + received[(r, pid, "b")]
                g_sc = dual_scales[pid]
                sol_b, inv_g_b, s_eff_b, fin_b = _damped_solve_batch(
                    A_tot.unsqueeze(0), b_tot.unsqueeze(0), g_sc.reshape(1), total_s, self.damping, self.abs_damping
                )
                res = ((sol_b[0] * inv_g_b[0]) / _nonzero(s_eff_b[0])).view(leaf.shape)
                solved_owned[leaf] = torch.where(fin_b[0], res, torch.full_like(res, float("nan")))
                ctx.solve_counts[leaf] = ctx.solve_counts.get(leaf, 0) + 1
                continue
            my_scale = (counts[my_pos] / total_s) if (reduction == "mean" and total_s > 0) else 1.0
            n_uses = len(meta_by_rank[my_pos][pid])
            global_factors: list[tuple[Any, ...]] = []
            for u_idx in range(n_uses):
                kind, meta, specs0 = meta_by_rank[my_pos][pid][u_idx]
                n_tensors = len(specs0)
                pieces_per_t: list[list[Tensor]] = [[] for _ in range(n_tensors)]
                my_tensors = _factor_split(leaf_records[leaf][u_idx])[1]
                for r in range(w):
                    for t_idx in range(n_tensors):
                        if r == my_pos:
                            t = my_tensors[t_idx]
                            if t_idx == n_tensors - 1 and my_scale != 1.0:
                                t = t * my_scale
                        else:
                            t = received[(r, pid, u_idx, t_idx)]
                        pieces_per_t[t_idx].append(t)
                cat_tensors = [torch.cat(ts, dim=0) for ts in pieces_per_t]
                global_factors.append(_factor_join(kind, cat_tensors, meta))
            owned_items.append((leaf, global_factors))
        solved_owned.update(self._solve_many(owned_items, ctx))
        full_updates: list[Tensor | None] = [
            solved_owned[leaf] if owner_pos_of[pid] == my_pos else None for pid, leaf in zip(shared_ids, ordered_leaves)
        ]

        locals_list = [local(leaf) for leaf in ordered_leaves]
        shards = exchange.scatter(full_updates, locals_list, update_dtypes)
        return {
            leaf: (
                DTensor.from_local(
                    shard,
                    leaf.device_mesh,
                    leaf.placements,
                    run_check=False,
                    shape=leaf.shape,
                    stride=_contiguous_stride(tuple(leaf.shape)),
                )
                if isinstance(leaf, DTensor)
                else shard
            )
            for leaf, shard in zip(ordered_leaves, shards)
        }


def _invalidate_observed_code(model: nn.Module) -> None:
    """Clear stale hook-free Dynamo code caches on `model` (PyTorch skips empty-hook guards by default)."""
    reset_code = getattr(torch._dynamo, "reset_code", None)
    if reset_code is None:
        return
    seen: set[Any] = set()

    def _reset(obj: Any) -> None:
        while obj is not None:
            code = getattr(obj, "__code__", None)
            if code is not None and code not in seen:
                seen.add(code)
                reset_code(code)
            obj = getattr(obj, "__wrapped__", None)

    try:
        from torch._dynamo import external_utils

        _reset(external_utils.wrap_inline(lambda: None))
    except Exception:
        pass
    for mod in model.modules():
        _reset(getattr(mod, "forward", None))
        _reset(getattr(type(mod), "forward", None))
        orig = getattr(mod, "_orig_mod", None)
        if orig is not None:
            _reset(getattr(orig, "forward", None))
            _reset(getattr(type(orig), "forward", None))


class _Backward:
    """One backward pass's observations across every autograd task running it."""

    def __init__(self) -> None:
        self.records: dict[int, dict[nn.Parameter, list[Any]]] = {}
        self.live: set[int] = set()
        self.seen_leaves: set[int] = set()
        self.fresh_leaves: set[int] = set()


class StatsHandle:
    """Removable handle returned by `attach(...)` / `observe(...)`."""

    def __init__(
        self,
        model: nn.Module,
        producers: Sequence[StatProducer],
        *,
        scaler: torch.amp.GradScaler | None = None,
        loss_reduction: LossReduction = "mean",
        process_group: dist.ProcessGroup | None = None,
    ) -> None:
        if loss_reduction not in ("mean", "sum"):
            raise ValueError(f"invalid loss_reduction={loss_reduction!r}")
        if not producers:
            raise ValueError("attach requires at least one StatProducer")
        self.producers = tuple(producers)
        self._model = _weakref(model)
        param_order = {p: i for i, (_, p) in enumerate(model.named_parameters())}
        self.ctx = CaptureContext(
            scaler=scaler, loss_reduction=loss_reduction, param_order=param_order, process_group=process_group
        )
        self.pending: WeakValueDictionary[int, _Backward] = WeakValueDictionary()
        self._published: dict[int, tuple[_weakref[Tensor], int]] = {}
        self._leaf_maps: list[tuple[nn.Module, dict[str, nn.Parameter]]] = []
        self.handles: list[Any] = []
        for module in model.modules():
            matched = [prod for prod in self.producers if isinstance(module, prod.module_types)]
            if matched:
                leaves = dict(module.named_parameters(recurse=False))
                self._leaf_maps.append((module, leaves))
                self.handles.append(module.register_forward_hook(self._forward(matched, leaves)))
        _invalidate_observed_code(model)

    @property
    def solve_counts(self) -> dict[nn.Parameter, int]:
        return self.ctx.solve_counts

    def _forward(self, matched: Sequence[StatProducer], leaves: dict[str, nn.Parameter]) -> Any:
        def hook(module: nn.Module, args: tuple[Any, ...], output: Tensor) -> None:
            if (
                observation_paused()
                or not isinstance(output, Tensor)
                or not output.requires_grad
                or not any(p.requires_grad for p in leaves.values())
            ):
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
        for leaf in leaves.values():
            lid = id(leaf)
            if lid in capture.seen_leaves:
                continue
            capture.seen_leaves.add(lid)
            prev = self._published.get(lid)
            if prev is not None:
                g = leaf.grad
                if g is None or prev[0]() is not g or g._version != prev[1]:
                    capture.fresh_leaves.add(lid)
        with torch.no_grad():
            shared_factors: list[tuple[nn.Parameter, tuple[Any, ...]]] | None = None
            shared_ids: set[int] = set()
            shared_pairs = [
                (p, item)
                for p, item in zip(matched, saved)
                if hasattr(p, "_uses_shared_factors") and p._uses_shared_factors(module)
            ]
            if len(shared_pairs) > 1:
                extractor = _lookup_handler(_DEFAULT_FACTOR_HANDLERS, module)
                if extractor is not None:
                    shared_factors = list(extractor(module, leaves, shared_pairs[0][1], grad_output, self.ctx.scaler))
                    shared_ids = {id(p) for p, _ in shared_pairs}
            for prod, item in zip(matched, saved):
                bucket = capture.records.setdefault(id(prod), {})
                items = (
                    prod.consume_factors(shared_factors)
                    if shared_factors is not None and id(prod) in shared_ids
                    else prod.consume(module, leaves, item, grad_output, self.ctx)
                )
                for leaf, payload in items:
                    if leaf.requires_grad:
                        bucket.setdefault(leaf, []).append(payload)

    def _ended(self, capture: _Backward, task: int) -> None:
        capture.live.discard(task)
        if not capture.live:
            # FSDP may queue its finalizer from a later hook on this same output.
            torch.autograd.graph.queue_callback(lambda: self._finish(capture))

    def _refresh_leaves(self, capture: _Backward) -> None:
        """Remap leaf references if `fully_shard` replaced `nn.Parameter` objects after `observe()`."""
        remap: dict[int, nn.Parameter] = {}
        for module, leaves in self._leaf_maps:
            for name, old_leaf in list(leaves.items()):
                cur = module._parameters.get(name)
                if isinstance(cur, nn.Parameter) and cur is not old_leaf:
                    leaves[name] = cur
                    remap[id(old_leaf)] = cur
        if not remap:
            return
        model = self._model()
        if model is not None:
            self.ctx.param_order = {p: i for i, (_, p) in enumerate(model.named_parameters())}
        else:
            for old_leaf in list(self.ctx.param_order):
                cur = remap.get(id(old_leaf))
                if cur is not None:
                    self.ctx.param_order[cur] = self.ctx.param_order.pop(old_leaf)
        for old_id, cur in remap.items():
            if old_id in capture.fresh_leaves:
                capture.fresh_leaves.add(id(cur))
        for pid, bucket in capture.records.items():
            if any(id(leaf) in remap for leaf in bucket):
                updated: dict[nn.Parameter, list[Any]] = {}
                for leaf, recs in bucket.items():
                    target = remap.get(id(leaf), leaf)
                    if target.requires_grad:
                        updated.setdefault(target, []).extend(recs)
                capture.records[pid] = updated

    @torch.no_grad()
    def _finish(self, capture: _Backward) -> None:
        if not self.handles:
            return
        self._refresh_leaves(capture)
        ready: list[tuple[nn.Parameter, StatKey, Tensor]] = []
        for prod in self.producers:
            records = capture.records.get(id(prod))
            if not records:
                continue
            for leaf, value in prod.finalize(records, self.ctx).items():
                have = None if id(leaf) in capture.fresh_leaves else getattr(leaf, prod.key.name, None)
                if have is not None and not getattr(prod, "accumulates", True):
                    raise RuntimeError(
                        f"{type(prod).__name__} cannot accumulate across multiple backward passes without "
                        "calling zero_grad(); run one backward pass per optimizer step"
                    )
                ready.append((leaf, prod.key, value if have is None else have + value))
        # Publishing after all producers finish ensures a later failure never leaves partial stats.
        if self.handles:
            for leaf, key, value in ready:
                set_param_stat(leaf, key, value)
                lid = id(leaf)
                g = leaf.grad
                if g is not None:
                    self._published[lid] = (_weakref(g), g._version)
                else:
                    self._published.pop(lid, None)

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []
        self._leaf_maps.clear()
        self._published.clear()

    def __enter__(self) -> "StatsHandle":
        return self

    def __exit__(self, *args: Any) -> None:
        self.remove()


def truegrad_param_groups(
    model: nn.Module,
    *,
    producer: TrueGrad | None = None,
    truegrad_kwargs: Mapping[str, Any] | None = None,
    other_kwargs: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Split `model`'s parameters into explicit optimizer param groups: one group with
    `second_moment=TRUEGRAD` for parameters belonging to TrueGrad-supported modules (`Linear`, `Conv`,
    `Norm`, `Embedding`), and a second ordinary-second-moment group for custom/unsupported modules
    (such as HuggingFace `Conv1D`, custom `*RMSNorm`, or standalone parameters)."""
    supported_types = producer.module_types if producer is not None else tuple(TrueGrad._DEFAULT_HANDLERS)
    key = producer.key if producer is not None else TRUEGRAD
    covered: set[int] = set()
    for module in model.modules():
        if isinstance(module, supported_types):
            for p in module.parameters(recurse=False):
                if p.requires_grad:
                    covered.add(id(p))
    tg_params: list[nn.Parameter] = []
    other_params: list[nn.Parameter] = []
    seen: set[int] = set()
    for p in model.parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if id(p) in covered:
            tg_params.append(p)
        else:
            other_params.append(p)
    groups: list[dict[str, Any]] = []
    if tg_params:
        groups.append({"params": tg_params, "second_moment": key, **(dict(truegrad_kwargs) if truegrad_kwargs else {})})
    if other_params:
        groups.append({"params": other_params, "second_moment": None, **(dict(other_kwargs) if other_kwargs else {})})
    return groups


def snat_param_groups(
    model: nn.Module,
    *,
    producer: SNAT | None = None,
    truegrad: bool | TrueGrad | None = None,
    snat_kwargs: Mapping[str, Any] | None = None,
    other_kwargs: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Split `model`'s parameters into explicit optimizer param groups: one group with
    `gradient=SNAT_KEY` for parameters belonging to SNAT-supported modules (e.g. `Linear`, `Conv`,
    `Norm`), and ordinary-gradient group(s) for excluded modules (such as `nn.Embedding`).
    When `truegrad=True` (or a `TrueGrad` producer), also routes `second_moment=TRUEGRAD` only onto
    TrueGrad-supported modules so custom modules (e.g. HF `*RMSNorm` / `Conv1D`) fall back cleanly."""
    supported_types = producer.module_types if producer is not None else tuple(SNAT._DEFAULT_HANDLERS)
    key = producer.key if producer is not None else SNAT_KEY
    snat_covered: set[int] = set()
    for module in model.modules():
        if isinstance(module, supported_types):
            for p in module.parameters(recurse=False):
                if p.requires_grad:
                    snat_covered.add(id(p))
    use_tg = bool(truegrad)
    tg_types = truegrad.module_types if isinstance(truegrad, TrueGrad) else tuple(TrueGrad._DEFAULT_HANDLERS)
    tg_key = truegrad.key if isinstance(truegrad, TrueGrad) else TRUEGRAD
    tg_covered: set[int] = set()
    if use_tg:
        for module in model.modules():
            if isinstance(module, tg_types):
                for p in module.parameters(recurse=False):
                    if p.requires_grad:
                        tg_covered.add(id(p))
    snat_tg_params: list[nn.Parameter] = []
    snat_only_params: list[nn.Parameter] = []
    tg_only_params: list[nn.Parameter] = []
    other_params: list[nn.Parameter] = []
    seen: set[int] = set()
    for p in model.parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        in_snat = id(p) in snat_covered
        in_tg = use_tg and id(p) in tg_covered
        if in_snat and in_tg:
            snat_tg_params.append(p)
        elif in_snat:
            snat_only_params.append(p)
        elif in_tg:
            tg_only_params.append(p)
        else:
            other_params.append(p)
    groups: list[dict[str, Any]] = []
    if snat_tg_params:
        groups.append(
            {
                "params": snat_tg_params,
                "gradient": key,
                "second_moment": tg_key,
                **(dict(snat_kwargs) if snat_kwargs else {}),
            }
        )
    if snat_only_params:
        extra = {"second_moment": None} if use_tg else {}
        groups.append(
            {"params": snat_only_params, "gradient": key, **extra, **(dict(snat_kwargs) if snat_kwargs else {})}
        )
    if tg_only_params:
        groups.append(
            {"params": tg_only_params, "second_moment": tg_key, **(dict(other_kwargs) if other_kwargs else {})}
        )
    if other_params:
        extra = {"second_moment": None} if use_tg else {}
        groups.append({"params": other_params, **extra, **(dict(other_kwargs) if other_kwargs else {})})
    return groups


def attach(
    model: nn.Module,
    producers: Sequence[StatProducer],
    *,
    scaler: torch.amp.GradScaler | None = None,
    loss_reduction: LossReduction = "mean",
    process_group: dist.ProcessGroup | None = None,
) -> StatsHandle:
    """Attach typed backward-observation producers to `model` and return a removable handle."""
    return StatsHandle(model, producers, scaler=scaler, loss_reduction=loss_reduction, process_group=process_group)


def observe(
    model: nn.Module,
    *,
    truegrad: bool = True,
    snat: float | None = None,
    snat_abs_damping: float = 0.0,
    distributed: SNATDistributed = "global",
    loss_reduction: LossReduction = "mean",
    max_samples: int | None = None,
    scaler: torch.amp.GradScaler | None = None,
    process_group: dist.ProcessGroup | None = None,
) -> StatsHandle:
    """Convenience wrapper around `attach(...)` for `TrueGrad` and/or `SNAT`."""
    producers: list[StatProducer] = []
    if truegrad:
        producers.append(TrueGrad(distributed=distributed, loss_reduction=loss_reduction, process_group=process_group))
    if snat is not None or snat_abs_damping > 0.0:
        producers.append(
            SNAT(
                0.0 if snat is None else snat,
                abs_damping=snat_abs_damping,
                max_samples=max_samples,
                distributed=distributed,
                loss_reduction=loss_reduction,
                process_group=process_group,
            )
        )
    if not producers:
        raise ValueError("observe requires at least one of truegrad=True, snat=damping, or snat_abs_damping>0")
    return attach(model, producers, scaler=scaler, loss_reduction=loss_reduction, process_group=process_group)
