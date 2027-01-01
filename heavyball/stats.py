"""Factored backward-observation plugins (`TrueGrad`, `SNAT`, and custom `StatProducer`s).

For declared atomic sites `s = 1..S` with gradient contributions `a_s` summing to `g = sum_s a_s`:
- `TrueGrad` computes `sum_s a_s ** 2` directly via factored kernels (`D^2.T @ X^2`, cuDNN
  `conv{1,2,3}d_weight(x^2, d^2)`, `index_add_`, and elementwise norm squares).
- `SNAT` solves the damped sample-space Gram `(K + damping * tr(K) / S * I)^-1 1` (or the exact
  dual `(J^T J + damping * tr(J^T J) / S * I)^-1 (J^T 1)` when `N <= S` and `(S * N + N^2) * elem <= budget`)
  directly from compact `Factor` dataclasses and factored cross-Grams, with zero `F.unfold` and
  zero parameter-space `while_loop`.

A backward pass keeps one capture across autograd tasks (including reentrant checkpointing).
Observations are skipped inside `pause_observation()` (e.g. SAM's perturbation pass). Failed
backwards never execute the completion callback, so nothing is published. Enabled `GradScaler`
scales are removed in wide compute dtype before squaring or Gram construction/damping."""

import itertools
import math
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, Protocol
from weakref import WeakValueDictionary, ref as _weakref

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard
from torch.nn import functional as F, grad as nn_grad

from .optimizer import (
    CompileMode,
    StatKey,
    _contiguous_stride,
    _resolve_compile_mode,
    compile_step,
    local,
    observation_paused,
    safe_scale,
    set_param_stat,
    wide,
)
from .sharding import Exchange, _flat_group_name, exchange_tensors, is_shard, layout, owners, rank, world

TRUEGRAD = StatKey("sum_grad_squared", sharded=True)
SNAT_KEY = StatKey("snat", sharded=True)

_SOLVER_CACHE = 64
_EXCHANGE_CACHE = 64
_SNAT_BATCH_BUDGET = 12 * 1024 * 1024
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
    compile_mode: CompileMode | None = None
    solvers: OrderedDict[Any, Any] = field(default_factory=OrderedDict)
    exchanges: OrderedDict[Any, tuple[list[Any], Exchange]] = field(default_factory=OrderedDict)
    solve_counts: dict[nn.Parameter, int] = field(default_factory=dict)
    damping_cells: dict[torch.device, list[Any]] = field(default_factory=dict)


class StatProducer(Protocol):
    """Protocol for backward-scoped parameter statistics consumed via `@transform(..., reads=(key,))`."""

    key: StatKey
    accumulates: bool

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


@contextmanager
def _no_tf32() -> Iterator[None]:
    """Ensure IEEE fp32 matmuls inside SNAT Gram construction and solves so Grams stay PSD."""
    prev = torch.backends.cuda.matmul.allow_tf32
    if not prev:
        yield
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def _unscale(d: Tensor, dtype: torch.dtype, scaler: torch.amp.GradScaler | None) -> Tensor:
    d = d.to(dtype)
    if scaler is None or not scaler.is_enabled():
        return d
    scale = getattr(scaler, "_scale", None)
    if scale is None:
        # GradScaler leaves _scale as None until scale() runs; dividing by init_scale corrupts unscaled grads.
        return d if isinstance(scaler, torch.amp.GradScaler) else d * (1.0 / scaler.get_scale())
    return d * scale.to(device=d.device, dtype=dtype).reciprocal()


def _lookup_handler(handlers: Mapping[type[nn.Module], ModuleHandler], module: nn.Module) -> ModuleHandler | None:
    for cls in type(module).__mro__:
        if (fn := handlers.get(cls)) is not None:
            return fn
    return None


def _kwarg_args(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> tuple[Any, ...]:
    if isinstance(inp := kwargs.get("input"), Tensor):
        return (inp,)
    for val in kwargs.values():
        if isinstance(val, Tensor):
            return (val,)
    return args


def _capture_input(args: tuple[Any, ...], kwargs: Mapping[str, Any] | None = None) -> Tensor:
    eff = args if (args and isinstance(args[0], Tensor)) else (_kwarg_args(args, kwargs) if kwargs else args)
    if eff and isinstance(eff[0], Tensor):
        return eff[0].detach()
    raise ValueError("observed module forward received no Tensor input in args or kwargs")


def _resolve_pg(
    leaves: Sequence[nn.Parameter], explicit_pg: dist.ProcessGroup | None, *, global_samples: bool = False
) -> tuple[dist.ProcessGroup | None, int, int, tuple[int, ...], str | None]:
    """Resolve `(pg, group_world, group_rank, global_members, group_name)` scoped to `explicit_pg` or
    the leaves' shared `DeviceMesh` sub-mesh, falling back to `WORLD` only for non-DTensor/full-world models."""
    if explicit_pg is not None:
        members = tuple(int(r) for r in dist.get_process_group_ranks(explicit_pg))
        return explicit_pg, len(members), dist.get_rank(explicit_pg), members, explicit_pg.group_name
    if not dist.is_initialized() or world() == 1:
        return None, 1, 0, (0,), None
    meshes: dict[tuple[int, ...], Any] = {}
    has_plain = False
    for leaf in leaves:
        if not isinstance(leaf, DTensor):
            has_plain = True
            continue
        mesh = leaf.device_mesh
        meshes.setdefault(tuple(int(r) for r in mesh.mesh.flatten().tolist()), mesh)
        if global_samples and mesh.ndim > 1:
            pls = leaf.placements
            bad = not all(isinstance(p, (Shard, Replicate, _StridedShard)) for p in pls) or any(
                isinstance(p, _StridedShard) or (isinstance(p, Shard) and p.dim != 0) for p in pls
            )
            if bad:
                raise ValueError(
                    f"distributed='global' cannot flatten multi-dim DeviceMesh with placement {pls}; "
                    "pass explicit data-parallel process_group"
                )
    if len(meshes) > 1:
        raise ValueError(
            f"observed leaves span multiple DeviceMeshes ({sorted(meshes)}); "
            "pass explicit process_group or attach one observer per mesh"
        )
    if len(meshes) == 1:
        mr, mesh = next(iter(meshes.items()))
        if global_samples and mesh.ndim > 1:
            dim_names = getattr(mesh, "mesh_dim_names", None) or ()
            if any(name.lower() in ("tp", "cp", "pp", "ep") for name in dim_names):
                raise ValueError(
                    f"distributed='global' cannot flatten multi-dim DeviceMesh {dim_names} without an explicit "
                    "data-parallel process_group"
                )
            shard_dims = {
                m for lf in leaves if isinstance(lf, DTensor) for m, p in enumerate(lf.placements) if is_shard(p)
            }
            if len(shard_dims) > 1:
                raise ValueError(
                    f"distributed='global' cannot flatten multi-dim DeviceMesh sharded across dims {sorted(shard_dims)}; "
                    "pass explicit data-parallel process_group"
                )
        if sorted(mr) != list(range(world())):
            if has_plain and global_samples:
                raise ValueError(
                    "observed leaves mix plain Tensors and DTensors on a strict sub-mesh; "
                    "pass explicit process_group or attach one observer per mesh"
                )
            gname = _flat_group_name(mesh)
            pg = mesh.get_group(0) if mesh.ndim == 1 else dist.distributed_c10d._resolve_process_group(gname)
            return pg, len(mr), dist.get_rank(pg), mr, gname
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


def _reduce_param(param: nn.Parameter, value: Tensor, op: str, pg: dist.ProcessGroup | None = None) -> Tensor:
    if isinstance(param, DTensor):
        mesh = param.device_mesh
        return DTensor.from_local(value, mesh, [Partial(op)] * mesh.ndim, run_check=False).redistribute(
            mesh, param.placements
        )
    if dist.is_initialized() and (dist.get_world_size(pg) if pg is not None else world()) > 1:
        dist.all_reduce(value, op=dist.ReduceOp.AVG if op == "avg" else dist.ReduceOp.SUM, group=pg)
    return value


def _rev_pad_pairs(pairs: Sequence[tuple[int, int]]) -> tuple[int, ...]:
    # F.pad expects spatial dims in reverse order: (W_l, W_r, H_l, H_r, ...).
    return tuple(v for left, right in reversed(pairs) for v in (left, right))


def _conv_spec(module: nn.Conv1d | nn.Conv2d | nn.Conv3d) -> tuple[Any, ...]:
    dim = len(module.kernel_size)
    k = tuple(int(v) for v in module.kernel_size)
    s = tuple(int(v) for v in module.stride)
    d = tuple(int(v) for v in module.dilation)
    groups, pmode = int(module.groups), str(module.padding_mode)
    if isinstance(module.padding, str):
        if module.padding == "valid":
            padding, asym_pad = (0,) * dim, ()
        elif module.padding == "same":
            if any(v != 1 for v in s):
                raise ValueError("padding='same' is only supported with stride=1")
            pairs = [(t // 2, t - t // 2) for ki, di in zip(k, d) for t in (max(di * (ki - 1), 0),)]
            padding, asym_pad = (0,) * dim, _rev_pad_pairs(pairs)
        else:
            raise ValueError(f"unsupported conv padding={module.padding!r}")
    else:
        pad_t = tuple(int(p) for p in module.padding)
        padding, asym_pad = ((0,) * dim, _rev_pad_pairs([(p, p) for p in pad_t])) if pmode != "zeros" else (pad_t, ())
    return (dim, k, s, padding, d, groups, pmode, asym_pad)


def _pad_conv(x: Tensor, spec: tuple[Any, ...], *, full: bool = False) -> tuple[Tensor, tuple[int, ...]]:
    dim, _, _, padding, _, _, pmode, asym_pad = spec
    if asym_pad:
        return F.pad(x, asym_pad, mode="constant" if pmode == "zeros" else pmode), (0,) * dim
    if full and any(p > 0 for p in padding):
        return F.pad(x, _rev_pad_pairs([(p, p) for p in padding]), mode="constant"), (0,) * dim
    return x, padding


def _conv_weight_grad(x: Tensor, weight_shape: tuple[int, ...], d: Tensor, spec: tuple[Any, ...]) -> Tensor:
    dim, _, stride, _, dilation, groups, _, _ = spec
    x_pad, pad = _pad_conv(x, spec)
    fn = (nn_grad.conv1d_weight, nn_grad.conv2d_weight, nn_grad.conv3d_weight)[dim - 1]
    return fn(x_pad, weight_shape, d, stride=stride, padding=pad, dilation=dilation, groups=groups)


def _conv_slice(
    lead: tuple[slice, ...], offsets: tuple[int, ...], out: tuple[int, ...], stride, dilation
) -> tuple[slice, ...]:
    return (
        *lead,
        *(slice(o * dil, o * dil + sz * st, st) for o, sz, st, dil in zip(offsets, out, stride, dilation)),
        slice(None),
    )


def _conv_kernel_gram(x1: Tensor, d1: Tensor, x2: Tensor, d2: Tensor, spec: tuple[Any, ...]) -> Tensor:
    """Exact conv Gram `K_{s1, s2}` packing kernel offsets into budgeted chunks so `(S, S)` is written
    once instead of `k_vol` times (9x-27x less Gram memory traffic for 3x3 / 3x3x3 convs)."""
    dim, kernel_size, stride, _, dilation, groups, _, _ = spec
    x1_pad = _pad_conv(x1, spec, full=True)[0]
    x2_pad = x1_pad if x2 is x1 else _pad_conv(x2, spec, full=True)[0]
    out1, out2 = d1.shape[2:], d2.shape[2:]
    b1, c_out, b2, c_in = d1.shape[0], d1.shape[1], d2.shape[0], x1.shape[1]
    s1, s2 = b1 * math.prod(out1), b2 * math.prod(out2)
    same_x = x2 is x1 and out2 == out1
    if groups == 1:
        perm = (0, *range(2, 2 + dim), 1)
        D1 = d1.permute(perm).reshape(s1, c_out)
        D2 = D1 if d2 is d1 else d2.permute(perm).reshape(s2, c_out)
        x1_cl = x1_pad.permute(perm).contiguous()
        x2_cl = x1_cl if x2 is x1 else x2_pad.permute(perm).contiguous()
        lead, p1_shape, p2_shape = (slice(None),), (s1, c_in), (s2, c_in)
    else:
        c_out_g, c_in_g = c_out // groups, c_in // groups
        perm = (1, 0, *range(3, 3 + dim), 2)
        D1 = d1.view(b1, groups, c_out_g, *out1).permute(perm).reshape(groups, s1, c_out_g)
        D2 = D1 if d2 is d1 else d2.view(b2, groups, c_out_g, *out2).permute(perm).reshape(groups, s2, c_out_g)
        x1_cl = x1_pad.view(b1, groups, c_in_g, *x1_pad.shape[2:]).permute(perm).contiguous()
        x2_cl = x1_cl if x2 is x1 else x2_pad.view(b2, groups, c_in_g, *x2_pad.shape[2:]).permute(perm).contiguous()
        lead, p1_shape, p2_shape = (slice(None), slice(None)), (groups, s1, c_in_g), (groups, s2, c_in_g)
    all_offsets = tuple(itertools.product(*(range(k) for k in kernel_size)))
    per_off_bytes = (s1 if same_x else (s1 + s2)) * c_in * x1.element_size()
    chunk_k = max(1, min(len(all_offsets), _SNAT_BATCH_BUDGET // max(per_off_bytes, 1)))
    K_x: Tensor | None = None
    for start in range(0, len(all_offsets), chunk_k):
        offs = all_offsets[start : start + chunk_k]
        p1_parts = [x1_cl[_conv_slice(lead, o, out1, stride, dilation)].reshape(p1_shape) for o in offs]
        p1 = p1_parts[0] if len(p1_parts) == 1 else torch.cat(p1_parts, dim=-1)
        if same_x:
            p2 = p1
        else:
            p2_parts = [x2_cl[_conv_slice(lead, o, out2, stride, dilation)].reshape(p2_shape) for o in offs]
            p2 = p2_parts[0] if len(p2_parts) == 1 else torch.cat(p2_parts, dim=-1)
        term = p1 @ p2.mT
        K_x = term if K_x is None else K_x + term
    assert K_x is not None
    gram = (D1 @ D2.mT) * K_x
    return gram if groups == 1 else gram.sum(0)


# ---- Typed per-site gradient factors (consumed by both TrueGrad and SNAT)


class Factor(Protocol):
    """Compact per-site gradient factor; `tensors[-1]` is always the gradient tensor `d`."""

    kind: ClassVar[str]

    @property
    def meta(self) -> Any: ...
    @property
    def sample_count(self) -> int: ...
    @property
    def tensors(self) -> tuple[Tensor, ...]: ...
    @property
    def elem_size(self) -> int: ...
    def join(self, tensors: Sequence[Tensor]) -> "Factor": ...
    def sum_squares(self, shape: tuple[int, ...]) -> tuple[Tensor, int]: ...
    def scale(self) -> Tensor: ...
    def balance(self, shared_scale: Tensor | None = None) -> tuple["Factor", Tensor]: ...
    def gram(self, other: "Factor") -> Tensor: ...
    def lift(self, alpha: Tensor, shape: tuple[int, ...]) -> Tensor: ...
    def materialize(self, shape: tuple[int, ...]) -> Tensor: ...


def _balance_pair(
    x: Tensor, d: Tensor, x_dims: tuple[int, ...], d_dim: int | tuple[int, ...], shared_scale: Tensor | None
) -> tuple[Tensor, Tensor, Tensor]:
    xs = x.abs().amax(dim=x_dims, keepdim=True)
    ds = d.abs().amax(dim=d_dim, keepdim=True)
    # Only maxima from the same sample bound an actual outer-product coordinate.
    products = xs * ds
    scale = products.amax() if shared_scale is None else shared_scale
    return x / safe_scale(xs), (d / safe_scale(ds)) * (products / safe_scale(scale)), scale


class _BaseFactor:
    __slots__ = ()
    kind: ClassVar[str]
    d: Tensor

    @property
    def meta(self) -> Any:
        return None

    @property
    def sample_count(self) -> int:
        return int(self.d.shape[0])

    @property
    def tensors(self) -> tuple[Tensor, ...]:
        return (self.d,)

    @property
    def elem_size(self) -> int:
        return self.d.element_size()

    @classmethod
    def _from_tensors(cls, tensors: Sequence[Tensor], meta: Any) -> Any:
        return cls(*tensors) if meta is None else cls(*tensors, meta)

    def join(self, tensors: Sequence[Tensor]) -> Any:
        return self._from_tensors(tensors, self.meta)

    def scale(self) -> Tensor:
        return self.d.abs().amax()

    def balance(self, shared_scale: Tensor | None = None) -> tuple[Any, Tensor]:
        scale = self.d.abs().amax() if shared_scale is None else shared_scale
        return self.join((*self.tensors[:-1], self.d / safe_scale(scale))), scale

    def gram(self, other: Factor) -> Tensor:
        raise ValueError(f"unsupported SNAT cross-Gram factor pair ({self.kind!r}, {other.kind!r})")

    def lift(self, alpha: Tensor, shape: tuple[int, ...]) -> Tensor:
        raise ValueError(f"SNAT does not support {type(self).__name__} lift")

    def materialize(self, shape: tuple[int, ...]) -> Tensor:
        raise ValueError(f"SNAT does not support {type(self).__name__} materialize")


@dataclass(frozen=True, slots=True)
class OuterFactor(_BaseFactor):
    """Rank-1 per-site outer-product factor `a_s = d_s @ x_s^T` (e.g. `nn.Linear.weight`)."""

    x: Tensor
    d: Tensor
    kind: ClassVar[str] = "outer"

    @property
    def tensors(self) -> tuple[Tensor, ...]:
        return (self.x, self.d)

    def sum_squares(self, shape: tuple[int, ...]) -> tuple[Tensor, int]:
        if self.d.numel() == 0 or self.x.numel() == 0:
            return torch.zeros(shape, dtype=self.d.dtype, device=self.d.device), 0
        sd, sx = safe_scale(self.d.abs().amax()), safe_scale(self.x.abs().amax())
        # Keep (sd * sx) paired before squaring so balanced extreme scales (e.g. 1e20 * 1e-20) stay finite.
        return ((self.d / sd).square().T @ (self.x / sx).square()) * (sd * sx).square(), self.sample_count

    def scale(self) -> Tensor:
        return (self.x.abs().amax(1) * self.d.abs().amax(1)).amax()

    def balance(self, shared_scale: Tensor | None = None) -> tuple["OuterFactor", Tensor]:
        xb, db, scale = _balance_pair(self.x, self.d, (1,), 1, shared_scale)
        return OuterFactor(xb, db), scale

    def gram(self, other: Factor) -> Tensor:
        if not isinstance(other, OuterFactor):
            return super().gram(other)
        return (self.x @ other.x.mT) * (self.d @ other.d.mT)

    def lift(self, alpha: Tensor, shape: tuple[int, ...]) -> Tensor:
        return ((self.d * alpha[:, None]).T @ self.x).view(shape)

    def materialize(self, shape: tuple[int, ...]) -> Tensor:
        return (self.d[:, :, None] * self.x[:, None, :]).reshape(self.x.shape[0], -1)


@dataclass(frozen=True, slots=True)
class ConvFactor(_BaseFactor):
    """Factored convolutional weight gradient `conv{1,2,3}d_weight(x, d, spec)`."""

    x: Tensor
    d: Tensor
    spec: tuple[Any, ...]
    kind: ClassVar[str] = "conv"

    @property
    def meta(self) -> Any:
        return self.spec

    @property
    def sample_count(self) -> int:
        return int(self.d.shape[0] * math.prod(self.d.shape[2:]))

    @property
    def tensors(self) -> tuple[Tensor, ...]:
        return (self.x, self.d)

    def sum_squares(self, shape: tuple[int, ...]) -> tuple[Tensor, int]:
        if self.d.numel() == 0 or self.x.numel() == 0:
            return torch.zeros(shape, dtype=self.d.dtype, device=self.d.device), 0
        sd, sx = safe_scale(self.d.abs().amax()), safe_scale(self.x.abs().amax())
        return _conv_weight_grad((self.x / sx).square(), shape, (self.d / sd).square(), self.spec) * (
            sd * sx
        ).square(), self.sample_count

    def scale(self) -> Tensor:
        xs, ds = self.x.abs().amax(dim=tuple(range(1, self.x.ndim))), self.d.abs().amax(dim=1)
        return (xs.view((xs.shape[0],) + (1,) * (ds.ndim - 1)) * ds).amax()

    def balance(self, shared_scale: Tensor | None = None) -> tuple["ConvFactor", Tensor]:
        xb, db, scale = _balance_pair(self.x, self.d, tuple(range(1, self.x.ndim)), 1, shared_scale)
        return ConvFactor(xb, db, self.spec), scale

    def gram(self, other: Factor) -> Tensor:
        if not isinstance(other, ConvFactor):
            return super().gram(other)
        if self.spec != other.spec:
            raise ValueError("cannot form SNAT cross-Gram between conv uses with different geometry")
        return _conv_kernel_gram(self.x, self.d, other.x, other.d, self.spec)

    def lift(self, alpha: Tensor, shape: tuple[int, ...]) -> Tensor:
        return _conv_weight_grad(self.x, shape, self.d * alpha.view(self.d.shape[0], 1, *self.d.shape[2:]), self.spec)

    def materialize(self, shape: tuple[int, ...]) -> Tensor:
        dim, kernel_size, stride, _, dilation, groups, _, _ = self.spec
        x_pad, out_sp = _pad_conv(self.x, self.spec, full=True)[0], self.d.shape[2:]
        B, c_out, c_in = self.d.shape[0], self.d.shape[1], self.x.shape[1]
        c_out_g, c_in_g, S = c_out // groups, c_in // groups, B * math.prod(out_sp)
        perm_d = (0, *range(2, 2 + dim), 1)
        D_flat = self.d.permute(perm_d).reshape(S, groups, c_out_g)
        patches = [
            x_pad[
                (
                    slice(None),
                    slice(None),
                    *(slice(o * dil, o * dil + sz * st, st) for o, sz, st, dil in zip(offs, out_sp, stride, dilation)),
                )
            ]
            .permute(perm_d)
            .reshape(S, groups, c_in_g)
            for offs in itertools.product(*(range(k) for k in kernel_size))
        ]
        X_patch = torch.stack(patches, dim=-1)
        return (D_flat[:, :, :, None, None] * X_patch[:, :, None, :, :]).reshape(S, -1)


@dataclass(frozen=True, slots=True)
class GatherFactor(_BaseFactor):
    """Row-scatter gradient factor for `nn.Embedding.weight` (`TrueGrad` only)."""

    idx: Tensor
    d: Tensor
    kind: ClassVar[str] = "gather"

    @property
    def tensors(self) -> tuple[Tensor, ...]:
        return (self.idx, self.d)

    def sum_squares(self, shape: tuple[int, ...]) -> tuple[Tensor, int]:
        if self.d.numel() == 0 or self.idx.numel() == 0:
            return torch.zeros(shape, dtype=self.d.dtype, device=self.d.device), 0
        sd = safe_scale(self.d.abs().amax())
        out = torch.zeros(shape, dtype=self.d.dtype, device=self.d.device).index_add_(
            0, self.idx, (self.d / sd).square()
        )
        return out * sd.square(), self.sample_count


@dataclass(frozen=True, slots=True)
class SingleFactor(_BaseFactor):
    """Explicit per-site gradient matrix `d` of shape `(S, N)` (biases, norm weights, custom leaves)."""

    d: Tensor
    kind: ClassVar[str] = "single"

    def sum_squares(self, shape: tuple[int, ...]) -> tuple[Tensor, int]:
        if self.d.numel() == 0:
            return torch.zeros(shape, dtype=self.d.dtype, device=self.d.device), 0
        sd = safe_scale(self.d.abs().amax())
        return ((self.d / sd).square().sum(0) * sd.square()).view(shape), self.sample_count

    def gram(self, other: Factor) -> Tensor:
        return self.d @ other.d.mT if isinstance(other, SingleFactor) else super().gram(other)

    def lift(self, alpha: Tensor, shape: tuple[int, ...]) -> Tensor:
        return (alpha @ self.d).view(shape)

    def materialize(self, shape: tuple[int, ...]) -> Tensor:
        return self.d


_FACTOR_TYPES = (OuterFactor, ConvFactor, GatherFactor, SingleFactor)


# ---- Shared built-in module factor extractors (consumed by both TrueGrad and SNAT)


def _resolve_affine_dtype(
    leaves: Mapping[str, nn.Parameter],
) -> tuple[nn.Parameter | None, nn.Parameter | None, bool, bool, torch.dtype]:
    weight, bias = leaves.get("weight"), leaves.get("bias")
    w_need = weight is not None and weight.requires_grad
    b_need = bias is not None and bias.requires_grad
    if not w_need and not b_need:
        return weight, bias, False, False, torch.float32
    ref = weight if w_need else bias
    assert ref is not None
    dtype = wide(ref.dtype)
    if w_need and b_need:
        assert bias is not None
        dtype = torch.promote_types(dtype, wide(bias.dtype))
    return weight, bias, w_need, b_need, dtype


def _batchnorm_normed(
    module: nn.BatchNorm1d | nn.BatchNorm2d | nn.BatchNorm3d, x: Tensor, dtype: torch.dtype
) -> Tensor:
    use_batch = module.training or not module.track_running_stats
    rm = None if (use_batch or module.running_mean is None) else module.running_mean.to(dtype)
    rv = None if (use_batch or module.running_var is None) else module.running_var.to(dtype)
    return F.batch_norm(x.to(dtype), rm, rv, None, None, training=use_batch, momentum=0.0, eps=module.eps)


def _extract_linear(module, leaves, x, d, scaler):
    weight, bias, w_need, b_need, dtype = _resolve_affine_dtype(leaves)
    if w_need or b_need:
        D = _unscale(d.reshape(-1, module.out_features), dtype, scaler)
        if w_need:
            yield weight, OuterFactor(x.reshape(-1, module.in_features).to(dtype), D)
        if b_need:
            yield bias, SingleFactor(D)


def _extract_conv(module, leaves, x, d, scaler):
    weight, bias, w_need, b_need, dtype = _resolve_affine_dtype(leaves)
    if not w_need and not b_need:
        return
    spec = _conv_spec(module)
    if x.ndim == spec[0] + 1:
        x, d = x.unsqueeze(0), d.unsqueeze(0)
    dw = _unscale(d, dtype, scaler)
    if w_need:
        yield weight, ConvFactor(x.to(dtype), dw, spec)
    if b_need:
        yield bias, SingleFactor(dw.permute(0, *range(2, 2 + spec[0]), 1).reshape(-1, module.out_channels))


def _extract_embedding(module, leaves, x, d, scaler):
    weight = leaves.get("weight")
    if weight is None or not weight.requires_grad:
        return
    idx, D = x.reshape(-1), _unscale(d.reshape(-1, weight.shape[1]), wide(weight.dtype), scaler)
    if module.padding_idx is not None:
        D = torch.where((idx == module.padding_idx)[:, None], torch.zeros_like(D), D)
    yield weight, GatherFactor(idx, D)


def _extract_norm(module, leaves, x, d, scaler):
    weight, bias, w_need, b_need, dtype = _resolve_affine_dtype(leaves)
    if not w_need and not b_need:
        return
    ref = weight if w_need else bias
    assert ref is not None
    width = ref.numel()
    D = _unscale(d.reshape(-1, width), dtype, scaler)
    if w_need:
        xw = x.to(dtype)
        normed = (
            F.layer_norm(xw, module.normalized_shape, eps=module.eps)
            if isinstance(module, nn.LayerNorm)
            else F.rms_norm(xw, module.normalized_shape, eps=module.eps)
        )
        yield weight, SingleFactor(D * normed.reshape(-1, width))
    if b_need:
        yield bias, SingleFactor(D)


def _extract_channel_norm(module, leaves, x, d, scaler, *, batch_norm: bool):
    weight, bias, w_need, b_need, dtype = _resolve_affine_dtype(leaves)
    if not w_need and not b_need:
        return
    ref = weight if w_need else bias
    assert ref is not None
    dw = _unscale(d, dtype, scaler)
    perm, ch = (0, *range(2, dw.ndim), 1), ref.numel()
    D = dw.permute(perm).reshape(-1, ch)
    if w_need:
        normed = (
            _batchnorm_normed(module, x, dtype)
            if batch_norm
            else F.group_norm(x.to(dtype), module.num_groups, None, None, eps=module.eps)
        )
        yield weight, SingleFactor(D * normed.permute(perm).reshape(-1, ch))
    if b_need:
        yield bias, SingleFactor(D)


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


class _FactoredProducer:
    """Shared registration, MRO lookup, input capture, and factor-sharing base for `TrueGrad` and `SNAT`."""

    key: StatKey
    accumulates: bool
    _DEFAULT_HANDLERS: dict[type[nn.Module], ModuleHandler]

    def _init_producer(
        self,
        *,
        distributed: SNATDistributed,
        loss_reduction: LossReduction | None,
        process_group: dist.ProcessGroup | None,
        handlers: Mapping[type[nn.Module], ModuleHandler] | None,
    ) -> None:
        if distributed not in ("global", "local"):
            raise ValueError(f"invalid distributed={distributed!r}")
        if loss_reduction is not None and loss_reduction not in ("mean", "sum"):
            raise ValueError(f"invalid loss_reduction={loss_reduction!r}")
        self.distributed, self.loss_reduction, self.process_group = distributed, loss_reduction, process_group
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

    def capture(
        self, module: nn.Module, args: tuple[Any, ...], output: Tensor, kwargs: Mapping[str, Any] | None = None
    ) -> Tensor:
        return _capture_input(args, kwargs)

    def factor_extractor(self, module: nn.Module) -> ModuleHandler | None:
        return _lookup_handler(self._handlers, module)

    def consume_factors(self, extracted: Sequence[tuple[nn.Parameter, Factor]]) -> Iterable[tuple[nn.Parameter, Any]]:
        return extracted

    def consume(
        self,
        module: nn.Module,
        leaves: Mapping[str, nn.Parameter],
        saved: Tensor,
        grad_output: Tensor,
        ctx: CaptureContext,
    ) -> Iterable[tuple[nn.Parameter, Any]]:
        handler = _lookup_handler(self._handlers, module)
        return (
            ()
            if handler is None
            else self.consume_factors(list(handler(module, leaves, saved, grad_output, ctx.scaler)))
        )


class TrueGrad(_FactoredProducer):
    """Fast factored per-site sum of squared gradients (`param.sum_grad_squared`).

    Extensible via `TrueGrad.register_default(module_cls, handler)` or per-instance `handlers=` / `.register()`.
    Handlers may yield `(param, Factor)` (automatically shared with `SNAT`) or `(param, (stat, count))`."""

    key: StatKey = TRUEGRAD
    accumulates: bool = True
    _DEFAULT_HANDLERS: dict[type[nn.Module], ModuleHandler] = dict(_DEFAULT_FACTOR_HANDLERS)

    def __init__(
        self,
        *,
        distributed: SNATDistributed = "global",
        loss_reduction: LossReduction | None = None,
        process_group: dist.ProcessGroup | None = None,
        handlers: Mapping[type[nn.Module], ModuleHandler] | None = None,
    ) -> None:
        self._init_producer(
            distributed=distributed, loss_reduction=loss_reduction, process_group=process_group, handlers=handlers
        )

    def consume_factors(
        self, extracted: Sequence[tuple[nn.Parameter, Any]]
    ) -> Iterable[tuple[nn.Parameter, tuple[Tensor, int]]]:
        for param, payload in extracted:
            yield param, payload.sum_squares(tuple(param.shape)) if isinstance(payload, _FACTOR_TYPES) else payload

    def finalize(
        self, leaf_records: Mapping[nn.Parameter, list[tuple[Tensor, int]]], ctx: CaptureContext
    ) -> dict[nn.Parameter, Tensor]:
        reduction = self.loss_reduction or ctx.loss_reduction
        ordered = sorted(leaf_records, key=lambda p: ctx.param_order[p])
        if not ordered:
            return {}
        pg, g_world, g_rank, _, _ = _resolve_pg(
            ordered, self.process_group or ctx.process_group, global_samples=(self.distributed == "global")
        )
        scales_gpu: Tensor | None = None
        if self.distributed == "global" and reduction == "mean" and g_world > 1:
            gathered = _gather_counts_gpu(
                [sum(r[1] for r in leaf_records[lf]) for lf in ordered], leaf_records[ordered[0]][0][0].device, pg
            )
            total_n = gathered.sum(0)
            scales_gpu = torch.where(
                total_n > 0, (gathered[g_rank].to(torch.float64) / total_n.clamp_min(1).to(torch.float64)).square(), 0.0
            )
        out: dict[nn.Parameter, Tensor] = {}
        for idx, leaf in enumerate(ordered):
            recs = leaf_records[leaf]
            total = recs[0][0] if len(recs) == 1 else sum((r[0] for r in recs[1:]), recs[0][0])
            if self.distributed == "local":
                out[leaf] = _reduce_param(leaf, total, "avg", pg)
            else:
                out[leaf] = _reduce_param(
                    leaf, total * scales_gpu[idx].to(total.dtype) if scales_gpu is not None else total, "sum", pg
                )
        return out


# ---- Fast factored / dual / cross-Gram SNAT solver (zero F.unfold, zero while_loop)


def _damped_solve_batch(
    A: Tensor, rhs: Tensor, scale: Tensor, S: int, damping: Tensor, abs_damping: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Solve `(s^2 * A + (damping * tr(s^2 * A) / S + abs_damping) * I) x = s * rhs` via Cholesky
    with overflow/underflow-free rescaling `s_eff = max(s, sqrt(abs_damping))`."""
    K = A.shape[-1]
    if S == 0 or K == 0:
        z = torch.zeros(A.shape[0], dtype=A.dtype, device=A.device)
        return torch.zeros_like(rhs), z, z, torch.ones(A.shape[0], dtype=torch.bool, device=A.device)
    finite = torch.isfinite(A).flatten(1).all(1) & torch.isfinite(scale)
    sa = torch.where(finite[:, None, None], A, torch.zeros_like(A))
    safe_A = 0.5 * (sa + sa.mT)
    safe_s = torch.where(finite, scale, torch.ones_like(scale))
    s_64 = safe_s.to(torch.float64)
    # Branchless on 0-d fp64 tensors so damping updates never recompile under fullgraph=True.
    abs_sqrt = torch.sqrt(abs_damping.to(torch.float64).clamp_min(0.0))
    s_eff_64 = torch.maximum(s_64, abs_sqrt)
    s_eff_safe = safe_scale(s_eff_64)
    inv_gamma_64 = torch.where(s_eff_64 > 0, s_64 / s_eff_safe, torch.zeros_like(s_64))
    abs_ratio = torch.where(s_eff_64 > 0, abs_sqrt / s_eff_safe, torch.zeros_like(s_64))
    A_eff = safe_A * (inv_gamma_64 * inv_gamma_64).to(A.dtype)[:, None, None]
    # Divide trace by S (not K) because tr(J^T J) == tr(J J^T) in the primal damping definition.
    raw_ridge = damping.to(A.dtype) * (A_eff.diagonal(dim1=-2, dim2=-1).sum(-1) / S) + (abs_ratio * abs_ratio).to(
        A.dtype
    )
    ok_sys = finite & (safe_s > 0) & (raw_ridge > 0)
    A_sys = torch.where(ok_sys[:, None, None], A_eff, torch.zeros_like(A_eff))
    rhs_sys = torch.where(ok_sys[:, None], rhs, torch.zeros_like(rhs))
    ridge = torch.where(ok_sys, raw_ridge, torch.ones_like(raw_ridge))
    L, info = torch.linalg.cholesky_ex(
        A_sys + ridge[:, None, None] * torch.eye(K, dtype=A.dtype, device=A.device).unsqueeze(0)
    )
    sol = torch.cholesky_solve(rhs_sys.unsqueeze(-1), L).squeeze(-1)
    return sol, inv_gamma_64.to(A.dtype), s_eff_64.to(A.dtype), finite & (info == 0)


def _finalize_damped_solve(out: Tensor, inv_g: Tensor, s_eff: Tensor, finite: Tensor) -> Tensor:
    while inv_g.ndim < out.ndim:
        inv_g, s_eff, finite = inv_g.unsqueeze(-1), s_eff.unsqueeze(-1), finite.unsqueeze(-1)
    scaled = (out * inv_g) / safe_scale(s_eff)
    return torch.where(finite, scaled, torch.full_like(scaled, float("nan")))


def _balance_outer_batch(X_b: Tensor, D_b: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    xs, ds = X_b.abs().amax(dim=2, keepdim=True), D_b.abs().amax(dim=2, keepdim=True)
    products = xs * ds
    scale = products.amax(dim=(1, 2))
    return X_b / safe_scale(xs), (D_b / safe_scale(ds)) * (products / safe_scale(scale[:, None, None])), scale


def _dual_solve_single_batch(
    J_b: Tensor, damping: Tensor, abs_damping: Tensor, outer_scale: Tensor | None = None
) -> Tensor:
    scale = J_b.abs().amax(dim=(1, 2))
    Js = J_b / safe_scale(scale[:, None, None])
    sol, inv_g, s_eff, finite = _damped_solve_batch(
        torch.bmm(Js.mT, Js),
        Js.sum(1),
        scale if outer_scale is None else scale * outer_scale,
        J_b.shape[1],
        damping,
        abs_damping,
    )
    return _finalize_damped_solve(sol, inv_g, s_eff, finite)


def _dual_solve(
    J: Tensor, shape: tuple[int, ...], damping: Tensor, abs_damping: Tensor, outer_scale: Tensor | None = None
) -> Tensor:
    return _dual_solve_single_batch(
        J.unsqueeze(0), damping, abs_damping, None if outer_scale is None else outer_scale.reshape(1)
    ).view(shape)


def _dual_solve_outer_batch(X_b: Tensor, D_b: Tensor, damping: Tensor, abs_damping: Tensor) -> Tensor:
    Xb, Db, scale = _balance_outer_batch(X_b, D_b)
    J_b = (Db[:, :, :, None] * Xb[:, :, None, :]).reshape(X_b.shape[0], X_b.shape[1], -1)
    out = _dual_solve_single_batch(J_b, damping, abs_damping, scale)
    return torch.where(torch.isfinite(scale)[:, None], out, torch.full_like(out, float("nan")))


def _outer_solve_batch(X_b: Tensor, D_b: Tensor, damping: Tensor, abs_damping: Tensor) -> Tensor:
    Xb, Db, scale = _balance_outer_batch(X_b, D_b)
    K = torch.bmm(Xb, Xb.mT) * torch.bmm(Db, Db.mT)
    alpha, inv_g, s_eff, finite = _damped_solve_batch(
        K, K.new_ones(K.shape[:2]), scale, K.shape[1], damping, abs_damping
    )
    return _finalize_damped_solve(torch.bmm((Db * alpha[:, :, None]).mT, Xb), inv_g, s_eff, finite)


def _single_primal_solve_batch(J_b: Tensor, damping: Tensor, abs_damping: Tensor) -> Tensor:
    scale = J_b.abs().amax(dim=(1, 2))
    Jb = J_b / safe_scale(scale[:, None, None])
    K = torch.bmm(Jb, Jb.mT)
    alpha, inv_g, s_eff, finite = _damped_solve_batch(
        K, K.new_ones(K.shape[:2]), scale, K.shape[1], damping, abs_damping
    )
    return _finalize_damped_solve(torch.bmm(alpha[:, None, :], Jb).squeeze(1), inv_g, s_eff, finite)


def _use_dual(n_el: int, s_count: int, elem: int, *, budget: int = _SNAT_BATCH_BUDGET) -> bool:
    return n_el <= s_count and (s_count * n_el + n_el * n_el) * elem <= budget


def _shared_factor_scale(factors: Sequence[Factor]) -> Tensor:
    scale = factors[0].scale()
    for f in factors[1:]:
        scale = torch.maximum(scale, f.scale())
    return scale


def _build_primal_gram(factors: Sequence[Factor]) -> tuple[list[Factor], Tensor, Tensor]:
    if len(factors) == 1:
        balanced, scale = factors[0].balance()
        return [balanced], balanced.gram(balanced), scale
    scale = _shared_factor_scale(factors)
    sf = [f.balance(scale)[0] for f in factors]
    K = sf[0].gram(sf[0])
    for u in range(1, len(sf)):
        K = K + sf[u].gram(sf[u])
    for u in range(len(sf)):
        for v in range(u + 1, len(sf)):
            cross = sf[u].gram(sf[v])
            K = K + cross + cross.mT
    return sf, K, scale


def _snat_direction_impl(
    factors: Sequence[Factor], shape: tuple[int, ...], damping: Tensor, abs_damping: Tensor
) -> Tensor:
    f0 = factors[0]
    S = f0.sample_count
    if S == 0:
        return torch.zeros(shape, dtype=f0.tensors[-1].dtype, device=f0.tensors[-1].device)
    if _use_dual(math.prod(shape), S, f0.elem_size):
        if len(factors) == 1 and isinstance(f0, SingleFactor):
            return _dual_solve(f0.d, shape, damping, abs_damping)
        if len(factors) > 1 or isinstance(f0, (OuterFactor, ConvFactor)):
            scale = f0.scale() if len(factors) == 1 else _shared_factor_scale(factors)
            scaled = [f.balance(scale)[0] for f in factors]
            J = scaled[0].materialize(shape)
            for f in scaled[1:]:
                J = J + f.materialize(shape)
            out = _dual_solve(J, shape, damping, abs_damping, scale)
            return torch.where(torch.isfinite(scale), out, torch.full_like(out, float("nan")))
    scaled_factors, K, scale = _build_primal_gram(factors)
    alpha_b, inv_g_b, s_eff_b, finite_b = _damped_solve_batch(
        K.unsqueeze(0), K.new_ones((1, S)), scale.reshape(1), S, damping, abs_damping
    )
    out = scaled_factors[0].lift(alpha_b[0], shape)
    for f in scaled_factors[1:]:
        out = out + f.lift(alpha_b[0], shape)
    return _finalize_damped_solve(out, inv_g_b[0], s_eff_b[0], finite_b[0])


def _make_single_solver(specs: tuple[tuple[type[Any], Any, int], ...], shape: tuple[int, ...]) -> Callable[..., Tensor]:
    def _run(flat_tensors: tuple[Tensor, ...], damping_t: Tensor, abs_damping_t: Tensor) -> Tensor:
        factors: list[Factor] = []
        pos = 0
        for cls, meta, n_t in specs:
            factors.append(cls._from_tensors(flat_tensors[pos : pos + n_t], meta))
            pos += n_t
        return _snat_direction_impl(factors, shape, damping_t, abs_damping_t)

    return _run


def snat_direction(
    factors: Sequence[Factor], shape: tuple[int, ...], damping: float | Tensor, abs_damping: float | Tensor = 0.0
) -> Tensor:
    """Compute the exact damped SNAT direction from `Factor` objects in IEEE fp32 (no TF32 truncation)."""
    dev = factors[0].tensors[-1].device
    d_t = damping if isinstance(damping, Tensor) else torch.tensor(damping, dtype=torch.float64, device=dev)
    ad_t = (
        abs_damping if isinstance(abs_damping, Tensor) else torch.tensor(abs_damping, dtype=torch.float64, device=dev)
    )
    with _no_tf32():
        return _snat_direction_impl(factors, shape, d_t, ad_t)


def _global_scale(counts: Sequence[int], pos: int, reduction: LossReduction) -> float:
    total = sum(counts)
    return (counts[pos] / total) if (reduction == "mean" and total > 0) else 1.0


class SNAT(_FactoredProducer):
    """Fast factored sample-space damped natural-gradient direction (`param.snat`).

    Uses primal factored Grams, exact dual solves within budget, and owner-sharded single-solve cross-rank
    exchange via `sharding.exchange_tensors` / `Exchange`. Supports relative (`damping * tr(K) / S`) and
    absolute (`abs_damping`) regularization. Excludes `nn.Embedding` and parameters tied across supported
    and unsupported modules so they retain full `param.grad` (use `snat_param_groups` / `handle.param_groups`).
    Extensible via `SNAT.register_default(module_cls, handler)` or per-instance `handlers=` / `.register()`."""

    key: StatKey = SNAT_KEY
    accumulates: bool = False
    _DEFAULT_HANDLERS: dict[type[nn.Module], ModuleHandler] = dict(_SHARED_FACTOR_HANDLERS)

    def __init__(
        self,
        damping: float = 1e-2,
        *,
        abs_damping: float = 0.0,
        max_samples: int | None = None,
        distributed: SNATDistributed = "global",
        loss_reduction: LossReduction | None = None,
        process_group: dist.ProcessGroup | None = None,
        compile_mode: CompileMode | None = None,
        handlers: Mapping[type[nn.Module], ModuleHandler] | None = None,
    ) -> None:
        if not math.isfinite(damping) or damping < 0.0:
            raise ValueError(f"invalid damping={damping!r}: must be finite and >= 0")
        if not math.isfinite(abs_damping) or abs_damping < 0.0:
            raise ValueError(f"invalid abs_damping={abs_damping!r}: must be finite and >= 0")
        if damping == 0.0 and abs_damping == 0.0:
            raise ValueError("SNAT requires damping > 0 or abs_damping > 0")
        if max_samples is not None and max_samples < 1:
            raise ValueError(f"invalid max_samples={max_samples!r}: must be >= 1")
        self.damping, self.abs_damping = float(damping), float(abs_damping)
        self.max_samples = None if max_samples is None else int(max_samples)
        self.compile_mode = None if compile_mode is None else _resolve_compile_mode(compile_mode)
        self._init_producer(
            distributed=distributed, loss_reduction=loss_reduction, process_group=process_group, handlers=handlers
        )

    def _damping_tensors(self, device: torch.device, ctx: CaptureContext) -> tuple[Tensor, Tensor]:
        entry = ctx.damping_cells.get(device)
        if entry is None:
            entry = ctx.damping_cells[device] = [
                torch.tensor(self.damping, dtype=torch.float64, device=device),
                self.damping,
                torch.tensor(self.abs_damping, dtype=torch.float64, device=device),
                self.abs_damping,
            ]
        else:
            for idx, val in ((0, self.damping), (2, self.abs_damping)):
                if entry[idx + 1] != val:
                    entry[idx].fill_(val)
                    entry[idx + 1] = val
        return entry[0], entry[2]

    def _cached_fn(self, key: Any, fn: Callable[..., Any], ctx: CaptureContext) -> Callable[..., Any]:
        mode = _resolve_compile_mode(self.compile_mode if self.compile_mode is not None else ctx.compile_mode)
        cache_key = (mode, key)
        if (compiled := ctx.solvers.get(cache_key)) is None:
            # ATen cuBLAS GEMM without combo kernels avoids Triton bmm max-autotune compile blowup.
            compiled = ctx.solvers[cache_key] = compile_step(fn, mode=mode, combo=False, aten_gemm=True)
            if len(ctx.solvers) > _SOLVER_CACHE:
                ctx.solvers.popitem(last=False)
        else:
            ctx.solvers.move_to_end(cache_key)
        return compiled

    def _validate_factors(self, leaf: nn.Parameter, factors: Sequence[Factor]) -> int:
        counts = {f.sample_count for f in factors}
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

    def _solve(self, leaf: nn.Parameter, factors: Sequence[Factor], ctx: CaptureContext) -> Tensor:
        s_count, shape = self._validate_factors(leaf, factors), tuple(leaf.shape)
        if s_count == 0:
            t_last = factors[0].tensors[-1]
            ctx.solve_counts[leaf] = ctx.solve_counts.get(leaf, 0) + 1
            return torch.zeros(shape, dtype=t_last.dtype, device=t_last.device)
        specs = tuple((type(f), f.meta, len(f.tensors)) for f in factors)
        flat_tensors = tuple(t for f in factors for t in f.tensors)
        spec_key = tuple(
            (f.kind, f.meta, tuple((t.shape, t.dtype, t.device, t.stride()) for t in f.tensors)) for f in factors
        )
        solve = self._cached_fn((shape, spec_key), _make_single_solver(specs, shape), ctx)
        d_t, ad_t = self._damping_tensors(flat_tensors[-1].device, ctx)
        with _no_tf32():
            res = solve(flat_tensors, d_t, ad_t)
        ctx.solve_counts[leaf] = ctx.solve_counts.get(leaf, 0) + 1
        return res

    def _solve_many(
        self, items: Sequence[tuple[nn.Parameter, Sequence[Factor]]], ctx: CaptureContext
    ) -> dict[nn.Parameter, Tensor]:
        if not items:
            return {}
        counts = [self._validate_factors(leaf, factors) for leaf, factors in items]
        if len(items) == 1:
            return {items[0][0]: self._solve(items[0][0], items[0][1], ctx)}
        out: dict[nn.Parameter, Tensor] = {}
        buckets: dict[Any, list[tuple[nn.Parameter, Factor]]] = {}
        leftover: list[tuple[nn.Parameter, Sequence[Factor]]] = []
        for (leaf, factors), s_count in zip(items, counts):
            shape = tuple(leaf.shape)
            if s_count == 0:
                t_last = factors[0].tensors[-1]
                out[leaf] = torch.zeros(shape, dtype=t_last.dtype, device=t_last.device)
                ctx.solve_counts[leaf] = ctx.solve_counts.get(leaf, 0) + 1
                continue
            f0 = factors[0]
            if len(factors) == 1 and isinstance(f0, (SingleFactor, OuterFactor)):
                mode = "dual" if _use_dual(math.prod(shape), s_count, f0.elem_size) else "primal"
                bkey = (mode, f0.kind, shape, s_count, tuple((tuple(t.shape), t.dtype, t.device) for t in f0.tensors))
                buckets.setdefault(bkey, []).append((leaf, f0))
            else:
                leftover.append((leaf, factors))
        with _no_tf32():
            for (mode, kind, shape, s_count, tspecs), group in buckets.items():
                if len(group) == 1:
                    leftover.append((group[0][0], [group[0][1]]))
                    continue
                dt, dev = tspecs[-1][1], tspecs[-1][2]
                elem = torch.empty((), dtype=dt, device="meta").element_size()
                n_el = math.prod(shape)
                in_bytes = sum(
                    math.prod(sh) * torch.empty((), dtype=dt_t, device="meta").element_size() for sh, dt_t, _ in tspecs
                )
                cost_per = (
                    (2 * s_count * n_el + 4 * n_el * n_el) * elem + (2 * in_bytes if kind == "outer" else in_bytes)
                    if mode == "dual"
                    else (6 * s_count * s_count if kind == "outer" else 5 * s_count * s_count) * elem + 2 * in_bytes
                )
                max_chunk = max(1, _SNAT_BATCH_BUDGET // max(cost_per, 1))
                if max_chunk == 1:
                    leftover.extend((leaf, [f0]) for leaf, f0 in group)
                    continue
                d_t, ad_t = self._damping_tensors(dev, ctx)
                for start in range(0, len(group), max_chunk):
                    chunk = group[start : start + max_chunk]
                    if len(chunk) == 1:
                        leftover.append((chunk[0][0], [chunk[0][1]]))
                        continue
                    ckey = (mode, kind, len(chunk), shape, s_count, dt, dev)
                    if kind == "outer":
                        solve_b = self._cached_fn(
                            ckey, _dual_solve_outer_batch if mode == "dual" else _outer_solve_batch, ctx
                        )
                        res_b = solve_b(
                            torch.stack([f.x for _, f in chunk]), torch.stack([f.d for _, f in chunk]), d_t, ad_t
                        )  # type: ignore[attr-defined]
                    else:
                        solve_b = self._cached_fn(
                            ckey, _dual_solve_single_batch if mode == "dual" else _single_primal_solve_batch, ctx
                        )
                        res_b = solve_b(torch.stack([f.d for _, f in chunk]), d_t, ad_t)  # type: ignore[attr-defined]
                    for k, (leaf, _) in enumerate(chunk):
                        ctx.solve_counts[leaf] = ctx.solve_counts.get(leaf, 0) + 1
                        out[leaf] = res_b[k].view(shape)
        for leaf, factors in leftover:
            out[leaf] = self._solve(leaf, factors, ctx)
        return out

    def finalize(
        self, leaf_records: Mapping[nn.Parameter, list[Factor]], ctx: CaptureContext
    ) -> dict[nn.Parameter, Tensor]:
        ordered = sorted(leaf_records, key=lambda p: ctx.param_order[p])
        if not ordered:
            return {}
        pg, g_world, _, _, _ = _resolve_pg(
            ordered, self.process_group or ctx.process_group, global_samples=(self.distributed == "global")
        )
        if self.distributed == "local" or g_world == 1:
            solved = self._solve_many([(leaf, leaf_records[leaf]) for leaf in ordered], ctx)
            return {
                leaf: (_reduce_param(leaf, solved[leaf], "avg", pg) if g_world > 1 else solved[leaf])
                for leaf in ordered
            }
        return self._finalize_global(leaf_records, ctx)

    def _validate_global_meta(
        self,
        shared_ids: Sequence[int],
        meta_by_rank: Sequence[dict[int, Any]],
        by_order: Mapping[int, nn.Parameter],
        members: tuple[int, ...],
        w: int,
    ) -> tuple[list[int], dict[int, list[int]]]:
        costs: list[int] = []
        global_counts: dict[int, list[int]] = {}
        for pid in shared_ids:
            leaf, counts = by_order[pid], []
            n_uses = len(meta_by_rank[0][pid])
            for r in range(w):
                if len(meta_by_rank[r][pid]) != n_uses:
                    raise ValueError(
                        f"global SNAT rank {members[r]} observed {len(meta_by_rank[r][pid])} uses vs {n_uses} "
                        f"on rank {members[0]} for shape {tuple(leaf.shape)}"
                    )
                use_counts = {sc for _, _, _, sc in meta_by_rank[r][pid]}
                if len(use_counts) != 1:
                    raise ValueError(
                        f"the uses of a parameter of shape {tuple(leaf.shape)} on rank {members[r]} "
                        f"see different sample counts {sorted(use_counts)}"
                    )
                counts.append(next(iter(use_counts)))
            for u_idx in range(n_uses):
                k0, m0, s0, _ = meta_by_rank[0][pid][u_idx]
                for r in range(1, w):
                    kr, mr, sr, _ = meta_by_rank[r][pid][u_idx]
                    if kr != k0 or mr != m0:
                        raise ValueError(
                            f"global SNAT rank {members[r]} factor mismatch for shape {tuple(leaf.shape)} use {u_idx}"
                        )
                    if k0 == "conv" and (s0[0][0][1:] != sr[0][0][1:] or s0[1][0][1:] != sr[1][0][1:]):
                        raise ValueError(
                            f"global SNAT conv spatial shapes must match across ranks for shape {tuple(leaf.shape)}"
                        )
            total_s = sum(counts)
            if self.max_samples is not None and total_s > self.max_samples:
                raise ValueError(
                    f"SNAT global sample count {total_s} exceeds max_samples={self.max_samples} for shape {tuple(leaf.shape)}"
                )
            global_counts[pid] = counts
            costs.append(total_s * total_s + total_s * leaf.numel())
        return costs, global_counts

    def _finalize_global(
        self, leaf_records: Mapping[nn.Parameter, list[Factor]], ctx: CaptureContext
    ) -> dict[nn.Parameter, Tensor]:
        ordered_local = sorted(leaf_records, key=lambda p: ctx.param_order[p])
        pg, w, my_pos, members, group = _resolve_pg(
            ordered_local, self.process_group or ctx.process_group, global_samples=True
        )
        assert pg is not None and group is not None
        reduction = self.loss_reduction or ctx.loss_reduction
        local_meta = [
            (
                ctx.param_order[lf],
                tuple(
                    (f.kind, f.meta, tuple((tuple(t.shape), t.dtype) for t in f.tensors), f.sample_count)
                    for f in leaf_records[lf]
                ),
            )
            for lf in ordered_local
        ]
        all_meta: list[list[tuple[int, Any]]] = [None] * w  # type: ignore[list-item]
        dist.all_gather_object(all_meta, local_meta, group=pg)
        by_order = {ctx.param_order[p]: p for p in leaf_records}
        meta_by_rank = [dict(entries) for entries in all_meta]
        id_sets = [set(m) for m in meta_by_rank]
        union_ids = set().union(*id_sets)
        if not union_ids:
            return {}
        if any(s != union_ids for s in id_sets):
            raise ValueError(
                f"global SNAT observed mismatched parameter sets across ranks (missing ids: {sorted(union_ids - set().intersection(*id_sets))})"
            )
        shared_ids = sorted(union_ids)
        costs, global_counts = self._validate_global_meta(shared_ids, meta_by_rank, by_order, members, w)
        owner_pos_list = owners(costs, w)
        owner_pos_of = dict(zip(shared_ids, owner_pos_list))
        owner_global_list = [members[o] for o in owner_pos_list]
        device = next(iter(by_order.values())).device

        # Single-use `SingleFactor` leaves with `N + 1 <= total_s / w` exchange O(N^2) dual stats `(J^T J, J^T 1)`.
        dual_pids = {
            pid
            for pid in shared_ids
            if len(meta_by_rank[0][pid]) == 1
            and meta_by_rank[0][pid][0][0] == "single"
            and _use_dual(
                by_order[pid].numel(),
                sum(global_counts[pid]),
                torch.empty((), dtype=meta_by_rank[0][pid][0][2][0][1], device="meta").element_size(),
            )
            and (by_order[pid].numel() + 1) * w <= sum(global_counts[pid])
        }
        dual_ordered = sorted(dual_pids)
        dual_scales: dict[int, Tensor] = {}
        dual_local_stats: dict[int, tuple[Tensor, Tensor]] = {}
        if dual_ordered:
            scaled_rows: list[Tensor] = []
            local_scales: list[Tensor] = []
            for pid in dual_ordered:
                sc = _global_scale(global_counts[pid], my_pos, reduction)
                D_r = leaf_records[by_order[pid]][0].d  # type: ignore[attr-defined]
                D_sc = D_r * sc if sc != 1.0 else D_r
                scaled_rows.append(D_sc)
                local_scales.append(
                    D_sc.abs().amax().to(torch.float64)
                    if D_sc.numel()
                    else torch.zeros((), dtype=torch.float64, device=device)
                )
            scale_vec = torch.stack(local_scales)
            dist.all_reduce(scale_vec, op=dist.ReduceOp.MAX, group=pg)
            with _no_tf32():
                for pid, D_sc, g_sc_64 in zip(dual_ordered, scaled_rows, scale_vec.unbind(0)):
                    g_sc = g_sc_64.to(D_sc.dtype)
                    dual_scales[pid] = g_sc
                    Ds = D_sc / safe_scale(g_sc)
                    dual_local_stats[pid] = (Ds.mT @ Ds, Ds.sum(0))

        all_dtypes = sorted(
            {dt for r in range(w) for pid in shared_ids for _, _, specs, _ in meta_by_rank[r][pid] for _, dt in specs},
            key=str,
        )
        received: dict[object, Tensor] = {}
        for dt in all_dtypes:
            send_b: list[list[tuple[object, Tensor]]] = [[] for _ in range(w)]
            recv_b: list[list[tuple[object, tuple[int, ...]]]] = [[] for _ in range(w)]
            for pid in shared_ids:
                dst, leaf = owner_pos_of[pid], by_order[pid]
                if pid in dual_pids:
                    if meta_by_rank[0][pid][0][2][0][1] != dt:
                        continue
                    if dst != my_pos:
                        A_r, b_r = dual_local_stats[pid]
                        send_b[dst].extend((((pid, "A"), A_r), ((pid, "b"), b_r)))
                    else:
                        n_el = leaf.numel()
                        for src in range(w):
                            if src != my_pos:
                                recv_b[src].extend((((src, pid, "A"), (n_el, n_el)), ((src, pid, "b"), (n_el,))))
                elif dst != my_pos:
                    sc = _global_scale(global_counts[pid], my_pos, reduction)
                    for u_idx, factor in enumerate(leaf_records[leaf]):
                        ts = factor.tensors
                        for t_idx, t in enumerate(ts):
                            if t.dtype == dt:
                                send_b[dst].append(
                                    ((pid, u_idx, t_idx), t * sc if (t_idx == len(ts) - 1 and sc != 1.0) else t)
                                )
                else:
                    for src in range(w):
                        if src != my_pos:
                            for u_idx, (_, _, specs, _) in enumerate(meta_by_rank[src][pid]):
                                for t_idx, (shp, t_dt) in enumerate(specs):
                                    if t_dt == dt:
                                        recv_b[src].append(((src, pid, u_idx, t_idx), shp))
            received.update(exchange_tensors(send_b, recv_b, dt, group, device))

        ordered_leaves = [by_order[pid] for pid in shared_ids]
        ex_key = (
            tuple(shared_ids),
            tuple(owner_global_list),
            tuple((tuple(lf.shape), lf.placements if isinstance(lf, DTensor) else None) for lf in ordered_leaves),
            group,
            members,
        )
        if (cached_ex := ctx.exchanges.get(ex_key)) is not None:
            ctx.exchanges.move_to_end(ex_key)
            exchange = cached_ex[1]
        else:
            layouts = [layout(lf) for lf in ordered_leaves]
            exchange = Exchange(layouts, owner_global_list, group=group, members=members)
            ctx.exchanges[ex_key] = (layouts, exchange)
            if len(ctx.exchanges) > _EXCHANGE_CACHE:
                ctx.exchanges.popitem(last=False)

        owned_items: list[tuple[nn.Parameter, list[Factor]]] = []
        solved_owned: dict[nn.Parameter, Tensor] = {}
        d_t, ad_t = self._damping_tensors(device, ctx)
        with _no_tf32():
            for pid, leaf in zip(shared_ids, ordered_leaves):
                if owner_pos_of[pid] != my_pos:
                    continue
                if pid in dual_pids:
                    A_tot, b_tot = dual_local_stats[pid]
                    for r in range(w):
                        if r != my_pos:
                            A_tot, b_tot = A_tot + received[(r, pid, "A")], b_tot + received[(r, pid, "b")]
                    sol_b, inv_g_b, s_eff_b, fin_b = _damped_solve_batch(
                        A_tot.unsqueeze(0),
                        b_tot.unsqueeze(0),
                        dual_scales[pid].reshape(1),
                        sum(global_counts[pid]),
                        d_t,
                        ad_t,
                    )
                    solved_owned[leaf] = _finalize_damped_solve(
                        sol_b[0].view(leaf.shape), inv_g_b[0], s_eff_b[0], fin_b[0]
                    )
                    ctx.solve_counts[leaf] = ctx.solve_counts.get(leaf, 0) + 1
                    continue
                sc = _global_scale(global_counts[pid], my_pos, reduction)
                global_factors: list[Factor] = []
                for u_idx, (_, _, specs0, _) in enumerate(meta_by_rank[my_pos][pid]):
                    my_factor, n_t = leaf_records[leaf][u_idx], len(specs0)
                    my_ts = my_factor.tensors
                    cat_ts = [
                        torch.cat(
                            [
                                (my_ts[ti] * sc if (ti == n_t - 1 and sc != 1.0) else my_ts[ti])
                                if r == my_pos
                                else received[(r, pid, u_idx, ti)]
                                for r in range(w)
                            ],
                            dim=0,
                        )
                        for ti in range(n_t)
                    ]
                    global_factors.append(my_factor.join(cat_ts))
                owned_items.append((leaf, global_factors))
        solved_owned.update(self._solve_many(owned_items, ctx))
        full_updates = [
            solved_owned[lf] if owner_pos_of[pid] == my_pos else None for pid, lf in zip(shared_ids, ordered_leaves)
        ]
        shards = exchange.scatter(
            full_updates, [local(lf) for lf in ordered_leaves], [wide(lf.dtype) for lf in ordered_leaves]
        )
        return {
            lf: (
                DTensor.from_local(
                    sh,
                    lf.device_mesh,
                    lf.placements,
                    run_check=False,
                    shape=lf.shape,
                    stride=_contiguous_stride(tuple(lf.shape)),
                )
                if isinstance(lf, DTensor)
                else sh
            )
            for lf, sh in zip(ordered_leaves, shards)
        }


def _invalidate_observed_code(model: nn.Module) -> None:
    """Clear stale hook-free Dynamo code caches on `model` (PyTorch skips empty-hook guards by default)."""
    if (reset_code := getattr(torch._dynamo, "reset_code", None)) is None:
        return
    seen: set[Any] = set()

    def _reset(obj: Any) -> None:
        while obj is not None:
            if (code := getattr(obj, "__code__", None)) is not None and code not in seen:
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
        if (orig := getattr(mod, "_orig_mod", None)) is not None:
            _reset(getattr(orig, "forward", None))
            _reset(getattr(type(orig), "forward", None))


class _Backward:
    """One backward pass's observations across every autograd task running it."""

    def __init__(self) -> None:
        self.records: dict[int, dict[nn.Parameter, list[Any]]] = {}
        self.live: set[int] = set()
        self.seen_leaves: set[int] = set()
        self.fresh_leaves: set[int] = set()


def _scan_module_coverage(
    model: nn.Module, producer_types: Sequence[tuple[type[nn.Module], ...]]
) -> tuple[list[tuple[nn.Module, dict[str, nn.Parameter], list[int]]], list[set[int]], list[set[int]]]:
    """Scan `model.modules()` once and track direct parameter ownership per producer type list."""
    matched_modules: list[tuple[nn.Module, dict[str, nn.Parameter], list[int]]] = []
    supported: list[set[int]] = [set() for _ in producer_types]
    unsupported: list[set[int]] = [set() for _ in producer_types]
    for module in model.modules():
        leaves = dict(module.named_parameters(recurse=False))
        leaf_ids = [id(p) for p in leaves.values()]
        matched_idx: list[int] = []
        for idx, mtypes in enumerate(producer_types):
            if isinstance(module, mtypes):
                matched_idx.append(idx)
                supported[idx].update(leaf_ids)
            elif leaf_ids:
                unsupported[idx].update(leaf_ids)
        if matched_idx:
            matched_modules.append((module, leaves, matched_idx))
    return matched_modules, supported, unsupported


def _partition_param_groups(
    model: nn.Module,
    specs: Sequence[tuple[str, StatKey, set[int]]],
    *,
    snat_kwargs: Mapping[str, Any] | None = None,
    truegrad_kwargs: Mapping[str, Any] | None = None,
    other_kwargs: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Partition unique trainable params in `model` by `(field, key, covered_ids)` subsets."""
    buckets: OrderedDict[tuple[tuple[str, StatKey | None], ...], list[nn.Parameter]] = OrderedDict()
    seen: set[int] = set()
    for p in model.parameters():
        pid = id(p)
        if p.requires_grad and pid not in seen:
            seen.add(pid)
            sig = tuple((field_name, key if pid in covered else None) for field_name, key, covered in specs)
            buckets.setdefault(sig, []).append(p)
    groups: list[dict[str, Any]] = []
    for sig in sorted(buckets, key=lambda s: tuple(val is None for _, val in s)):
        active = {field_name for field_name, val in sig if val is not None}
        group: dict[str, Any] = {"params": buckets[sig], **dict(sig)}
        if "gradient" in active:
            if "second_moment" in active and truegrad_kwargs:
                group.update(truegrad_kwargs)
            if snat_kwargs:
                group.update(snat_kwargs)
        elif "second_moment" in active:
            if truegrad_kwargs is not None:
                group.update(truegrad_kwargs)
            elif other_kwargs:
                group.update(other_kwargs)
        elif other_kwargs:
            group.update(other_kwargs)
        groups.append(group)
    return groups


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
        compile_mode: CompileMode | None = None,
    ) -> None:
        if loss_reduction not in ("mean", "sum"):
            raise ValueError(f"invalid loss_reduction={loss_reduction!r}")
        if not producers:
            raise ValueError("attach requires at least one StatProducer")
        self.producers, self._model = tuple(producers), _weakref(model)
        self.ctx = CaptureContext(
            scaler=scaler,
            loss_reduction=loss_reduction,
            param_order={p: i for i, (_, p) in enumerate(model.named_parameters())},
            process_group=process_group,
            compile_mode=None if compile_mode is None else _resolve_compile_mode(compile_mode),
        )
        self.pending: WeakValueDictionary[int, _Backward] = WeakValueDictionary()
        self._published: dict[int, tuple[_weakref[Tensor], int]] = {}
        self._leaf_maps: list[tuple[nn.Module, dict[str, nn.Parameter]]] = []
        self.handles: list[Any] = []
        matched_modules, supported, unsupported = _scan_module_coverage(model, [p.module_types for p in self.producers])
        # Params shared between supported and unsupported modules (e.g. tied Embedding+Linear under SNAT)
        # are excluded from that producer so optimizers never silently consume a partial gradient/stat.
        self._excluded = {id(self.producers[i]): supported[i] & unsupported[i] for i in range(len(self.producers))}
        for module, leaves, matched_idx in matched_modules:
            matched = [self.producers[i] for i in matched_idx]
            self._leaf_maps.append((module, leaves))
            self.handles.append(module.register_forward_hook(self._forward(matched, leaves), with_kwargs=True))
        _invalidate_observed_code(model)

    @property
    def solve_counts(self) -> dict[nn.Parameter, int]:
        return self.ctx.solve_counts

    def _forward(self, matched: Sequence[StatProducer], leaves: dict[str, nn.Parameter]) -> Any:
        def hook(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
            if (
                observation_paused()
                or not isinstance(output, Tensor)
                or not output.requires_grad
                or not any(p.requires_grad for p in leaves.values())
            ):
                return
            eff_args = args if (args and isinstance(args[0], Tensor)) else _kwarg_args(args, kwargs)
            saved: list[Any] = []
            slots: list[int] = []
            shared_slot: int | None = None
            for prod in matched:
                if type(prod).capture is _FactoredProducer.capture:
                    if shared_slot is None:
                        shared_slot = len(saved)
                        saved.append(prod.capture(module, eff_args, output))
                    slots.append(shared_slot)
                else:
                    slots.append(len(saved))
                    saved.append(prod.capture(module, eff_args, output))
            if (parent := torch._C._current_graph_task_id()) >= 0:
                self._capture(parent)
            output.register_hook(lambda d: self._backward(matched, module, leaves, saved, slots, d, parent))

        return hook

    def _capture(self, task: int, parent: int = -1) -> _Backward:
        owner = task if parent < 0 else parent
        capture = self.pending.get(owner) or next((c for c in self.pending.values() if c.live), None) or _Backward()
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
        saved: list[Any],
        slots: Sequence[int],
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
            if prev is not None and (leaf.grad is None or prev[0]() is not leaf.grad or leaf.grad._version != prev[1]):
                capture.fresh_leaves.add(lid)
        try:
            with torch.no_grad():
                exs = [p.factor_extractor(module) if isinstance(p, _FactoredProducer) else None for p in matched]
                multi: dict[tuple[int, int], int] = {}
                if len(matched) > 1:
                    for ex, slot in zip(exs, slots):
                        if ex is not None:
                            ek = (id(ex), slot)
                            multi[ek] = multi.get(ek, 0) + 1
                extracted_cache: dict[tuple[int, int], list[tuple[nn.Parameter, Any]]] = {}
                for prod, ex, slot in zip(matched, exs, slots):
                    bucket = capture.records.setdefault(id(prod), {})
                    ek = (id(ex), slot) if ex is not None else None
                    if ek is not None and multi.get(ek, 0) > 1:
                        if (shared := extracted_cache.get(ek)) is None:
                            shared = extracted_cache[ek] = list(
                                ex(module, leaves, saved[slot], grad_output, self.ctx.scaler)
                            )  # type: ignore[misc]
                        items: Iterable[tuple[nn.Parameter, Any]] = prod.consume_factors(shared)  # type: ignore[attr-defined]
                    else:
                        items = prod.consume(module, leaves, saved[slot], grad_output, self.ctx)
                    excluded = self._excluded.get(id(prod))
                    for leaf, payload in items:
                        if leaf.requires_grad and (not excluded or id(leaf) not in excluded):
                            bucket.setdefault(leaf, []).append(payload)
        finally:
            # Recomputed checkpoint frames (parent >= 0) are task-local; outer forwards may be reused by retain_graph=True.
            if parent >= 0:
                saved.clear()

    def _ended(self, capture: _Backward, task: int) -> None:
        capture.live.discard(task)
        if not capture.live:
            # FSDP may queue its finalizer from a later hook on this same output.
            torch.autograd.graph.queue_callback(lambda: self._finish(capture))

    def _refresh_leaves(self, capture: _Backward | None) -> None:
        """Remap leaf references if `fully_shard` replaced `nn.Parameter` objects after `observe()`."""
        remap: dict[int, nn.Parameter] = {}
        for module, leaves in self._leaf_maps:
            for name, old_leaf in list(leaves.items()):
                if isinstance(cur := module._parameters.get(name), nn.Parameter) and cur is not old_leaf:
                    leaves[name], remap[id(old_leaf)] = cur, cur
        if not remap:
            return
        for pid, excluded in self._excluded.items():
            if excluded:
                self._excluded[pid] = {id(remap[lid]) if lid in remap else lid for lid in excluded}
        if self.ctx.solve_counts:
            updated_sc: dict[nn.Parameter, int] = {}
            for old_leaf, cnt in self.ctx.solve_counts.items():
                target = remap.get(id(old_leaf), old_leaf)
                updated_sc[target] = updated_sc.get(target, 0) + cnt
            self.ctx.solve_counts = updated_sc
        self._published = {lid: e for lid, e in self._published.items() if lid not in remap and e[0]() is not None}
        if (model := self._model()) is not None:
            self.ctx.param_order = {p: i for i, (_, p) in enumerate(model.named_parameters())}
        else:
            for old_leaf in list(self.ctx.param_order):
                if (cur := remap.get(id(old_leaf))) is not None:
                    self.ctx.param_order[cur] = self.ctx.param_order.pop(old_leaf)
        if capture is None:
            return
        capture.fresh_leaves.update(id(cur) for old_id, cur in remap.items() if old_id in capture.fresh_leaves)
        for pid, bucket in capture.records.items():
            if any(id(leaf) in remap for leaf in bucket):
                updated: dict[nn.Parameter, list[Any]] = {}
                for leaf, recs in bucket.items():
                    if (target := remap.get(id(leaf), leaf)).requires_grad:
                        updated.setdefault(target, []).extend(recs)
                capture.records[pid] = updated

    def param_groups(
        self,
        *,
        fields: Mapping[StatKey, str] | None = None,
        snat_kwargs: Mapping[str, Any] | None = None,
        truegrad_kwargs: Mapping[str, Any] | None = None,
        other_kwargs: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Partition trainable parameters by attached producers: when both `SNAT_KEY` and `TRUEGRAD`
        are attached, SNAT-covered layers get `gradient=SNAT_KEY, second_moment=None` and
        `second_moment=TRUEGRAD` is routed only to non-SNAT fallback layers."""
        if (model := self._model()) is None:
            raise RuntimeError("observed model has been garbage-collected")
        if not self.handles:
            raise RuntimeError("StatsHandle has been removed")
        self._refresh_leaves(None)
        field_map = {SNAT_KEY: "gradient", TRUEGRAD: "second_moment", **(dict(fields) if fields else {})}
        specs: list[tuple[str, StatKey, set[int]]] = []
        used_fields: set[str] = set()
        for prod in self.producers:
            if (field_name := field_map.get(prod.key)) is None:
                raise ValueError(
                    f"no param-group field mapped for {prod.key!r}; pass fields={{{prod.key!r}: 'gradient' | 'second_moment'}}"
                )
            if field_name in used_fields:
                raise ValueError(f"multiple producers map to param-group field {field_name!r}")
            used_fields.add(field_name)
            excluded = self._excluded.get(id(prod), set())
            covered = {
                id(p)
                for m, lfs in self._leaf_maps
                if isinstance(m, prod.module_types)
                for p in lfs.values()
                if p.requires_grad and id(p) not in excluded
            }
            specs.append((field_name, prod.key, covered))
        if (snat_cov := next((c for f, k, c in specs if f == "gradient" and k == SNAT_KEY), None)) is not None:
            specs = [(f, k, c - snat_cov if (f == "second_moment" and k == TRUEGRAD) else c) for f, k, c in specs]
        return _partition_param_groups(
            model, specs, snat_kwargs=snat_kwargs, truegrad_kwargs=truegrad_kwargs, other_kwargs=other_kwargs
        )

    @torch.no_grad()
    def _finish(self, capture: _Backward) -> None:
        if not self.handles:
            return
        self._refresh_leaves(capture)
        ready: list[tuple[nn.Parameter, StatKey, Tensor]] = []
        for prod in self.producers:
            if not (records := capture.records.get(id(prod))):
                continue
            for leaf, value in prod.finalize(records, self.ctx).items():
                have = None if id(leaf) in capture.fresh_leaves else getattr(leaf, prod.key.name, None)
                if have is not None and not getattr(prod, "accumulates", False):
                    raise RuntimeError(
                        f"{type(prod).__name__} cannot accumulate across multiple backward passes without "
                        "calling zero_grad(); run one backward pass per optimizer step"
                    )
                ready.append((leaf, prod.key, value if have is None else have + value))
        # Publishing after all producers finish ensures a later failure never leaves partial stats.
        if self.handles:
            self._published = {lid: e for lid, e in self._published.items() if e[0]() is not None}
            for leaf, key, value in ready:
                set_param_stat(leaf, key, value)
                if (g := leaf.grad) is not None:
                    self._published[id(leaf)] = (_weakref(g), g._version)
                else:
                    self._published.pop(id(leaf), None)

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []
        self._leaf_maps.clear()
        self._excluded.clear()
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
    """Split `model`'s parameters into `second_moment=TRUEGRAD` for TrueGrad-supported modules and
    ordinary groups for unsupported or mixed-use tied parameters."""
    supported_types = producer.module_types if producer is not None else tuple(TrueGrad._DEFAULT_HANDLERS)
    _, supported, unsupported = _scan_module_coverage(model, [supported_types])
    return _partition_param_groups(
        model,
        [("second_moment", producer.key if producer is not None else TRUEGRAD, supported[0] - unsupported[0])],
        truegrad_kwargs=truegrad_kwargs,
        other_kwargs=other_kwargs,
    )


def snat_param_groups(
    model: nn.Module,
    *,
    producer: SNAT | None = None,
    truegrad: bool | TrueGrad | None = None,
    snat_kwargs: Mapping[str, Any] | None = None,
    truegrad_kwargs: Mapping[str, Any] | None = None,
    other_kwargs: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Split `model`'s parameters into `gradient=SNAT_KEY, second_moment=None` for SNAT-supported modules
    and `gradient=None` for excluded modules (e.g. `nn.Embedding`) and mixed-use tied parameters.
    When `truegrad=True` (or a `TrueGrad` producer), routes `second_moment=TRUEGRAD` only onto
    non-SNAT parameters owned exclusively by TrueGrad-supported modules."""
    supported_types = producer.module_types if producer is not None else tuple(SNAT._DEFAULT_HANDLERS)
    key = producer.key if producer is not None else SNAT_KEY
    if truegrad:
        tg_types = truegrad.module_types if isinstance(truegrad, TrueGrad) else tuple(TrueGrad._DEFAULT_HANDLERS)
        tg_key = truegrad.key if isinstance(truegrad, TrueGrad) else TRUEGRAD
        _, supported, unsupported = _scan_module_coverage(model, [supported_types, tg_types])
        snat_cov = supported[0] - unsupported[0]
        specs = [("gradient", key, snat_cov), ("second_moment", tg_key, (supported[1] - unsupported[1]) - snat_cov)]
    else:
        _, supported, unsupported = _scan_module_coverage(model, [supported_types])
        specs = [("gradient", key, supported[0] - unsupported[0])]
    return _partition_param_groups(
        model, specs, snat_kwargs=snat_kwargs, truegrad_kwargs=truegrad_kwargs, other_kwargs=other_kwargs
    )


def attach(
    model: nn.Module,
    producers: Sequence[StatProducer],
    *,
    scaler: torch.amp.GradScaler | None = None,
    loss_reduction: LossReduction = "mean",
    process_group: dist.ProcessGroup | None = None,
    compile_mode: CompileMode | None = None,
) -> StatsHandle:
    """Attach typed backward-observation producers to `model` and return a removable handle."""
    return StatsHandle(
        model,
        producers,
        scaler=scaler,
        loss_reduction=loss_reduction,
        process_group=process_group,
        compile_mode=compile_mode,
    )


def observe(
    model: nn.Module,
    *,
    truegrad: bool | None = None,
    snat: float | None = None,
    snat_abs_damping: float = 0.0,
    distributed: SNATDistributed = "global",
    loss_reduction: LossReduction = "mean",
    max_samples: int | None = None,
    scaler: torch.amp.GradScaler | None = None,
    process_group: dist.ProcessGroup | None = None,
    compile_mode: CompileMode | None = None,
) -> StatsHandle:
    """Convenience wrapper around `attach(...)` for `TrueGrad` and/or `SNAT`.

    When `truegrad=None`, attaches `TrueGrad` only if neither `snat` nor `snat_abs_damping` is set."""
    use_tg = (snat is None and snat_abs_damping == 0.0) if truegrad is None else bool(truegrad)
    producers: list[StatProducer] = []
    if use_tg:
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
                compile_mode=compile_mode,
            )
        )
    if not producers:
        raise ValueError("observe requires at least one of truegrad=True, snat=damping, or snat_abs_damping>0")
    return attach(
        model,
        producers,
        scaler=scaler,
        loss_reduction=loss_reduction,
        process_group=process_group,
        compile_mode=compile_mode,
    )
