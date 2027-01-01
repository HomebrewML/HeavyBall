"""One base for every heavyball optimizer.

An optimizer is a chain of transforms per leaf. A transform is a function of the running update
that reads and writes its own state, declared once with `@transform`. The base collects the active
leaves of every group, keeps their state in `state[p]`, turns hyperparameters into 0-d fp64 cells so
schedulers never recompile, and makes one compiled call per step that runs every chain. A chain that
holds a whole-leaf transform runs on the leaf's owner rank over the full leaf (heavyball.sharding);
every other chain runs on the leaf's local shard, with leaf-wide sums reduced across the shard group."""

import inspect
import itertools
import math
import sys
import types
import weakref
from collections import OrderedDict, namedtuple
from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, NamedTuple

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed._functional_collectives import all_reduce
from torch.distributed.tensor import DTensor

from .sharding import AllGatherExchange, Exchange, assign_owners, gather_owner_state_to_rank0, layout, rank, world

MODE = "max-autotune-no-cudagraphs"
CompileMode = Literal["max-autotune-no-cudagraphs", "default"]
_COMPILE_MODES: tuple[CompileMode, ...] = ("max-autotune-no-cudagraphs", "default")
_DEFAULT_COMPILE_MODE: CompileMode = MODE
MODE_OPTIONS: dict[str, Any] = {
    "max_autotune_gemm": True,
    "max_autotune_pointwise": False,
    "coordinate_descent_tuning": False,
    "triton.cudagraphs": False,
}
COMBO: dict[str, Any] = {
    "combo_kernels": True,
    "combo_kernel_max_num_nodes": 512,
    "combo_kernel_max_num_args": 250,
    "combo_kernel_allow_mixed_sizes": 2,
    "combo_kernel_max_distance": -1,
}


def _resolve_compile_mode(mode: CompileMode | None = None) -> CompileMode:
    resolved = _DEFAULT_COMPILE_MODE if mode is None else mode
    if not isinstance(resolved, str) or resolved not in _COMPILE_MODES:
        raise ValueError(
            f"invalid compile_mode={resolved!r}; expected one of {_COMPILE_MODES} "
            "(use 'default' for faster compilation; eager and reduce-overhead are not supported)"
        )
    return resolved  # type: ignore[return-value]


def get_compile_mode() -> CompileMode:
    """Return the active process-default HeavyBall compile mode."""
    return _DEFAULT_COMPILE_MODE


def set_compile_mode(mode: CompileMode) -> CompileMode:
    """Set the process-default HeavyBall compile mode and return the previous mode."""
    global _DEFAULT_COMPILE_MODE
    prev = _DEFAULT_COMPILE_MODE
    _DEFAULT_COMPILE_MODE = _resolve_compile_mode(mode)
    return prev


@contextmanager
def use_compile_mode(mode: CompileMode) -> Iterator[None]:
    """Temporarily override the process-default HeavyBall compile mode."""
    prev = set_compile_mode(mode)
    try:
        yield
    finally:
        set_compile_mode(prev)


# State storage codecs: `(primary_dtype, correction_dtype)`. `"bfloat16+16"` belongs only in
# `MASTER_CODECS` because the bf16 primary already lives in `param` (saving 2 B/elem vs fp32 master).
CODECS: dict[str, tuple[torch.dtype | None, torch.dtype | None]] = {
    "float32": (None, None),
    "bfloat16": (torch.bfloat16, None),
    "bfloat16+8": (torch.bfloat16, torch.int8),
    "float16": (torch.float16, None),
}
MASTER_CODECS: dict[str, tuple[torch.dtype, torch.dtype]] = {
    "bfloat16+8": (torch.bfloat16, torch.int8),
    "bfloat16+16": (torch.bfloat16, torch.uint8),
}
MasterWeightsSpec = bool | Literal["bfloat16+8", "bfloat16+16"] | None
StorageDtype = Literal["float32", "bfloat16", "bfloat16+8", "float16"]


def _normalize_master_weights(value: Any) -> str | None:
    if value is False or value is None:
        return None
    if value is True:
        return "bfloat16+16"
    if isinstance(value, str) and value in MASTER_CODECS:
        return value
    raise ValueError(f"invalid master_weights={value!r}; expected False, None, True, 'bfloat16+8', or 'bfloat16+16'")


_CACHE, _PLAN_CACHE, _EXCHANGE_CACHE = 16, 8, 64
_EXCHANGE_SEQ = itertools.count(1)
_EMPTY_STATS: Mapping[Any, Tensor] = MappingProxyType({})
_PARAM_STATS: dict[int, tuple[weakref.ref[Tensor], set[str]]] = {}
_OBSERVE_PAUSED: ContextVar[bool] = ContextVar("_OBSERVE_PAUSED", default=False)
_SALT_MUL = 0x517CC1B727220A95
_SALT_MASK = (1 << 63) - 1

AnyExchange = Exchange | AllGatherExchange
_BoxSpec = tuple[tuple[int, ...], tuple[tuple[int, int], ...], int]
_ShardInfo = tuple[tuple[str, ...], tuple[str, ...], int, _BoxSpec | None, int]


@dataclass(slots=True)
class _RoundCtx:
    """Trace-time deterministic rounding context bound per leaf inside compiled steps so stochastic
    rounding is replica-identical across HSDP/DDP and resumable across checkpoints/resharding."""

    counter: Tensor
    offset: int
    size: int
    param_salt: int | Tensor
    box_spec: _BoxSpec | None = None
    local_shape: tuple[int, ...] | None = None
    stage: int = 0
    seq: int = 0


_ROUND_CTX: _RoundCtx | None = None


@dataclass(frozen=True, slots=True)
class StatKey:
    """Typed key identifying an auxiliary tensor attached to parameters."""

    name: str
    sharded: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or not self.name.isidentifier():
            raise ValueError(f"invalid StatKey name={self.name!r}")


def resolve_stat_key(spec: Any) -> StatKey | None:
    """Normalize None, a StatKey, a serialized `(name, sharded)` pair, or an object with `.key: StatKey`."""
    if spec is None:
        return None
    if isinstance(spec, StatKey):
        return spec
    if isinstance(spec, (tuple, list)) and len(spec) == 2 and isinstance(spec[0], str) and isinstance(spec[1], bool):
        return StatKey(spec[0], sharded=spec[1])
    key = getattr(spec, "key", None)
    if isinstance(key, StatKey):
        return key
    raise ValueError(f"expected None, StatKey, or StatProducer with .key, got {spec!r}")


def _serialize_stat_key(spec: Any) -> tuple[str, bool] | None:
    """Encode a stat spec as a primitive `(name, sharded)` tuple for `weights_only=True` and DCP."""
    key = resolve_stat_key(spec)
    return None if key is None else (key.name, key.sharded)


def _contiguous_stride(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * max(shape[i + 1], 1)
    return tuple(strides)


def _zeros_ecc(template: Tensor, corr_dtype: torch.dtype) -> Tensor:
    """Allocate zero ECC storage matching `template` (`int8 (*shape)` or NCCL-safe `uint8 (*shape, 2)`)."""
    if corr_dtype is torch.int8:
        return torch.zeros_like(template, dtype=torch.int8)
    g_shape = (*template.shape, 2)
    if isinstance(template, DTensor):
        lt = template.to_local()
        loc = torch.zeros((*lt.shape, 2), dtype=torch.uint8, device=lt.device)
        return DTensor.from_local(
            loc,
            template.device_mesh,
            template.placements,
            run_check=False,
            shape=g_shape,
            stride=_contiguous_stride(g_shape),
        )
    return torch.zeros(g_shape, dtype=torch.uint8, device=template.device)


def _dcp_frame_matches(co_name: str) -> Any:
    frame = sys._getframe(3)
    for _ in range(16):
        if frame is None:
            return None
        if (
            frame.f_code.co_name == co_name
            and frame.f_globals.get("__name__") == "torch.distributed.checkpoint.state_dict"
        ):
            return frame
        frame = frame.f_back
    return None


def _called_by_dcp_init_optim_state() -> bool:
    """Detect PyTorch DCP's `_init_optim_state` probe (`grad=zeros, lr=0, opt.step(closure=None)`)."""
    return _dcp_frame_matches("_init_optim_state") is not None


def _dcp_wants_full_state_dict() -> bool:
    """True when `state_dict()` is invoked inside PyTorch DCP with `StateDictOptions(full_state_dict=True)`."""
    frame = _dcp_frame_matches("_get_optim_state_dict")
    return bool(getattr(frame.f_locals.get("info"), "full_state_dict", False)) if frame is not None else False


def _dcp_or_eval_guard(
    opt: torch.optim.Optimizer, closure: Callable[[], Tensor] | None, *, check_eval: bool = True
) -> bool:
    """Handle DCP's `_init_optim_state` probe via `init_state()` (returning True) and reject eval mode."""
    if closure is None and not opt.state and _called_by_dcp_init_optim_state():
        opt.init_state()  # type: ignore[attr-defined]
        return True
    if check_eval and any(group.get("train_mode", True) is False for group in opt.param_groups):
        raise RuntimeError("optimizer is in eval mode; call train() before step()")
    return False


def _check_not_fsdp1(param: Tensor) -> None:
    """Fail loudly on legacy FSDP1 (`FullyShardedDataParallel` / Lightning `FSDPStrategy`)."""
    if not isinstance(param, DTensor) and (
        type(param).__name__ == "FlatParameter"
        or getattr(param, "_fsdp_flattened", False)
        or getattr(param, "_is_sharded", False)
    ):
        raise RuntimeError(
            "HeavyBall does not support legacy FSDP1 (FullyShardedDataParallel / Lightning FSDPStrategy), "
            "which flattens multi-dimensional parameters into 1-D slices without DTensor placements. "
            "Use FSDP2 (torch.distributed.fsdp.fully_shard, or Lightning ModelParallelStrategy with fully_shard)."
        )


def _validate_grad(param: Tensor) -> Tensor:
    _check_not_fsdp1(param)
    grad = param.grad
    assert grad is not None
    if grad.shape != param.shape or grad.device != param.device:
        raise ValueError("gradient shape and device must match the parameter")
    if isinstance(param, DTensor) and (not isinstance(grad, DTensor) or grad.placements != param.placements):
        raise ValueError("gradient placements must match the parameter")
    return grad


def _validate_stat(param: Tensor, sk: StatKey, *, kind: str = "stat") -> None:
    val = getattr(param, sk.name, None)
    if val is None:
        raise ValueError(
            f"parameter of shape {tuple(param.shape)} is missing required {kind} {sk.name!r} "
            "(ensure an observer is attached and unsupported modules are routed to a separate param group)"
        )
    if val.device != param.device:
        raise ValueError(f"stat {sk.name!r} device must match the parameter")
    if sk.sharded:
        if val.shape != param.shape:
            raise ValueError(f"stat {sk.name!r} shape must match the parameter")
        if isinstance(param, DTensor) and (not isinstance(val, DTensor) or val.placements != param.placements):
            raise ValueError(f"stat {sk.name!r} placements must match the parameter")


def set_param_stat(param: Tensor, key: StatKey, value: Tensor) -> None:
    """Attach an auxiliary stat tensor to `param` and register its name for automatic `zero_grad()` clearing."""
    setattr(param, key.name, value)
    pid = id(param)
    entry = _PARAM_STATS.get(pid)
    if entry is not None and entry[0]() is param:
        entry[1].add(key.name)
        return

    def _drop(ref: Any, _pid: int = pid) -> None:
        cur = _PARAM_STATS.get(_pid)
        if cur is not None and cur[0] is ref:
            _PARAM_STATS.pop(_pid, None)

    _PARAM_STATS[pid] = (weakref.ref(param, _drop), {key.name})


def _registered_stat_names(param: Tensor) -> set[str]:
    entry = _PARAM_STATS.get(id(param))
    return entry[1] if (entry is not None and entry[0]() is param) else set()


@contextmanager
def pause_observation() -> Iterator[None]:
    """Suppress backward observation hooks within this dynamic scope (e.g. discarded perturbation passes)."""
    token = _OBSERVE_PAUSED.set(True)
    try:
        yield
    finally:
        _OBSERVE_PAUSED.reset(token)


def observation_paused() -> bool:
    return _OBSERVE_PAUSED.get()


def _param_shard_info(cache: dict[int, _ShardInfo], param: Tensor) -> _ShardInfo:
    info = cache.get(id(param))
    if info is not None:
        return info
    if isinstance(param, DTensor):
        lay = layout(param)
        c_off = lay.contiguous_offset
        offset, box_spec = (
            (c_off, None)
            if c_off is not None
            else (0, (lay.shape, lay.local_box, math.prod(b - a for a, b in lay.local_box)))
        )
        info = (lay.shard_groups, lay.dim0_groups, offset, box_spec, len(lay.boxes))
    else:
        info = ((), (), 0, None, 1)
    cache[id(param)] = info
    return info


def _update_cells(
    cache: dict[int, dict[str, list[Any]]], index: int, device: torch.device, values: Mapping[str, float]
) -> dict[str, Tensor]:
    cells = cache.get(index)
    sample_key = next(iter(values))
    if cells is None or cells.keys() != values.keys() or cells[sample_key][0].device != device:
        cells = cache[index] = {name: [torch.zeros((), dtype=torch.float64, device=device), None] for name in values}
    for name, entry in cells.items():
        if entry[1] != values[name]:
            entry[0].fill_(values[name])
            entry[1] = values[name]
    return {name: entry[0] for name, entry in cells.items()}


def _spec_of(t: Tensor) -> tuple[Any, ...]:
    lt = local(t)
    mesh, pl = (t.device_mesh, t.placements) if isinstance(t, DTensor) else (None, None)
    return (tuple(t.shape), tuple(lt.shape), tuple(lt.stride()), t.dtype, t.device, type(t), mesh, pl)


def _spec_matches(t: Tensor | None, spec: tuple[Any, ...]) -> bool:
    if (
        t is None
        or tuple(t.shape) != spec[0]
        or t.dtype is not spec[3]
        or t.device != spec[4]
        or type(t) is not spec[5]
    ):
        return False
    if spec[6] is not None and (t.device_mesh is not spec[6] or t.placements != spec[7]):
        return False
    lt = local(t)
    return tuple(lt.shape) == spec[1] and tuple(lt.stride()) == spec[2]


class _LeafMeta(NamedTuple):
    same_clock: bool
    has_param_ecc: bool
    stat_keys: tuple[StatKey, ...]
    mesh_groups: tuple[str, ...]
    dim0_group: tuple[str, ...]
    shape: tuple[int, ...]
    size: int
    offset: int
    box_spec: _BoxSpec | None
    salt: int


class _GroupPlan(NamedTuple):
    chains: tuple[tuple[Callable[..., Any], ...], ...]
    splits: tuple[int, ...]
    shapes: tuple[tuple[int, ...], ...]
    whole: tuple[int, ...]
    active_whole: tuple[int, ...]
    whole_commits: tuple[bool, ...]
    whole_stat_keys: tuple[tuple[StatKey, ...], ...]
    skip: frozenset[int]
    exchange: AnyExchange | None
    reads: tuple[int, ...]
    parameters: AnyExchange | None
    reads_ecc: tuple[int, ...]
    param_ecc_ex: AnyExchange | None
    param_ecc_dtypes: tuple[torch.dtype, ...]
    stat_exchanges: tuple[tuple[StatKey, tuple[int, ...], AnyExchange, tuple[torch.dtype, ...]], ...]
    grad_dtypes: tuple[torch.dtype, ...]
    param_dtypes: tuple[torch.dtype, ...]
    update_dtypes: tuple[torch.dtype, ...]
    cell_names: tuple[str, ...]
    leaf_meta: tuple[_LeafMeta, ...]
    state_layout: tuple[tuple[tuple[tuple[str, bool], ...], ...], ...]
    buckets: tuple[tuple[int, ...], ...]


class _ParamSpec(NamedTuple):
    param: Tensor
    param_spec: tuple[Any, ...]
    has_ecc: bool
    ecc_dtype: torch.dtype | None
    param_slot: int
    grad_slot: int
    grad_spec: tuple[Any, ...]
    same_clock: bool
    clock_slot: int
    clock_spec: tuple[Any, ...] | None
    stat_slots: tuple[tuple[str, int, tuple[Any, ...]], ...]


@dataclass(frozen=True, slots=True)
class CompiledStepPlan:
    """Single build-on-miss execution plan executed identically on hit and miss."""

    compiled_fn: Callable[..., Any]
    static_args: tuple[Any, ...]
    cell_indices: tuple[tuple[tuple[str, int], ...], ...]
    dynamic_slots: tuple[int, ...]
    route_snapshot: tuple[tuple[str, ...], ...]
    param_specs: tuple[tuple[_ParamSpec, ...], ...]
    state_dtypes: tuple[tuple[tuple[tuple[str, Tensor, torch.dtype, tuple[int, ...]], ...], ...], ...]
    device: torch.device
    clear_slots: tuple[int, ...]


Leaf = namedtuple(
    "Leaf",
    "param grad step clock group size offset batched stats dim0_group shape",
    defaults=(False, _EMPTY_STATS, (), None),
)


class Stored(NamedTuple):
    """Corrected narrow storage: RTN `bfloat16` primary paired with signed `int8` (`bfloat16+8`) or
    NCCL-safe `uint8` `(*shape, 2)` (`bfloat16+16`) residual."""

    value: Tensor
    correction: Tensor

    @property
    def dtype(self) -> torch.dtype:
        return self.value.dtype

    @property
    def shape(self) -> torch.Size:
        return self.value.shape

    @property
    def device(self) -> torch.device:
        return self.value.device


class _BatchEntry:
    """Lazy-stack, cache-on-read, single-flush wrapper around same-shape per-leaf storage tensors."""

    __slots__ = ("orig", "buf", "dirty")

    def __init__(self, orig: Sequence[Tensor | Stored]) -> None:
        self.orig, self.buf, self.dirty = orig, None, False


def _stack_orig(orig: Sequence[Tensor | Stored]) -> Tensor | Stored:
    if isinstance(orig[0], Stored):
        return Stored(torch.stack([o.value for o in orig]), torch.stack([o.correction for o in orig]))  # type: ignore[union-attr]
    return torch.stack(orig)  # type: ignore[arg-type]


def _flush_batch(entries: Sequence[_BatchEntry]) -> None:
    for entry in entries:
        if not entry.dirty or entry.buf is None:
            continue
        if isinstance(entry.buf, Stored):
            for k, dst in enumerate(entry.orig):
                dst.value.copy_(entry.buf.value[k])  # type: ignore[union-attr]
                dst.correction.copy_(entry.buf.correction[k])  # type: ignore[union-attr]
        else:
            for k, dst in enumerate(entry.orig):
                dst.copy_(entry.buf[k])  # type: ignore[union-attr]


def safe_scale(s: Tensor) -> Tensor:
    """Replace zero or non-finite scales with 1 so max-scaled divisions never produce NaN."""
    return torch.where((s > 0) & torch.isfinite(s), s, torch.ones_like(s))


def batch_view(t: Tensor, target: Tensor) -> Tensor:
    """Reshape a 1-D per-leaf vector `(B,)` to broadcast over a batched tensor `(B, *leaf_shape)`."""
    return t.view((-1,) + (1,) * (target.ndim - 1)) if t.ndim == 1 and target.ndim > 1 else t


def scalar(cells: Mapping[str, Any], name: str, dtype: torch.dtype) -> Tensor:
    """Cast cell `name` to `dtype`, memoized per `(cells, name, dtype)` during tracing."""
    memo = cells.get("_memo")
    if memo is None:
        return cells[name].to(dtype)
    key = ("c", name, dtype)
    if key not in memo:
        memo[key] = cells[name].to(dtype)
    return memo[key]


def decay_scale(cells: Mapping[str, Any], dtype: torch.dtype) -> Tensor:
    """`1 - lr * weight_decay` in `dtype`, memoized per `(cells, dtype)` during tracing."""
    memo = cells.get("_memo")
    if memo is None:
        return 1 - cells["lr"].to(dtype) * cells["weight_decay"].to(dtype)
    key = ("wd", dtype)
    if key not in memo:
        memo[key] = 1 - scalar(cells, "lr", dtype) * scalar(cells, "weight_decay", dtype)
    return memo[key]


def compile_step(
    fn: Callable[..., Any], *, mode: CompileMode | None = None, combo: bool = True, aten_gemm: bool = False
) -> Callable[..., Any]:
    resolved = _resolve_compile_mode(mode)
    if isinstance(fn, types.FunctionType):
        # Distinct PyCodeObject per plan avoids Dynamo's shared accumulated_recompile_limit (256).
        fn = types.FunctionType(fn.__code__.replace(), fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__)
    opts: dict[str, Any] = {}
    if resolved != "default":
        opts.update(MODE_OPTIONS)
        if aten_gemm:
            opts["max_autotune_gemm_backends"] = "ATEN"
    if combo:
        opts.update(COMBO)
    if opts:
        return torch.compile(fn, fullgraph=True, dynamic=False, options=opts, isolate_recompiles=True)
    return torch.compile(fn, mode=resolved, fullgraph=True, dynamic=False, isolate_recompiles=True)


def wide(dtype: torch.dtype) -> torch.dtype:
    return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype


def promote(x: Tensor | Stored | _BatchEntry) -> Tensor:
    """`x` in its compute dtype, reconstructing `Stored` arithmetically so Inductor matmul templates
    never misclassify bitcast views and subnormals never flush to zero."""
    if isinstance(x, _BatchEntry):
        if x.buf is None:
            x.buf = _stack_orig(x.orig)
        x = x.buf
    if isinstance(x, Stored):
        word = x.value.view(torch.int16).to(torch.int32)
        exp = (word >> 7) & 0xFF
        if x.correction.dtype is torch.uint8:
            raw16 = x.correction[..., 0].to(torch.int32) | (x.correction[..., 1].to(torch.int32) << 8)
            q = raw16 - ((raw16 & 0x8000) << 1)
            shift = 2.0**-23
        else:
            q = x.correction.to(torch.int32)
            shift = 2.0**-15
        # Round-to-nearest packing can step up into a power of two (mantissa == 0) with negative residual.
        step_exp = torch.where(((word & 0x7F) == 0) & (q < 0) & (exp > 1), exp - 1, exp)
        corr = (q.to(torch.float32) * shift) * torch.exp2(step_exp.clamp(1, 254).to(torch.float32) - 127.0)
        corr = torch.where(word < 0, -corr, corr)
        return x.value.to(torch.float32) + torch.where(exp == 255, 0.0, corr)
    return x.to(torch.float32) if x.dtype in (torch.float16, torch.bfloat16) else x


def raw(x: Tensor | Stored | _BatchEntry) -> Tensor:
    """Resolve lazy `_BatchEntry` and `Stored` ECC buffers while keeping narrow non-ECC dtypes as-is."""
    if isinstance(x, _BatchEntry):
        if x.buf is None:
            x.buf = _stack_orig(x.orig)
        x = x.buf
    return promote(x) if isinstance(x, Stored) else x


def state_target(saved: Mapping[str, Any], key: str) -> Tensor | Stored:
    ecc_key = key + ".ecc"
    return Stored(local(saved[key]), local(saved[ecc_key])) if ecc_key in saved else local(saved[key])


def param_target(param: Tensor, saved: Mapping[str, Any]) -> Tensor | Stored:
    return Stored(local(param), local(saved["param.ecc"])) if "param.ecc" in saved else local(param)


def _split_bf16_int8(bits: Tensor, finite: Tensor, dither: Tensor | int) -> tuple[Tensor, Tensor]:
    """Round fp32 bits once to a finite multiple of 256 and split into RTN bf16 plus signed int8
    residual `q in [-128, 127]`. Sets bf16 quiet-NaN bit (`0x0040`) for lower-16-bit-payload NaNs."""
    is_nan = ~finite & ((bits & 0x007FFFFF) != 0)
    r = (bits + dither) & -256
    r = torch.where(finite & ((r & 0x7F800000) != 0x7F800000), r, bits & -256)
    r_hi = r + 0x8000
    hi_raw = torch.where(finite & ((r_hi & 0x7F800000) != 0x7F800000), r_hi >> 16, r >> 16)
    hi = torch.where(is_nan, hi_raw | 0x0040, hi_raw).to(torch.int16)
    q = torch.where(finite, ((r - (hi.to(torch.int32) << 16)) >> 8).clamp(-128, 127), 0).to(torch.int8)
    return hi.view(torch.bfloat16), q


def host(value: Tensor | float | int) -> float:
    return float(value.item()) if isinstance(value, Tensor) else float(value)


def local(tensor: Tensor) -> Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def arguments(scope: Mapping[str, Any], *consumed: str) -> dict[str, Any]:
    """Constructor named arguments as group defaults without `self`, `params`, `options`, `__class__`, and consumed names."""
    return {k: v for k, v in scope.items() if k not in ("self", "params", "options", "__class__", *consumed)}


def checked(
    name: str,
    value: Tensor | float | int,
    low: float = 0.0,
    high: float = math.inf,
    *,
    low_open: bool = False,
    high_open: bool = False,
) -> float:
    number = host(value)
    inside = (low < number if low_open else low <= number) and (number < high if high_open else number <= high)
    if not (math.isfinite(number) and inside):
        raise ValueError(f"invalid {name}={value!r}")
    return number


def count(name: str, value: Tensor | float | int, low: int = 1) -> int:
    number = host(value)
    if not (math.isfinite(number) and number >= low and number == int(number)):
        raise ValueError(f"invalid {name}={value!r}")
    return int(number)


def _mix64(x: Tensor) -> Tensor:
    """SplitMix64 bijection on int64 tensors."""
    x = x * -7046029254386353131 + -7046029254386353131
    x = (x ^ (x >> 30)) * -4658895280553007687
    x = (x ^ (x >> 27)) * -7723592293110705685
    return x ^ (x >> 31)


def _dither_bits(bits: Tensor, mask: int) -> Tensor:
    """Uniform integer dither in `[0, mask]`, deterministic under `_ROUND_CTX` and global RNG otherwise."""
    ctx = _ROUND_CTX
    if ctx is None:
        return torch.randint_like(bits, 0, mask + 1)
    seq = ctx.seq
    ctx.seq = seq + 1
    counter, salt_offset = ctx.counter, ctx.stage * 31 + seq
    if counter.ndim == 1:
        per = bits.numel() // counter.shape[0]
        stride = max(ctx.size, per)
        salts = ((ctx.param_salt * 1009 + salt_offset) * _SALT_MUL) & _SALT_MASK
        index = (
            torch.arange(per, device=bits.device, dtype=torch.int64)[None, :]
            + counter.to(torch.int64)[:, None] * stride
            + salts[:, None]
        )
    else:
        ps = ctx.param_salt
        salt = ((ps if isinstance(ps, Tensor) else int(ps)) * 1009 + salt_offset) * _SALT_MUL & _SALT_MASK
        n = bits.numel()
        stride = max(ctx.size, n)
        matches_local = ctx.local_shape is not None and tuple(bits.shape) == ctx.local_shape
        if ctx.box_spec is not None and matches_local and n == ctx.box_spec[2] and n > 0:
            gshape, lbox, _ = ctx.box_spec
            g_stride, elem_idx = 1, None
            for dim_sz, (a, b) in zip(reversed(gshape), reversed(lbox)):
                coord = torch.arange(a, b, device=bits.device, dtype=torch.int64) * g_stride
                elem_idx = coord if elem_idx is None else coord.unsqueeze(-1) + elem_idx.unsqueeze(0)
                g_stride *= dim_sz
            assert elem_idx is not None
            index = elem_idx.reshape(-1) + counter.to(torch.int64) * stride + salt
        else:
            base = ctx.offset if (matches_local and n < ctx.size) else 0
            index = (
                base + torch.arange(n, device=bits.device, dtype=torch.int64) + counter.to(torch.int64) * stride + salt
            )
    return ((_mix64(index) >> 16) & mask).to(torch.int32).view(bits.shape)


@contextmanager
def _rounding_scope(
    counter: Tensor,
    offset: int,
    size: int,
    param_salt: int | Tensor,
    box_spec: _BoxSpec | None = None,
    local_shape: tuple[int, ...] | None = None,
    *,
    stage: int = 0,
) -> Iterator[None]:
    global _ROUND_CTX
    prev = _ROUND_CTX
    _ROUND_CTX = _RoundCtx(counter, offset, size, param_salt, box_spec, local_shape, stage)
    try:
        yield
    finally:
        _ROUND_CTX = prev


def stochastic_round(x: Tensor) -> Tensor:
    """Round fp32 to bf16 with uniform dither, preserving NaNs and never overflowing finite values to inf."""
    bits = x.to(torch.float32).view(torch.int32)
    finite = (bits & 0x7F800000) != 0x7F800000
    is_nan = ~finite & ((bits & 0x007FFFFF) != 0)
    rounded = (bits + _dither_bits(bits, 0xFFFF)) & -65536
    non_finite = torch.where(is_nan, bits | 0x00400000, bits) & -65536
    rounded = torch.where(finite & ((rounded & 0x7F800000) != 0x7F800000), rounded, non_finite)
    return rounded.view(torch.float32).to(torch.bfloat16)


def _stochastic_round_fp16(x: Tensor) -> Tensor:
    """Exact value-space stochastic rounding from fp32 to fp16 across normals and subnormals."""
    x32 = x.to(torch.float32)
    finite = torch.isfinite(x32)
    ax = torch.where(finite, x32.abs().clamp(max=65504.0), 0.0)
    q = ax.to(torch.float16)
    q_bits, qf = q.view(torch.int16), q.to(torch.float32)
    ge = ax >= qf
    lo_bits = torch.where(ge, q_bits, (q_bits - 1).clamp(min=0))
    hi_bits = torch.where(ge, (q_bits + (ax > qf).to(torch.int16)).clamp(max=0x7BFF), q_bits)
    lo, hi = lo_bits.view(torch.float16).to(torch.float32), hi_bits.view(torch.float16).to(torch.float32)
    # Odd 24-bit integers in [1, 2^24 - 1] convert exactly to fp32 (zero midpoint bias).
    u = ((_dither_bits(x32.view(torch.int32), 0x7FFFFF) << 1) | 1).to(torch.float32) * (2.0**-24)
    chosen_bits = torch.where((ax - lo) > u * (hi - lo), hi_bits, lo_bits)
    out = (chosen_bits | ((x32.view(torch.int32) >> 16) & -32768).to(torch.int16)).view(torch.float16)
    return torch.where(finite, out, x32.to(torch.float16))


def _pack_bf16_ecc(value: Tensor, corr_dtype: torch.dtype = torch.int8) -> tuple[Tensor, Tensor]:
    """Pack fp32 into RTN bf16 plus signed int8 (`bfloat16+8`) or uint8 `(*shape, 2)` (`bfloat16+16`,
    exact lossless for all normals, subnormals, and ±0 below the max binade top half-ULP; clamped near
    `FLT_MAX`). Preserves lower-16-bit-payload NaNs via the bf16 quiet-NaN bit."""
    bits = value.to(torch.float32).view(torch.int32)
    finite = (bits & 0x7F800000) != 0x7F800000
    if corr_dtype is torch.uint8:
        is_nan = ~finite & ((bits & 0x007FFFFF) != 0)
        rounded = bits + 0x8000
        hi_raw = torch.where(finite & ((rounded & 0x7F800000) != 0x7F800000), rounded >> 16, bits >> 16)
        hi = torch.where(is_nan, hi_raw | 0x0040, hi_raw).to(torch.int16)
        lo_u = torch.where(finite, (bits - (hi.to(torch.int32) << 16)).clamp(-32768, 32767), 0) & 0xFFFF
        return hi.view(torch.bfloat16), torch.stack(
            ((lo_u & 0xFF).to(torch.uint8), ((lo_u >> 8) & 0xFF).to(torch.uint8)), dim=-1
        )
    return _split_bf16_int8(bits, finite, _dither_bits(bits, 0xFF))


def _write(target: Tensor | Stored | _BatchEntry, value: Tensor, *, stochastic: bool) -> None:
    is_batch = isinstance(target, _BatchEntry)
    dst = target.orig[0] if is_batch else target
    if isinstance(dst, Stored):
        if dst.value.is_meta:
            return
        if dst.correction.dtype is torch.uint8 or stochastic:
            vals, corrs = _pack_bf16_ecc(value, dst.correction.dtype)
        else:
            bits = value.to(torch.float32).view(torch.int32)
            vals, corrs = _split_bf16_int8(bits, (bits & 0x7F800000) != 0x7F800000, 0x80)
        if is_batch:
            target.buf, target.dirty = Stored(vals, corrs), True  # type: ignore[union-attr]
        else:
            dst.value.copy_(vals)
            dst.correction.copy_(corrs)
        return
    if dst.is_meta:
        return
    if stochastic and dst.dtype is torch.bfloat16 and value.dtype is not torch.bfloat16:
        value = stochastic_round(value)
    elif stochastic and dst.dtype is torch.float16 and value.dtype is not torch.float16:
        value = _stochastic_round_fp16(value)
    elif value.dtype is not dst.dtype:
        value = value.to(dst.dtype)
    if is_batch:
        target.buf, target.dirty = value, True  # type: ignore[union-attr]
    else:
        dst.copy_(value)


def store(target: Tensor | Stored | _BatchEntry, value: Tensor) -> None:
    """Write `value` into `target` with deterministic stochastic rounding for narrow/ECC targets."""
    _write(target, value, stochastic=True)


def write_modal(target: Tensor | Stored | _BatchEntry, value: Tensor) -> None:
    """Deterministic write for modal swaps and SAM perturbations (lossless `bfloat16+16`, RTN `bfloat16+8`/plain)."""
    _write(target, value, stochastic=False)


def _group_tuple(groups: str | tuple[str, ...] | None) -> tuple[str, ...]:
    return () if not groups else ((groups,) if isinstance(groups, str) else tuple(groups))


def _reduce_over(t: Tensor, op: str, groups: str | tuple[str, ...] | None) -> Tensor:
    gs = _group_tuple(groups)
    if not gs:
        return t
    out = t.view(1) if t.ndim == 0 else t
    for g in gs:
        out = all_reduce(out, op, g)
    return out[0] if t.ndim == 0 else out


def _dim0_group(leaf: Leaf) -> str | tuple[str, ...] | None:
    return leaf.dim0_group if leaf.shape is not None else leaf.group


def _non_dim0_groups(leaf: Leaf) -> tuple[str, ...]:
    if leaf.shape is None:
        return ()
    dim0 = set(_group_tuple(leaf.dim0_group))
    return tuple(g for g in _group_tuple(leaf.group) if g not in dim0)


def leaf_sum(x: Tensor, leaf: Leaf) -> Tensor:
    """Sum over the whole leaf (per batch item when `leaf.batched`), across all sharded mesh dims."""
    if leaf.batched:
        dims = tuple(range(1, x.ndim))
        return _reduce_over(x.sum(dims, keepdim=True) if dims else x, "sum", leaf.group)
    return _reduce_over(x.sum(), "sum", leaf.group)


def leaf_max(x: Tensor, leaf: Leaf) -> Tensor:
    """Maximum over the whole leaf (per batch item when `leaf.batched`), safe for empty shards."""
    if leaf.batched:
        dims = tuple(range(1, x.ndim))
        top = (
            x
            if not dims
            else (x.amax(dims, keepdim=True) if x.numel() else x.new_full((x.shape[0],) + (1,) * len(dims), -math.inf))
        )
        return _reduce_over(top, "max", leaf.group)
    return _reduce_over(x.amax() if x.numel() else x.new_full((), -math.inf), "max", leaf.group)


def leaf_norm(x: Tensor, leaf: Leaf) -> Tensor:
    """Overflow- and underflow-free L2 norm (1-pass fp64 for non-fp64 inputs, 2-pass max-scaled for fp64)."""
    if x.dtype is not torch.float64:
        return leaf_sum(x.to(torch.float64).square(), leaf).sqrt().to(x.dtype)
    s = leaf_max(x.abs(), leaf).clamp_min(0.0)
    return s * leaf_sum((x / safe_scale(s)).square(), leaf).sqrt()


def leaf_sums(xs: Sequence[Tensor], leaf: Leaf) -> tuple[Tensor, ...]:
    dims = tuple(range(1, xs[0].ndim)) if leaf.batched else ()
    stacked = (
        torch.stack([x.sum(dims, keepdim=True) if dims else x for x in xs], dim=0)
        if leaf.batched
        else torch.stack([x.sum() for x in xs])
    )
    return _reduce_over(stacked, "sum", leaf.group).unbind(0)


def leaf_norms(xs: Sequence[Tensor], leaf: Leaf) -> tuple[Tensor, ...]:
    """Compute multiple L2 norms on the same leaf with a single cross-shard reduction."""
    if not xs:
        return ()
    if len(xs) == 1:
        return (leaf_norm(xs[0], leaf),)
    if all(x.dtype is not torch.float64 for x in xs):
        return tuple(
            r.sqrt().to(x.dtype) for r, x in zip(leaf_sums([x.to(torch.float64).square() for x in xs], leaf), xs)
        )
    if leaf.batched:
        dims = tuple(range(1, xs[0].ndim))
        max_list = [
            x.abs().amax(dims, keepdim=True)
            if (dims and x.numel())
            else (x.abs() if not dims else x.new_full((x.shape[0],) + (1,) * len(dims), -math.inf))
            for x in xs
        ]
        scales = _reduce_over(torch.stack(max_list, dim=0), "max", leaf.group).clamp_min(0.0).unbind(0)
        sq_list = [
            (x / safe_scale(s)).square().sum(dims, keepdim=True) if dims else (x / safe_scale(s)).square()
            for x, s in zip(xs, scales)
        ]
        sq_all = _reduce_over(torch.stack(sq_list, dim=0), "sum", leaf.group)
        return tuple(s * r.sqrt() for s, r in zip(scales, sq_all.unbind(0)))
    scales = (
        _reduce_over(
            torch.stack([x.abs().amax() if x.numel() else x.new_full((), -math.inf) for x in xs]), "max", leaf.group
        )
        .clamp_min(0.0)
        .unbind(0)
    )
    sq_all = _reduce_over(
        torch.stack([(x / safe_scale(s)).square().sum() for x, s in zip(xs, scales)]), "sum", leaf.group
    )
    return tuple(s * r.sqrt() for s, r in zip(scales, sq_all.unbind(0)))


def leaf_sum_dim0(x: Tensor, leaf: Leaf) -> Tensor:
    return _reduce_over(x.sum(1 if leaf.batched else 0, keepdim=True), "sum", _dim0_group(leaf))


def leaf_sums_dim0(xs: Sequence[Tensor], leaf: Leaf) -> tuple[Tensor, ...]:
    dim = 1 if leaf.batched else 0
    return _reduce_over(torch.stack([x.sum(dim, keepdim=True) for x in xs], dim=0), "sum", _dim0_group(leaf)).unbind(0)


def leaf_max_dim0(x: Tensor, leaf: Leaf) -> Tensor:
    dim = 1 if leaf.batched else 0
    if x.shape[dim]:
        top = x.amax(dim, keepdim=True)
    else:
        top = x.new_full((x.shape[0], 1, *x.shape[2:]) if leaf.batched else (1, x.shape[1]), -math.inf)
    return _reduce_over(top, "max", _dim0_group(leaf))


def leaf_col_norm(x: Tensor, leaf: Leaf) -> Tensor:
    if x.dtype is not torch.float64:
        return leaf_sum_dim0(x.to(torch.float64).square(), leaf).sqrt().to(x.dtype)
    s = leaf_max_dim0(x.abs(), leaf).clamp_min(0.0)
    return s * leaf_sum_dim0((x / safe_scale(s)).square(), leaf).sqrt()


def leaf_row_norm(flat: Tensor, leaf: Leaf) -> Tensor:
    groups = _non_dim0_groups(leaf)
    if flat.dtype is not torch.float64:
        return (
            _reduce_over(flat.to(torch.float64).square().sum(dim=-1, keepdim=True), "sum", groups).sqrt().to(flat.dtype)
        )
    s = flat.abs().amax(dim=-1, keepdim=True) if flat.shape[-1] else flat.new_zeros((*flat.shape[:-1], 1))
    s = _reduce_over(s, "max", groups).clamp_min(0.0)
    return s * _reduce_over((flat / safe_scale(s)).square().sum(dim=-1, keepdim=True), "sum", groups).sqrt()


def hash_normal(like: Tensor, counter: Tensor, offset: int = 0, size: int | None = None) -> Tensor:
    """Standard normal noise from a splitmix64 + Box-Muller hash of element index and `counter`."""
    if counter.ndim == 1:
        leaf_numel = like[0].numel() if size is None else size
        index = (
            offset
            + torch.arange(leaf_numel, device=like.device, dtype=torch.int64)[None, :]
            + counter.to(torch.int64)[:, None] * leaf_numel
        )
    else:
        sz = like.numel() if size is None else size
        index = (
            offset + torch.arange(like.numel(), device=like.device, dtype=torch.int64) + counter.to(torch.int64) * sz
        )
    h1, h2 = _mix64(index), _mix64(index + 0x632BE59BD9B4E019)
    if like.dtype is torch.float64:
        u1 = ((h1 >> 11) & ((1 << 53) - 1)).to(torch.float64) / float(1 << 53) + 2.0**-54
        u2 = ((h2 >> 11) & ((1 << 53) - 1)).to(torch.float64) / float(1 << 53) + 2.0**-54
    else:
        u1 = ((h1 >> 41) & ((1 << 23) - 1)).to(torch.float32) * (2.0**-23) + 2.0**-24
        u2 = ((h2 >> 41) & ((1 << 23) - 1)).to(torch.float32) * (2.0**-23) + 2.0**-24
    return ((-2.0 * u1.log()).sqrt() * (2.0 * math.pi * u2).cos()).view(like.shape).to(like.dtype)


def debias(step: Tensor, omb: Tensor, cells: Mapping[str, Any] | None = None) -> Tensor:
    """Operand-guarded lerp weight `(1 - beta) / (1 - beta ** step)`."""
    del cells
    omb_in, omb_ge1 = (omb > 0) & (omb < 1), omb >= 1
    safe_omb = torch.where(omb_in, omb, 0.5)
    log_beta = torch.log1p(-safe_omb)
    active = omb_in & (step > 0)
    denom = -torch.expm1(torch.where(active, step.to(omb.dtype), 1.0) * log_beta)
    return torch.where(omb_ge1, 1.0, torch.where(active, safe_omb / torch.where(active, denom, 1.0), 0.0))


def log_decay(omb: float) -> float:
    """log(1 - omb) for validated `omb in (0, 1]`; -1000.0 at `omb == 1` (`beta == 0`)."""
    return -1000.0 if omb >= 1.0 else math.log1p(-omb)


def decay_from_omb(name: str, omb: float) -> dict[str, float]:
    return {name: omb, "log_" + name: log_decay(omb)}


def decay_cells(name: str, beta: float) -> dict[str, float]:
    return decay_from_omb(name, 1.0 - beta)


def debias_cell(
    step: Tensor, omb_name: str, cells: Mapping[str, Any], dtype: torch.dtype, *, clock_key: str | int | None = None
) -> Tensor:
    """Inline debias using precomputed `log_<omb_name>`; memoizes by `(clock_key, omb_name, dtype)` when given."""
    omb = scalar(cells, omb_name, dtype)
    log_key = "log_" + omb_name
    if log_key not in cells:
        return debias(step, omb)
    memo = cells.get("_memo") if clock_key is not None else None
    if memo is not None:
        dkey = ("dc", clock_key, omb_name, dtype)
        if dkey in memo:
            return memo[dkey]
        skey = ("sf", clock_key, dtype)
        if skey not in memo:
            memo[skey] = step.to(dtype)
        sf = memo[skey]
    else:
        sf = step.to(dtype)
    out = omb / (-torch.expm1(sf * scalar(cells, log_key, dtype)))
    if memo is not None:
        memo[dkey] = out
    return out


TransformStage = Literal["direction", "commit", "retract"]
WdCommit = Literal["none", "replaceable", "cautious"]
_STAGES: tuple[TransformStage, ...] = ("direction", "commit", "retract")
_WD_COMMITS: tuple[WdCommit, ...] = ("none", "replaceable", "cautious")


@dataclass(frozen=True, slots=True)
class StateSlot:
    """Declarative specification for one transform state tensor slot."""

    name: str
    init: Callable[[Tensor, Tensor, Mapping[str, Any], torch.dtype], Tensor | None] | None = None
    wide: bool = False
    transport: Literal["linear", "rms"] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"invalid StateSlot name={self.name!r}")
        if self.name in ("step", "param.ecc"):
            raise ValueError(f"transform state key {self.name!r} is reserved")
        if self.transport is not None and self.transport not in ("linear", "rms"):
            raise ValueError(f"invalid StateSlot transport={self.transport!r}; expected None, 'linear', or 'rms'")


def _normalize_slots(raw_slots: Sequence[StateSlot | str]) -> tuple[StateSlot, ...]:
    if isinstance(raw_slots, (str, bytes)):
        raise TypeError(f"transform state must be a sequence of StateSlot or str, not {raw_slots!r}")
    out: list[StateSlot] = []
    for item in raw_slots:
        if isinstance(item, StateSlot):
            out.append(item)
        elif isinstance(item, str):
            out.append(StateSlot(item))
        else:
            raise ValueError(f"state entry must be StateSlot or str, got {item!r}")
    return tuple(out)


def _sig_arity(fn: Callable[..., Any]) -> tuple[int, int]:
    params = tuple(inspect.signature(fn).parameters.values())
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params):
        return (0, 2)
    pos = [p for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    return (sum(1 for p in pos if p.default is inspect.Parameter.empty), len(pos))


def resolve_slots(
    fn: Callable[..., Any], group: Mapping[str, Any] | None = None, sample: Tensor | None = None
) -> tuple[StateSlot, ...]:
    """Resolve a transform's `state_slots` (static tuple or callable `(group)` / `(group, sample)`)."""
    spec = fn.state_slots
    if not callable(spec):
        return spec
    req, max_a = fn._state_arity
    if sample is not None and max_a >= 2:
        return _normalize_slots(spec(group or {}, sample))
    return _normalize_slots(spec(group or {})) if req <= 1 else ()


def reads_of(fn: Callable[..., Any], group: Mapping[str, Any] | None = None) -> tuple[StatKey, ...]:
    out = tuple(fn.reads(group or {}) if callable(fn.reads) else fn.reads)
    for sk in out:
        if not isinstance(sk, StatKey):
            raise ValueError(f"transform {getattr(fn, '__name__', fn)!r} declared non-StatKey read {sk!r}")
    return out


def constants_of(fn: Callable[..., Any], group: Mapping[str, Any]) -> dict[str, Any]:
    return dict(fn.constants(group)) if fn.constants is not None else {}


def reads_param_of(fn: Callable[..., Any], group: Mapping[str, Any] | None = None) -> bool:
    return bool(fn.reads_param(group or {}) if callable(fn.reads_param) else fn.reads_param)


def chain_storage_keys(
    chain: Sequence[Callable[..., Any]], group: Mapping[str, Any], sample: Tensor | None = None
) -> tuple[tuple[tuple[str, str], ...], ...]:
    """Map logical state keys to unique `state[param]` keys (bare if unique, `<idx>.<key>` if shared)."""
    per_fn = [tuple(slot.name for slot in resolve_slots(fn, group, sample)) for fn in chain]
    counts: dict[str, int] = {}
    for ks in per_fn:
        for k in ks:
            if k in ("step", "param.ecc"):
                raise ValueError(f"transform state key {k!r} is reserved")
            counts[k] = counts.get(k, 0) + 1
    return tuple(tuple((k, k if counts[k] == 1 else f"{t_idx}.{k}") for k in ks) for t_idx, ks in enumerate(per_fn))


def transform(
    state: Sequence[StateSlot | str] | Callable[..., Sequence[StateSlot | str]] = (),
    *,
    hyper: Callable[[Mapping[str, Any]], dict[str, float]] | None = None,
    constants: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
    stage: TransformStage = "direction",
    whole: bool = False,
    seeds: bool = False,
    reads_param: bool | Callable[[Mapping[str, Any]], bool] | None = None,
    reads: tuple[StatKey, ...] | Callable[[Mapping[str, Any]], tuple[StatKey, ...]] = (),
    cost: Callable[[Tensor, Mapping[str, Any]], int] | None = None,
    tags: Sequence[str] = (),
    wd_commit: WdCommit = "none",
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Declare a composable chain element using `StateSlot`s and `stage` (`direction`/`commit`/`retract`).
    `reads_param` defaults to `stage != "direction"`; `wd_commit` is `"none"`, `"replaceable"`, or
    `"cautious"` (supports cautious weight decay natively and is replaceable)."""
    if stage not in _STAGES:
        raise ValueError(f"invalid stage={stage!r}; expected one of {_STAGES}")
    if wd_commit not in _WD_COMMITS:
        raise ValueError(f"invalid wd_commit={wd_commit!r}; expected one of {_WD_COMMITS}")
    is_dyn = callable(state)
    state_spec: Any = state if is_dyn else _normalize_slots(state)
    state_arity = _sig_arity(state) if is_dyn else (0, 0)
    resolved_reads_param = (stage != "direction") if reads_param is None else reads_param
    frozen_tags = frozenset(tags)

    def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
        fn.state_slots, fn._state_arity = state_spec, state_arity
        fn.hyper, fn.constants = hyper or (lambda group: {}), constants
        fn.stage, fn.whole, fn.seeds = stage, bool(whole), bool(seeds)
        fn.reads_param = resolved_reads_param
        fn.reads = reads if callable(reads) else tuple(reads)
        fn.cost, fn.tags, fn.wd_commit = cost, frozen_tags, wd_commit
        return fn

    return wrap


def _whole_split(chain: Sequence[Callable[..., Any]]) -> int:
    return max((k + 1 for k, fn in enumerate(chain) if fn.whole), default=0)


def apply_value(leaf: Leaf, update: Tensor, cells: Mapping[str, Any]) -> Tensor:
    p = promote(leaf.param)
    return p * decay_scale(cells, p.dtype) - scalar(cells, "lr", p.dtype) * update.to(p.dtype)


def run_chain(
    chain: Sequence[Callable[..., Any]],
    u: Tensor | None,
    leaf: Leaf,
    states: Sequence[dict[str, Any]],
    cells: Mapping[str, Any],
    *,
    commit: bool = True,
    initial_p: Tensor | None = None,
) -> Tensor | None:
    """Execute a 3-stage `direction -> commit -> retract` chain with a single terminal `store`."""
    p, committed = initial_p, initial_p is not None
    for fn, st in zip(chain, states):
        stage = fn.stage
        if stage == "retract":
            if not committed:
                p, committed, u = apply_value(leaf, u, cells), True, None  # type: ignore[arg-type]
            p = fn(p, leaf, st, cells)
        elif stage == "commit":
            if committed:
                raise ValueError(
                    f"transform {getattr(fn, '__name__', fn)!r} with stage='commit' cannot follow a commit/retract"
                )
            p, committed, u = fn(u, leaf, st, cells), True, None
        else:
            if committed:
                raise ValueError(f"direction transform {getattr(fn, '__name__', fn)!r} cannot follow a commit/retract")
            u = fn(u, leaf, st, cells)
    if not commit:
        return p if committed else u
    if not committed:
        p = apply_value(leaf, u, cells)  # type: ignore[arg-type]
    assert p is not None
    store(leaf.param, p)
    return None


def chain_update(
    chain: Sequence[Callable[..., Any]], leaf: Leaf, states: Sequence[dict[str, Any]], cells: Mapping[str, Any]
) -> Tensor | None:
    return run_chain(chain, promote(leaf.grad), leaf, states, cells, commit=False)


def chain_step(
    chain: Sequence[Callable[..., Any]], leaf: Leaf, states: Sequence[dict[str, Any]], cells: Mapping[str, Any]
) -> None:
    run_chain(chain, promote(leaf.grad), leaf, states, cells, commit=True)


def _pack_leaf_args(
    out: list[Any],
    param: Tensor,
    grad: Tensor,
    step: Tensor,
    saved: Mapping[str, Tensor],
    chain: Sequence[Callable[..., Any]],
    group: Mapping[str, Any],
    *,
    has_ecc: bool,
    clock: Tensor | None = None,
    stat_keys: Sequence[StatKey] = (),
    salt_t: Tensor | None = None,
) -> tuple[Any, ...]:
    """Append `param, [param.ecc], grad, step, [clock], [stats...], [salt_t], state...` to `out`."""
    param_slot = len(out)
    out.append(local(param).detach())
    if has_ecc:
        out.append(local(saved["param.ecc"]))
    grad_slot = len(out)
    out.extend((grad, step))
    clock_slot = -1
    if clock is not None and clock is not step:
        clock_slot = len(out)
        out.append(clock)
    stat_slots: list[tuple[str, int, tuple[Any, ...]]] = []
    for sk in stat_keys:
        raw_stat = getattr(param, sk.name)
        stat_slots.append((sk.name, len(out), _spec_of(raw_stat)))
        out.append(local(raw_stat))
    if salt_t is not None:
        out.append(salt_t)
    state_layout, state_checks, state_dtypes = [], [], []
    for key_map in chain_storage_keys(chain, group, param):
        tl, tc, td = [], [], []
        for logical_key, storage_key in key_map:
            if storage_key not in saved:
                continue
            rs = saved[storage_key]
            lrs = local(rs)
            tc.append((storage_key, rs, lrs.dtype, tuple(lrs.shape)))
            ecc_key = storage_key + ".ecc"
            if ecc_key in saved:
                re = saved[ecc_key]
                lre = local(re)
                tl.append((logical_key, True))
                tc.append((ecc_key, re, lre.dtype, tuple(lre.shape)))
                td.append((lrs.dtype, lre.dtype))
                out.extend((lrs, lre))
            else:
                tl.append((logical_key, False))
                td.append((lrs.dtype, None))
                out.append(lrs)
        state_layout.append(tuple(tl))
        state_checks.append(tuple(tc))
        state_dtypes.append(tuple(td))
    return tuple(state_layout), tuple(state_checks), tuple(state_dtypes), param_slot, grad_slot, clock_slot, stat_slots


def _run_leaf_scoped(
    chain: Sequence[Callable[..., Any]],
    leaf: Leaf,
    leaf_states: Sequence[dict[str, Any]],
    cells: Mapping[str, Any],
    salt: int | Tensor,
    box_spec: _BoxSpec | None,
    *,
    stage: int = 0,
    u: Tensor | None = None,
    initial_p: Tensor | None = None,
) -> None:
    lp_raw = leaf.param.value if isinstance(leaf.param, Stored) else leaf.param
    with _rounding_scope(leaf.step, leaf.offset, leaf.size, salt, box_spec, tuple(lp_raw.shape), stage=stage):
        run_chain(
            chain,
            promote(leaf.grad) if (u is None and initial_p is None) else u,
            leaf,
            leaf_states,
            cells,
            commit=True,
            initial_p=initial_p,
        )


def _unpack_and_run_leaf(
    args: Sequence[Any],
    pos: int,
    *,
    has_param_ecc: bool,
    same_clock: bool,
    stat_keys: tuple[StatKey, ...],
    has_salt_t: bool,
    state_layout: tuple[tuple[tuple[str, bool], ...], ...],
    mesh_groups: tuple[str, ...],
    dim0_group: tuple[str, ...],
    shape: tuple[int, ...],
    size: int,
    offset: int,
    run_chain_fn: Sequence[Callable[..., Any]] | None = None,
    cells: Mapping[str, Any] | None = None,
    box_spec: _BoxSpec | None = None,
    salt: int | None = None,
    stage: int = 0,
) -> tuple[Leaf, list[dict[str, Any]], int]:
    """Unpack one leaf packed by `_pack_leaf_args`; if `run_chain_fn` is set, step and execute it."""
    if has_param_ecc:
        param_t: Tensor | Stored = Stored(args[pos], args[pos + 1])
        pos += 2
    else:
        param_t, pos = args[pos], pos + 1
    grad_t, step_t, pos = args[pos], args[pos + 1], pos + 2
    clock_t = step_t if same_clock else args[pos]
    pos += 0 if same_clock else 1
    extra_stats: Mapping[StatKey, Tensor] = (
        {sk: args[pos + idx] for idx, sk in enumerate(stat_keys)} if stat_keys else _EMPTY_STATS
    )
    pos += len(stat_keys)
    salt_val: int | Tensor = args[pos] if has_salt_t else (0 if salt is None else salt)
    pos += 1 if has_salt_t else 0
    leaf_states: list[dict[str, Any]] = []
    for t_layout in state_layout:
        st: dict[str, Any] = {}
        for k, is_stored in t_layout:
            st[k] = Stored(args[pos], args[pos + 1]) if is_stored else args[pos]
            pos += 2 if is_stored else 1
        leaf_states.append(st)
    leaf = Leaf(param_t, grad_t, step_t, clock_t, mesh_groups, size, offset, False, extra_stats, dim0_group, shape)
    if run_chain_fn is not None and cells is not None:
        step_t.add_(1)
        _run_leaf_scoped(run_chain_fn, leaf, leaf_states, cells, salt_val, box_spec, stage=stage)
    return leaf, leaf_states, pos


class Optimizer(torch.optim.Optimizer):
    """Generic base for composable transform optimizers.

    Shared options: `gradient` (None, `StatKey`, or `StatProducer`), `storage_dtype` (`"float32"`,
    `"bfloat16+8"`, `"bfloat16"`, or `"float16"`), `master_weights` (`False`, `None`,
    `True`/`"bfloat16+16"`, or `"bfloat16+8"`), `cross_layer_sharding` (`"shard"`, `"world"`, or
    `False`), and `compile_mode` (`"max-autotune-no-cudagraphs"` or `"default"`)."""

    chains: dict[str, tuple[Callable[..., Any], ...]] = {}
    stat_options: tuple[str, ...] = ("gradient",)
    options: tuple[str, ...] = ("gradient", "storage_dtype", "master_weights", "stats")

    def __init__(
        self,
        params: Any,
        defaults: dict[str, Any] | None = None,
        *,
        chains: Mapping[str, Sequence[Callable[..., Any]]] | Sequence[Callable[..., Any]] | None = None,
        route: Callable[[Tensor, Mapping[str, Any]], str] | None = None,
        gradient: StatKey | Any = None,
        storage_dtype: StorageDtype = "float32",
        master_weights: MasterWeightsSpec = False,
        cross_layer_sharding: Literal["shard", "world", False] = "shard",
        compile_mode: CompileMode | None = None,
        **extra_defaults: Any,
    ) -> None:
        if chains is not None:
            self.chains = (
                {n: tuple(c) for n, c in chains.items()} if isinstance(chains, Mapping) else {"all": tuple(chains)}
            )
        self._route_fn = route
        if cross_layer_sharding is True:
            raise ValueError("cross_layer_sharding=True is ambiguous; pass 'shard' (default) or 'world'")
        if cross_layer_sharding is False:
            self._sharding_mode: Literal["world", "shard", "replicated"] = "replicated"
        elif isinstance(cross_layer_sharding, str) and cross_layer_sharding in ("shard", "world"):
            self._sharding_mode = cross_layer_sharding  # type: ignore[assignment]
        else:
            raise ValueError(
                f"invalid cross_layer_sharding={cross_layer_sharding!r}; expected 'shard', 'world', or False"
            )
        self.cross_layer_sharding = cross_layer_sharding
        self.compile_mode: CompileMode = _resolve_compile_mode(compile_mode)
        merged = {
            **(defaults or {}),
            **extra_defaults,
            "gradient": gradient,
            "storage_dtype": storage_dtype,
            "master_weights": master_weights,
        }
        self._normalize_group(merged)
        for name, chain in self.chains.items():
            if not chain:
                raise ValueError(f"chain {name!r} is empty")
            chain_storage_keys(chain, merged)
        self.hyper(merged)
        self._validate_group_stats(merged)
        self._owners: dict[int, int] = {}
        self._loads: dict[tuple[int, ...], dict[int, float]] = {}
        self._cells: dict[int, dict[str, list[Any]]] = {}
        self._compiled: OrderedDict[Any, Callable[..., Any]] = OrderedDict()
        self._plans: OrderedDict[tuple[Any, ...], CompiledStepPlan] = OrderedDict()
        self._exchanges: OrderedDict[tuple[Any, ...], tuple[int, AnyExchange]] = OrderedDict()
        self._shard_meta: dict[int, _ShardInfo] = {}
        self._unseeded: set[int] = set()
        self._bw_handles: weakref.WeakSet[BackwardStepHandle] = weakref.WeakSet()
        super().__init__(params, merged)
        for group in self.param_groups:
            self._normalize_group(group)
            for p in group["params"]:
                _check_not_fsdp1(p)
            self.hyper(group)
            self._validate_group_stats(group)
        # Re-balance all initial whole leaves jointly across all initial groups.
        self._owners.clear()
        self._loads.clear()
        self._assign_whole_list(
            [
                (p, g, self.chains[self.route(p, g)])
                for g in self.param_groups
                for p in g["params"]
                if any(fn.whole for fn in self.chains[self.route(p, g)])
            ]
        )

    def _normalize_group(self, group: dict[str, Any]) -> None:
        for opt_name in self.stat_options:
            if opt_name in group:
                group[opt_name] = _serialize_stat_key(group[opt_name])
        if "stats" in group and group["stats"] is not None:
            group["stats"] = tuple(_serialize_stat_key(s) for s in group["stats"])
        group["master_weights"] = _normalize_master_weights(group.get("master_weights", False))

    def _chain_reads(self, chain: Sequence[Callable[..., Any]], group: Mapping[str, Any] | None = None) -> set[StatKey]:
        return {key for fn in chain for key in reads_of(fn, group)}

    def _validate_group_stats(self, group: Mapping[str, Any]) -> None:
        all_reads = {key for chain in self.chains.values() for key in self._chain_reads(chain, group)}
        for opt_name in self.stat_options:
            sk = resolve_stat_key(group.get(opt_name))
            if sk is not None and opt_name != "gradient" and sk not in all_reads:
                raise ValueError(f"{type(self).__name__} does not support {opt_name}={sk.name!r}")
        for stat in group.get("stats", ()):
            sk = resolve_stat_key(stat)
            if sk is None or sk not in all_reads:
                raise ValueError(f"{type(self).__name__} does not consume stat {stat!r}")

    def route(self, param: Tensor, group: Mapping[str, Any]) -> str:
        return self._route_fn(param, group) if self._route_fn is not None else next(iter(self.chains))

    def constants(self, group: Mapping[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for chain in self.chains.values():
            for fn in chain:
                for name, value in constants_of(fn, group).items():
                    if name in out and out[name] != value:
                        raise ValueError(f"transforms disagree on constant {name!r}")
                    out[name] = value
        return out

    def advance(self, group: dict[str, Any]) -> None:
        """Once per step, after the group's step count moved."""

    def prepare(self, group: dict[str, Any]) -> None:
        group.setdefault("step", 0)

    def clock(self, param: Tensor, group: Mapping[str, Any], step: Tensor, cells: Mapping[str, Any]) -> Tensor:
        return step

    def hyper(self, group: Mapping[str, Any], dtype: torch.dtype = torch.float64) -> dict[str, float]:
        resolve_stat_key(group.get("gradient"))
        if group.get("storage_dtype", "float32") not in CODECS:
            raise ValueError(f"invalid storage_dtype={group.get('storage_dtype')!r}")
        _normalize_master_weights(group.get("master_weights", False))
        cells = {
            "lr": checked("lr", group["lr"]),
            "weight_decay": checked("weight_decay", group.get("weight_decay", 0.0)),
        }
        for chain in self.chains.values():
            for fn in chain:
                for name, value in fn.hyper(group).items():
                    if name in cells and cells[name] != value:
                        raise ValueError(f"transforms disagree on {name}")
                    cells[name] = value
        if "eps" in cells and cells["eps"] < torch.finfo(dtype).tiny:
            raise ValueError(f"eps={cells['eps']!r} underflows the {dtype} compute dtype")
        return cells

    def _leaf_cost(self, param: Tensor, group: Mapping[str, Any], chain: Sequence[Callable[..., Any]]) -> int:
        declared = [fn.cost(param, group) for fn in chain if fn.cost is not None]
        return max(declared) if declared else param.numel() * (math.prod(param.shape[:1]) + math.prod(param.shape[1:]))

    def _assign_whole_list(
        self, entries: Sequence[tuple[Tensor, Mapping[str, Any], Sequence[Callable[..., Any]]]]
    ) -> None:
        pending = [(p, g, ch) for p, g, ch in entries if id(p) not in self._owners]
        if not pending:
            return
        local_rank = rank()
        if self._sharding_mode == "replicated":
            for p, _, _ in pending:
                self._owners[id(p)] = local_rank
            return
        w, items = world(), []
        for p, g, ch in pending:
            lay = layout(p)
            if self._sharding_mode == "shard":
                if lay.replicated:
                    self._owners[id(p)] = local_rank
                    continue
                cands = tuple(lay.group_members(local_rank))
            else:
                cands = tuple(lay.mesh_ranks) if lay.mesh_ranks else tuple(range(w))
            items.append((p, self._leaf_cost(p, g, ch), cands))
        if not items:
            return
        for (p, _, _), owner in zip(
            items, assign_owners([c for _, c, _ in items], [cd for _, _, cd in items], self._loads)
        ):
            self._owners[id(p)] = owner

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        merged = {**self.defaults, **{k: v for k, v in param_group.items() if k != "params"}}
        self._normalize_group(merged)
        self.hyper(merged)
        self._validate_group_stats(merged)
        super().add_param_group(param_group)
        added = self.param_groups[-1]
        self._normalize_group(added)
        for p in added["params"]:
            _check_not_fsdp1(p)
        self._assign_whole_list(
            [
                (p, added, self.chains[self.route(p, added)])
                for p in added["params"]
                if any(fn.whole for fn in self.chains[self.route(p, added)])
            ]
        )
        self._plans.clear()

    def state_dict(self) -> dict[str, Any]:
        sd = super().state_dict()
        if (
            self._sharding_mode != "replicated"
            and dist.is_initialized()
            and world() > 1
            and _dcp_wants_full_state_dict()
        ):
            gather_owner_state_to_rank0(sd)
        return sd

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        for group in state_dict["param_groups"]:
            merged = {**self.defaults, **{k: v for k, v in group.items() if k != "params"}}
            self._normalize_group(merged)
            self.hyper(merged)
            self._validate_group_stats(merged)
        preserve = getattr(torch.optim, "preserve_state_dtype_on_load", None)
        if preserve is not None:
            with preserve():
                super().load_state_dict(state_dict)
        else:
            super().load_state_dict(state_dict)
        params, pg_by_id = {}, {}
        for saved, group in zip(state_dict["param_groups"], self.param_groups):
            self._normalize_group(group)
            params.update(zip(saved["params"], group["params"]))
            for p in group["params"]:
                pg_by_id[id(p)] = group
        local_rank = rank()
        for index, saved in state_dict["state"].items():
            param = params[index]
            drop_keys: set[str] = set()
            if self._sharding_mode != "replicated":
                group = pg_by_id[id(param)]
                chain = self.chains[self.route(param, group)]
                split = _whole_split(chain)
                if split > 0 and self._owners.get(id(param), local_rank) != local_rank:
                    drop_keys = {sk for km in chain_storage_keys(chain, group, param)[:split] for _, sk in km}
            st_p = self.state[param]
            for key, value in saved.items():
                if key in drop_keys or key.removesuffix(".ecc") in drop_keys:
                    st_p.pop(key, None)
                elif isinstance(value, Tensor):
                    st_p[key] = value.detach().to(device=param.device, copy=True)
        self._cells.clear()
        self._shard_meta.clear()
        self._unseeded.clear()
        self._plans.clear()
        self._compiled.clear()
        for handle in list(self._bw_handles):
            handle.clear_cache()

    def zero_grad(self, set_to_none: bool = True) -> None:
        super().zero_grad(set_to_none)
        for group in self.param_groups:
            grad_key = resolve_stat_key(group.get("gradient"))
            group_stats = {sk.name for chain in self.chains.values() for sk in self._chain_reads(chain, group)}
            if grad_key is not None:
                group_stats.add(grad_key.name)
            for param in group["params"]:
                for name in group_stats | _registered_stat_names(param):
                    value = getattr(param, name, None)
                    if value is not None:
                        setattr(param, name, None) if set_to_none else value.zero_()

    def gradient(self, param: Tensor, group: Mapping[str, Any]) -> Tensor:
        grad_key = resolve_stat_key(group.get("gradient"))
        return local(param.grad if grad_key is None else getattr(param, grad_key.name))

    def _exchange_entry_for(
        self, group: Mapping[str, Any], owner_params: Sequence[Tensor], layout_tensors: Sequence[Tensor]
    ) -> tuple[int, AnyExchange]:
        key = (self._sharding_mode, *(id(p) for p in owner_params), *(tuple(t.shape) for t in layout_tensors))
        entry = self._exchanges.get(key)
        if entry is not None:
            self._exchanges.move_to_end(key)
            return entry
        self._assign_whole_list([(p, group, self.chains[self.route(p, group)]) for p in owner_params])
        layouts = [layout(t) for t in layout_tensors]
        ex: AnyExchange = (
            Exchange(layouts, [self._owners[id(p)] for p in owner_params], mode=self._sharding_mode)
            if self._sharding_mode in ("world", "shard")
            else AllGatherExchange(layouts)
        )
        entry = self._exchanges[key] = (next(_EXCHANGE_SEQ), ex)
        if len(self._exchanges) > _EXCHANGE_CACHE:
            self._exchanges.popitem(last=False)
        return entry

    def _exchange_entry(self, group: Mapping[str, Any], matrix: Sequence[Tensor]) -> tuple[int, AnyExchange]:
        return self._exchange_entry_for(group, matrix, matrix)

    def _exchange(self, group: Mapping[str, Any], matrix: Sequence[Tensor]) -> AnyExchange:
        return self._exchange_entry(group, matrix)[1]

    def _ensure_param_ecc(
        self, param: Tensor, mw: str | None, state: MutableMapping[str, Tensor] | None = None
    ) -> bool:
        st_p = self.state[param] if state is None else state
        if mw is None:
            return False
        if param.dtype is torch.float16:
            raise ValueError(f"master_weights={mw!r} is only supported for bfloat16 parameters (got torch.float16)")
        if param.dtype is not torch.bfloat16:
            return False
        expected_dt = MASTER_CODECS[mw][1]
        if "param.ecc" not in st_p:
            st_p["param.ecc"] = _zeros_ecc(param, expected_dt)
        elif st_p["param.ecc"].dtype is not expected_dt:
            raise ValueError(
                f"existing param.ecc dtype {st_p['param.ecc'].dtype} does not match master_weights={mw!r} "
                f"(expected {expected_dt}); refusing to silently zero master-weight correction"
            )
        return True

    def _shard_info(self, param: Tensor) -> tuple[tuple[str, ...], tuple[str, ...], int, _BoxSpec | None]:
        mg, d0, off, box, _ = _param_shard_info(self._shard_meta, param)
        return mg, d0, off, box

    def _cells_for(
        self, index: int, group: Mapping[str, Any], device: torch.device, values: dict[str, float] | None = None
    ) -> dict[str, Tensor]:
        return _update_cells(self._cells, index, device, self.hyper(group) if values is None else values)

    def _init(
        self,
        param: Tensor,
        group: Mapping[str, Any],
        chain: Sequence[Callable[..., Any]],
        full_param: Tensor | None,
        full_grad: Tensor | None,
        owned: bool,
        local_grad: Tensor | None = None,
        salt: int = 1,
    ) -> dict[str, Tensor]:
        state: dict[str, Tensor] = {"step": torch.zeros((), dtype=torch.int64, device=param.device)}
        self._ensure_param_ecc(param, _normalize_master_weights(group.get("master_weights", False)), state)
        split = _whole_split(chain)
        if not owned and split == len(chain):
            return state
        storage = group.get("storage_dtype", "float32")
        if storage != "float32" and param.dtype is torch.float64:
            raise ValueError(f"storage_dtype={storage!r} is not supported for torch.float64 parameters; use 'float32'")
        wide_dtype, (narrow_dtype, correction) = wide(param.dtype), CODECS[storage]
        _, _, p_offset, p_box_spec = self._shard_info(param)
        key_maps = chain_storage_keys(chain, group, full_param if (split > 0 and full_param is not None) else param)
        for t_idx, (fn, key_map) in enumerate(zip(chain, key_maps)):
            is_whole = t_idx < split
            if is_whole and not owned:
                continue
            tp, tg = (
                (full_param, full_grad) if is_whole else (param, local_grad if local_grad is not None else full_grad)
            )
            assert tp is not None and tg is not None
            for k_idx, (slot, (_, storage_key)) in enumerate(zip(resolve_slots(fn, group, tp), key_map)):
                raw_val = (
                    slot.init(tp, tg, group, wide_dtype)
                    if slot.init is not None
                    else torch.zeros_like(tp, dtype=wide_dtype)
                )
                if raw_val is None:
                    continue
                if narrow_dtype is not None and raw_val.ndim > 0 and not slot.wide and raw_val.is_floating_point():
                    value = torch.zeros_like(raw_val, dtype=narrow_dtype)
                    ecc = _zeros_ecc(value, correction) if correction is not None else None
                    if raw_val.numel() and not raw_val.is_meta:
                        mp = (not is_whole) and raw_val.shape == param.shape
                        r_off, r_size = (p_offset, param.numel()) if mp else (0, raw_val.numel())
                        r_box, r_loc = (p_box_spec, tuple(local(raw_val).shape)) if mp else (None, None)
                        dst: Tensor | Stored = Stored(local(value), local(ecc)) if ecc is not None else local(value)
                        with _rounding_scope(
                            state["step"], r_off, r_size, salt * 37 + t_idx * 13 + k_idx, r_box, r_loc
                        ):
                            store(dst, local(raw_val))
                    state[storage_key] = value
                    if ecc is not None:
                        state[storage_key + ".ecc"] = ecc
                else:
                    state[storage_key] = raw_val
        return state

    def _compiled_for(self, key: Any, plan: tuple[_GroupPlan, ...]) -> Callable[..., Any]:
        compiled = self._compiled.get(key)
        if compiled is not None:
            self._compiled.move_to_end(key)
            return compiled

        def run(*flat_args: Any) -> None:
            pos = 0
            for gp in plan:
                cells: dict[str, Any] = {name: flat_args[pos + i] for i, name in enumerate(gp.cell_names)}
                pos += len(gp.cell_names)
                cells["_memo"] = {}
                leaves, states = [], []
                for lm, leaf_layout in zip(gp.leaf_meta, gp.state_layout):
                    leaf, leaf_states, pos = _unpack_and_run_leaf(
                        flat_args,
                        pos,
                        has_param_ecc=lm.has_param_ecc,
                        same_clock=lm.same_clock,
                        stat_keys=lm.stat_keys,
                        has_salt_t=False,
                        state_layout=leaf_layout,
                        mesh_groups=lm.mesh_groups,
                        dim0_group=lm.dim0_group,
                        shape=lm.shape,
                        size=lm.size,
                        offset=lm.offset,
                    )
                    leaves.append(leaf)
                    states.append(leaf_states)
                bucket_salts: list[Tensor | None] = []
                for bucket in gp.buckets:
                    bucket_salts.append(flat_args[pos] if len(bucket) > 1 else None)
                    pos += 1 if len(bucket) > 1 else 0
                for leaf in leaves:
                    leaf.step.add_(1)

                # Launch whole-leaf gathers before running local elementwise chains to overlap comm and compute.
                param_h = (
                    gp.parameters.gather_async(
                        [
                            leaves[i].param.value if isinstance(leaves[i].param, Stored) else leaves[i].param
                            for i in gp.reads
                        ],
                        gp.param_dtypes,
                    )
                    if gp.reads and gp.parameters is not None
                    else None
                )
                ecc_h = (
                    gp.param_ecc_ex.gather_async(
                        [leaves[i].param.correction for i in gp.reads_ecc], gp.param_ecc_dtypes
                    )
                    if gp.reads_ecc and gp.param_ecc_ex is not None
                    else None
                )
                stat_hs = [
                    (sk, rs, ex, ex.gather_async([leaves[i].stats[sk] for i in rs], dts))
                    for sk, rs, ex, dts in gp.stat_exchanges
                ]
                local_grads = [leaves[i].grad for i in gp.active_whole]
                grad_h = (
                    gp.exchange.gather_async(local_grads, gp.grad_dtypes)
                    if gp.active_whole and gp.exchange is not None
                    else None
                )

                for i in range(len(gp.chains)):
                    if gp.splits[i] == 0 and i not in gp.skip:
                        _run_leaf_scoped(
                            gp.chains[i], leaves[i], states[i], cells, gp.leaf_meta[i].salt, gp.leaf_meta[i].box_spec
                        )
                if grad_h is None or gp.exchange is None:
                    continue

                whole_leaves = list(leaves)
                full_ecc = (
                    {i: fe for i, fe in zip(gp.reads_ecc, gp.param_ecc_ex.finish_gather(ecc_h)) if fe is not None}
                    if ecc_h is not None and gp.param_ecc_ex is not None
                    else {}
                )
                if param_h is not None and gp.parameters is not None:
                    for i, full in zip(gp.reads, gp.parameters.finish_gather(param_h)):
                        if full is not None:
                            whole_leaves[i] = whole_leaves[i]._replace(
                                param=Stored(full, full_ecc[i]) if i in full_ecc else full
                            )
                for sk, readers, stat_ex, sh in stat_hs:
                    for i, full in zip(readers, stat_ex.finish_gather(sh)):
                        if full is not None:
                            whole_leaves[i] = whole_leaves[i]._replace(stats={**whole_leaves[i].stats, sk: full})

                gathered = gp.exchange.finish_gather(grad_h)
                updates: list[Tensor | None] = [None] * len(gp.active_whole)
                reads_set = set(gp.reads)
                for b_idx, bucket in enumerate(gp.buckets):
                    if len(bucket) == 1:
                        pos_idx = bucket[0]
                        i = gp.active_whole[pos_idx]
                        split, full = gp.splits[i], gathered[pos_idx]
                        leaf = whole_leaves[i]._replace(grad=full, group=(), dim0_group=(), offset=0)
                        commit_here = (
                            gp.whole_commits[pos_idx]
                            and split == len(gp.chains[i])
                            and not gp.leaf_meta[i].has_param_ecc
                        )
                        if gp.whole_commits[pos_idx] and i not in reads_set:
                            p_dt = leaf.param.dtype if commit_here else wide(leaf.param.dtype)
                            leaf = leaf._replace(param=torch.empty(gp.shapes[i], dtype=p_dt, device=full.device))
                        with _rounding_scope(leaf.step, 0, leaf.size, gp.leaf_meta[i].salt):
                            out = run_chain(
                                gp.chains[i][:split],
                                promote(leaf.grad),
                                leaf,
                                states[i][:split],
                                cells,
                                commit=commit_here,
                            )
                        updates[pos_idx] = (leaf.param if commit_here else out).view(gp.shapes[i])  # type: ignore[union-attr]
                        continue
                    idxs = [gp.active_whole[p_idx] for p_idx in bucket]
                    i0 = idxs[0]
                    split, shape = gp.splits[i0], gp.shapes[i0]
                    has_ecc = gp.leaf_meta[i0].has_param_ecc
                    commit_here = gp.whole_commits[bucket[0]] and split == len(gp.chains[i0]) and not has_ecc
                    full_grad = torch.stack([gathered[p_idx] for p_idx in bucket])
                    if i0 in reads_set:
                        full_param: Tensor | Stored = (
                            Stored(
                                torch.stack([whole_leaves[i].param.value for i in idxs]),
                                torch.stack([whole_leaves[i].param.correction for i in idxs]),
                            )
                            if has_ecc
                            else torch.stack([whole_leaves[i].param for i in idxs])
                        )
                    else:
                        p_dt = (
                            (whole_leaves[i0].param.dtype if commit_here else wide(whole_leaves[i0].param.dtype))
                            if gp.whole_commits[bucket[0]]
                            else whole_leaves[i0].param.dtype
                        )
                        full_param = torch.empty((len(idxs), *shape), dtype=p_dt, device=full_grad.device)
                    w_sks = gp.whole_stat_keys[bucket[0]]
                    b_stats = (
                        {sk: torch.stack([whole_leaves[i].stats[sk] for i in idxs]) for sk in w_sks}
                        if w_sks
                        else _EMPTY_STATS
                    )
                    b_leaf = Leaf(
                        full_param,
                        full_grad,
                        torch.stack([whole_leaves[i].step for i in idxs]),
                        torch.stack([whole_leaves[i].clock for i in idxs]),
                        (),
                        whole_leaves[i0].size,
                        0,
                        True,
                        b_stats,
                        (),
                        shape,
                    )
                    b_entries: list[_BatchEntry] = []
                    b_states = []
                    for t_idx in range(split):
                        b_st = {k: _BatchEntry([states[i][t_idx][k] for i in idxs]) for k in states[i0][t_idx]}
                        b_entries.extend(b_st.values())
                        b_states.append(b_st)
                    with _rounding_scope(b_leaf.step, 0, b_leaf.size, bucket_salts[b_idx]):  # type: ignore[arg-type]
                        out = run_chain(
                            gp.chains[i0][:split], promote(full_grad), b_leaf, b_states, cells, commit=commit_here
                        )
                    _flush_batch(b_entries)
                    out_batch = b_leaf.param if commit_here else out
                    for k, p_idx in enumerate(bucket):
                        updates[p_idx] = out_batch[k].view(shape)  # type: ignore[index]

                for pos_idx, (i, shard) in enumerate(
                    zip(gp.active_whole, gp.exchange.scatter(updates, local_grads, gp.update_dtypes))
                ):
                    split, tail, lm = gp.splits[i], gp.chains[i][gp.splits[i] :], gp.leaf_meta[i]
                    lp_raw = leaves[i].param.value if isinstance(leaves[i].param, Stored) else leaves[i].param
                    val = shard.view_as(lp_raw)
                    if gp.whole_commits[pos_idx] and not tail:
                        if lm.has_param_ecc:
                            with _rounding_scope(
                                leaves[i].step, lm.offset, lm.size, lm.salt, lm.box_spec, tuple(lp_raw.shape)
                            ):
                                store(leaves[i].param, val)
                        else:
                            lp_raw.copy_(val)
                    elif gp.whole_commits[pos_idx]:
                        _run_leaf_scoped(
                            tail,
                            leaves[i],
                            states[i][split:],
                            cells,
                            lm.salt,
                            lm.box_spec,
                            stage=1,
                            initial_p=promote(val),
                        )
                    else:
                        _run_leaf_scoped(
                            tail, leaves[i], states[i][split:], cells, lm.salt, lm.box_spec, stage=1, u=promote(val)
                        )

        compiled = self._compiled[key] = compile_step(run, mode=self.compile_mode, combo=True)
        if len(self._compiled) > _CACHE:
            self._compiled.popitem(last=False)
        return compiled

    def _active(self, group: Mapping[str, Any]) -> list[Tensor]:
        active = [param for param in group["params"] if param.grad is not None]
        grad_key = resolve_stat_key(group.get("gradient"))
        for param in active:
            _validate_grad(param)
            if grad_key is not None:
                _validate_stat(param, grad_key, kind="gradient stat")
            for sk in self._chain_reads(self.chains[self.route(param, group)], group):
                _validate_stat(param, sk)
        return active

    def _seed_params(
        self,
        group: Mapping[str, Any],
        params: Sequence[Tensor],
        chains: Sequence[Sequence[Callable[..., Any]]],
        whole: Sequence[int],
        grads: Sequence[Tensor] | None = None,
        group_idx: int = 0,
    ) -> list[int]:
        """Initialize state for uninitialized leaves; `grads=None` uses zero gradients without compiling."""
        fresh = (
            [i for i, p in enumerate(params) if not self.state[p]]
            if grads is None
            else [i for i, p in enumerate(params) if not self.state[p] or id(p) in self._unseeded]
        )
        if not fresh:
            return fresh
        param_pos = {id(p): p_pos for p_pos, p in enumerate(group["params"])}
        fresh_whole = [i for i in fresh if i in whole]
        whole_map: dict[int, tuple[Tensor | None, Tensor | None]] = {}
        if fresh_whole:
            sub = self._exchange(group, [params[i] for i in fresh_whole])
            p_locs = [local(params[i]) for i in fresh_whole]
            g_locs = [torch.zeros_like(f) for f in p_locs] if grads is None else [grads[i] for i in fresh_whole]
            full_ps = sub.gather(p_locs, [params[i].dtype for i in fresh_whole])
            full_gs = sub.gather(g_locs, [g.dtype for g in g_locs])
            whole_map = {i: (fp, fg) for i, fp, fg in zip(fresh_whole, full_ps, full_gs)}
        grad_key = resolve_stat_key(group.get("gradient"))
        for i in fresh:
            p = params[i]
            local_src = (
                torch.zeros_like(p) if grads is None else (p.grad if grad_key is None else getattr(p, grad_key.name))
            )
            fp, fg = whole_map.get(i, (p, local_src))
            salt = group_idx * 1_000_003 + param_pos.get(id(p), i) + 1
            st = self.state[p]
            st.clear()
            st.update(self._init(p, group, chains[i], fp, fg, fp is not None, local_grad=local_src, salt=salt))
            if grads is None:
                if any(fn.seeds for fn in chains[i]):
                    self._unseeded.add(id(p))
            else:
                self._unseeded.discard(id(p))
        return fresh

    @torch.no_grad()
    def init_state(self) -> None:
        """Allocate optimizer state buffers without modifying parameters or compiling kernels."""
        for g_idx, group in enumerate(self.param_groups):
            params = [p for p in group["params"] if p.requires_grad]
            if not params:
                continue
            chains = [self.chains[self.route(p, group)] for p in params]
            self.prepare(group)
            self._seed_params(
                group,
                params,
                chains,
                [i for i, ch in enumerate(chains) if any(fn.whole for fn in ch)],
                grads=None,
                group_idx=g_idx,
            )
        self._plans.clear()

    def _match_plan(
        self,
        plan: CompiledStepPlan,
        active_groups: Sequence[tuple[int, dict[str, Any], list[Tensor]]],
        cell_maps: Sequence[dict[str, Any]],
        routes: tuple[tuple[str, ...], ...],
        device: torch.device,
    ) -> list[tuple[int, Any]] | None:
        if plan.device != device or plan.route_snapshot != routes:
            return None
        dyn: list[tuple[int, Any]] = []
        for g_pos, (_, group, active) in enumerate(active_groups):
            cell_map, c_idx = cell_maps[g_pos], plan.cell_indices[g_pos]
            if tuple(cell_map) != tuple(name for name, _ in c_idx):
                return None
            for name, slot in c_idx:
                if cell_map[name] is not plan.static_args[slot]:
                    dyn.append((slot, cell_map[name]))
            grad_key = resolve_stat_key(group.get("gradient"))
            for ps, st_checks, p in zip(plan.param_specs[g_pos], plan.state_dtypes[g_pos], active):
                if p is not ps.param or not _spec_matches(p, ps.param_spec):
                    return None
                st_p = self.state.get(p)
                if st_p is None or (("param.ecc" in st_p) != ps.has_ecc):
                    return None
                if ps.has_ecc and st_p["param.ecc"].dtype is not ps.ecc_dtype:
                    return None
                for skey, ref_t, dt, shp in st_checks:
                    cur_t = st_p.get(skey)
                    if cur_t is not ref_t or cur_t.dtype is not dt or tuple(cur_t.shape) != shp:
                        return None
                raw_g = p.grad if grad_key is None else getattr(p, grad_key.name, None)
                if not _spec_matches(raw_g, ps.grad_spec):
                    return None
                clock_t = self.clock(p, group, st_p["step"], cell_map)
                if ps.same_clock:
                    if clock_t is not st_p["step"]:
                        return None
                elif clock_t is st_p["step"] or ps.clock_spec is None or not _spec_matches(clock_t, ps.clock_spec):
                    return None
                else:
                    dyn.append((ps.clock_slot, clock_t))
                dyn.append((ps.param_slot, local(p).detach()))
                dyn.append((ps.grad_slot, local(raw_g)))  # type: ignore[arg-type]
                for attr_name, slot, s_spec in ps.stat_slots:
                    raw_s = getattr(p, attr_name, None)
                    if not _spec_matches(raw_s, s_spec):
                        return None
                    dyn.append((slot, local(raw_s)))  # type: ignore[arg-type]
        return dyn

    def _build_plan(
        self,
        plan_key: tuple[Any, ...],
        active_groups: Sequence[tuple[int, dict[str, Any], list[Tensor]]],
        device: torch.device,
        cell_maps: Sequence[dict[str, Any]],
        routes: tuple[tuple[str, ...], ...],
        skips: tuple[frozenset[int], ...],
        opts_list: Sequence[tuple[tuple[str, Any], ...]],
        consts_list: Sequence[dict[str, Any]],
    ) -> tuple[CompiledStepPlan, list[tuple[int, Any]]]:
        keys, group_plans, flat_args = [], [], []
        all_cell_indices, all_param_specs, all_state_dtypes, clear_slots = [], [], [], []
        for g_pos, (index, group, active) in enumerate(active_groups):
            names = routes[g_pos]
            chains = tuple(self.chains[name] for name in names)
            splits = tuple(_whole_split(chain) for chain in chains)
            whole = tuple(i for i, sp in enumerate(splits) if sp > 0)
            skip = skips[g_pos]
            active_whole = tuple(i for i in whole if i not in skip)
            live_grads = [self.gradient(p, group) for p in active]
            ex_id, exchange = (
                self._exchange_entry(group, [active[i] for i in active_whole]) if active_whole else (0, None)
            )
            whole_commits = tuple(any(fn.stage != "direction" for fn in chains[i][: splits[i]]) for i in active_whole)
            whole_reads_map = {i: self._chain_reads(chains[i][: splits[i]], group) for i in active_whole}
            whole_stat_keys_per = tuple(tuple(sorted(whole_reads_map[i], key=lambda sk: sk.name)) for i in active_whole)
            cell_map = cell_maps[g_pos]
            cell_names = tuple(cell_map)
            all_cell_indices.append(tuple((cname, len(flat_args) + ci) for ci, cname in enumerate(cell_names)))
            flat_args.extend(cell_map.values())
            param_pos = {id(p): p_pos for p_pos, p in enumerate(group["params"])}
            mw = _normalize_master_weights(group.get("master_weights", False))
            group["master_weights"] = mw
            grad_key = resolve_stat_key(group.get("gradient"))
            leaf_meta, state_layout, state_dtypes_sig, g_param_specs, g_state_checks, stat_sigs = [], [], [], [], [], []
            for i, p in enumerate(active):
                mg, d0, offset, box_spec = self._shard_info(p)
                st_p, has_ecc = self.state[p], self._ensure_param_ecc(p, mw)
                step_t, lg = st_p["step"], live_grads[i]
                clock_t = self.clock(p, group, step_t, cell_map)
                same_clock = clock_t is step_t
                extra_keys = tuple(sorted(self._chain_reads(chains[i], group), key=lambda sk: sk.name))
                salt = index * 1_000_003 + param_pos[id(p)] + 1
                leaf_meta.append(
                    _LeafMeta(
                        same_clock, has_ecc, extra_keys, mg, d0, tuple(p.shape), p.numel(), offset, box_spec, salt
                    )
                )
                l_layout, l_checks, l_dtypes, p_slot, g_slot, clk_slot, st_slots = _pack_leaf_args(
                    flat_args,
                    p,
                    lg,
                    step_t,
                    st_p,
                    chains[i],
                    group,
                    has_ecc=has_ecc,
                    clock=clock_t,
                    stat_keys=extra_keys,
                )
                state_layout.append(l_layout)
                state_dtypes_sig.append(l_dtypes)
                # Keep dynamic `param`, `grad`, `clock`, and `stat` slots cleared in `static_args`.
                clear_slots.extend(
                    (p_slot, g_slot, *([clk_slot] if clk_slot >= 0 else ()), *(s for _, s, _ in st_slots))
                )
                raw_g = p.grad if grad_key is None else getattr(p, grad_key.name)
                ecc_dt = st_p["param.ecc"].dtype if has_ecc else None
                g_param_specs.append(
                    _ParamSpec(
                        p,
                        _spec_of(p),
                        has_ecc,
                        ecc_dt,
                        p_slot,
                        g_slot,
                        _spec_of(raw_g),
                        same_clock,
                        clk_slot,
                        None if same_clock else _spec_of(clock_t),
                        tuple(st_slots),
                    )
                )
                flat_checks = [("step", step_t, step_t.dtype, tuple(step_t.shape))]
                if has_ecc:
                    lpe = local(st_p["param.ecc"])
                    flat_checks.append(("param.ecc", st_p["param.ecc"], lpe.dtype, tuple(lpe.shape)))
                flat_checks.extend(item for tc in l_checks for item in tc)
                g_state_checks.append(tuple(flat_checks))
                stat_sigs.append(
                    tuple(
                        (sk, tuple(local(getattr(p, sk.name)).shape), local(getattr(p, sk.name)).dtype)
                        for sk in extra_keys
                    )
                )
            all_param_specs.append(tuple(g_param_specs))
            all_state_dtypes.append(tuple(g_state_checks))
            shapes = tuple(ps.param_spec[0] for ps in g_param_specs)
            signature = tuple(
                (
                    names[i],
                    shapes[i],
                    g_param_specs[i].param_spec[1],
                    g_param_specs[i].param_spec[2],
                    g_param_specs[i].param_spec[3],
                    g_param_specs[i].ecc_dtype,
                    live_grads[i].dtype,
                    stat_sigs[i],
                    leaf_meta[i].mesh_groups,
                    leaf_meta[i].dim0_group,
                    leaf_meta[i].offset if leaf_meta[i].mesh_groups else 0,
                    leaf_meta[i].box_spec,
                    leaf_meta[i].salt,
                )
                for i in range(len(active))
            )
            buckets_map: dict[Any, list[int]] = {}
            local_rank = rank()
            for pos_idx, i in enumerate(active_whole):
                if (
                    exchange is not None
                    and self._sharding_mode != "replicated"
                    and self._owners[id(active[i])] != local_rank
                ):
                    continue
                sp = splits[i]
                w_stat_sig = tuple(sig for sig in stat_sigs[i] if sig[0] in whole_reads_map[i])
                b_key = (
                    names[i],
                    sp,
                    whole_commits[pos_idx],
                    sp == len(chains[i]),
                    shapes[i],
                    g_param_specs[i].param_spec[3],
                    g_param_specs[i].ecc_dtype,
                    live_grads[i].dtype,
                    w_stat_sig,
                    state_layout[i][:sp],
                    state_dtypes_sig[i][:sp],
                )
                buckets_map.setdefault(b_key, []).append(pos_idx)
            buckets_t = tuple(tuple(gp_pos) for gp_pos in buckets_map.values())
            for bucket in buckets_t:
                if len(bucket) > 1:
                    flat_args.append(
                        torch.tensor(
                            [leaf_meta[active_whole[p_idx]].salt for p_idx in bucket], dtype=torch.int64, device=device
                        )
                    )
            reads = tuple(i for i in active_whole if any(reads_param_of(fn, group) for fn in chains[i][: splits[i]]))
            param_ex_id, parameters = self._exchange_entry(group, [active[i] for i in reads]) if reads else (0, None)
            reads_ecc = tuple(i for i in reads if leaf_meta[i].has_param_ecc)
            param_ecc_ex_id, param_ecc_ex = (
                self._exchange_entry_for(
                    group, [active[i] for i in reads_ecc], [self.state[active[i]]["param.ecc"] for i in reads_ecc]
                )
                if reads_ecc
                else (0, None)
            )
            param_ecc_dtypes = tuple(local(self.state[active[i]]["param.ecc"]).dtype for i in reads_ecc)
            whole_stat_keys = sorted(
                {sk for i in active_whole for sk in whole_reads_map[i] if sk.sharded}, key=lambda sk: sk.name
            )
            stat_exchanges, stat_ex_ids = [], []
            for sk in whole_stat_keys:
                readers = tuple(i for i in active_whole if sk in whole_reads_map[i])
                s_ex_id, s_ex = self._exchange_entry(group, [active[i] for i in readers])
                s_dtypes = tuple(local(getattr(active[i], sk.name)).dtype for i in readers)
                stat_exchanges.append((sk, readers, s_ex, s_dtypes))
                stat_ex_ids.append((sk.name, s_ex_id, s_dtypes))
            grad_dtypes = tuple(live_grads[i].dtype for i in active_whole)
            param_dtypes = tuple(g_param_specs[i].param_spec[3] for i in reads)
            update_dtypes = tuple(
                (
                    g_param_specs[i].param_spec[3]
                    if (splits[i] == len(chains[i]) and not leaf_meta[i].has_param_ecc)
                    else wide(g_param_specs[i].param_spec[3])
                )
                if whole_commits[pos_idx]
                else wide(live_grads[i].dtype)
                for pos_idx, i in enumerate(active_whole)
            )
            keys.append(
                (
                    index,
                    opts_list[g_pos],
                    tuple(sorted(consts_list[g_pos].items())),
                    tuple(sorted(skip)),
                    ex_id,
                    param_ex_id,
                    param_ecc_ex_id,
                    param_ecc_dtypes,
                    tuple(stat_ex_ids),
                    signature,
                    cell_names,
                    tuple(state_layout),
                    tuple(state_dtypes_sig),
                    buckets_t,
                )
            )
            group_plans.append(
                _GroupPlan(
                    chains,
                    splits,
                    shapes,
                    whole,
                    active_whole,
                    whole_commits,
                    whole_stat_keys_per,
                    skip,
                    exchange,
                    reads,
                    parameters,
                    reads_ecc,
                    param_ecc_ex,
                    param_ecc_dtypes,
                    tuple(stat_exchanges),
                    grad_dtypes,
                    param_dtypes,
                    update_dtypes,
                    cell_names,
                    tuple(leaf_meta),
                    tuple(state_layout),
                    buckets_t,
                )
            )
        compiled_fn = self._compiled_for(tuple(keys), tuple(group_plans))
        clear_t = tuple(clear_slots)
        dyn = [(slot, flat_args[slot]) for slot in clear_t]
        static_args = list(flat_args)
        for slot in clear_t:
            static_args[slot] = None
        plan = CompiledStepPlan(
            compiled_fn,
            tuple(static_args),
            tuple(all_cell_indices),
            clear_t,
            routes,
            tuple(all_param_specs),
            tuple(all_state_dtypes),
            device,
            clear_t,
        )
        self._plans[plan_key] = plan
        self._plans.move_to_end(plan_key)
        if len(self._plans) > _PLAN_CACHE:
            self._plans.popitem(last=False)
        return plan, dyn

    def _run_plan(self, plan: CompiledStepPlan, dyn: Sequence[tuple[int, Any]]) -> None:
        args = list(plan.static_args)
        for slot, val in dyn:
            args[slot] = val
        try:
            plan.compiled_fn(*args)
        finally:
            for slot in plan.clear_slots:
                args[slot] = None

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        if _dcp_or_eval_guard(self, closure, check_eval=False):
            return None
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        active_groups = [(i, g, active) for i, g in enumerate(self.param_groups) if (active := self._active(g))]
        if not active_groups:
            return loss
        device = active_groups[0][2][0].device
        if any(p.device != device for _, _, active in active_groups for p in active):
            raise ValueError("one step runs on one device")
        # Validate every group's hyperparameters before mutating any group's step/advance state.
        pre_narrow = [
            min((wide(p.dtype) for p in active), key=lambda d: torch.finfo(d).max) for _, _, active in active_groups
        ]
        for g_pos, (_, group, _) in enumerate(active_groups):
            self.hyper(group, pre_narrow[g_pos])
        for _, group, _ in active_groups:
            group["step"] = group.get("step", 0) + 1
            self.advance(group)
        cell_maps, consts_list, routes_list, opts_list, skips_list = [], [], [], [], []
        for g_pos, (index, group, active) in enumerate(active_groups):
            values = self.hyper(group, pre_narrow[g_pos])
            consts = self.constants(group)
            cell_maps.append({**self._cells_for(index, group, device, values), **consts})
            consts_list.append(consts)
            names = tuple(self.route(p, group) for p in active)
            routes_list.append(names)
            opts_list.append(tuple((opt, group.get(opt)) for opt in self.options))
            if any(not self.state[p] or id(p) in self._unseeded for p in active):
                chains = tuple(self.chains[name] for name in names)
                whole = tuple(i for i, ch in enumerate(chains) if any(fn.whole for fn in ch))
                fresh = self._seed_params(
                    group, active, chains, whole, grads=[self.gradient(p, group) for p in active], group_idx=index
                )
                skips_list.append(frozenset(i for i in fresh if any(fn.seeds for fn in chains[i])))
            else:
                skips_list.append(frozenset())
        routes, skips = tuple(routes_list), tuple(skips_list)
        plan_key = (
            tuple(index for index, _, _ in active_groups),
            tuple(tuple(p.grad is not None for p in group["params"]) for _, group, _ in active_groups),
            tuple(opts_list),
            routes,
            tuple(tuple(sorted(c.items())) for c in consts_list),
            tuple(tuple(sorted(s)) for s in skips),
        )
        plan = self._plans.get(plan_key)
        dyn = self._match_plan(plan, active_groups, cell_maps, routes, device) if plan is not None else None
        if plan is None or dyn is None:
            plan, dyn = self._build_plan(
                plan_key, active_groups, device, cell_maps, routes, skips, opts_list, consts_list
            )
        else:
            self._plans.move_to_end(plan_key)
        self._run_plan(plan, dyn)
        return loss


SAMNormalizer = Literal["global", "leaf", "rms"] | Callable[..., Any] | None


def _local_max_fp64(v: Tensor, dev: torch.device) -> Tensor:
    return v.abs().amax().to(torch.float64) if v.numel() else torch.zeros((), dtype=torch.float64, device=dev)


def _perturb(
    groups: Sequence[tuple[Sequence[tuple[Tensor, Tensor, Tensor | None, tuple[str, ...], int]], Tensor]],
    adaptive: Sequence[bool],
    normalizer: SAMNormalizer,
    eps_val: float,
    mg_sizes: Mapping[tuple[str, ...], int],
    cross_group: str | None = None,
) -> list[Tensor]:
    """Save every active leaf (and optional `param.ecc`), then perturb deterministically via `write_modal`."""
    saved: list[Tensor] = []
    entries: list[tuple[Tensor | Stored, Tensor, Tensor, Tensor, Leaf, Tensor, bool]] = []
    for (leaves, ball), squared in zip(groups, adaptive):
        for param, grad, ecc, mesh_groups, size in leaves:
            saved.append(param.clone())
            if ecc is not None:
                saved.append(ecc.clone())
                target: Tensor | Stored = Stored(param, ecc)
            else:
                target = param
            p, g = promote(target), promote(grad)
            entries.append(
                (
                    target,
                    p,
                    g,
                    g * p.square() if squared else g,
                    Leaf(target, grad, None, None, mesh_groups, size, 0, False, _EMPTY_STATS),
                    ball,
                    squared,
                )
            )
    if not entries:
        return saved
    if callable(normalizer):
        dirs = normalizer([(p, g, leaf_ref, sq) for _, p, g, _, leaf_ref, _, sq in entries], eps_val)
        for (target, p, _, _, _, ball, _), direction in zip(entries, dirs, strict=True):
            write_modal(target, p + direction.to(p.dtype) * ball.to(p.dtype))
        return saved
    if normalizer is None:
        for target, p, _, raw_step, _, ball, _ in entries:
            write_modal(target, p + raw_step * ball.to(p.dtype))
        return saved
    by_mg: dict[tuple[str, ...], list[tuple[int, Tensor]]] = {}
    for idx, (_, p, g, _, leaf_ref, _, sq) in enumerate(entries):
        by_mg.setdefault(_group_tuple(leaf_ref.group), []).append((idx, g * p.abs() if sq else g))
    sorted_mgs = sorted(by_mg, key=lambda mg: (-mg_sizes.get(mg, 1), mg))
    if normalizer == "global":
        dev = entries[0][1].device
        if all(v.dtype is not torch.float64 for items in by_mg.values() for _, v in items):
            top: Tensor | None = None
            group_sqs = [
                _reduce_over(torch.stack([v.to(torch.float64).square().sum() for _, v in by_mg[mg]]).sum(), "sum", mg)
                for mg in sorted_mgs
            ]
        else:
            group_maxes = [
                _reduce_over(torch.stack([_local_max_fp64(v, dev) for _, v in by_mg[mg]]).amax(), "max", mg)
                for mg in sorted_mgs
            ]
            top = _reduce_over(torch.stack(group_maxes).amax().clamp_min(0.0), "max", cross_group).clamp_min(0.0)
            top_safe = safe_scale(top)
            group_sqs = [
                _reduce_over(
                    torch.stack(
                        [(v / top_safe.to(v.dtype)).square().sum(dtype=torch.float64) for _, v in by_mg[mg]]
                    ).sum(),
                    "sum",
                    mg,
                )
                for mg in sorted_mgs
            ]
        total_sq = _reduce_over(torch.stack(group_sqs).sum(), "sum", cross_group)
        g_norm = (total_sq.sqrt() if top is None else top * total_sq.sqrt()) + eps_val
        for target, p, _, raw_step, _, ball, _ in entries:
            write_modal(target, p + raw_step * (ball / g_norm).to(p.dtype))
        return saved
    norms: list[Tensor | None] = [None] * len(entries)
    for mg in sorted_mgs:
        items = by_mg[mg]
        for (idx, _), n_val in zip(
            items, leaf_norms([v for _, v in items], Leaf(None, None, None, None, mg, 0, 0, False, _EMPTY_STATS))
        ):
            norms[idx] = n_val
    for (target, p, _, raw_step, leaf_ref, ball, _), n in zip(entries, norms):
        assert n is not None
        if normalizer == "rms":
            n = n / math.sqrt(max(leaf_ref.size, 1))
        write_modal(target, p + raw_step * (ball.to(p.dtype) / (n + eps_val)))
    return saved


def _restore(params: Sequence[Tensor], saved: Sequence[Tensor]) -> None:
    for param, old in zip(params, saved):
        param.copy_(old)


class SAM(torch.optim.Optimizer):
    """Sharpness-Aware Minimization (ASAM by default): pause observations, perturb by `ball` under
    `normalizer`, evaluate the closure, restore, and step the wrapped optimizer."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        ball: float = 0.1,
        adaptive: bool = True,
        normalizer: SAMNormalizer = "global",
        eps: float = 1e-12,
        process_group: dist.ProcessGroup | None = None,
        compile_mode: CompileMode | None = None,
    ) -> None:
        if normalizer is not None and normalizer not in ("global", "leaf", "rms") and not callable(normalizer):
            raise ValueError(
                f"invalid SAM normalizer={normalizer!r}; expected 'global', 'leaf', 'rms', None, or callable"
            )
        checked("ball", ball, 0.0)
        checked("eps", eps, 0.0, low_open=True)
        self.optimizer, self.normalizer, self.eps, self.process_group = optimizer, normalizer, float(eps), process_group
        self.compile_mode: CompileMode = _resolve_compile_mode(
            getattr(optimizer, "compile_mode", None) if compile_mode is None else compile_mode
        )
        self._init_done = False
        super().__init__(optimizer.param_groups, dict(ball=float(ball), adaptive=bool(adaptive)))
        self._sync_groups()
        self._init_done = True
        self._cells: dict[int, dict[str, list[Any]]] = {}
        self._compiled: OrderedDict[Any, Callable[..., Any]] = OrderedDict()
        self._shard_meta: dict[int, _ShardInfo] = {}
        self._norm_ref: Any = None
        self._norm_gen = 0

    def _normalizer_key(self) -> Any:
        if not callable(self.normalizer):
            return self.normalizer
        if self.normalizer is not self._norm_ref:
            self._norm_ref, self._norm_gen = self.normalizer, self._norm_gen + 1
        return ("callable", self._norm_gen)

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        if not getattr(self, "_init_done", False):
            super().add_param_group(param_group)
            return
        self.optimizer.add_param_group(param_group)
        self._sync_groups()

    def _sync_groups(self) -> None:
        self.state, self.param_groups = self.optimizer.state, self.optimizer.param_groups
        for group in self.param_groups:
            group.setdefault("ball", self.defaults["ball"])
            group.setdefault("adaptive", self.defaults["adaptive"])

    def _plan(self) -> list[tuple[bool, list[tuple[Tensor, Tensor, Tensor | None, tuple[str, ...], int, int]], Tensor]]:
        self._sync_groups()
        plans = []
        for index, group in enumerate(self.param_groups):
            ball_val = checked("ball", group["ball"], 0.0)
            leaves = []
            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = _validate_grad(param)
                st_p = self.optimizer.state.get(param)
                ecc = local(st_p["param.ecc"]) if (st_p is not None and "param.ecc" in st_p) else None
                mg, _, _, _, g_size = _param_shard_info(self._shard_meta, param)
                leaves.append((local(param), local(grad), ecc, mg, g_size, param.numel()))
            if leaves:
                cell = _update_cells(self._cells, index, leaves[0][0].device, {"ball": ball_val})["ball"]
                plans.append((bool(group["adaptive"]), leaves, cell))
        return plans

    def _graph(
        self, phase: str, plans: Sequence[Any], body: Callable[..., Any], inputs: tuple[Any, ...], *extra: Any
    ) -> Any:
        flat_args: list[Any] = []
        if phase == "perturb":
            shapes = tuple(
                (
                    sq,
                    tuple(
                        (lp.shape, lp.dtype, lg.dtype, None if ecc is None else ecc.dtype, mg, gs, sz)
                        for lp, lg, ecc, mg, gs, sz in leaves
                    ),
                )
                for sq, leaves, _ in plans
            )
            cross_group = None if self.process_group is None else self.process_group.group_name
            key: Any = ("perturb", self._normalizer_key(), self.eps, cross_group, shapes)
            compiled = self._compiled.get(key)
            meta, mg_sizes = [], {}
            for leaves, cell in inputs[0]:
                meta.append([(mg, sz, ecc is not None) for _, _, ecc, mg, _, sz in leaves])
                flat_args.append(cell)
                for lp, lg, ecc, mg, g_size, _ in leaves:
                    mg_key = _group_tuple(mg)
                    mg_sizes[mg_key] = max(mg_sizes.get(mg_key, 1), g_size)
                    flat_args.extend((lp.detach(), lg, ecc) if ecc is not None else (lp.detach(), lg))
            if compiled is None:

                def run(*args: Any) -> Any:
                    pos, groups = 0, []
                    for leaf_specs in meta:
                        cell, pos, leaves = args[pos], pos + 1, []
                        for mg, sz, has_ecc in leaf_specs:
                            leaves.append((args[pos], args[pos + 1], args[pos + 2] if has_ecc else None, mg, sz))
                            pos += 3 if has_ecc else 2
                        groups.append((leaves, cell))
                    return body(groups, *extra, mg_sizes, cross_group)

                compiled = self._compiled[key] = compile_step(run, mode=self.compile_mode)
        else:
            params, saved = inputs
            n = len(params)
            key = ("restore", tuple((t.shape, t.dtype, t.device) for t in params))
            compiled = self._compiled.get(key)
            flat_args = [*(t.detach() for t in params), *saved]
            if compiled is None:
                compiled = self._compiled[key] = compile_step(
                    lambda *args: body(args[:n], args[n:]), mode=self.compile_mode, combo=False
                )
        self._compiled.move_to_end(key)
        if len(self._compiled) > _CACHE:
            self._compiled.popitem(last=False)
        return compiled(*flat_args)

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        if _dcp_or_eval_guard(self, closure, check_eval=closure is not None):
            return None
        if closure is None:
            raise ValueError("SAM.step() requires a closure")
        with pause_observation(), torch.enable_grad():
            closure()
        plans = self._plan()
        targets = [
            t
            for _, leaves, _ in plans
            for lp, _, ecc, _, _, _ in leaves
            for t in ((lp, ecc) if ecc is not None else (lp,))
        ]
        saved = (
            self._graph(
                "perturb",
                plans,
                _perturb,
                ([(leaves, cell) for _, leaves, cell in plans],),
                [sq for sq, _, _ in plans],
                self.normalizer,
                self.eps,
            )
            if plans
            else ()
        )
        self.optimizer.zero_grad(set_to_none=True)
        try:
            with torch.enable_grad():
                loss = closure()
        except BaseException:
            if plans:
                self._graph("restore", plans, _restore, (targets, saved))
            self.optimizer.zero_grad(set_to_none=True)
            raise
        if plans:
            self._graph("restore", plans, _restore, (targets, saved))
        self.optimizer.step()
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.optimizer.zero_grad(set_to_none)

    def state_dict(self) -> dict[str, Any]:
        self._sync_groups()
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.optimizer.load_state_dict(state_dict)
        self._sync_groups()
        self._shard_meta.clear()
        self._compiled.clear()

    def init_state(self) -> None:
        if hasattr(self.optimizer, "init_state"):
            self.optimizer.init_state()

    def train(self, mode: bool = True) -> "SAM":
        if hasattr(self.optimizer, "train"):
            self.optimizer.train(mode)
        return self

    def eval(self) -> "SAM":
        return self.train(False)


class _SplitState(MutableMapping):
    """Live `MutableMapping` view merging child optimizers' `state` dicts without sharing dict identity."""

    def __init__(self, optimizers: Sequence[torch.optim.Optimizer]) -> None:
        self._optimizers = optimizers
        self._by_param: dict[int, torch.optim.Optimizer] = {}
        self.refresh()

    def refresh(self) -> None:
        self._by_param = {id(p): opt for opt in self._optimizers for group in opt.param_groups for p in group["params"]}

    def _lookup(self, key: object) -> torch.optim.Optimizer | None:
        opt = self._by_param.get(id(key))
        if opt is None:
            self.refresh()
            opt = self._by_param.get(id(key))
        return opt

    def _owner(self, param: Any) -> torch.optim.Optimizer:
        opt = self._lookup(param)
        if opt is None:
            raise KeyError(param)
        return opt

    def __getitem__(self, key: Any) -> Any:
        return self._owner(key).state[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        self._owner(key).state[key] = value

    def __delitem__(self, key: Any) -> None:
        del self._owner(key).state[key]

    def __contains__(self, key: object) -> bool:
        opt = self._lookup(key)
        return opt is not None and key in opt.state

    def __iter__(self) -> Iterator[Any]:
        for opt in self._optimizers:
            yield from opt.state

    def __len__(self) -> int:
        return sum(len(opt.state) for opt in self._optimizers)

    def __bool__(self) -> bool:
        return any(bool(opt.state) for opt in self._optimizers)

    def clear(self) -> None:
        for opt in self._optimizers:
            opt.state.clear()


class SplitOpt(torch.optim.Optimizer):
    """Run one optimizer per spec `{"params": ..., "optimizer": cls, **kwargs}`."""

    def __init__(self, specs: Sequence[Mapping[str, Any]]) -> None:
        self.optimizers: list[torch.optim.Optimizer] = []
        for spec in specs:
            spec_d = dict(spec)
            params = list(spec_d.pop("params"))
            if params:
                self.optimizers.append(spec_d.pop("optimizer")(params, **spec_d))
        if not self.optimizers:
            raise ValueError("no optimizers created")
        self._init_done = False
        super().__init__([g for opt in self.optimizers for g in opt.param_groups], {})
        self.state = _SplitState(self.optimizers)
        self._bind_children()
        self._init_done = True

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        if not getattr(self, "_init_done", False):
            super().add_param_group(param_group)
            return
        spec_d = dict(param_group)
        if "optimizer" not in spec_d:
            raise ValueError("SplitOpt.add_param_group requires an 'optimizer' class in param_group")
        params = list(spec_d.pop("params"))
        if not params:
            return
        existing = {id(p) for g in self.param_groups for p in g["params"]}
        if any(id(p) in existing for p in params):
            raise ValueError("some parameters appear in more than one parameter group")
        self.optimizers.append(spec_d.pop("optimizer")(params, **spec_d))
        self._bind_children()

    def _bind_children(self) -> None:
        self.param_groups[:] = [g for opt in self.optimizers for g in opt.param_groups]
        if isinstance(self.state, _SplitState):
            self.state.refresh()

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        if _dcp_or_eval_guard(self, closure, check_eval=True):
            return None
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for optimizer in self.optimizers:
            optimizer.step()
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none)

    def state_dict(self) -> dict[str, Any]:
        merged_state, merged_groups, next_id = {}, [], 0
        for optimizer in self.optimizers:
            sub_sd = optimizer.state_dict()
            id_map: dict[int, int] = {}
            for group in sub_sd["param_groups"]:
                remapped = []
                for old_id in group["params"]:
                    if old_id not in id_map:
                        id_map[old_id] = next_id
                        next_id += 1
                    remapped.append(id_map[old_id])
                merged_groups.append({**group, "params": remapped})
            merged_state.update({id_map[k]: v for k, v in sub_sd["state"].items() if k in id_map})
        return {"state": merged_state, "param_groups": merged_groups}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        all_groups, all_state = state_dict["param_groups"], state_dict["state"]
        total_expected = sum(len(o.param_groups) for o in self.optimizers)
        if len(all_groups) != total_expected:
            raise ValueError(f"loaded state dict has {len(all_groups)} param groups, expected {total_expected}")
        cursor = 0
        for optimizer in self.optimizers:
            n_groups = len(optimizer.param_groups)
            id_map: dict[Any, int] = {}
            sub_groups = []
            for group in all_groups[cursor : cursor + n_groups]:
                remapped = []
                for pid in group["params"]:
                    if pid not in id_map:
                        id_map[pid] = len(id_map)
                    remapped.append(id_map[pid])
                sub_groups.append({**group, "params": remapped})
            cursor += n_groups
            optimizer.load_state_dict(
                {"state": {id_map[p]: all_state[p] for p in id_map if p in all_state}, "param_groups": sub_groups}
            )
        self._bind_children()

    def init_state(self) -> None:
        for optimizer in self.optimizers:
            if hasattr(optimizer, "init_state"):
                optimizer.init_state()
            elif not optimizer.state:
                saved_grads, saved_lrs = [], []
                for g in optimizer.param_groups:
                    if "lr" in g:
                        saved_lrs.append((g, g["lr"]))
                        g["lr"] = 0.0
                    for p in g["params"]:
                        if p.requires_grad and p.grad is None:
                            saved_grads.append(p)
                            p.grad = torch.zeros_like(p)
                try:
                    optimizer.step()
                finally:
                    for g, lr in saved_lrs:
                        g["lr"] = lr
                    for p in saved_grads:
                        p.grad = None
        self._bind_children()

    def train(self, mode: bool = True) -> "SplitOpt":
        for optimizer in self.optimizers:
            if hasattr(optimizer, "train"):
                optimizer.train(mode)
        return self

    def eval(self) -> "SplitOpt":
        return self.train(False)


class BackwardStepHandle:
    """Removable handle returned by `step_in_backward(optimizer)` updating each elementwise parameter
    immediately after its gradient finishes accumulating in backward and freeing `param.grad`."""

    def __init__(self, optimizer: Optimizer) -> None:
        if not isinstance(optimizer, Optimizer):
            raise ValueError(f"step_in_backward requires a HeavyBall Optimizer, got {type(optimizer).__name__}")
        if type(optimizer).clock is not Optimizer.clock or type(optimizer).advance is not Optimizer.advance:
            raise ValueError(
                f"step_in_backward does not support group-clock/modal optimizer {type(optimizer).__name__}"
            )
        self.optimizer = optimizer
        optimizer._plans.clear()
        self._compiled: OrderedDict[Any, Callable[..., Any]] = OrderedDict()
        self._salts: dict[int, Tensor] = {}
        self._step_cells: dict[tuple[int, torch.device], tuple[dict[str, Any], dict[str, Any], tuple[str, ...]]] = {}
        self._step_counted = False
        self._stepped_groups: set[int] = set()
        self._group_sig = self._snapshot_sig(optimizer)
        self.handles: list[Any] = []
        for g_idx, group in enumerate(optimizer.param_groups):
            self._validate_group_dynamic(group)
            optimizer.prepare(group)
            for p_pos, param in enumerate(group["params"]):
                self._validate_param_chain(param, group)
                self.handles.append(
                    param.register_post_accumulate_grad_hook(self._hook(g_idx, group, g_idx * 1_000_003 + p_pos + 1))
                )
        optimizer._bw_handles.add(self)

    @staticmethod
    def _snapshot_sig(opt: Optimizer) -> tuple[tuple[int, tuple[int, ...]], ...]:
        return tuple((id(g), tuple(id(p) for p in g["params"])) for g in opt.param_groups)

    def _validate_group_dynamic(self, group: Mapping[str, Any]) -> None:
        if resolve_stat_key(group.get("gradient")) is not None:
            raise ValueError("step_in_backward does not support custom backward-stat gradients")

    def _validate_param_chain(
        self, param: Tensor, group: Mapping[str, Any]
    ) -> tuple[str, tuple[Callable[..., Any], ...]]:
        _check_not_fsdp1(param)
        name = self.optimizer.route(param, group)
        chain = self.optimizer.chains[name]
        if _whole_split(chain) > 0:
            raise ValueError(
                f"step_in_backward does not support whole-leaf matrix transform chain {name!r} on {type(self.optimizer).__name__}"
            )
        if any(fn.seeds for fn in chain) or self.optimizer._chain_reads(chain, group):
            raise ValueError(
                f"step_in_backward does not support seeding or backward-stat reads on {type(self.optimizer).__name__}"
            )
        return name, chain

    def clear_cache(self) -> None:
        self._compiled.clear()
        self._salts.clear()
        self._step_cells.clear()

    def _compile_leaf(
        self,
        key: Any,
        chain: tuple[Callable[..., Any], ...],
        cell_names: tuple[str, ...],
        state_layout: tuple[tuple[tuple[str, bool], ...], ...],
        has_param_ecc: bool,
        mesh_groups: tuple[str, ...],
        dim0_group: tuple[str, ...],
        shape: tuple[int, ...],
        size: int,
        offset: int,
        box_spec: _BoxSpec | None,
    ) -> Callable[..., Any]:
        compiled = self._compiled.get(key)
        if compiled is not None:
            self._compiled.move_to_end(key)
            return compiled

        def run(*args: Any) -> None:
            cells: dict[str, Any] = {name: args[i] for i, name in enumerate(cell_names)}
            cells["_memo"] = {}
            _unpack_and_run_leaf(
                args,
                len(cell_names),
                has_param_ecc=has_param_ecc,
                same_clock=True,
                stat_keys=(),
                has_salt_t=True,
                state_layout=state_layout,
                mesh_groups=mesh_groups,
                dim0_group=dim0_group,
                shape=shape,
                size=size,
                offset=offset,
                run_chain_fn=chain,
                cells=cells,
                box_spec=box_spec,
            )

        compiled = self._compiled[key] = compile_step(run, mode=self.optimizer.compile_mode, combo=False)
        if len(self._compiled) > 64:
            self._compiled.popitem(last=False)
        return compiled

    def _reset_step_count(self) -> None:
        self._step_counted = False
        self._stepped_groups.clear()
        self._step_cells.clear()

    def _hook(self, g_idx: int, group: dict[str, Any], salt_val: int) -> Callable[[Tensor], None]:
        opt = self.optimizer

        @torch.no_grad()
        def hook(param: Tensor) -> None:
            if not self.handles or param.grad is None:
                return
            if self._snapshot_sig(opt) != self._group_sig:
                raise RuntimeError(
                    "optimizer.param_groups changed while BackwardStepHandle is attached; remove the handle first"
                )
            grad = _validate_grad(param)
            self._validate_group_dynamic(group)
            name, chain = self._validate_param_chain(param, group)
            mw = _normalize_master_weights(group.get("master_weights", False))
            group["master_weights"] = mw
            if not opt.state[param]:
                opt.state[param].update(
                    opt._init(param, group, chain, param, grad, True, local_grad=grad, salt=salt_val)
                )
            st_p, has_ecc = opt.state[param], opt._ensure_param_ecc(param, mw)
            sc_key = (g_idx, param.device)
            if sc_key not in self._step_cells:
                narrow_wide = min((wide(p.dtype) for p in group["params"]), key=lambda d: torch.finfo(d).max)
                consts = opt.constants(group)
                cell_map = {**opt._cells_for(g_idx, group, param.device, opt.hyper(group, narrow_wide)), **consts}
                self._step_cells[sc_key] = (cell_map, consts, tuple(cell_map))
            cell_map, consts, cell_names = self._step_cells[sc_key]
            mesh_groups, dim0_group, offset, box_spec = opt._shard_info(param)
            salt_t = self._salts.get(salt_val)
            if salt_t is None or salt_t.device != param.device:
                salt_t = self._salts[salt_val] = torch.tensor(salt_val, dtype=torch.int64, device=param.device)
            lp, lg, args = local(param), local(grad), list(cell_map.values())
            sl_t, _, state_dtypes, _, _, _, _ = _pack_leaf_args(
                args, param, lg, st_p["step"], st_p, chain, group, has_ecc=has_ecc, salt_t=salt_t
            )
            key = (
                name,
                tuple(param.shape),
                tuple(lp.shape),
                lp.dtype,
                st_p["param.ecc"].dtype if has_ecc else None,
                lg.dtype,
                mesh_groups,
                dim0_group,
                offset,
                box_spec,
                cell_names,
                tuple(sorted(consts.items())),
                sl_t,
                state_dtypes,
            )
            self._compile_leaf(
                key,
                chain,
                cell_names,
                sl_t,
                has_ecc,
                mesh_groups,
                dim0_group,
                tuple(param.shape),
                param.numel(),
                offset,
                box_spec,
            )(*args)
            param.grad = None
            if g_idx not in self._stepped_groups:
                self._stepped_groups.add(g_idx)
                group["step"] = group.get("step", 0) + 1
            if not self._step_counted:
                self._step_counted = True
                opt._opt_called = True
                opt._step_count = getattr(opt, "_step_count", 0) + 1
                torch.autograd.graph.queue_callback(self._reset_step_count)

        return hook

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []
        self._reset_step_count()
        self.optimizer._bw_handles.discard(self)
        self.optimizer._plans.clear()

    def __enter__(self) -> "BackwardStepHandle":
        return self

    def __exit__(self, *args: Any) -> None:
        self.remove()


def step_in_backward(optimizer: Optimizer) -> BackwardStepHandle:
    """Attach compiled post-accumulate-grad hooks to an elementwise `Optimizer` so each parameter
    updates and frees its gradient immediately during backward. Do not combine with gradient
    accumulation, `SAM`, backward-stat observers, `Modal` optimizers, or whole-leaf matrix optimizers."""
    return BackwardStepHandle(optimizer)
