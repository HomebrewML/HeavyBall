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

from .sharding import AllGatherExchange, Exchange, ShardExchange, WorldExchange, layout, rank, world

MODE = "max-autotune-no-cudagraphs"
# Equivalent to MODE ("max-autotune-no-cudagraphs") so combo-kernel options can be merged.
MODE_OPTIONS = {
    "max_autotune": True,
    "coordinate_descent_tuning": True,
    "triton.cudagraphs": False,
}
# Enable combo kernels to fuse independent same-step elementwise ops across shapes
# while preserving Inductor's default peak-memory guard (`combo_kernel_peak_memory_pct_threshold=0.05`).
COMBO = {
    "combo_kernels": True,
    "combo_kernel_max_num_nodes": 512,
    "combo_kernel_max_num_args": 250,
    "combo_kernel_allow_mixed_sizes": 2,
    "combo_kernel_max_distance": -1,
}
# State storage by name: the parameter's own wide dtype, narrow fp16/bf16 with deterministic stochastic
# rounding, or bf16 with 8 (int8, 15 fraction bits) or 16 (uint8 (*shape, 2), NCCL-safe lossless fp32)
# lower bits stored beside it.
STORAGE: dict[str, torch.dtype | None] = {
    "float32": None,
    "bfloat16": torch.bfloat16,
    "bfloat16+8": torch.bfloat16,
    "bfloat16+16": torch.bfloat16,
    "float16": torch.float16,
}
CORRECTION: dict[str, torch.dtype] = {"bfloat16+8": torch.int8, "bfloat16+16": torch.uint8}
MASTER_WEIGHTS: dict[str, torch.dtype] = {"bfloat16+8": torch.int8, "bfloat16+16": torch.uint8}
MasterWeightsSpec = bool | Literal["none", "bfloat16+8", "bfloat16+16"] | None
StorageDtype = Literal["float32", "bfloat16", "bfloat16+8", "bfloat16+16", "float16"]


def _normalize_master_weights(value: Any) -> str | None:
    if value is False or value is None or value == "none":
        return None
    if value is True:
        return "bfloat16+16"
    if isinstance(value, str) and value in MASTER_WEIGHTS:
        return value
    raise ValueError(f"invalid master_weights={value!r}; expected False, True, 'bfloat16+8', or 'bfloat16+16'")


_CACHE = 16
_EXCHANGE_CACHE = 64
_EXCHANGE_SEQ = itertools.count(1)
_EMPTY_STATS: Mapping[Any, Tensor] = MappingProxyType({})
_PARAM_STATS: dict[int, tuple[weakref.ref[Tensor], set[str]]] = {}
_OBSERVE_PAUSED: ContextVar[bool] = ContextVar("_OBSERVE_PAUSED", default=False)
# Trace-time deterministic rounding context `(counter, offset, size, param_salt, seq_box)` bound per leaf
# inside compiled steps so stochastic rounding is replica-identical across HSDP/DDP and resumable across
# checkpoints/resharding without extra persistent state. `None` outside step (e.g. direct 1-arg tests).
_ROUND_CTX: (
    tuple[Tensor, int, int, int | Tensor, list[int], tuple[tuple[int, ...], tuple[tuple[int, int], ...], int] | None]
    | None
) = None
_SALT_MUL = 0x517CC1B727220A95
_SALT_MASK = (1 << 63) - 1

AnyExchange = Exchange | WorldExchange | ShardExchange | AllGatherExchange


@dataclass(frozen=True, slots=True)
class StatKey:
    """Typed key identifying an auxiliary tensor attached to parameters."""

    name: str
    sharded: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or not self.name.isidentifier():
            raise ValueError(f"invalid StatKey name={self.name!r}")


def resolve_stat_key(spec: Any) -> StatKey | None:
    """Normalize None, a StatKey, a serialized `(name, sharded)` pair, or an object carrying
    `.key: StatKey` into a `StatKey`."""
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
    """Encode a stat spec as a primitive `(name, sharded)` tuple so `param_groups` works with
    `torch.load(weights_only=True)` and PyTorch DCP `StateDictOptions(cpu_offload=True, full_state_dict=True)`."""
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
    """Allocate zero ECC storage matching `template`'s device, shape, and DTensor placements:
    `int8` `(*shape)` for 8-bit ECC, or NCCL-safe `uint8` `(*shape, 2)` for 16-bit lossless ECC."""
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


def _called_by_dcp_init_optim_state() -> bool:
    """Detect PyTorch DCP's `_init_optim_state` probe (`grad=zeros, lr=0, opt.step(closure=None)`),
    so HeavyBall initializes state via `init_state()` without compiling a dummy graph, mutating
    retracted weights, or failing on closure or backward-stat optimizers."""
    frame = sys._getframe(2)
    for _ in range(16):
        if frame is None:
            return False
        if (
            frame.f_code.co_name == "_init_optim_state"
            and frame.f_globals.get("__name__") == "torch.distributed.checkpoint.state_dict"
        ):
            return True
        frame = frame.f_back
    return False


def _dcp_wants_full_state_dict() -> bool:
    """True when `state_dict()` is invoked inside PyTorch DCP's `_get_optim_state_dict`
    with `StateDictOptions(full_state_dict=True)`."""
    frame = sys._getframe(2)
    for _ in range(16):
        if frame is None:
            return False
        if (
            frame.f_code.co_name == "_get_optim_state_dict"
            and frame.f_globals.get("__name__") == "torch.distributed.checkpoint.state_dict"
        ):
            info = frame.f_locals.get("info")
            return bool(getattr(info, "full_state_dict", False))
        frame = frame.f_back
    return False


def _check_not_fsdp1(param: Tensor) -> None:
    """Fail loudly on legacy FSDP1 (`FullyShardedDataParallel` / Lightning `FSDPStrategy`), which flattens
    2-D weights into 1-D non-DTensor slices and would silently downgrade matrix optimizers."""
    if not isinstance(param, DTensor) and (
        type(param).__name__ == "FlatParameter"
        or getattr(param, "_fsdp_flattened", False)
        or getattr(param, "_is_sharded", False)
    ):
        raise RuntimeError(
            "HeavyBall does not support legacy FSDP1 (FullyShardedDataParallel / Lightning FSDPStrategy), "
            "which flattens multi-dimensional parameters into 1-D slices without DTensor placements. "
            "Use FSDP2 (torch.distributed.fsdp.fully_shard, or Lightning ModelParallelStrategy with "
            "fully_shard in configure_model)."
        )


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


@dataclass(frozen=True, slots=True)
class _LeafMeta:
    same_clock: bool
    has_param_ecc: bool
    stat_keys: tuple[StatKey, ...]
    mesh_groups: tuple[str, ...]
    dim0_group: tuple[str, ...]
    shape: tuple[int, ...]
    size: int
    offset: int
    box_spec: tuple[tuple[int, ...], tuple[tuple[int, int], ...], int] | None
    salt: int


@dataclass(frozen=True, slots=True)
class _GroupPlan:
    chains: tuple[tuple[Callable, ...], ...]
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
    shared_clock: bool
    leaf_meta: tuple[_LeafMeta, ...]
    state_layout: tuple[tuple[tuple[tuple[str, bool], ...], ...], ...]
    buckets: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class _FastEntry:
    param: Tensor
    grad_slot: int
    grad_spec: tuple[Any, ...] | None
    stat_slots: tuple[tuple[str, int, tuple[Any, ...]], ...]


@dataclass(slots=True)
class _FastCache:
    groups: list[dict[str, Any]]
    grad_attrs: list[str]
    active: list[list[_FastEntry]]
    opts: list[tuple[tuple[str, Any], ...]]
    consts: list[dict[str, Any]]
    cell_names: list[tuple[str, ...]]
    narrow: list[torch.dtype]
    refresh: list[bool]
    device: torch.device
    fn: Callable[..., Any]
    args: list[Any]
    clear_slots: list[int]


Leaf = namedtuple(
    "Leaf",
    "param grad step clock group size offset batched stats dim0_group shape",
    defaults=(False, _EMPTY_STATS, (), None),
)


class Stored(NamedTuple):
    """Corrected narrow storage: a `bfloat16` primary tensor paired with `int8` (15-bit) or
    NCCL-safe `uint8` `(*shape, 2)` (lossless 32-bit fp32) lower bits."""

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
        self.orig = orig
        self.buf: Tensor | Stored | None = None
        self.dirty = False


def _stack_orig(orig: Sequence[Tensor | Stored]) -> Tensor | Stored:
    if isinstance(orig[0], Stored):
        return Stored(
            torch.stack([o.value for o in orig]),  # type: ignore[union-attr]
            torch.stack([o.correction for o in orig]),  # type: ignore[union-attr]
        )
    return torch.stack(orig)  # type: ignore[arg-type]


def _flush_batch(entries: Sequence[_BatchEntry]) -> None:
    """Copy each modified stacked batch buffer back into its per-leaf targets once at bucket exit."""
    for entry in entries:
        if not entry.dirty or entry.buf is None:
            continue
        buf = entry.buf
        if isinstance(buf, Stored):
            for k, dst in enumerate(entry.orig):
                dst.value.copy_(buf.value[k])  # type: ignore[union-attr]
                dst.correction.copy_(buf.correction[k])  # type: ignore[union-attr]
        else:
            for k, dst in enumerate(entry.orig):
                dst.copy_(buf[k])  # type: ignore[union-attr]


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
    val = memo.get(key)
    if val is None:
        val = memo[key] = cells[name].to(dtype)
    return val


def decay_scale(cells: Mapping[str, Any], dtype: torch.dtype) -> Tensor:
    """`1 - lr * weight_decay` in `dtype`, memoized per `(cells, dtype)` during tracing."""
    memo = cells.get("_memo")
    if memo is None:
        return 1 - cells["lr"].to(dtype) * cells["weight_decay"].to(dtype)
    key = ("wd", dtype)
    val = memo.get(key)
    if val is None:
        val = memo[key] = 1 - scalar(cells, "lr", dtype) * scalar(cells, "weight_decay", dtype)
    return val


def compile_step(fn: Callable[..., Any], *, combo: bool = True) -> Callable[..., Any]:
    if isinstance(fn, types.FunctionType):
        # Give each compiled plan its own PyCodeObject so distinct optimizers / structural keys in
        # one process don't exhaust Dynamo's shared accumulated_recompile_limit (256) on `run.__code__`,
        # and dead plans' Dynamo cache entries can be GC'd while preserving per-plan recompile_limit.
        fn = types.FunctionType(fn.__code__.replace(), fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__)
    if not combo:
        return torch.compile(fn, mode=MODE, fullgraph=True, dynamic=False, isolate_recompiles=True)
    options = {**MODE_OPTIONS, **COMBO}
    return torch.compile(fn, fullgraph=True, dynamic=False, options=options, isolate_recompiles=True)


def wide(dtype: torch.dtype) -> torch.dtype:
    return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype


def promote(x: Tensor | Stored | _BatchEntry) -> Tensor:
    """`x` in its compute dtype: a new fp32 tensor for a narrow one, `x` itself otherwise, and a state of
    corrected storage reconstructed from its bf16 primary and int8 (`bfloat16+8`) or int16 (`bfloat16+16`)
    correction bits. A transform reads what it needs from the promoted state before `store` writes back."""
    if isinstance(x, _BatchEntry):
        if x.buf is None:
            x.buf = _stack_orig(x.orig)
        x = x.buf
    if isinstance(x, Stored):
        # Reconstruct arithmetically; Inductor matmul templates misclassify int32->fp32 bitcast views as int32.
        # Keep exp2 argument in [-126, 127] (strictly normal fp32) and scale by 2^-15 or 2^-23 so small
        # exponents and subnormals never lose bits to fast-math FTZ or overflow when exp == 255.
        word = x.value.view(torch.int16).to(torch.int32)
        exp = (word >> 7) & 0xFF
        if x.correction.dtype is torch.uint8:
            raw16 = x.correction[..., 0].to(torch.int32) | (x.correction[..., 1].to(torch.int32) << 8)
            lo = raw16 - ((raw16 & 0x8000) << 1)
            # Round-to-nearest packing can step up into a power of two (mantissa == 0) with lo < 0;
            # below that boundary each fp32 ULP is half as wide (exp - 1).
            step_exp = torch.where(((word & 0x7F) == 0) & (lo < 0) & (exp > 1), exp - 1, exp)
            scale = torch.exp2(step_exp.clamp(1, 254).to(torch.float32) - 127.0)
            corr = (lo.to(torch.float32) * (2.0**-23)) * scale
        else:
            scale = torch.exp2(exp.clamp(1, 254).to(torch.float32) - 127.0)
            corr = ((x.correction.to(torch.int32) & 0xFF).to(torch.float32) * (2.0**-15)) * scale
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
    """Return the local state tensor or `Stored(value, correction)` pair for eager state helpers."""
    ecc_key = key + ".ecc"
    return Stored(local(saved[key]), local(saved[ecc_key])) if ecc_key in saved else local(saved[key])


def param_target(param: Tensor, saved: Mapping[str, Any]) -> Tensor | Stored:
    """Return `Stored(local(param), local(saved['param.ecc']))` when master weights are active, else `local(param)`."""
    return Stored(local(param), local(saved["param.ecc"])) if "param.ecc" in saved else local(param)


def write_modal(target: Tensor | Stored, value: Tensor) -> None:
    """Deterministic write for modal train/eval swaps: lossless pack for `bfloat16+16`, deterministic
    round-to-nearest pack for `bfloat16+8`, and RTN cast for plain tensors."""
    if isinstance(target, Stored):
        if target.value.is_meta:
            return
        if target.correction.dtype is torch.uint8:
            vals, corrs = _pack_bf16_ecc(value, torch.uint8)
        else:
            bits = value.to(torch.float32).view(torch.int32)
            finite = (bits & 0x7F800000) != 0x7F800000
            rounded = (bits + 0x80) & -256
            ovf = finite & ((rounded & 0x7F800000) == 0x7F800000)
            rounded = torch.where(finite & ~ovf, rounded, bits & -256)
            vals = (rounded >> 16).to(torch.int16).view(torch.bfloat16)
            corrs = ((rounded >> 8) & 0xFF).to(torch.int8)
        target.value.copy_(vals)
        target.correction.copy_(corrs)
    else:
        target.copy_(value.to(target.dtype))


def host(value: Tensor | float | int) -> float:
    return float(value.item()) if isinstance(value, Tensor) else float(value)


def local(tensor: Tensor) -> Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def arguments(scope: Mapping[str, Any], *consumed: str) -> dict[str, Any]:
    """A constructor's named arguments as its group defaults: `locals()` at its first line, without
    `self`, `params`, `options`, Python's zero-arg `super()` `__class__` cell, and consumed names."""
    return {
        name: value
        for name, value in scope.items()
        if name not in ("self", "params", "options", "__class__", *consumed)
    }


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
    """A hyperparameter that must be a whole number of at least `low`."""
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
    """Uniform integer dither in `[0, mask]`, deterministic under `_ROUND_CTX` and global RNG otherwise.
    Produces bit-identical bits across batched/unbatched and arbitrary DTensor Shard/Replicate views."""
    ctx = _ROUND_CTX
    if ctx is None:
        return torch.randint_like(bits, 0, mask + 1)
    counter, offset, size, param_salt, seq_box, box_spec = ctx
    seq = seq_box[0]
    seq_box[0] = seq + 1
    if counter.ndim == 1:
        b = counter.shape[0]
        per = bits.numel() // b
        stride = max(size, per)
        # param_salt is a (B,) int64 tensor of per-leaf salts matching each unbatched leaf's scalar salt.
        salts = ((param_salt * 1009 + seq) * _SALT_MUL) & _SALT_MASK
        index = (
            torch.arange(per, device=bits.device, dtype=torch.int64)[None, :]
            + counter.to(torch.int64)[:, None] * stride
            + salts[:, None]
        )
    else:
        salt = (
            ((param_salt * 1009 + seq) * _SALT_MUL) & _SALT_MASK
            if isinstance(param_salt, Tensor)
            else ((int(param_salt) * 1009 + seq) * _SALT_MUL) & _SALT_MASK
        )
        n = bits.numel()
        stride = max(size, n)
        if box_spec is not None and n == box_spec[2] and n > 0:
            gshape, lbox, _ = box_spec
            g_stride = 1
            elem_idx: Tensor | None = None
            for dim_sz, (a, b) in zip(reversed(gshape), reversed(lbox)):
                coord = torch.arange(a, b, device=bits.device, dtype=torch.int64) * g_stride
                elem_idx = coord if elem_idx is None else coord.unsqueeze(-1) + elem_idx.unsqueeze(0)
                g_stride *= dim_sz
            assert elem_idx is not None
            index = elem_idx.reshape(-1) + counter.to(torch.int64) * stride + salt
        else:
            base = offset if n <= size else 0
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
    box_spec: tuple[tuple[int, ...], tuple[tuple[int, int], ...], int] | None = None,
) -> Iterator[None]:
    global _ROUND_CTX
    prev = _ROUND_CTX
    _ROUND_CTX = (counter, offset, size, param_salt, [0], box_spec)
    try:
        yield
    finally:
        _ROUND_CTX = prev


def stochastic_round(x: Tensor) -> Tensor:
    """Round fp32 to bf16 with a uniform dither on the dropped bits, never overflowing finite values to inf."""
    bits = x.to(torch.float32).view(torch.int32)
    rounded = (bits + _dither_bits(bits, 0xFFFF)) & -65536
    rounded = torch.where((rounded & 0x7F800000) == 0x7F800000, bits & -65536, rounded)
    return rounded.view(torch.float32).to(torch.bfloat16)


def _stochastic_round_fp16(x: Tensor) -> Tensor:
    """Exact value-space stochastic rounding from fp32 to fp16 across normals and subnormals,
    clamping finite values to ±65504 so finite values never overflow to inf."""
    x32 = x.to(torch.float32)
    finite = torch.isfinite(x32)
    ax = torch.where(finite, x32.abs().clamp(max=65504.0), 0.0)
    q = ax.to(torch.float16)
    q_bits = q.view(torch.int16)
    qf = q.to(torch.float32)
    ge = ax >= qf
    lo_bits = torch.where(ge, q_bits, (q_bits - 1).clamp(min=0))
    hi_bits = torch.where(ge, (q_bits + (ax > qf).to(torch.int16)).clamp(max=0x7BFF), q_bits)
    lo = lo_bits.view(torch.float16).to(torch.float32)
    hi = hi_bits.view(torch.float16).to(torch.float32)
    u = (_dither_bits(x32.view(torch.int32), 0xFFFFFF).to(torch.float32) + 0.5) * (2.0**-24)
    chosen_bits = torch.where((ax - lo) > u * (hi - lo), hi_bits, lo_bits)
    sign_bit = ((x32.view(torch.int32) >> 16) & -32768).to(torch.int16)
    out = (chosen_bits | sign_bit).view(torch.float16)
    return torch.where(finite, out, x32.to(torch.float16))


def _pack_bf16_ecc(value: Tensor, corr_dtype: torch.dtype = torch.int8) -> tuple[Tensor, Tensor]:
    """Pack fp32 into bf16 plus int8 (stochastically rounded 15-bit) or uint8 (*shape, 2)
    (round-to-nearest bf16 + little-endian signed 16-bit residual, bijective lossless fp32 across all
    normals, subnormals, and ±0)."""
    bits = value.to(torch.float32).view(torch.int32)
    if corr_dtype is torch.uint8:
        finite = (bits & 0x7F800000) != 0x7F800000
        rounded = bits + 0x8000
        ovf = finite & ((rounded & 0x7F800000) == 0x7F800000)
        hi = torch.where(finite & ~ovf, rounded >> 16, bits >> 16).to(torch.int16)
        lo = torch.where(finite, (bits - (hi.to(torch.int32) << 16)).clamp(-32768, 32767), 0) & 0xFFFF
        corrs = torch.stack(((lo & 0xFF).to(torch.uint8), ((lo >> 8) & 0xFF).to(torch.uint8)), dim=-1)
        return hi.view(torch.bfloat16), corrs
    rounded = (bits + _dither_bits(bits, 0xFF)) & -256
    rounded = torch.where((rounded & 0x7F800000) == 0x7F800000, bits & -256, rounded)
    return (rounded >> 16).to(torch.int16).view(torch.bfloat16), ((rounded >> 8) & 0xFF).to(torch.int8)


def store(target: Tensor | Stored | _BatchEntry, value: Tensor) -> None:
    """Write `value` into `target`; bf16 and fp16 targets take deterministic stochastic rounding.
    Corrected `Stored` targets keep top 24 bits (`int8`, low 8 rounded stochastically) or all 32 bits
    (`int16`, lossless fp32 split), never overflowing finite values to infinity."""
    if isinstance(target, _BatchEntry):
        first = target.orig[0]
        if isinstance(first, Stored):
            if first.value.is_meta:
                return
            vals, corrs = _pack_bf16_ecc(value, first.correction.dtype)
            target.buf = Stored(vals, corrs)
            target.dirty = True
            return
        if first.is_meta:
            return
        if first.dtype is torch.bfloat16 and value.dtype is not torch.bfloat16:
            value = stochastic_round(value)
        elif first.dtype is torch.float16 and value.dtype is not torch.float16:
            value = _stochastic_round_fp16(value)
        elif value.dtype is not first.dtype:
            value = value.to(first.dtype)
        target.buf = value
        target.dirty = True
        return
    if isinstance(target, Stored):
        if target.value.is_meta:
            return
        vals, corrs = _pack_bf16_ecc(value, target.correction.dtype)
        target.value.copy_(vals)
        target.correction.copy_(corrs)
        return
    if target.is_meta:
        return
    if target.dtype is torch.bfloat16 and value.dtype is not torch.bfloat16:
        value = stochastic_round(value)
    elif target.dtype is torch.float16 and value.dtype is not torch.float16:
        value = _stochastic_round_fp16(value)
    target.copy_(value)


def _group_tuple(groups: str | tuple[str, ...] | None) -> tuple[str, ...]:
    if not groups:
        return ()
    return (groups,) if isinstance(groups, str) else tuple(groups)


def _reduce_over(t: Tensor, op: str, groups: str | tuple[str, ...] | None) -> Tensor:
    for g in _group_tuple(groups):
        t = all_reduce(t, op, g)
    return t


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
        total = x.sum(dims, keepdim=True) if dims else x
        return _reduce_over(total, "sum", leaf.group)
    total = x.sum()
    return _reduce_over(total.view(1), "sum", leaf.group)[0] if _group_tuple(leaf.group) else total


def leaf_max(x: Tensor, leaf: Leaf) -> Tensor:
    """Maximum over the whole leaf (per batch item when `leaf.batched`), safe for empty shards."""
    if leaf.batched:
        dims = tuple(range(1, x.ndim))
        if not dims:
            top = x
        elif x.numel():
            top = x.amax(dims, keepdim=True)
        else:
            top = x.new_full((x.shape[0],) + (1,) * len(dims), -math.inf)
        return _reduce_over(top, "max", leaf.group)
    top = x.amax() if x.numel() else x.new_full((), -math.inf)
    return _reduce_over(top.view(1), "max", leaf.group)[0] if _group_tuple(leaf.group) else top


def leaf_norm(x: Tensor, leaf: Leaf) -> Tensor:
    """Overflow- and underflow-free L2 norm over the whole leaf.
    Uses a single fp64-accumulated pass (1 DRAM read, 1 collective) for non-fp64 inputs since every
    finite fp32/bf16/fp16 square fits inside fp64 normal range with >1e215x headroom; falls back to
    2-pass max-scaling for fp64."""
    if x.dtype is not torch.float64:
        return leaf_sum(x.to(torch.float64).square(), leaf).sqrt().to(x.dtype)
    s = leaf_max(x.abs(), leaf).clamp_min(0.0)
    return s * leaf_sum((x / safe_scale(s)).square(), leaf).sqrt()


def leaf_sums(xs: Sequence[Tensor], leaf: Leaf) -> tuple[Tensor, ...]:
    """Sum multiple tensors over the whole leaf in a single cross-shard reduction."""
    if leaf.batched:
        dims = tuple(range(1, xs[0].ndim))
        stacked = torch.stack([x.sum(dims, keepdim=True) if dims else x for x in xs], dim=0)
    else:
        stacked = torch.stack([x.sum() for x in xs])
    reduced = _reduce_over(stacked, "sum", leaf.group)
    return reduced.unbind(0)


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
        top_all = torch.stack(max_list, dim=0)
        top_all = _reduce_over(top_all, "max", leaf.group).clamp_min(0.0)
        scales = top_all.unbind(0)
        sq_list = [
            (x / safe_scale(s)).square().sum(dims, keepdim=True) if dims else (x / safe_scale(s)).square()
            for x, s in zip(xs, scales)
        ]
        sq_all = torch.stack(sq_list, dim=0)
        sq_all = _reduce_over(sq_all, "sum", leaf.group)
        return tuple(s * r.sqrt() for s, r in zip(scales, sq_all.unbind(0)))
    max_list = [x.abs().amax() if x.numel() else x.new_full((), -math.inf) for x in xs]
    top_all = torch.stack(max_list)
    top_all = _reduce_over(top_all, "max", leaf.group).clamp_min(0.0)
    scales = top_all.unbind(0)
    sq_all = torch.stack([(x / safe_scale(s)).square().sum() for x, s in zip(xs, scales)])
    sq_all = _reduce_over(sq_all, "sum", leaf.group)
    return tuple(s * r.sqrt() for s, r in zip(scales, sq_all.unbind(0)))


def leaf_sum_dim0(x: Tensor, leaf: Leaf) -> Tensor:
    """Sum along leaf dim 0 over the whole leaf, reducing only across the mesh dim sharding axis 0."""
    dim = 1 if leaf.batched else 0
    total = x.sum(dim, keepdim=True)
    return _reduce_over(total, "sum", _dim0_group(leaf))


def leaf_sums_dim0(xs: Sequence[Tensor], leaf: Leaf) -> tuple[Tensor, ...]:
    """Sum multiple tensors along leaf dim 0 in a single cross-shard reduction."""
    dim = 1 if leaf.batched else 0
    stacked = torch.stack([x.sum(dim, keepdim=True) for x in xs], dim=0)
    reduced = _reduce_over(stacked, "sum", _dim0_group(leaf))
    return reduced.unbind(0)


def leaf_max_dim0(x: Tensor, leaf: Leaf) -> Tensor:
    """Maximum along leaf dim 0 over the whole leaf, safe for empty shards."""
    dim = 1 if leaf.batched else 0
    if x.shape[dim]:
        top = x.amax(dim, keepdim=True)
    elif leaf.batched:
        top = x.new_full((x.shape[0], 1, *x.shape[2:]), -math.inf)
    else:
        top = x.new_full((1, x.shape[1]), -math.inf)
    return _reduce_over(top, "max", _dim0_group(leaf))


def leaf_col_norm(x: Tensor, leaf: Leaf) -> Tensor:
    """Overflow- and underflow-free column L2 norm along leaf dim 0 over the whole leaf."""
    if x.dtype is not torch.float64:
        return leaf_sum_dim0(x.to(torch.float64).square(), leaf).sqrt().to(x.dtype)
    s = leaf_max_dim0(x.abs(), leaf).clamp_min(0.0)
    return s * leaf_sum_dim0((x / safe_scale(s)).square(), leaf).sqrt()


def leaf_row_norm(flat: Tensor, leaf: Leaf) -> Tensor:
    """Overflow- and underflow-free per-row L2 norm along the last axis, reducing across any sharded
    non-leading mesh dims (zero collectives for unsharded or `Shard(0)` leaves)."""
    groups = _non_dim0_groups(leaf)
    if flat.dtype is not torch.float64:
        sq = flat.to(torch.float64).square().sum(dim=-1, keepdim=True)
        return _reduce_over(sq, "sum", groups).sqrt().to(flat.dtype)
    s = flat.abs().amax(dim=-1, keepdim=True) if flat.shape[-1] else flat.new_zeros((*flat.shape[:-1], 1))
    s = _reduce_over(s, "max", groups).clamp_min(0.0)
    sq = (flat / safe_scale(s)).square().sum(dim=-1, keepdim=True)
    return s * _reduce_over(sq, "sum", groups).sqrt()


def hash_normal(like: Tensor, counter: Tensor, offset: int = 0, size: int | None = None) -> Tensor:
    """Standard normal noise from a counter-based hash of the element index and `counter` (splitmix64
    then Box-Muller): identical in eager and compiled runs and on every rank, so a preconditioner's
    probe vector is reproducible and an oracle can replay it. Runs Box-Muller in `float64` when
    `like.dtype is torch.float64` and in `float32` otherwise. Supports batched `counter` of shape `(B,)`
    for `like` of shape `(B, *leaf_shape)`."""
    if counter.ndim == 1:
        leaf_numel = like[0].numel() if size is None else size
        index = (
            offset
            + torch.arange(leaf_numel, device=like.device, dtype=torch.int64)[None, :]
            + counter.to(torch.int64)[:, None] * leaf_numel
        )
    else:
        size = like.numel() if size is None else size
        index = (
            offset + torch.arange(like.numel(), device=like.device, dtype=torch.int64) + counter.to(torch.int64) * size
        )
    h1, h2 = _mix64(index), _mix64(index + 0x632BE59BD9B4E019)
    if like.dtype is torch.float64:
        u1 = ((h1 >> 11) & ((1 << 53) - 1)).to(torch.float64) / float(1 << 53) + 2.0**-54
        u2 = ((h2 >> 11) & ((1 << 53) - 1)).to(torch.float64) / float(1 << 53) + 2.0**-54
    else:
        # 23-bit midpoints in [2^-24, 1 - 2^-24]: every value is exact in fp32 and strictly in (0, 1).
        u1 = ((h1 >> 41) & ((1 << 23) - 1)).to(torch.float32) * (2.0**-23) + 2.0**-24
        u2 = ((h2 >> 41) & ((1 << 23) - 1)).to(torch.float32) * (2.0**-23) + 2.0**-24
    return ((-2.0 * u1.log()).sqrt() * (2.0 * math.pi * u2).cos()).view(like.shape).to(like.dtype)


def debias(step: Tensor, omb: Tensor, cells: Mapping[str, Any] | None = None) -> Tensor:
    """Lerp weight of a debiased EMA after `step` observations: (1 - beta) / (1 - beta ** step).
    Operand-guarded so beta=0 (`omb=1`) and `step=0` never produce -inf or NaN inside `torch.where`."""
    memo = cells.get("_memo") if cells is not None else None
    if memo is not None:
        dkey = ("d", id(step), id(omb))
        cached = memo.get(dkey)
        if cached is not None:
            return cached
        okey = ("o", id(omb))
        prep = memo.get(okey)
        if prep is None:
            omb_in = (omb > 0) & (omb < 1)
            omb_ge1 = omb >= 1
            safe_omb = torch.where(omb_in, omb, 0.5)
            prep = memo[okey] = (omb, omb_in, omb_ge1, safe_omb, torch.log1p(-safe_omb))
        _, omb_in, omb_ge1, safe_omb, log_beta = prep
        skey = ("s", id(step), omb.dtype)
        sprep = memo.get(skey)
        if sprep is None:
            sprep = memo[skey] = (step, step > 0, step.to(omb.dtype))
        _, step_pos, step_f = sprep
    else:
        omb_in = (omb > 0) & (omb < 1)
        omb_ge1 = omb >= 1
        safe_omb = torch.where(omb_in, omb, 0.5)
        log_beta = torch.log1p(-safe_omb)
        step_pos, step_f = step > 0, step.to(omb.dtype)
    active = omb_in & step_pos
    safe_step = torch.where(active, step_f, 1.0)
    denom = -torch.expm1(safe_step * log_beta)
    safe_denom = torch.where(active, denom, 1.0)
    result = safe_omb / safe_denom
    out = torch.where(omb_ge1, 1.0, torch.where(active, result, 0.0))
    if memo is not None:
        memo[dkey] = out
    return out


def log_decay(omb: float) -> float:
    """log(1 - omb) for validated `omb` in (0, 1]; -1000.0 at `omb == 1` (`beta == 0`) so
    `expm1(step * log_beta) == -1.0` exact to the last bit in fp32 and fp64 for every `step >= 1`."""
    return -1000.0 if omb >= 1.0 else math.log1p(-omb)


def decay_from_omb(name: str, omb: float) -> dict[str, float]:
    """Emit `{name: omb, f"log_{name}": log_decay(omb)}` for fast `debias_cell` lookup."""
    return {name: omb, "log_" + name: log_decay(omb)}


def decay_cells(name: str, beta: float) -> dict[str, float]:
    """Emit `{name: 1 - beta, f"log_{name}": log_decay(1 - beta)}` for fast `debias_cell` lookup."""
    return decay_from_omb(name, 1.0 - beta)


def debias_cell(step: Tensor, omb_name: str, cells: Mapping[str, Any], dtype: torch.dtype) -> Tensor:
    """Fast inline debias using host-precomputed `log_<omb_name>` cell for validated `beta in [0, 1)`
    and `step >= 1`. Keeps op count minimal so Inductor inlines weights with zero 0-d scratch buffers."""
    omb = scalar(cells, omb_name, dtype)
    log_key = "log_" + omb_name
    if log_key not in cells:
        return debias(step, omb, cells)
    memo = cells.get("_memo")
    if memo is not None:
        dkey = ("dc", id(step), omb_name, dtype)
        cached = memo.get(dkey)
        if cached is not None:
            return cached
        skey = ("sf", id(step), dtype)
        sp = memo.get(skey)
        if sp is None:
            sp = memo[skey] = (step, step.to(dtype))
        _, sf = sp
    else:
        sf = step.to(dtype)
    out = omb / (-torch.expm1(sf * scalar(cells, log_key, dtype)))
    if memo is not None:
        memo[dkey] = out
    return out


def _arity(fn: Callable[..., Any]) -> tuple[int, int]:
    params = tuple(inspect.signature(fn).parameters.values())
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params):
        return (0, 2)
    pos = [p for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    req = sum(1 for p in pos if p.default is inspect.Parameter.empty)
    return (req, len(pos))


def keys_of(
    fn: Callable[..., Any], group: Mapping[str, Any] | None = None, param: Tensor | None = None
) -> tuple[str, ...]:
    if not callable(fn.keys):
        return tuple(fn.keys)
    req, max_a = fn._keys_arity
    if param is not None and max_a >= 2:
        return tuple(fn.keys(group or {}, param))
    if req <= 1:
        return tuple(fn.keys(group or {}))
    return ()


def wide_of(
    fn: Callable[..., Any], group: Mapping[str, Any] | None = None, param: Tensor | None = None
) -> frozenset[str]:
    spec = fn.wide
    if not callable(spec):
        return frozenset(spec)
    req, max_a = fn._wide_arity
    if param is not None and max_a >= 2:
        return frozenset(spec(group or {}, param))
    if req <= 1:
        return frozenset(spec(group or {}))
    return frozenset()


def reads_of(fn: Callable[..., Any], group: Mapping[str, Any] | None = None) -> tuple[StatKey, ...]:
    spec = fn.reads
    vals = spec(group or {}) if callable(spec) else spec
    out = tuple(vals)
    for sk in out:
        if not isinstance(sk, StatKey):
            raise ValueError(f"transform {getattr(fn, '__name__', fn)!r} declared non-StatKey read {sk!r}")
    return out


def transport_of(fn: Callable[..., Any], group: Mapping[str, Any] | None = None) -> dict[str, str]:
    spec = fn.transport
    if spec is None:
        return {}
    return dict(spec(group or {}) if callable(spec) else spec)


def constants_of(fn: Callable[..., Any], group: Mapping[str, Any]) -> dict[str, Any]:
    return dict(fn.constants(group)) if fn.constants is not None else {}


def is_step_dependent(fn: Callable[..., Any], group: Mapping[str, Any]) -> bool:
    spec = fn.step_dependent
    return bool(spec(group)) if callable(spec) else bool(spec)


def parameter_of(fn: Callable[..., Any], group: Mapping[str, Any] | None = None) -> bool:
    spec = fn.parameter
    return bool(spec(group or {})) if callable(spec) else bool(spec)


def chain_storage_keys(
    chain: Sequence[Callable[..., Any]], group: Mapping[str, Any], param: Tensor | None = None
) -> tuple[tuple[tuple[str, str], ...], ...]:
    """Map each transform's logical state keys to unique `state[param]` storage keys.
    Keys used once keep their bare name; keys reused across transforms are scoped as `<idx>.<key>`."""
    per_fn = [keys_of(fn, group, param) for fn in chain]
    counts: dict[str, int] = {}
    for ks in per_fn:
        for k in ks:
            if k in ("step", "param.ecc"):
                raise ValueError(f"transform state key {k!r} is reserved")
            counts[k] = counts.get(k, 0) + 1
    return tuple(tuple((k, k if counts[k] == 1 else f"{t_idx}.{k}") for k in ks) for t_idx, ks in enumerate(per_fn))


def transform(
    *keys: str | Callable[..., tuple[str, ...]],
    hyper: Callable[[Mapping[str, Any]], dict[str, float]] | None = None,
    constants: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
    init: Callable[[Tensor, Tensor, Mapping[str, Any], torch.dtype], dict[str, Tensor | None]] | None = None,
    wide: tuple[str, ...] | Callable[..., tuple[str, ...]] = (),
    transport: Mapping[str, str] | Callable[[Mapping[str, Any]], Mapping[str, str]] | None = None,
    cost: Callable[[Tensor, Mapping[str, Any]], int] | None = None,
    whole: bool = False,
    applies: bool = False,
    retract: bool = False,
    seeds: bool = False,
    parameter: bool | Callable[[Mapping[str, Any]], bool] = False,
    batchable: bool = True,
    step_dependent: bool | Callable[[Mapping[str, Any]], bool] = False,
    reads: tuple[StatKey, ...] | Callable[[Mapping[str, Any]], tuple[StatKey, ...]] = (),
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Declare a composable chain element.

    `keys` names its logical state (a tuple, `fn(group)`, or `fn(group, param)`); `hyper(group)` its
    validated fp64 cell values; `constants(group)` Python compile-time branch flags; `init` state
    creation; `wide` keys that must stay in wide compute dtype; `transport` maps state keys to frame
    transport rules (e.g. `"linear"` or `"rms"`); `cost` estimates compute for owner load balancing;
    `whole` requests the full leaf on its owner; `applies` commits the update to `leaf.param`
    (returning the new wide parameter tensor or writing `leaf.param` and returning `None`); `retract`
    projects the committed parameter tensor `p -> p_proj` before the single terminal `store`; `seeds`
    consumes the first observation without writing `leaf.param`; `parameter` gathers `leaf.param` for
    whole transforms; `batchable` allows same-shape stacking; `step_dependent` re-evaluates
    `hyper(group)` after `group["step"]` increments; `reads` declares consumed `StatKey`s (static
    tuple or `fn(group)`)."""

    def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
        key_spec = keys[0] if len(keys) == 1 and callable(keys[0]) else tuple(keys)
        fn.keys = key_spec
        fn._keys_arity = _arity(key_spec) if callable(key_spec) else (0, 0)
        fn.hyper = hyper or (lambda group: {})
        fn.constants = constants
        fn.init = init
        fn.wide = wide if callable(wide) else tuple(wide)
        fn._wide_arity = _arity(wide) if callable(wide) else (0, 0)
        fn.transport = transport
        fn.cost = cost
        fn.whole = whole
        fn.applies = applies
        fn.retract = retract
        fn.seeds = seeds
        fn.parameter = True if retract and parameter is False else parameter
        fn.batchable = batchable
        fn.step_dependent = step_dependent
        fn.reads = reads if callable(reads) else tuple(reads)
        return fn

    return wrap


def _whole_split(chain: Sequence[Callable[..., Any]]) -> int:
    """Prefix length up through the last `whole=True` transform (`0` for pure elementwise chains)."""
    return max((k + 1 for k, fn in enumerate(chain) if fn.whole), default=0)


def apply_value(leaf: Leaf, update: Tensor, cells: Mapping[str, Any]) -> Tensor:
    """Return `p * (1 - lr * wd) - lr * u` in `p`'s compute dtype without storing."""
    p = promote(leaf.param)
    return p * decay_scale(cells, p.dtype) - scalar(cells, "lr", p.dtype) * update.to(p.dtype)


def apply(leaf: Leaf, update: Tensor, cells: Mapping[str, Any]) -> None:
    """p = p * (1 - lr * wd) - lr * u."""
    store(leaf.param, apply_value(leaf, update, cells))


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
    """Execute a 3-stage `direction -> commit -> retract` transform chain with a single terminal `store`."""
    p = initial_p
    committed = initial_p is not None
    for fn, st in zip(chain, states):
        if fn.retract:
            if not committed:
                p = apply_value(leaf, u, cells)  # type: ignore[arg-type]
                committed = True
                u = None
            elif p is None:
                p = promote(leaf.param)
            p = fn(p, leaf, st, cells)
        elif fn.applies:
            p = fn(u, leaf, st, cells)
            committed = True
            u = None
        else:
            u = fn(u, leaf, st, cells)
    if not commit:
        if committed:
            return promote(leaf.param) if p is None else p
        return u
    if not committed:
        p = apply_value(leaf, u, cells)  # type: ignore[arg-type]
    if p is not None:
        store(leaf.param, p)
    return None


def chain_update(
    chain: Sequence[Callable[..., Any]],
    leaf: Leaf,
    states: Sequence[dict[str, Any]],
    cells: Mapping[str, Any],
) -> Tensor | None:
    return run_chain(chain, promote(leaf.grad), leaf, states, cells, commit=False)


def chain_step(
    chain: Sequence[Callable[..., Any]],
    leaf: Leaf,
    states: Sequence[dict[str, Any]],
    cells: Mapping[str, Any],
) -> None:
    run_chain(chain, promote(leaf.grad), leaf, states, cells, commit=True)


def _tensor_spec(t: Tensor) -> tuple[Any, ...]:
    return (t.shape, t.dtype, t.device, type(t), t.placements if isinstance(t, DTensor) else None)


def _match_spec(t: Tensor | None, spec: tuple[Any, ...]) -> bool:
    return (
        t is not None
        and t.shape == spec[0]
        and t.dtype == spec[1]
        and t.device == spec[2]
        and type(t) is spec[3]
        and (spec[4] is None or t.placements == spec[4])
    )


class Optimizer(torch.optim.Optimizer):
    """Generic base for composable transform optimizers.

    Subclasses set `chains` (name -> tuple of `@transform` functions) and optionally override
    `route`, `constants`, `advance`, `prepare`, or `clock`; callers may also pass `chains=` and
    `route=` directly without subclassing. Shared options: `gradient` (None, `StatKey`, or
    `StatProducer`), `storage_dtype` (`"float32"`, `"bfloat16+16"`, `"bfloat16+8"`, `"bfloat16"`,
    or `"float16"`), `master_weights` (`False`, `True`/`"bfloat16+16"`, or `"bfloat16+8"`), and
    `cross_layer_sharding` (`"shard"`, `True`/`"world"`, or `False`)."""

    chains: dict[str, tuple[Callable[..., Any], ...]] = {}
    stat_options: tuple[str, ...] = ("gradient",)
    options: tuple[str, ...] = ("gradient", "storage_dtype", "master_weights")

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
        cross_layer_sharding: bool | Literal["world", "shard"] = "shard",
        combo_kernels: bool = True,
        **extra_defaults: Any,
    ) -> None:
        if chains is not None:
            if isinstance(chains, Mapping):
                self.chains = {name: tuple(chain) for name, chain in chains.items()}
            else:
                self.chains = {"all": tuple(chains)}
        self._route_fn = route
        if not isinstance(cross_layer_sharding, (bool, str)) or cross_layer_sharding not in (
            True,
            False,
            "world",
            "shard",
        ):
            raise ValueError(f"invalid cross_layer_sharding={cross_layer_sharding!r}")
        if cross_layer_sharding is True or cross_layer_sharding == "world":
            self._sharding_mode: Literal["world", "shard", "replicated"] = "world"
        elif cross_layer_sharding == "shard":
            self._sharding_mode = "shard"
        else:
            self._sharding_mode = "replicated"
        self.cross_layer_sharding = cross_layer_sharding
        self.combo_kernels = bool(combo_kernels)
        merged = dict(defaults or {})
        merged.update(extra_defaults)
        merged["gradient"] = gradient
        merged["storage_dtype"] = storage_dtype
        merged["master_weights"] = master_weights
        self._normalize_group(merged)
        for name, chain in self.chains.items():
            if not chain:
                raise ValueError(f"chain {name!r} is empty")
            chain_storage_keys(chain, merged)
        self.hyper(merged)
        self._validate_group_stats(merged)
        self._owners: dict[int, int] = {}
        self._loads: dict[tuple[int, ...], dict[int, int]] = {}
        self._cells: dict[int, dict[str, list[Any]]] = {}
        self._compiled: OrderedDict[Any, Callable[..., Any]] = OrderedDict()
        self._exchanges: OrderedDict[tuple[Any, ...], tuple[int, AnyExchange]] = OrderedDict()
        self._shard_meta: dict[
            int,
            tuple[
                tuple[str, ...],
                tuple[str, ...],
                int,
                tuple[tuple[int, ...], tuple[tuple[int, int], ...], int] | None,
            ],
        ] = {}
        self._unseeded: set[int] = set()
        self._synced_groups: dict[int, bool] = {}
        self._last_step: _FastCache | None = None
        super().__init__(params, merged)
        for group in self.param_groups:
            self._synced_groups[id(group)] = True
            self._normalize_group(group)
            for p in group["params"]:
                _check_not_fsdp1(p)
            self.hyper(group)
            self._validate_group_stats(group)
        # Re-balance all initial whole leaves jointly across all initial groups (super().__init__ ran add_param_group per group).
        self._owners.clear()
        self._loads.clear()
        initial_whole = [
            (p, group, self.chains[self.route(p, group)])
            for group in self.param_groups
            for p in group["params"]
            if any(fn.whole for fn in self.chains[self.route(p, group)])
        ]
        self._assign_whole_list(initial_whole)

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
        if self._route_fn is not None:
            return self._route_fn(param, group)
        return next(iter(self.chains))

    def constants(self, group: Mapping[str, Any]) -> dict[str, Any]:
        """Python constants the transforms branch on this step; part of the compile key."""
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
        """Populate derived non-stepping group metadata before `init_state` allocates buffers,
        so DCP `set_optimizer_state_dict` restores every lazily created `param_groups` key."""
        group.setdefault("step", 0)

    def clock(self, param: Tensor, group: Mapping[str, Any], step: Tensor, cells: Mapping[str, Any]) -> Tensor:
        """The count a leaf's transforms debias with: its own step, or the group's for group-counted optimizers."""
        return step

    def _group_needs_refresh(self, group: Mapping[str, Any]) -> bool:
        return (
            type(self).advance is not Optimizer.advance
            or type(self).clock is not Optimizer.clock
            or any(is_step_dependent(fn, group) for chain in self.chains.values() for fn in chain)
        )

    def hyper(self, group: Mapping[str, Any], dtype: torch.dtype = torch.float64) -> dict[str, float]:
        """Validated cell values for a group; every transform of every chain contributes its own."""
        resolve_stat_key(group.get("gradient"))
        if group.get("storage_dtype", "float32") not in STORAGE:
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
        if declared:
            return max(declared)
        return param.numel() * (math.prod(param.shape[:1]) + math.prod(param.shape[1:]))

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
        w = world()
        costs = [self._leaf_cost(p, g, ch) for p, g, ch in pending]
        for i in sorted(range(len(costs)), key=lambda i: (-costs[i], i)):
            p = pending[i][0]
            lay = layout(p)
            if self._sharding_mode == "shard":
                if lay.replicated:
                    # Keep replicated leaves local without bumping one rank's shard-group load asymmetrically.
                    self._owners[id(p)] = local_rank
                    continue
                candidates = tuple(lay.group_members(local_rank))
            else:
                candidates = tuple(lay.mesh_ranks) if lay.mesh_ranks else tuple(range(w))
            # Key loads strictly by candidate domain so every rank in `candidates` computes identical owners
            # even when a model mixes 1D FSDP2 leaves (e.g. embed/head) with 2D FSDP2+TP leaves (blocks).
            dom_loads = self._loads.setdefault(candidates, {r: 0 for r in candidates})
            owner = min(candidates, key=lambda r: (dom_loads[r], r))
            self._owners[id(p)] = owner
            dom_loads[owner] += costs[i]

    def _clear_fast_grads(self) -> None:
        self._last_step = None

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        merged = {**self.defaults, **{key: value for key, value in param_group.items() if key != "params"}}
        self._normalize_group(merged)
        self.hyper(merged)
        self._validate_group_stats(merged)
        super().add_param_group(param_group)
        added = self.param_groups[-1]
        self._synced_groups[id(added)] = True
        self._normalize_group(added)
        for p in added["params"]:
            _check_not_fsdp1(p)
        whole_entries = [
            (p, added, self.chains[self.route(p, added)])
            for p in added["params"]
            if any(fn.whole for fn in self.chains[self.route(p, added)])
        ]
        self._assign_whole_list(whole_entries)
        self._clear_fast_grads()

    def _gather_owner_state_to_rank0(self, sd: dict[str, Any]) -> None:
        """Gather owner-only non-DTensor whole-leaf state tensors from ranks 1..world-1 onto rank 0
        so PyTorch DCP `StateDictOptions(full_state_dict=True)` never drops non-rank-0 layers."""
        w = world()
        r = rank()
        state_map = sd["state"]
        local_meta: dict[Any, list[tuple[str, tuple[int, ...], torch.dtype]]] = {}
        for pid, entry in state_map.items():
            items = [
                (k, tuple(v.shape), v.dtype)
                for k, v in entry.items()
                if isinstance(v, Tensor) and not isinstance(v, DTensor) and k != "step"
            ]
            if items:
                local_meta[pid] = items
        all_meta: list[dict[Any, list[tuple[str, tuple[int, ...], torch.dtype]]]] = [{} for _ in range(w)]
        dist.all_gather_object(all_meta, local_meta)
        seen: set[tuple[Any, str]] = {(pid, k) for pid, items in all_meta[0].items() for k, _, _ in items}
        transfers: list[tuple[int, Any, str, tuple[int, ...], torch.dtype]] = []
        for src in range(1, w):
            for pid in sorted(all_meta[src], key=str):
                for k, shape, dtype in all_meta[src][pid]:
                    if (pid, k) not in seen:
                        seen.add((pid, k))
                        transfers.append((src, pid, k, shape, dtype))
        if not transfers:
            return
        comm_dev = (
            torch.device(f"cuda:{torch.cuda.current_device()}") if torch.cuda.is_available() else torch.device("cpu")
        )
        copied_pids: set[Any] = set()
        for src, pid, k, shape, dtype in transfers:
            if r == src:
                send_t = state_map[pid][k].detach().contiguous().to(device=comm_dev)
                if send_t.ndim == 0:
                    send_t = send_t.reshape(1)
                dist.send(send_t, dst=0)
            elif r == 0:
                buf = torch.empty(shape if shape else (1,), dtype=dtype, device=comm_dev)
                dist.recv(buf, src=src)
                if not shape:
                    buf = buf.reshape(())
                if pid not in copied_pids:
                    state_map[pid] = dict(state_map.get(pid, {}))
                    copied_pids.add(pid)
                state_map[pid][k] = buf

    def state_dict(self) -> dict[str, Any]:
        sd = super().state_dict()
        if (
            self._sharding_mode != "replicated"
            and dist.is_initialized()
            and world() > 1
            and _dcp_wants_full_state_dict()
        ):
            self._gather_owner_state_to_rank0(sd)
        return sd

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        for group in state_dict["param_groups"]:
            merged = {**self.defaults, **{key: value for key, value in group.items() if key != "params"}}
            self._normalize_group(merged)
            self.hyper(merged)
            self._validate_group_stats(merged)
        preserve = getattr(torch.optim, "preserve_state_dtype_on_load", None)
        if preserve is not None:
            with preserve():
                super().load_state_dict(state_dict)
        else:
            super().load_state_dict(state_dict)
        # Ensure loaded state tensors keep their exact saved dtype on the parameter's device,
        # and drop whole-leaf state belonging to other ranks (e.g. from full_state_dict=True loads).
        params = {}
        param_groups_by_id: dict[int, dict[str, Any]] = {}
        for saved, group in zip(state_dict["param_groups"], self.param_groups):
            self._normalize_group(group)
            params.update(zip(saved["params"], group["params"]))
            for p in group["params"]:
                param_groups_by_id[id(p)] = group
        local_rank = rank()
        for index, saved in state_dict["state"].items():
            param = params[index]
            drop_keys: set[str] = set()
            if self._sharding_mode != "replicated":
                group = param_groups_by_id[id(param)]
                chain = self.chains[self.route(param, group)]
                split = _whole_split(chain)
                if split > 0 and self._owners.get(id(param), local_rank) != local_rank:
                    key_maps = chain_storage_keys(chain, group, param)
                    drop_keys = {sk for km in key_maps[:split] for _, sk in km}
            st_p = self.state[param]
            for key, value in saved.items():
                if key in drop_keys or key.removesuffix(".ecc") in drop_keys:
                    st_p.pop(key, None)
                    continue
                if isinstance(value, Tensor):
                    st_p[key] = value.detach().to(device=param.device, copy=True)
        self._cells.clear()
        self._shard_meta.clear()
        self._unseeded.clear()
        self._synced_groups.clear()
        self._clear_fast_grads()

    def zero_grad(self, set_to_none: bool = True) -> None:
        super().zero_grad(set_to_none)
        for group in self.param_groups:
            grad_key = resolve_stat_key(group.get("gradient"))
            group_stats = {sk.name for chain in self.chains.values() for sk in self._chain_reads(chain, group)}
            if grad_key is not None:
                group_stats.add(grad_key.name)
            for param in group["params"]:
                names = group_stats | _registered_stat_names(param)
                for name in names:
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
        if self._sharding_mode == "world":
            exchange: AnyExchange = WorldExchange(layouts, [self._owners[id(p)] for p in owner_params])
        elif self._sharding_mode == "shard":
            exchange = ShardExchange(layouts, [self._owners[id(p)] for p in owner_params])
        else:
            exchange = AllGatherExchange(layouts)
        entry = (next(_EXCHANGE_SEQ), exchange)
        self._exchanges[key] = entry
        if len(self._exchanges) > _EXCHANGE_CACHE:
            self._exchanges.popitem(last=False)
        return entry

    def _exchange_entry(self, group: Mapping[str, Any], matrix: Sequence[Tensor]) -> tuple[int, AnyExchange]:
        return self._exchange_entry_for(group, matrix, matrix)

    def _exchange(self, group: Mapping[str, Any], matrix: Sequence[Tensor]) -> AnyExchange:
        return self._exchange_entry(group, matrix)[1]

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
        mw = _normalize_master_weights(group.get("master_weights", False))
        if mw is not None:
            if param.dtype is torch.float16:
                raise ValueError(f"master_weights={mw!r} is only supported for bfloat16 parameters (got torch.float16)")
            if param.dtype is torch.bfloat16:
                state["param.ecc"] = _zeros_ecc(param, MASTER_WEIGHTS[mw])
        split = _whole_split(chain)
        if not owned and split == len(chain):
            return state
        storage = group.get("storage_dtype", "float32")
        if storage != "float32" and param.dtype is torch.float64:
            raise ValueError(f"storage_dtype={storage!r} is not supported for torch.float64 parameters; use 'float32'")
        wide_dtype = wide(param.dtype)
        narrow_dtype, correction = STORAGE[storage], CORRECTION.get(storage)
        _, _, p_offset, p_box_spec = self._shard_info(param)
        key_maps = chain_storage_keys(chain, group, full_param if (split > 0 and full_param is not None) else param)
        for t_idx, (fn, key_map) in enumerate(zip(chain, key_maps)):
            is_whole = t_idx < split
            if is_whole:
                if not owned:
                    continue
                tp, tg = full_param, full_grad
            else:
                tp = param
                tg = local_grad if local_grad is not None else full_grad
            made = fn.init(tp, tg, group, wide_dtype) if fn.init else {}
            wide_keys = wide_of(fn, group, tp)
            for k_idx, (logical_key, storage_key) in enumerate(key_map):
                raw_val = made[logical_key] if logical_key in made else torch.zeros_like(tp, dtype=wide_dtype)
                if raw_val is None:
                    continue
                if (
                    narrow_dtype is not None
                    and raw_val.ndim > 0
                    and logical_key not in wide_keys
                    and raw_val.is_floating_point()
                ):
                    value = torch.zeros_like(raw_val, dtype=narrow_dtype)
                    match_param = (not is_whole) and raw_val.shape == param.shape
                    r_off = p_offset if match_param else 0
                    r_size = param.numel() if match_param else raw_val.numel()
                    r_box = p_box_spec if match_param else None
                    r_salt = salt * 37 + t_idx * 13 + k_idx
                    if correction is not None:
                        ecc = _zeros_ecc(value, correction)
                        if raw_val.numel() and not raw_val.is_meta:
                            with _rounding_scope(state["step"], r_off, r_size, r_salt, r_box):
                                store(Stored(local(value), local(ecc)), local(raw_val))
                        state[storage_key] = value
                        state[storage_key + ".ecc"] = ecc
                    else:
                        if raw_val.numel() and not raw_val.is_meta:
                            with _rounding_scope(state["step"], r_off, r_size, r_salt, r_box):
                                store(local(value), local(raw_val))
                        state[storage_key] = value
                else:
                    state[storage_key] = raw_val
        return state

    def _cells_for(
        self, index: int, group: Mapping[str, Any], device: torch.device, values: dict[str, float] | None = None
    ) -> dict[str, Tensor]:
        cells = self._cells.get(index)
        if values is None:
            values = self.hyper(group)
        if cells is None or cells["lr"][0].device != device or cells.keys() != values.keys():
            cells = self._cells[index] = {
                name: [torch.zeros((), dtype=torch.float64, device=device), None] for name in values
            }
        for name, entry in cells.items():
            if entry[1] != values[name]:
                entry[0].fill_(values[name])
                entry[1] = values[name]
        return {name: entry[0] for name, entry in cells.items()}

    def _compiled_for(self, key: Any, plan: tuple[_GroupPlan, ...]) -> Callable[..., Any]:
        compiled = self._compiled.get(key)
        if compiled is not None:
            self._compiled.move_to_end(key)
            return compiled

        def run(*flat_args: Any) -> None:
            pos = 0
            for gp in plan:
                cells: dict[str, Any] = {}
                for name in gp.cell_names:
                    cells[name] = flat_args[pos]
                    pos += 1
                cells["_memo"] = {}
                leaves: list[Leaf] = []
                first_step: Tensor | None = None
                for lm in gp.leaf_meta:
                    if lm.has_param_ecc:
                        param: Tensor | Stored = Stored(flat_args[pos], flat_args[pos + 1])
                        pos += 2
                    else:
                        param = flat_args[pos]
                        pos += 1
                    grad, step = flat_args[pos], flat_args[pos + 1]
                    pos += 2
                    if first_step is None:
                        first_step = step
                    if lm.same_clock:
                        clock = first_step if gp.shared_clock else step
                    else:
                        clock = flat_args[pos]
                        pos += 1
                    if lm.stat_keys:
                        extra_stats: Mapping[StatKey, Tensor] = {}
                        for sk in lm.stat_keys:
                            extra_stats[sk] = flat_args[pos]
                            pos += 1
                    else:
                        extra_stats = _EMPTY_STATS
                    leaves.append(
                        Leaf(
                            param,
                            grad,
                            step,
                            clock,
                            lm.mesh_groups,
                            lm.size,
                            lm.offset,
                            False,
                            extra_stats,
                            lm.dim0_group,
                            lm.shape,
                        )
                    )
                states = []
                for leaf_layout in gp.state_layout:
                    leaf_states = []
                    for transform_layout in leaf_layout:
                        st = {}
                        for k, is_stored in transform_layout:
                            if is_stored:
                                st[k] = Stored(flat_args[pos], flat_args[pos + 1])
                                pos += 2
                            else:
                                st[k] = flat_args[pos]
                                pos += 1
                        leaf_states.append(st)
                    states.append(leaf_states)

                bucket_salts: list[Tensor | None] = []
                for bucket in gp.buckets:
                    if len(bucket) > 1:
                        bucket_salts.append(flat_args[pos])
                        pos += 1
                    else:
                        bucket_salts.append(None)

                for i in range(len(gp.chains)):
                    leaves[i].step.add_(1)

                # Launch whole-leaf gathers before running local elementwise chains to overlap comm and compute.
                param_handle = (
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
                param_ecc_handle = (
                    gp.param_ecc_ex.gather_async(
                        [leaves[i].param.correction for i in gp.reads_ecc], gp.param_ecc_dtypes
                    )
                    if gp.reads_ecc and gp.param_ecc_ex is not None
                    else None
                )
                stat_handles = [
                    (
                        sk,
                        readers,
                        stat_ex,
                        stat_ex.gather_async([leaves[i].stats[sk] for i in readers], stat_dtypes),
                    )
                    for sk, readers, stat_ex, stat_dtypes in gp.stat_exchanges
                ]
                local_grads = [leaves[i].grad for i in gp.active_whole]
                grad_handle = (
                    gp.exchange.gather_async(local_grads, gp.grad_dtypes)
                    if gp.active_whole and gp.exchange is not None
                    else None
                )

                for i in range(len(gp.chains)):
                    if gp.splits[i] == 0 and i not in gp.skip:
                        lm = gp.leaf_meta[i]
                        with _rounding_scope(leaves[i].step, lm.offset, lm.size, lm.salt, lm.box_spec):
                            run_chain(gp.chains[i], promote(leaves[i].grad), leaves[i], states[i], cells, commit=True)

                if grad_handle is None or gp.exchange is None:
                    continue

                whole_leaves = list(leaves)
                full_param_ecc: dict[int, Tensor] = {}
                if param_ecc_handle is not None and gp.param_ecc_ex is not None:
                    for i, full_ecc in zip(gp.reads_ecc, gp.param_ecc_ex.finish_gather(param_ecc_handle)):
                        if full_ecc is not None:
                            full_param_ecc[i] = full_ecc
                if param_handle is not None and gp.parameters is not None:
                    for i, full in zip(gp.reads, gp.parameters.finish_gather(param_handle)):
                        if full is not None:
                            whole_leaves[i] = whole_leaves[i]._replace(
                                param=Stored(full, full_param_ecc[i]) if i in full_param_ecc else full
                            )
                for sk, readers, stat_ex, sh in stat_handles:
                    for i, full in zip(readers, stat_ex.finish_gather(sh)):
                        if full is not None:
                            updated = dict(whole_leaves[i].stats)
                            updated[sk] = full
                            whole_leaves[i] = whole_leaves[i]._replace(stats=updated)

                gathered = gp.exchange.finish_gather(grad_handle)
                updates: list[Tensor | None] = [None] * len(gp.active_whole)
                reads_set = set(gp.reads)
                for b_idx, bucket in enumerate(gp.buckets):
                    if len(bucket) == 1:
                        pos_idx = bucket[0]
                        i = gp.active_whole[pos_idx]
                        split = gp.splits[i]
                        full = gathered[pos_idx]
                        leaf = whole_leaves[i]._replace(grad=full, group=(), dim0_group=(), offset=0)
                        has_ecc = gp.leaf_meta[i].has_param_ecc
                        commit_here = gp.whole_commits[pos_idx] and split == len(gp.chains[i]) and not has_ecc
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
                        res = (
                            (promote(leaf.param) if isinstance(leaf.param, Stored) else leaf.param)
                            if out is None
                            else out
                        )
                        updates[pos_idx] = res.view(gp.shapes[i])
                        continue
                    idxs = [gp.active_whole[p_idx] for p_idx in bucket]
                    i0 = idxs[0]
                    split = gp.splits[i0]
                    shape = gp.shapes[i0]
                    whole_chain = gp.chains[i0][:split]
                    has_ecc = gp.leaf_meta[i0].has_param_ecc
                    commit_here = gp.whole_commits[bucket[0]] and split == len(gp.chains[i0]) and not has_ecc
                    full_grad = torch.stack([gathered[p_idx] for p_idx in bucket])
                    if i0 in reads_set:
                        if has_ecc:
                            full_param: Tensor | Stored = Stored(
                                torch.stack([whole_leaves[i].param.value for i in idxs]),
                                torch.stack([whole_leaves[i].param.correction for i in idxs]),
                            )
                        else:
                            full_param = torch.stack([whole_leaves[i].param for i in idxs])
                    elif gp.whole_commits[bucket[0]]:
                        p_dt = whole_leaves[i0].param.dtype if commit_here else wide(whole_leaves[i0].param.dtype)
                        full_param = torch.empty((len(idxs), *shape), dtype=p_dt, device=full_grad.device)
                    else:
                        full_param = whole_leaves[i0].param
                    w_stat_keys = gp.whole_stat_keys[bucket[0]]
                    batched_stats: Mapping[StatKey, Tensor] = (
                        {sk: torch.stack([whole_leaves[i].stats[sk] for i in idxs]) for sk in w_stat_keys}
                        if w_stat_keys
                        else _EMPTY_STATS
                    )
                    batched_leaf = Leaf(
                        full_param,
                        full_grad,
                        torch.stack([whole_leaves[i].step for i in idxs]),
                        torch.stack([whole_leaves[i].clock for i in idxs]),
                        (),
                        whole_leaves[i0].size,
                        0,
                        True,
                        batched_stats,
                        (),
                        shape,
                    )
                    batched_states = []
                    batch_entries: list[_BatchEntry] = []
                    for t_idx in range(split):
                        b_st = {}
                        for k in states[i0][t_idx]:
                            entry = _BatchEntry([states[i][t_idx][k] for i in idxs])
                            b_st[k] = entry
                            batch_entries.append(entry)
                        batched_states.append(b_st)
                    with _rounding_scope(batched_leaf.step, 0, batched_leaf.size, bucket_salts[b_idx]):  # type: ignore[arg-type]
                        out = run_chain(
                            whole_chain,
                            promote(full_grad),
                            batched_leaf,
                            batched_states,
                            cells,
                            commit=commit_here,
                        )
                    _flush_batch(batch_entries)
                    out_batch = (
                        (promote(batched_leaf.param) if isinstance(batched_leaf.param, Stored) else batched_leaf.param)
                        if out is None
                        else out
                    )
                    for k, p_idx in enumerate(bucket):
                        updates[p_idx] = out_batch[k].view(shape)

                for pos_idx, (i, shard) in enumerate(
                    zip(gp.active_whole, gp.exchange.scatter(updates, local_grads, gp.update_dtypes))
                ):
                    split = gp.splits[i]
                    tail = gp.chains[i][split:]
                    lm = gp.leaf_meta[i]
                    lp_raw = leaves[i].param.value if isinstance(leaves[i].param, Stored) else leaves[i].param
                    val = shard.view_as(lp_raw)
                    if gp.whole_commits[pos_idx] and not tail:
                        if lm.has_param_ecc:
                            with _rounding_scope(leaves[i].step, lm.offset, lm.size, lm.salt, lm.box_spec):
                                store(leaves[i].param, val)
                        else:
                            lp_raw.copy_(val)
                    elif gp.whole_commits[pos_idx]:
                        with _rounding_scope(leaves[i].step, lm.offset, lm.size, lm.salt, lm.box_spec):
                            run_chain(
                                tail, None, leaves[i], states[i][split:], cells, commit=True, initial_p=promote(val)
                            )
                    else:
                        with _rounding_scope(leaves[i].step, lm.offset, lm.size, lm.salt, lm.box_spec):
                            run_chain(tail, promote(val), leaves[i], states[i][split:], cells, commit=True)

        compiled = compile_step(run, combo=self.combo_kernels)
        self._compiled[key] = compiled
        if len(self._compiled) > _CACHE:
            self._compiled.popitem(last=False)
        return compiled

    def _active(self, group: Mapping[str, Any]) -> list[Tensor]:
        """The group's leaves with gradients, their gradients and observations validated."""
        active = [param for param in group["params"] if param.grad is not None]
        grad_key = resolve_stat_key(group.get("gradient"))
        for param in active:
            _check_not_fsdp1(param)
            grad = param.grad
            if grad.shape != param.shape or grad.device != param.device:
                raise ValueError("gradient shape and device must match the parameter")
            if isinstance(param, DTensor) and (not isinstance(grad, DTensor) or grad.placements != param.placements):
                raise ValueError("gradient placements must match the parameter")
            if grad_key is not None:
                alt = getattr(param, grad_key.name, None)
                if alt is None:
                    raise ValueError(
                        f"parameter of shape {tuple(param.shape)} is missing required gradient stat {grad_key.name!r} "
                        "(ensure an observer is attached and unsupported modules are routed to a separate param group)"
                    )
                if alt.device != param.device:
                    raise ValueError(f"stat {grad_key.name!r} device must match the parameter")
                if grad_key.sharded:
                    if alt.shape != param.shape:
                        raise ValueError(f"stat {grad_key.name!r} shape must match the parameter")
                    if isinstance(param, DTensor) and (
                        not isinstance(alt, DTensor) or alt.placements != param.placements
                    ):
                        raise ValueError(f"stat {grad_key.name!r} placements must match the parameter")
            chain = self.chains[self.route(param, group)]
            for sk in self._chain_reads(chain, group):
                val = getattr(param, sk.name, None)
                if val is None:
                    raise ValueError(
                        f"parameter of shape {tuple(param.shape)} is missing required stat {sk.name!r} "
                        "(ensure an observer is attached and unsupported modules are routed to a separate param group)"
                    )
                if val.device != param.device:
                    raise ValueError(f"stat {sk.name!r} device must match the parameter")
                if sk.sharded:
                    if val.shape != param.shape:
                        raise ValueError(f"stat {sk.name!r} shape must match the parameter")
                    if isinstance(param, DTensor) and (
                        not isinstance(val, DTensor) or val.placements != param.placements
                    ):
                        raise ValueError(f"stat {sk.name!r} placements must match the parameter")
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
        """Initialize state for uninitialized leaves: whole leaves from gathered parameter and gradient
        on their owner, elementwise leaves from their local shard. `grads=None` uses zero gradients
        without compiling or modifying parameters (for `init_state`)."""
        if grads is None:
            fresh = [i for i in range(len(params)) if not self.state[params[i]]]
        else:
            fresh = [i for i in range(len(params)) if not self.state[params[i]] or id(params[i]) in self._unseeded]
        if not fresh:
            return fresh
        param_pos = {id(p): p_pos for p_pos, p in enumerate(group["params"])}
        fresh_whole = [i for i in fresh if i in whole]
        grad_key = resolve_stat_key(group.get("gradient"))
        if fresh_whole:
            sub = self._exchange(group, [params[i] for i in fresh_whole])
            param_locals = [local(params[i]) for i in fresh_whole]
            if grads is None:
                grad_locals = [torch.zeros_like(f) for f in param_locals]
                grad_dtypes = [params[i].dtype for i in fresh_whole]
            else:
                grad_locals = [grads[i] for i in fresh_whole]
                grad_dtypes = [g.dtype for g in grad_locals]
            param_dtypes = [params[i].dtype for i in fresh_whole]
            fulls = sub.gather(param_locals, param_dtypes)
            full_grads = sub.gather(grad_locals, grad_dtypes)
            for i, full_param, full_grad in zip(fresh_whole, fulls, full_grads):
                owned = full_param is not None
                local_src = (
                    torch.zeros_like(params[i])
                    if grads is None
                    else (params[i].grad if grad_key is None else getattr(params[i], grad_key.name))
                )
                salt = group_idx * 1_000_003 + param_pos.get(id(params[i]), i) + 1
                st = self.state[params[i]]
                st.clear()
                st.update(
                    self._init(
                        params[i], group, chains[i], full_param, full_grad, owned, local_grad=local_src, salt=salt
                    )
                )
                if grads is None:
                    if any(fn.seeds for fn in chains[i]):
                        self._unseeded.add(id(params[i]))
                else:
                    self._unseeded.discard(id(params[i]))
        for i in fresh:
            if i not in whole:
                source = (
                    torch.zeros_like(params[i])
                    if grads is None
                    else (params[i].grad if grad_key is None else getattr(params[i], grad_key.name))
                )
                salt = group_idx * 1_000_003 + param_pos.get(id(params[i]), i) + 1
                st = self.state[params[i]]
                st.clear()
                st.update(
                    self._init(params[i], group, chains[i], params[i], source, True, local_grad=source, salt=salt)
                )
                if grads is None:
                    if any(fn.seeds for fn in chains[i]):
                        self._unseeded.add(id(params[i]))
                else:
                    self._unseeded.discard(id(params[i]))
        return fresh

    @torch.no_grad()
    def init_state(self) -> None:
        """Allocate optimizer state buffers without modifying parameters or compiling kernels.
        Skips frozen (`requires_grad=False`) parameters so DCP checkpoints match training state."""
        for g_idx, group in enumerate(self.param_groups):
            params = [param for param in group["params"] if param.requires_grad]
            if not params:
                continue
            chains = [self.chains[self.route(param, group)] for param in params]
            whole = [i for i, chain in enumerate(chains) if any(fn.whole for fn in chain)]
            self.prepare(group)
            self._seed_params(group, params, chains, whole, grads=None, group_idx=g_idx)
        self._clear_fast_grads()

    def _shard_info(
        self, param: Tensor
    ) -> tuple[tuple[str, ...], tuple[str, ...], int, tuple[tuple[int, ...], tuple[tuple[int, int], ...], int] | None]:
        info = self._shard_meta.get(id(param))
        if info is not None:
            return info
        mesh_groups: tuple[str, ...] = ()
        dim0_group: tuple[str, ...] = ()
        offset = 0
        box_spec: tuple[tuple[int, ...], tuple[tuple[int, int], ...], int] | None = None
        if isinstance(param, DTensor):
            lay = layout(param)
            mesh_groups = lay.shard_groups
            dim0_group = lay.dim0_groups
            c_off = lay.contiguous_offset
            if c_off is not None:
                offset = c_off
            else:
                box_spec = (lay.shape, lay.local_box, math.prod(b - a for a, b in lay.local_box))
        info = self._shard_meta[id(param)] = (mesh_groups, dim0_group, offset, box_spec)
        return info

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        if closure is None and not self.state and _called_by_dcp_init_optim_state():
            self.init_state()
            return None
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        cached = self._last_step
        if cached is not None and len(self.param_groups) == len(cached.groups):
            args = cached.args
            matched = True
            for j, group in enumerate(self.param_groups):
                if group is not cached.groups[j]:
                    matched = False
                    break
                if tuple((name, group.get(name)) for name in self.options) != cached.opts[j]:
                    matched = False
                    break
                params = group["params"]
                exp_entries = cached.active[j]
                if len(params) != len(exp_entries):
                    matched = False
                    break
                grad_attr = cached.grad_attrs[j]
                is_default_grad = grad_attr == "grad"
                for p, entry in zip(params, exp_entries):
                    if p is not entry.param:
                        matched = False
                        break
                    if entry.grad_slot < 0:
                        if p.grad is not None:
                            matched = False
                            break
                        continue
                    if p.grad is None:
                        matched = False
                        break
                    src = p.grad if is_default_grad else getattr(p, grad_attr, None)
                    if entry.grad_spec is None or not _match_spec(src, entry.grad_spec):
                        matched = False
                        break
                    args[entry.grad_slot] = local(src)  # type: ignore[arg-type]
                    if entry.stat_slots:
                        for attr_name, slot, s_spec in entry.stat_slots:
                            st_val = getattr(p, attr_name, None)
                            if not _match_spec(st_val, s_spec):
                                matched = False
                                break
                            args[slot] = local(st_val)  # type: ignore[arg-type]
                        if not matched:
                            break
                if not matched:
                    break
            if matched:
                try:
                    # Validate every group's hyperparameters before mutating step/advance state.
                    validated = [self.hyper(group, cached.narrow[j]) for j, group in enumerate(self.param_groups)]
                    for group in self.param_groups:
                        group["step"] = group.get("step", 0) + 1
                        self.advance(group)
                    all_same = True
                    for j, group in enumerate(self.param_groups):
                        values = self.hyper(group, cached.narrow[j]) if cached.refresh[j] else validated[j]
                        cell_map = self._cells_for(j, group, cached.device, values)
                        consts = self.constants(group)
                        if tuple(cell_map) + tuple(consts) != cached.cell_names[j] or consts != cached.consts[j]:
                            all_same = False
                    if all_same:
                        cached.fn(*args)
                        return loss
                finally:
                    for slot in cached.clear_slots:
                        args[slot] = None
                return self._step_plans(
                    [(j, g, [p for p in g["params"] if p.grad is not None]) for j, g in enumerate(self.param_groups)],
                    loss,
                    advance=False,
                )
            self._clear_fast_grads()
        plans = [
            (index, group, active) for index, group in enumerate(self.param_groups) if (active := self._active(group))
        ]
        if not plans:
            return loss
        return self._step_plans(plans, loss, advance=True)

    def _step_plans(
        self, plans: Sequence[tuple[int, dict[str, Any], list[Tensor]]], loss: Tensor | None, *, advance: bool
    ) -> Tensor | None:
        device = plans[0][2][0].device
        if any(param.device != device for _, _, active in plans for param in active):
            raise ValueError("one step runs on one device")
        keys, plan, flat_args = [], [], []
        fast_ok = len(plans) == len(self.param_groups)
        c_groups, c_grad_attrs, c_active, c_opts, c_consts, c_cell_names, c_narrow, c_refresh = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        c_clear_slots: list[int] = []
        for index, group, active in plans:
            # Validate hyper before mutating step/advance state.
            narrow_wide = min((wide(p.dtype) for p in active), key=lambda d: torch.finfo(d).max)
            values = self.hyper(group, narrow_wide)
            needs_refresh = self._group_needs_refresh(group)
            names = [self.route(param, group) for param in active]
            chains = tuple(self.chains[name] for name in names)
            if advance:
                group["step"] = group.get("step", 0) + 1
                self.advance(group)
                if needs_refresh:
                    values = self.hyper(group, narrow_wide)
            splits = tuple(_whole_split(chain) for chain in chains)
            whole = tuple(i for i, split in enumerate(splits) if split > 0)
            grad_key = resolve_stat_key(group.get("gradient"))
            grad_attr = "grad" if grad_key is None else grad_key.name
            live_grads = [self.gradient(param, group) for param in active]
            fresh = self._seed_params(group, active, chains, whole, grads=live_grads, group_idx=index)
            gid = id(group)
            if len(active) != len(group["params"]) or (fresh and group.get("step", 0) > 1):
                self._synced_groups[gid] = False
            shared_clock = bool(
                self._synced_groups.get(gid, False) and type(self).clock is Optimizer.clock and len(active) > 1
            )
            skip = frozenset(i for i in fresh if any(fn.seeds for fn in chains[i]))
            active_whole = tuple(i for i in whole if i not in skip)
            ex_id, exchange = (
                self._exchange_entry(group, [active[i] for i in active_whole]) if active_whole else (0, None)
            )
            whole_commits = tuple(any(fn.applies or fn.retract for fn in chains[i][: splits[i]]) for i in active_whole)
            whole_stat_keys_per = tuple(
                tuple(sorted(self._chain_reads(chains[i][: splits[i]], group), key=lambda sk: sk.name))
                for i in active_whole
            )
            constants = self.constants(group)
            cell_map = {**self._cells_for(index, group, device, values), **constants}
            cell_names = tuple(cell_map)
            flat_args.extend(cell_map.values())
            param_pos = {id(p): p_pos for p_pos, p in enumerate(group["params"])}
            leaves = []
            leaf_meta = []
            grad_slots_by_id: dict[int, int] = {}
            stat_slots_by_id: dict[int, tuple[tuple[str, int, tuple[Any, ...]], ...]] = {}
            mw = _normalize_master_weights(group.get("master_weights", False))
            group["master_weights"] = mw
            for i, param in enumerate(active):
                mesh_groups, dim0_group, offset, box_spec = self._shard_info(param)
                st_p = self.state[param]
                if mw is not None:
                    if param.dtype is torch.float16:
                        raise ValueError(
                            f"master_weights={mw!r} is only supported for bfloat16 parameters (got torch.float16)"
                        )
                    if param.dtype is torch.bfloat16 and (
                        "param.ecc" not in st_p or st_p["param.ecc"].dtype is not MASTER_WEIGHTS[mw]
                    ):
                        st_p["param.ecc"] = _zeros_ecc(param, MASTER_WEIGHTS[mw])
                has_param_ecc = mw is not None and "param.ecc" in st_p
                step_t = st_p["step"]
                lp = local(param)
                lg = live_grads[i]
                clock_t = self.clock(param, group, step_t, cell_map)
                same_clock = clock_t is step_t
                extra_keys = tuple(sorted(self._chain_reads(chains[i], group), key=lambda sk: sk.name))
                salt = index * 1_000_003 + param_pos[id(param)] + 1
                leaves.append((lp, lg, step_t, clock_t, mesh_groups, param.numel(), offset))
                leaf_meta.append(
                    _LeafMeta(
                        same_clock,
                        has_param_ecc,
                        extra_keys,
                        mesh_groups,
                        dim0_group,
                        tuple(param.shape),
                        param.numel(),
                        offset,
                        box_spec,
                        salt,
                    )
                )
                flat_args.append(lp)
                if has_param_ecc:
                    flat_args.append(local(st_p["param.ecc"]))
                grad_slot = len(flat_args)
                grad_slots_by_id[id(param)] = grad_slot
                c_clear_slots.append(grad_slot)
                flat_args.extend((lg, step_t))
                if not same_clock:
                    flat_args.append(clock_t)
                st_slots: list[tuple[str, int, tuple[Any, ...]]] = []
                for sk in extra_keys:
                    raw_stat = getattr(param, sk.name)
                    slot = len(flat_args)
                    c_clear_slots.append(slot)
                    st_slots.append((sk.name, slot, _tensor_spec(raw_stat)))
                    flat_args.append(local(raw_stat))
                stat_slots_by_id[id(param)] = tuple(st_slots)
            state_layout = []
            for i, param in enumerate(active):
                leaf_layout = []
                saved = self.state[param]
                key_maps = chain_storage_keys(chains[i], group, param)
                for key_map in key_maps:
                    t_layout = []
                    for logical_key, storage_key in key_map:
                        if storage_key not in saved:
                            continue
                        ecc_key = storage_key + ".ecc"
                        if ecc_key in saved:
                            t_layout.append((logical_key, True))
                            flat_args.append(local(saved[storage_key]))
                            flat_args.append(local(saved[ecc_key]))
                        else:
                            t_layout.append((logical_key, False))
                            flat_args.append(local(saved[storage_key]))
                    leaf_layout.append(tuple(t_layout))
                state_layout.append(tuple(leaf_layout))
            shapes = tuple(tuple(param.shape) for param in active)
            stat_sigs = tuple(
                tuple(
                    (sk, tuple(local(getattr(active[i], sk.name)).shape), local(getattr(active[i], sk.name)).dtype)
                    for sk in leaf_meta[i].stat_keys
                )
                for i in range(len(active))
            )
            signature = tuple(
                (
                    names[i],
                    shapes[i],
                    tuple(leaf[0].shape),
                    leaf[0].dtype,
                    self.state[active[i]]["param.ecc"].dtype if leaf_meta[i].has_param_ecc else None,
                    leaf[1].dtype,
                    stat_sigs[i],
                    leaf[4],
                    leaf_meta[i].dim0_group,
                    leaf[6] if leaf[4] else 0,
                    leaf_meta[i].box_spec,
                    leaf_meta[i].salt,
                )
                for i, leaf in enumerate(leaves)
            )
            # Group owned, active, batchable whole-leaf prefixes by identical shape, prefix chain, dtypes, stats, and state layout.
            buckets_map: dict[Any, list[int]] = {}
            buckets: list[tuple[int, ...]] = []
            local_rank = rank()
            for pos_idx, i in enumerate(active_whole):
                if (
                    exchange is not None
                    and self._sharding_mode != "replicated"
                    and self._owners[id(active[i])] != local_rank
                ):
                    continue
                split = splits[i]
                whole_chain = chains[i][:split]
                if not all(fn.batchable for fn in whole_chain):
                    buckets.append((pos_idx,))
                    continue
                whole_reads_keys = self._chain_reads(whole_chain, group)
                w_stat_sig = tuple(sig for sig in stat_sigs[i] if sig[0] in whole_reads_keys)
                b_key = (
                    names[i],
                    split,
                    whole_commits[pos_idx],
                    split == len(chains[i]),
                    shapes[i],
                    leaves[i][0].dtype,
                    self.state[active[i]]["param.ecc"].dtype if leaf_meta[i].has_param_ecc else None,
                    leaves[i][1].dtype,
                    w_stat_sig,
                    state_layout[i][:split],
                )
                buckets_map.setdefault(b_key, []).append(pos_idx)
            for group_pos in buckets_map.values():
                buckets.append(tuple(group_pos))
            buckets_t = tuple(buckets)
            for bucket in buckets_t:
                if len(bucket) > 1:
                    flat_args.append(
                        torch.tensor(
                            [leaf_meta[active_whole[p_idx]].salt for p_idx in bucket],
                            dtype=torch.int64,
                            device=device,
                        )
                    )
            reads = tuple(i for i in active_whole if any(parameter_of(fn, group) for fn in chains[i][: splits[i]]))
            param_ex_id, parameters = self._exchange_entry(group, [active[i] for i in reads]) if reads else (0, None)
            reads_ecc = tuple(i for i in reads if leaf_meta[i].has_param_ecc)
            param_ecc_ex_id, param_ecc_ex = (
                self._exchange_entry_for(
                    group,
                    [active[i] for i in reads_ecc],
                    [self.state[active[i]]["param.ecc"] for i in reads_ecc],
                )
                if reads_ecc
                else (0, None)
            )
            param_ecc_dtypes = tuple(local(self.state[active[i]]["param.ecc"]).dtype for i in reads_ecc)
            whole_stat_keys = sorted(
                {sk for i in active_whole for sk in self._chain_reads(chains[i][: splits[i]], group) if sk.sharded},
                key=lambda sk: sk.name,
            )
            stat_exchanges = []
            stat_ex_ids = []
            for sk in whole_stat_keys:
                readers = tuple(i for i in active_whole if sk in self._chain_reads(chains[i][: splits[i]], group))
                s_ex_id, s_ex = self._exchange_entry(group, [active[i] for i in readers])
                s_dtypes = tuple(local(getattr(active[i], sk.name)).dtype for i in readers)
                stat_exchanges.append((sk, readers, s_ex, s_dtypes))
                stat_ex_ids.append((sk.name, s_ex_id, s_dtypes))
            grad_dtypes = tuple(leaves[i][1].dtype for i in active_whole)
            param_dtypes = tuple(leaves[i][0].dtype for i in reads)
            update_dtypes = tuple(
                (
                    leaves[i][0].dtype
                    if (splits[i] == len(chains[i]) and not leaf_meta[i].has_param_ecc)
                    else wide(leaves[i][0].dtype)
                )
                if whole_commits[pos_idx]
                else wide(leaves[i][1].dtype)
                for pos_idx, i in enumerate(active_whole)
            )
            opts = tuple((name, group.get(name)) for name in self.options)
            key = (
                index,
                opts,
                tuple(sorted(constants.items())),
                tuple(sorted(skip)),
                shared_clock,
                ex_id,
                param_ex_id,
                param_ecc_ex_id,
                param_ecc_dtypes,
                tuple(stat_ex_ids),
                signature,
                cell_names,
                tuple(state_layout),
                buckets_t,
            )
            keys.append(key)
            plan.append(
                _GroupPlan(
                    chains=chains,
                    splits=splits,
                    shapes=shapes,
                    whole=whole,
                    active_whole=active_whole,
                    whole_commits=whole_commits,
                    whole_stat_keys=whole_stat_keys_per,
                    skip=skip,
                    exchange=exchange,
                    reads=reads,
                    parameters=parameters,
                    reads_ecc=reads_ecc,
                    param_ecc_ex=param_ecc_ex,
                    param_ecc_dtypes=param_ecc_dtypes,
                    stat_exchanges=tuple(stat_exchanges),
                    grad_dtypes=grad_dtypes,
                    param_dtypes=param_dtypes,
                    update_dtypes=update_dtypes,
                    cell_names=cell_names,
                    shared_clock=shared_clock,
                    leaf_meta=tuple(leaf_meta),
                    state_layout=tuple(state_layout),
                    buckets=buckets_t,
                )
            )
            if skip:
                fast_ok = False
            elif fast_ok:
                c_groups.append(group)
                c_grad_attrs.append(grad_attr)
                entries_list = []
                for p in group["params"]:
                    pid = id(p)
                    if pid in grad_slots_by_id:
                        src = p.grad if grad_attr == "grad" else getattr(p, grad_attr)
                        entries_list.append(
                            _FastEntry(p, grad_slots_by_id[pid], _tensor_spec(src), stat_slots_by_id[pid])
                        )
                    else:
                        entries_list.append(_FastEntry(p, -1, None, ()))
                c_active.append(entries_list)
                c_opts.append(opts)
                c_consts.append(constants)
                c_cell_names.append(cell_names)
                c_narrow.append(narrow_wide)
                c_refresh.append(needs_refresh)
        compiled = self._compiled_for(tuple(keys), tuple(plan))
        try:
            compiled(*flat_args)
        finally:
            if fast_ok:
                for slot in c_clear_slots:
                    flat_args[slot] = None
        if fast_ok:
            self._last_step = _FastCache(
                groups=c_groups,
                grad_attrs=c_grad_attrs,
                active=c_active,
                opts=c_opts,
                consts=c_consts,
                cell_names=c_cell_names,
                narrow=c_narrow,
                refresh=c_refresh,
                device=device,
                fn=compiled,
                args=flat_args,
                clear_slots=c_clear_slots,
            )
        else:
            self._last_step = None
        return loss


SAMNormalizer = Literal["global", "leaf", "rms"] | Callable[..., Any] | None


def _perturb(
    groups: Sequence[tuple[Sequence[tuple[Tensor, Tensor, tuple[str, ...], int]], Tensor]],
    adaptive: Sequence[bool],
    normalizer: SAMNormalizer,
    eps_val: float,
) -> list[Tensor]:
    """Save every active leaf, then apply the SAM/ASAM perturbation under the chosen normalizer:
    `"global"` (exact max-scaled cross-shard L2 norm across all active leaves), `"leaf"` (per-leaf
    L2 norm), `"rms"` (per-leaf RMS norm), `None` (unnormalized `ball * dir`), or a custom callable
    `normalizer(entries, eps) -> Sequence[Tensor]`."""
    saved: list[Tensor] = []
    entries: list[tuple[Tensor, Tensor, Tensor, Tensor, Leaf, Tensor, bool]] = []
    for (leaves, ball), squared in zip(groups, adaptive):
        for param, grad, mesh_groups, size in leaves:
            saved.append(param.clone())
            p, g = promote(param), promote(grad)
            leaf_ref = Leaf(param, grad, None, None, mesh_groups, size, 0, False, _EMPTY_STATS)
            entries.append((param, p, g, g * p.square() if squared else g, leaf_ref, ball, squared))
    if not entries:
        return saved
    if callable(normalizer):
        dirs = normalizer([(p, g, leaf_ref, sq) for _, p, g, _, leaf_ref, _, sq in entries], eps_val)
        for (param, p, _, _, _, ball, _), direction in zip(entries, dirs, strict=True):
            param.copy_((p + direction.to(p.dtype) * ball.to(p.dtype)).to(param.dtype))
        return saved
    if normalizer is None:
        for param, p, _, raw_step, _, ball, _ in entries:
            param.copy_((p + raw_step * ball.to(p.dtype)).to(param.dtype))
        return saved
    if normalizer == "global":
        # Cross-shard global norm of `|p| * g` (ASAM) or `g` (SAM): 1 all-reduce per mesh dim for non-fp64, 2 for fp64.
        by_group: dict[tuple[str, ...], list[Tensor]] = {}
        for _, p, g, _, leaf_ref, _, sq in entries:
            by_group.setdefault(_group_tuple(leaf_ref.group), []).append(g * p.abs() if sq else g)
        if all(v.dtype is not torch.float64 for vecs in by_group.values() for v in vecs):
            group_sqs = []
            for mg, vecs in by_group.items():
                local_sq = torch.stack([v.to(torch.float64).square().sum() for v in vecs]).sum()
                group_sqs.append(_reduce_over(local_sq.view(1), "sum", mg)[0] if mg else local_sq)
            g_norm = torch.stack(group_sqs).sum().sqrt() + eps_val
        else:
            dev = entries[0][1].device
            group_maxes: list[Tensor] = []
            for mg, vecs in by_group.items():
                local_max = torch.stack(
                    [
                        v.abs().amax().to(torch.float64)
                        if v.numel()
                        else torch.zeros((), dtype=torch.float64, device=dev)
                        for v in vecs
                    ]
                ).amax()
                group_maxes.append(_reduce_over(local_max.view(1), "max", mg)[0] if mg else local_max)
            top = torch.stack(group_maxes).amax().clamp_min(0.0)
            top_safe = safe_scale(top)
            group_sqs = []
            for mg, vecs in by_group.items():
                local_sq = torch.stack(
                    [(v / top_safe.to(v.dtype)).square().sum(dtype=torch.float64) for v in vecs]
                ).sum()
                group_sqs.append(_reduce_over(local_sq.view(1), "sum", mg)[0] if mg else local_sq)
            g_norm = top * torch.stack(group_sqs).sum().sqrt() + eps_val
        for param, p, _, raw_step, _, ball, _ in entries:
            param.copy_((p + raw_step * (ball / g_norm).to(p.dtype)).to(param.dtype))
        return saved
    # Per-leaf `"leaf"` / `"rms"` norms: pack all leaves per mesh-group tuple into 1 all-reduce per dim (2 for fp64).
    by_mg: dict[tuple[str, ...], list[tuple[int, Tensor]]] = {}
    for idx, (_, p, g, _, leaf_ref, _, sq) in enumerate(entries):
        by_mg.setdefault(_group_tuple(leaf_ref.group), []).append((idx, g * p.abs() if sq else g))
    dev = entries[0][1].device
    norms: list[Tensor | None] = [None] * len(entries)
    for mg, items in by_mg.items():
        if all(v.dtype is not torch.float64 for _, v in items):
            sq_vec = torch.stack([v.to(torch.float64).square().sum() for _, v in items])
            if mg:
                sq_vec = _reduce_over(sq_vec, "sum", mg)
            for (idx, v), n_val in zip(items, sq_vec.sqrt().unbind(0)):
                norms[idx] = n_val.to(v.dtype)
        else:
            max_vec = torch.stack(
                [
                    v.abs().amax().to(torch.float64) if v.numel() else torch.zeros((), dtype=torch.float64, device=dev)
                    for _, v in items
                ]
            )
            if mg:
                max_vec = _reduce_over(max_vec, "max", mg)
            max_vec = max_vec.clamp_min(0.0)
            scales = max_vec.unbind(0)
            sq_vec = torch.stack(
                [(v / safe_scale(s).to(v.dtype)).square().sum(dtype=torch.float64) for (_, v), s in zip(items, scales)]
            )
            if mg:
                sq_vec = _reduce_over(sq_vec, "sum", mg)
            for (idx, v), s, sq_val in zip(items, scales, sq_vec.unbind(0)):
                norms[idx] = (s * sq_val.sqrt()).to(v.dtype)
    for (param, p, _, raw_step, leaf_ref, ball, _), n in zip(entries, norms):
        assert n is not None
        if normalizer == "rms":
            n = n / math.sqrt(max(leaf_ref.size, 1))
        param.copy_((p + raw_step * (ball.to(p.dtype) / (n + eps_val))).to(param.dtype))
    return saved


def _restore(params: Sequence[Tensor], saved: Sequence[Tensor]) -> None:
    for param, old in zip(params, saved):
        param.copy_(old)


class SAM(torch.optim.Optimizer):
    """Sharpness-Aware Minimization (ASAM by default): take the gradient at the base point (with
    backward observations paused), perturb each active leaf by `ball` under `normalizer` (`"global"`
    for standard global-norm SAM/ASAM, `"leaf"` for per-leaf L2 norm when global norms are
    unavailable, `"rms"` for per-leaf RMS norm, `None` for unnormalized `ball * dir`, or a custom
    callable), evaluate the closure at the perturbed point, restore the saved base point, and step
    the wrapped optimizer. Perturbation, restore, and inner step each compile as one graph; `ball`
    travels through a 0-d fp64 cell so scheduling it never recompiles."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        ball: float = 0.1,
        adaptive: bool = True,
        normalizer: SAMNormalizer = "global",
        eps: float = 1e-12,
    ) -> None:
        if normalizer is not None and normalizer not in ("global", "leaf", "rms") and not callable(normalizer):
            raise ValueError(
                f"invalid SAM normalizer={normalizer!r}; expected 'global', 'leaf', 'rms', None, or callable"
            )
        checked("ball", ball, 0.0)
        checked("eps", eps, 0.0, low_open=True)
        self.optimizer = optimizer
        self.normalizer = normalizer
        self.eps = float(eps)
        self._init_done = False
        super().__init__(optimizer.param_groups, dict(ball=float(ball), adaptive=bool(adaptive)))
        self.state = optimizer.state
        self.param_groups = optimizer.param_groups
        self._sync_groups()
        self._init_done = True
        self._cells: dict[int, list[Any]] = {}
        self._compiled: OrderedDict[Any, Callable[..., Any]] = OrderedDict()
        self._shard_meta: dict[int, tuple[tuple[str, ...], int]] = {}

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        if not getattr(self, "_init_done", False):
            super().add_param_group(param_group)
            return
        self.optimizer.add_param_group(param_group)
        self._sync_groups()

    def _sync_groups(self) -> None:
        self.state = self.optimizer.state
        self.param_groups = self.optimizer.param_groups
        for group in self.param_groups:
            group.setdefault("ball", self.defaults["ball"])
            group.setdefault("adaptive", self.defaults["adaptive"])

    def _leaf_shard(self, param: Tensor) -> tuple[tuple[str, ...], int]:
        info = self._shard_meta.get(id(param))
        if info is not None:
            return info
        mesh_groups = layout(param).shard_groups if isinstance(param, DTensor) else ()
        info = self._shard_meta[id(param)] = (mesh_groups, param.numel())
        return info

    def _plan(self) -> list[tuple[bool, list[tuple[Tensor, Tensor, tuple[str, ...], int]], Tensor]]:
        """Each group's active leaves as `(local_param, local_grad, mesh_groups, full_numel)`, with a `ball` cell."""
        self._sync_groups()
        plans = []
        for index, group in enumerate(self.param_groups):
            ball_val = checked("ball", group["ball"], 0.0)
            leaves = [
                (local(param), local(param.grad), *self._leaf_shard(param))
                for param in group["params"]
                if param.grad is not None
            ]
            if not leaves:
                continue
            cell = self._cells.get(index)
            if cell is None or cell[0].device != leaves[0][0].device:
                cell = self._cells[index] = [torch.zeros((), dtype=torch.float64, device=leaves[0][0].device), None]
            if cell[1] != ball_val:
                cell[0].fill_(ball_val)
                cell[1] = ball_val
            plans.append((bool(group["adaptive"]), leaves, cell[0]))
        return plans

    def _graph(
        self,
        phase: str,
        plans: Sequence[tuple[bool, list[tuple[Tensor, Tensor, tuple[str, ...], int]], Tensor]],
        body: Callable[..., Any],
        inputs: tuple[Any, ...],
        *extra: Any,
    ) -> Any:
        """`body(*inputs, *extra)` as one compiled graph, reused while shapes, sharding, normalizer, and
        `adaptive` flags hold."""
        shapes = tuple(
            (squared, tuple((param.shape, param.dtype, mg, sz) for param, _, mg, sz in leaves))
            for squared, leaves, _ in plans
        )
        norm_key = self.normalizer if not callable(self.normalizer) else id(self.normalizer)
        key = (phase, norm_key, self.eps, shapes)
        compiled = self._compiled.get(key)
        if compiled is not None:
            self._compiled.move_to_end(key)
        flat_args: list[Any] = []
        if phase == "perturb":
            meta = []
            for leaves, cell in inputs[0]:
                meta.append([(mg, sz) for _, _, mg, sz in leaves])
                flat_args.append(cell)
                for p, g, _, _ in leaves:
                    flat_args.extend((p, g))
            if compiled is None:

                def run(*args: Any) -> Any:
                    pos, groups = 0, []
                    for leaf_specs in meta:
                        cell = args[pos]
                        pos += 1
                        leaves = [
                            (args[pos + 2 * k], args[pos + 2 * k + 1], mg, sz) for k, (mg, sz) in enumerate(leaf_specs)
                        ]
                        pos += 2 * len(leaf_specs)
                        groups.append((leaves, cell))
                    return body(groups, *extra)

                compiled = self._compiled[key] = compile_step(run)
        else:
            params, saved = inputs
            n = len(params)
            flat_args = [*params, *saved]
            if compiled is None:
                compiled = self._compiled[key] = compile_step(lambda *args: body(args[:n], args[n:]))
        if len(self._compiled) > _CACHE:
            self._compiled.popitem(last=False)
        return compiled(*flat_args)

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        if closure is None:
            if not self.state and _called_by_dcp_init_optim_state():
                self.init_state()
                return None
            raise ValueError("SAM.step() requires a closure")
        if any(group.get("train_mode", True) is False for group in self.param_groups):
            raise RuntimeError("optimizer is in eval mode; call train() before step()")
        with pause_observation(), torch.enable_grad():
            closure()
        plans = self._plan()
        params = [param for _, leaves, _ in plans for param, _, _, _ in leaves]
        saved = (
            self._graph(
                "perturb",
                plans,
                _perturb,
                ([(leaves, cell) for _, leaves, cell in plans],),
                [squared for squared, _, _ in plans],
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
                self._graph("restore", plans, _restore, (params, saved))
            self.optimizer.zero_grad(set_to_none=True)
            raise
        if plans:
            self._graph("restore", plans, _restore, (params, saved))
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
    """Live `MutableMapping` view merging each child optimizer's `state` dict without sharing dict
    identity across children, keeping each child's `state_dict()` isolated while PyTorch DCP and
    Lightning observe live `SplitOpt.state`."""

    def __init__(self, optimizers: Sequence[torch.optim.Optimizer]) -> None:
        self._optimizers = optimizers
        self._by_param: dict[int, torch.optim.Optimizer] = {}
        self.refresh()

    def refresh(self) -> None:
        self._by_param = {id(p): opt for opt in self._optimizers for group in opt.param_groups for p in group["params"]}

    def _owner(self, param: Any) -> torch.optim.Optimizer:
        opt = self._by_param.get(id(param))
        if opt is None:
            self.refresh()
            opt = self._by_param.get(id(param))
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
        opt = self._by_param.get(id(key))
        if opt is not None:
            return key in opt.state
        return any(key in o.state for o in self._optimizers)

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
        super().__init__([group for optimizer in self.optimizers for group in optimizer.param_groups], {})
        self.state = _SplitState(self.optimizers)
        self._bind_children()
        self._init_done = True

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        if not getattr(self, "_init_done", False):
            super().add_param_group(param_group)
            return
        spec_d = dict(param_group)
        if "optimizer" not in spec_d:
            raise ValueError(
                "SplitOpt.add_param_group requires an 'optimizer' class in param_group "
                "({'params': ..., 'optimizer': cls, **kwargs})"
            )
        params = list(spec_d.pop("params"))
        if not params:
            return
        existing = {id(p) for g in self.param_groups for p in g["params"]}
        if any(id(p) in existing for p in params):
            raise ValueError("some parameters appear in more than one parameter group")
        self.optimizers.append(spec_d.pop("optimizer")(params, **spec_d))
        self._bind_children()

    def _bind_children(self) -> None:
        """Keep `self.param_groups` aliasing the live child group dicts and refresh the `_SplitState`
        owner map so PyTorch LR schedulers, `torch.load(weights_only=True)`, and DCP work cleanly."""
        self.param_groups[:] = [group for optimizer in self.optimizers for group in optimizer.param_groups]
        if isinstance(self.state, _SplitState):
            self.state.refresh()

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        if closure is None and not self.state and _called_by_dcp_init_optim_state():
            self.init_state()
            return None
        if any(group.get("train_mode", True) is False for group in self.param_groups):
            raise RuntimeError("optimizer is in eval mode; call train() before step()")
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
        merged_state: dict[int, dict[str, Any]] = {}
        merged_groups: list[dict[str, Any]] = []
        next_id = 0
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
            for old_id, entry in sub_sd["state"].items():
                if old_id in id_map:
                    merged_state[id_map[old_id]] = entry
        return {"state": merged_state, "param_groups": merged_groups}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        all_groups = state_dict["param_groups"]
        all_state = state_dict["state"]
        total_expected = sum(len(o.param_groups) for o in self.optimizers)
        if len(all_groups) != total_expected:
            raise ValueError(f"loaded state dict has {len(all_groups)} param groups, expected {total_expected}")
        cursor = 0
        for optimizer in self.optimizers:
            n_groups = len(optimizer.param_groups)
            slice_groups = all_groups[cursor : cursor + n_groups]
            cursor += n_groups
            id_map: dict[Any, int] = {}
            sub_groups: list[dict[str, Any]] = []
            for group in slice_groups:
                remapped = []
                for pid in group["params"]:
                    if pid not in id_map:
                        id_map[pid] = len(id_map)
                    remapped.append(id_map[pid])
                sub_groups.append({**group, "params": remapped})
            sub_state = {id_map[pid]: all_state[pid] for pid in id_map if pid in all_state}
            optimizer.load_state_dict({"state": sub_state, "param_groups": sub_groups})
        self._bind_children()

    def init_state(self) -> None:
        for optimizer in self.optimizers:
            if hasattr(optimizer, "init_state"):
                optimizer.init_state()
            elif not optimizer.state:
                saved_grads = []
                saved_lrs = []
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
    """Removable handle returned by `step_in_backward(optimizer)` that updates each compatible
    elementwise parameter as soon as its gradient finishes accumulating in backward and frees
    `param.grad` immediately."""

    def __init__(self, optimizer: Optimizer) -> None:
        if not isinstance(optimizer, Optimizer):
            raise ValueError(f"step_in_backward requires a HeavyBall Optimizer, got {type(optimizer).__name__}")
        if type(optimizer).clock is not Optimizer.clock or type(optimizer).advance is not Optimizer.advance:
            raise ValueError(
                f"step_in_backward does not support group-clock/modal optimizer {type(optimizer).__name__}"
            )
        self.optimizer = optimizer
        # Backward hooks step parameters individually, so discard any cached shared-clock or fast-step plan.
        optimizer._synced_groups.clear()
        optimizer._clear_fast_grads()
        self._compiled: OrderedDict[Any, Callable[..., Any]] = OrderedDict()
        self._salts: dict[int, Tensor] = {}
        self._step_counted = False
        self.handles: list[Any] = []
        for g_idx, group in enumerate(optimizer.param_groups):
            if resolve_stat_key(group.get("gradient")) is not None:
                raise ValueError("step_in_backward does not support custom backward-stat gradients")
            if optimizer._group_needs_refresh(group):
                raise ValueError(
                    f"step_in_backward does not support step-dependent group schedules on {type(optimizer).__name__}"
                )
            for p_pos, param in enumerate(group["params"]):
                _check_not_fsdp1(param)
                name = optimizer.route(param, group)
                chain = optimizer.chains[name]
                if _whole_split(chain) > 0:
                    raise ValueError(
                        f"step_in_backward does not support whole-leaf matrix transform chain {name!r} "
                        f"on {type(optimizer).__name__}"
                    )
                if any(fn.seeds for fn in chain) or optimizer._chain_reads(chain, group):
                    raise ValueError(
                        f"step_in_backward does not support seeding or backward-stat reads on {type(optimizer).__name__}"
                    )
                salt_val = g_idx * 1_000_003 + p_pos + 1
                self.handles.append(param.register_post_accumulate_grad_hook(self._hook(g_idx, group, salt_val)))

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
        box_spec: tuple[tuple[int, ...], tuple[tuple[int, int], ...], int] | None,
    ) -> Callable[..., Any]:
        compiled = self._compiled.get(key)
        if compiled is not None:
            self._compiled.move_to_end(key)
            return compiled

        def run(*args: Any) -> None:
            pos = 0
            cells: dict[str, Any] = {}
            for name in cell_names:
                cells[name] = args[pos]
                pos += 1
            if has_param_ecc:
                param_t: Tensor | Stored = Stored(args[pos], args[pos + 1])
                pos += 2
            else:
                param_t = args[pos]
                pos += 1
            grad_t, step_t, salt_t = args[pos], args[pos + 1], args[pos + 2]
            pos += 3
            leaf_states: list[dict[str, Any]] = []
            for t_layout in state_layout:
                st: dict[str, Any] = {}
                for k, is_stored in t_layout:
                    if is_stored:
                        st[k] = Stored(args[pos], args[pos + 1])
                        pos += 2
                    else:
                        st[k] = args[pos]
                        pos += 1
                leaf_states.append(st)
            step_t.add_(1)
            leaf = Leaf(
                param_t, grad_t, step_t, step_t, mesh_groups, size, offset, False, _EMPTY_STATS, dim0_group, shape
            )
            with _rounding_scope(step_t, offset, size, salt_t, box_spec):
                run_chain(chain, promote(grad_t), leaf, leaf_states, cells, commit=True)

        compiled = self._compiled[key] = compile_step(run, combo=False)
        if len(self._compiled) > 64:
            self._compiled.popitem(last=False)
        return compiled

    def _reset_step_count(self) -> None:
        self._step_counted = False

    def _hook(self, g_idx: int, group: dict[str, Any], salt_val: int) -> Callable[[Tensor], None]:
        opt = self.optimizer

        @torch.no_grad()
        def hook(param: Tensor) -> None:
            if not self.handles or param.grad is None:
                return
            grad = param.grad
            if grad.shape != param.shape or grad.device != param.device:
                raise ValueError("gradient shape and device must match the parameter")
            if isinstance(param, DTensor) and (not isinstance(grad, DTensor) or grad.placements != param.placements):
                raise ValueError("gradient placements must match the parameter")
            name = opt.route(param, group)
            chain = opt.chains[name]
            mw = _normalize_master_weights(group.get("master_weights", False))
            group["master_weights"] = mw
            if mw is not None and param.dtype is torch.float16:
                raise ValueError(f"master_weights={mw!r} is only supported for bfloat16 parameters (got torch.float16)")
            if not opt.state[param]:
                opt.state[param].update(
                    opt._init(param, group, chain, param, grad, True, local_grad=grad, salt=salt_val)
                )
            st_p = opt.state[param]
            if (
                mw is not None
                and param.dtype is torch.bfloat16
                and ("param.ecc" not in st_p or st_p["param.ecc"].dtype is not MASTER_WEIGHTS[mw])
            ):
                st_p["param.ecc"] = _zeros_ecc(param, MASTER_WEIGHTS[mw])
            has_ecc = mw is not None and "param.ecc" in st_p
            values = opt.hyper(group, wide(param.dtype))
            consts = opt.constants(group)
            cell_map = {**opt._cells_for(g_idx, group, param.device, values), **consts}
            cell_names = tuple(cell_map)
            mesh_groups, dim0_group, offset, box_spec = opt._shard_info(param)
            salt_t = self._salts.get(salt_val)
            if salt_t is None or salt_t.device != param.device:
                salt_t = self._salts[salt_val] = torch.tensor(salt_val, dtype=torch.int64, device=param.device)
            lp, lg = local(param), local(grad)
            args: list[Any] = list(cell_map.values())
            args.append(lp)
            if has_ecc:
                args.append(local(st_p["param.ecc"]))
            args.extend((lg, st_p["step"], salt_t))
            state_layout: list[tuple[tuple[str, bool], ...]] = []
            for key_map in chain_storage_keys(chain, group, param):
                t_layout: list[tuple[str, bool]] = []
                for logical_key, storage_key in key_map:
                    if storage_key not in st_p:
                        continue
                    ecc_key = storage_key + ".ecc"
                    if ecc_key in st_p:
                        t_layout.append((logical_key, True))
                        args.append(local(st_p[storage_key]))
                        args.append(local(st_p[ecc_key]))
                    else:
                        t_layout.append((logical_key, False))
                        args.append(local(st_p[storage_key]))
                state_layout.append(tuple(t_layout))
            sl_t = tuple(state_layout)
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
            )
            fn = self._compile_leaf(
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
            )
            fn(*args)
            param.grad = None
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
        self._step_counted = False

    def __enter__(self) -> "BackwardStepHandle":
        return self

    def __exit__(self, *args: Any) -> None:
        self.remove()


def step_in_backward(optimizer: Optimizer) -> BackwardStepHandle:
    """Attach compiled post-accumulate-grad hooks to an elementwise `Optimizer` so each parameter
    updates and frees its gradient immediately during backward. Do not combine with gradient
    accumulation, `SAM`, backward-stat observers, `Modal` optimizers, or whole-leaf matrix optimizers."""
    return BackwardStepHandle(optimizer)
