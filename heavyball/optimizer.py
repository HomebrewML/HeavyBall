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
import weakref
from collections import OrderedDict, namedtuple
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import torch
from torch import Tensor
from torch.distributed._functional_collectives import all_reduce
from torch.distributed.tensor import DTensor, Shard

from .sharding import AllGatherExchange, Exchange, ShardExchange, layout, rank, world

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
# State storage by name: the parameter's own wide dtype, or bf16, or bf16 with eight more bits of each
# fp32 word kept in an int8 beside it (three bytes a value, fifteen fraction bits).
STORAGE = {"float32": None, "bfloat16": torch.bfloat16, "bfloat16+8": torch.bfloat16}
CORRECTION = {"bfloat16+8": torch.int8}
_CACHE = 16
_EXCHANGE_CACHE = 64
_EXCHANGE_SEQ = itertools.count(1)
_EMPTY_STATS: Mapping[Any, Tensor] = MappingProxyType({})
_PARAM_STATS: dict[int, tuple[weakref.ref[Tensor], set[str]]] = {}
_OBSERVE_PAUSED: ContextVar[bool] = ContextVar("_OBSERVE_PAUSED", default=False)

AnyExchange = Exchange | ShardExchange | AllGatherExchange


@dataclass(frozen=True, slots=True)
class StatKey:
    """Typed key identifying an auxiliary tensor attached to parameters."""

    name: str
    sharded: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or not self.name.isidentifier():
            raise ValueError(f"invalid StatKey name={self.name!r}")


def resolve_stat_key(spec: Any) -> StatKey | None:
    """Normalize None, a StatKey, or an object carrying `.key: StatKey` into a StatKey."""
    if spec is None:
        return None
    if isinstance(spec, StatKey):
        return spec
    key = getattr(spec, "key", None)
    if isinstance(key, StatKey):
        return key
    raise ValueError(f"expected None, StatKey, or StatProducer with .key, got {spec!r}")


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


def _format_bytes(nbytes: int) -> str:
    value = float(nbytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{int(value)} B" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{nbytes} B"


@dataclass(frozen=True, slots=True)
class ExecutionSummary:
    """Zero-allocation execution and persistent-state summary produced on `meta` tensors."""

    routes: dict[int, str]
    owners: dict[int, int]
    owner_loads: tuple[int, ...]
    persistent_state_bytes: int
    per_param_state_bytes: tuple[int, ...]
    estimated_workspace_bytes: int
    required_stats: tuple[StatKey, ...]
    whole_leaf_count: int
    elementwise_leaf_count: int
    compile_mode: str

    def __str__(self) -> str:
        lines = [
            f"ExecutionSummary (compile_mode={self.compile_mode})",
            f"  leaves: {len(self.per_param_state_bytes)} total "
            f"({self.whole_leaf_count} whole-matrix, {self.elementwise_leaf_count} elementwise)",
            f"  persistent_state: {_format_bytes(self.persistent_state_bytes)}",
            f"  estimated_workspace: {_format_bytes(self.estimated_workspace_bytes)}",
        ]
        if len(self.owner_loads) > 1 or any(self.owner_loads):
            total_load = sum(self.owner_loads)
            if total_load > 0 and len(self.owner_loads) > 1:
                avg = total_load / len(self.owner_loads)
                imbalance = max(self.owner_loads) / avg
                lines.append(f"  owner_loads: {list(self.owner_loads)} (max/mean={imbalance:.2f}x)")
            else:
                lines.append(f"  owner_loads: {list(self.owner_loads)}")
        if self.required_stats:
            lines.append(f"  required_stats: {', '.join(sk.name for sk in self.required_stats)}")
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class _LeafMeta:
    same_clock: bool
    stat_keys: tuple[StatKey, ...]
    mesh_group: str | None
    size: int
    offset: int


@dataclass(frozen=True, slots=True)
class _GroupPlan:
    chains: tuple[tuple[Callable, ...], ...]
    shapes: tuple[tuple[int, ...], ...]
    whole: tuple[int, ...]
    skip: frozenset[int]
    exchange: AnyExchange | None
    reads: tuple[int, ...]
    parameters: AnyExchange | None
    stat_exchanges: tuple[tuple[StatKey, tuple[int, ...], AnyExchange, tuple[torch.dtype, ...]], ...]
    grad_dtypes: tuple[torch.dtype, ...]
    param_dtypes: tuple[torch.dtype, ...]
    update_dtypes: tuple[torch.dtype, ...]
    cell_names: tuple[str, ...]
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


Leaf = namedtuple("Leaf", "param grad step clock group size offset batched stats", defaults=(False, _EMPTY_STATS))
# A state tensor of corrected storage: its bf16 value and the bits it keeps below.
Stored = namedtuple("Stored", "value correction")


class _BatchEntry:
    """Mutable wrapper around a stacked batch buffer so `store` marks only written keys dirty."""

    __slots__ = ("buf", "dirty")

    def __init__(self, buf: Tensor | Stored) -> None:
        self.buf = buf
        self.dirty = False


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
    if not combo:
        return torch.compile(fn, mode=MODE, fullgraph=True, dynamic=False, isolate_recompiles=True)
    options = {**MODE_OPTIONS, **COMBO}
    return torch.compile(fn, fullgraph=True, dynamic=False, options=options, isolate_recompiles=True)


def wide(dtype: torch.dtype) -> torch.dtype:
    return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype


def promote(x: Tensor | Stored | _BatchEntry) -> Tensor:
    """`x` in its compute dtype: a new fp32 tensor for a narrow one, `x` itself otherwise, and a state of
    corrected storage from its bf16 value and the eight bits it keeps below. A transform reads what it
    needs from the promoted state before `store` writes that state."""
    if isinstance(x, _BatchEntry):
        x = x.buf
    if isinstance(x, Stored):
        # Reconstruct arithmetically; Inductor matmul templates misclassify int32->fp32 bitcast views as int32.
        word = x.value.view(torch.int16).to(torch.int32)
        exp = (word >> 7) & 0xFF
        corr = (x.correction.to(torch.int32) & 0xFF).to(torch.float32) * torch.exp2(
            exp.clamp_min(1).to(torch.float32) - 142.0
        )
        corr = torch.where(word < 0, -corr, corr)
        return x.value.to(torch.float32) + torch.where(exp == 255, 0.0, corr)
    return x.to(torch.float32) if x.dtype in (torch.float16, torch.bfloat16) else x


def host(value: Tensor | float | int) -> float:
    return float(value.item()) if isinstance(value, Tensor) else float(value)


def local(tensor: Tensor) -> Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def rows(tensor: Tensor) -> Tensor:
    """The local shard as rows, well defined for empty shards and 0-D scalars."""
    if tensor.ndim == 0:
        return tensor.reshape(1, 1)
    return tensor.reshape(tensor.shape[0], math.prod(tensor.shape[1:]))


def arguments(scope: Mapping[str, Any], *consumed: str) -> dict[str, Any]:
    """A constructor's named arguments as its group defaults: `locals()` at its first line, without
    `self`, `params`, `options` and the names the constructor itself consumes."""
    return {name: value for name, value in scope.items() if name not in ("self", "params", "options", *consumed)}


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


def stochastic_round(x: Tensor) -> Tensor:
    """Round fp32 to bf16 with a uniform dither on the dropped bits, never overflowing finite values to inf."""
    bits = x.to(torch.float32).view(torch.int32)
    rounded = (bits + torch.randint_like(bits, 0, 1 << 16)) & -65536
    rounded = torch.where((rounded & 0x7F800000) == 0x7F800000, bits & -65536, rounded)
    return rounded.view(torch.float32).to(torch.bfloat16)


def _pack_bf16_ecc(value: Tensor) -> tuple[Tensor, Tensor]:
    """Stochastically round fp32 to bf16 plus 8-bit int8 correction without overflowing finite values to inf."""
    bits = value.to(torch.float32).view(torch.int32)
    rounded = (bits + torch.randint_like(bits, 0, 256)) & -256
    rounded = torch.where((rounded & 0x7F800000) == 0x7F800000, bits & -256, rounded)
    return (rounded >> 16).to(torch.int16).view(torch.bfloat16), ((rounded >> 8) & 0xFF).to(torch.int8)


def store(target: Tensor | Stored | _BatchEntry, value: Tensor) -> None:
    """Write `value` into `target`; bf16 targets take stochastic rounding.
    A state of corrected storage keeps the top 24 bits of the fp32 word, the low eight rounded
    stochastically and never on to infinity."""
    if isinstance(target, _BatchEntry):
        target.dirty = True
        target = target.buf
    if isinstance(target, Stored):
        if target.value.is_meta:
            return
        vals, corrs = _pack_bf16_ecc(value)
        target.value.copy_(vals)
        target.correction.copy_(corrs)
        return
    if target.is_meta:
        return
    if target.dtype is torch.bfloat16 and value.dtype is not torch.bfloat16:
        value = stochastic_round(value)
    target.copy_(value)


def _copy_batch_back(targets: Sequence[Tensor | Stored], buf: Tensor | Stored) -> None:
    """Copy a stacked storage buffer back into each leaf's target without double rounding."""
    if isinstance(buf, Stored):
        for k, target in enumerate(targets):
            target.value.copy_(buf.value[k])
            target.correction.copy_(buf.correction[k])
    else:
        for k, target in enumerate(targets):
            target.copy_(buf[k])


def leaf_sum(x: Tensor, leaf: Leaf) -> Tensor:
    """Sum over the whole leaf (per batch item when `leaf.batched`), across shard holders."""
    if leaf.batched:
        dims = tuple(range(1, x.ndim))
        total = x.sum(dims, keepdim=True) if dims else x
        return all_reduce(total, "sum", leaf.group) if leaf.group else total
    total = x.sum()
    return all_reduce(total.view(1), "sum", leaf.group)[0] if leaf.group else total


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
        return all_reduce(top, "max", leaf.group) if leaf.group else top
    top = x.amax() if x.numel() else x.new_full((), -math.inf)
    return all_reduce(top.view(1), "max", leaf.group)[0] if leaf.group else top


def leaf_norm(x: Tensor, leaf: Leaf) -> Tensor:
    """Max-scaled L2 norm over the whole leaf: avoids overflow and underflow for extreme finite scales."""
    s = leaf_max(x.abs(), leaf).clamp_min(0.0)
    return s * leaf_sum((x / safe_scale(s)).square(), leaf).sqrt()


def leaf_sum_dim0(x: Tensor, leaf: Leaf) -> Tensor:
    """Sum along leaf dim 0 over the whole leaf, across the ranks holding its shards."""
    dim = 1 if leaf.batched else 0
    total = x.sum(dim, keepdim=True)
    return all_reduce(total, "sum", leaf.group) if leaf.group else total


def leaf_max_dim0(x: Tensor, leaf: Leaf) -> Tensor:
    """Maximum along leaf dim 0 over the whole leaf, across shard holders (safe for empty shards)."""
    dim = 1 if leaf.batched else 0
    if x.shape[dim]:
        top = x.amax(dim, keepdim=True)
    elif leaf.batched:
        top = x.new_full((x.shape[0], 1, *x.shape[2:]), -math.inf)
    else:
        top = x.new_full((1, x.shape[1]), -math.inf)
    return all_reduce(top, "max", leaf.group) if leaf.group else top


def leaf_col_norm(x: Tensor, leaf: Leaf) -> Tensor:
    """Max-scaled column L2 norm along leaf dim 0 over the whole leaf."""
    s = leaf_max_dim0(x.abs(), leaf).clamp_min(0.0)
    return s * leaf_sum_dim0((x / safe_scale(s)).square(), leaf).sqrt()


def hash_normal(like: Tensor, counter: Tensor, offset: int = 0, size: int | None = None) -> Tensor:
    """Standard normal noise from a counter-based hash of the element index and `counter` (splitmix64
    then Box-Muller): identical in eager and compiled runs and on every rank, so a preconditioner's
    probe vector is reproducible and an oracle can replay it. Supports batched `counter` of shape `(B,)`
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

    def mix(x: Tensor) -> Tensor:
        x = x * -7046029254386353131 + 0x9E3779B97F4A7C15
        x = (x ^ (x >> 30)) * -4658895280553007687
        x = (x ^ (x >> 27)) * -7723592293110705685
        return x ^ (x >> 31)

    def uniform(x: Tensor) -> Tensor:
        return ((x >> 11) & ((1 << 53) - 1)).to(torch.float64) / float(1 << 53) + 2.0**-54

    u1, u2 = uniform(mix(index)), uniform(mix(index + 0x632BE59BD9B4E019))
    return ((-2 * u1.log()).sqrt() * (2 * math.pi * u2).cos()).view(like.shape).to(like.dtype)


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


def chain_storage_keys(
    chain: Sequence[Callable[..., Any]], group: Mapping[str, Any], param: Tensor | None = None
) -> tuple[tuple[tuple[str, str], ...], ...]:
    """Map each transform's logical state keys to unique `state[param]` storage keys.
    Keys used once keep their bare name; keys reused across transforms are scoped as `<idx>.<key>`."""
    per_fn = [keys_of(fn, group, param) for fn in chain]
    counts: dict[str, int] = {}
    for ks in per_fn:
        for k in ks:
            if k == "step":
                raise ValueError("transform state key 'step' is reserved")
            counts[k] = counts.get(k, 0) + 1
    return tuple(tuple((k, k if counts[k] == 1 else f"{t_idx}.{k}") for k in ks) for t_idx, ks in enumerate(per_fn))


def transform(
    *keys: str | Callable[..., tuple[str, ...]],
    hyper: Callable[[Mapping[str, Any]], dict[str, float]] | None = None,
    constants: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
    init: Callable[[Tensor, Tensor, Mapping[str, Any], torch.dtype], dict[str, Tensor | None]] | None = None,
    wide: tuple[str, ...] | Callable[..., tuple[str, ...]] = (),
    transport: Mapping[str, str] | Callable[[Mapping[str, Any]], Mapping[str, str]] | None = None,
    workspace: Callable[[tuple[int, ...], Mapping[str, Tensor], Mapping[str, Any]], int] | None = None,
    cost: Callable[[Tensor, Mapping[str, Any]], int] | None = None,
    whole: bool = False,
    applies: bool = False,
    seeds: bool = False,
    parameter: bool = False,
    batchable: bool = True,
    step_dependent: bool | Callable[[Mapping[str, Any]], bool] = False,
    reads: tuple[StatKey, ...] | Callable[[Mapping[str, Any]], tuple[StatKey, ...]] = (),
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Declare a composable chain element.

    `keys` names its logical state (a tuple, `fn(group)`, or `fn(group, param)`); `hyper(group)` its
    validated fp64 cell values; `constants(group)` Python compile-time branch flags; `init` state
    creation; `wide` keys that must stay in wide compute dtype; `transport` maps state keys to frame
    transport rules (e.g. `"linear"` or `"rms"`); `workspace` and `cost` estimate memory/compute for
    `summary()` and owner load balancing; `whole` requests the full leaf on its owner; `applies`
    writes `leaf.param` itself; `seeds` consumes the first observation without writing `leaf.param`;
    `parameter` gathers `leaf.param` for whole transforms; `batchable` allows same-shape stacking;
    `step_dependent` re-evaluates `hyper(group)` after `group["step"]` increments; `reads` declares
    consumed `StatKey`s (static tuple or `fn(group)`)."""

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
        fn.workspace = workspace
        fn.cost = cost
        fn.whole = whole
        fn.applies = applies
        fn.seeds = seeds
        fn.parameter = parameter
        fn.batchable = batchable
        fn.step_dependent = step_dependent
        fn.reads = reads if callable(reads) else tuple(reads)
        return fn

    return wrap


def apply(leaf: Leaf, update: Tensor, cells: Mapping[str, Any]) -> None:
    """p = p * (1 - lr * wd) - lr * u."""
    p = promote(leaf.param)
    store(leaf.param, p * decay_scale(cells, p.dtype) - scalar(cells, "lr", p.dtype) * update.to(p.dtype))


def chain_update(
    chain: Sequence[Callable[..., Any]],
    leaf: Leaf,
    states: Sequence[dict[str, Any]],
    cells: Mapping[str, Any],
) -> Tensor | None:
    update = promote(leaf.grad)
    for fn, state in zip(chain, states):
        update = fn(update, leaf, state, cells)
    return update


def chain_step(
    chain: Sequence[Callable[..., Any]],
    leaf: Leaf,
    states: Sequence[dict[str, Any]],
    cells: Mapping[str, Any],
) -> None:
    update = chain_update(chain, leaf, states, cells)
    if not chain[-1].applies:
        apply(leaf, update, cells)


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
    `StatProducer`), `storage_dtype` (`"float32"`, `"bfloat16"`, or `"bfloat16+8"`), and
    `cross_layer_sharding` (`True`/`"world"`, `"shard"`, or `False`)."""

    chains: dict[str, tuple[Callable[..., Any], ...]] = {}
    options: tuple[str, ...] = ("gradient", "storage_dtype")

    def __init__(
        self,
        params: Any,
        defaults: dict[str, Any] | None = None,
        *,
        chains: Mapping[str, Sequence[Callable[..., Any]]] | Sequence[Callable[..., Any]] | None = None,
        route: Callable[[Tensor, Mapping[str, Any]], str] | None = None,
        gradient: StatKey | Any = None,
        storage_dtype: str = "float32",
        cross_layer_sharding: bool | Literal["world", "shard"] = True,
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
        merged["gradient"] = resolve_stat_key(gradient)
        merged["storage_dtype"] = storage_dtype
        for name, chain in self.chains.items():
            if not chain:
                raise ValueError(f"chain {name!r} is empty")
            chain_storage_keys(chain, merged)
        self.hyper(merged)
        self._validate_group_stats(merged)
        self._owners: dict[int, int] = {}
        self._loads: list[int] = [0] * world()
        self._cells: dict[int, dict[str, list[Any]]] = {}
        self._compiled: OrderedDict[Any, Callable[..., Any]] = OrderedDict()
        self._exchanges: OrderedDict[tuple[Any, ...], tuple[int, AnyExchange]] = OrderedDict()
        self._shard_meta: dict[int, tuple[str | None, int]] = {}
        self._last_step: _FastCache | None = None
        super().__init__(params, merged)
        for group in self.param_groups:
            group["gradient"] = resolve_stat_key(group.get("gradient"))
            self.hyper(group)
            self._validate_group_stats(group)
        # Re-balance all initial whole leaves jointly across all initial groups (super().__init__ ran add_param_group per group).
        self._owners.clear()
        self._loads = [0] * world()
        initial_whole = [
            (p, group, self.chains[self.route(p, group)])
            for group in self.param_groups
            for p in group["params"]
            if any(fn.whole for fn in self.chains[self.route(p, group)])
        ]
        self._assign_whole_list(initial_whole)

    def _chain_reads(self, chain: Sequence[Callable[..., Any]], group: Mapping[str, Any] | None = None) -> set[StatKey]:
        return {key for fn in chain for key in reads_of(fn, group)}

    def _validate_group_stats(self, group: Mapping[str, Any]) -> None:
        resolve_stat_key(group.get("gradient"))
        all_reads = {key for chain in self.chains.values() for key in self._chain_reads(chain, group)}
        for stat in group.get("stats", ()):
            if not isinstance(stat, StatKey) or stat not in all_reads:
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
        if len(self._loads) != w:
            self._loads = [0] * w
        costs = [self._leaf_cost(p, g, ch) for p, g, ch in pending]
        for i in sorted(range(len(costs)), key=lambda i: (-costs[i], i)):
            p = pending[i][0]
            if self._sharding_mode == "shard":
                lay = layout(p)
                candidates = lay.group_members(local_rank)
            else:
                candidates = range(w)
            owner = min(candidates, key=lambda r: (self._loads[r], r))
            self._owners[id(p)] = owner
            self._loads[owner] += costs[i]

    def _clear_fast_grads(self) -> None:
        self._last_step = None

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        merged = {**self.defaults, **{key: value for key, value in param_group.items() if key != "params"}}
        merged["gradient"] = resolve_stat_key(merged.get("gradient"))
        self.hyper(merged)
        self._validate_group_stats(merged)
        super().add_param_group(param_group)
        added = self.param_groups[-1]
        added["gradient"] = merged["gradient"]
        whole_entries = [
            (p, added, self.chains[self.route(p, added)])
            for p in added["params"]
            if any(fn.whole for fn in self.chains[self.route(p, added)])
        ]
        self._assign_whole_list(whole_entries)
        self._clear_fast_grads()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        for group in state_dict["param_groups"]:
            merged = {**self.defaults, **{key: value for key, value in group.items() if key != "params"}}
            merged["gradient"] = resolve_stat_key(merged.get("gradient"))
            self.hyper(merged)
            self._validate_group_stats(merged)
        super().load_state_dict(state_dict)
        # torch narrows floating state to the parameter dtype while loading; heavyball state keeps its own.
        params = {}
        for saved, group in zip(state_dict["param_groups"], self.param_groups):
            group["gradient"] = resolve_stat_key(group.get("gradient"))
            params.update(zip(saved["params"], group["params"]))
        for index, saved in state_dict["state"].items():
            for key, value in saved.items():
                if isinstance(value, Tensor):
                    self.state[params[index]][key] = value.to(device=params[index].device)
        self._cells.clear()
        self._shard_meta.clear()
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

    def _exchange_entry(self, group: Mapping[str, Any], matrix: Sequence[Tensor]) -> tuple[int, AnyExchange]:
        key = (self._sharding_mode, *(id(p) for p in matrix))
        entry = self._exchanges.get(key)
        if entry is not None:
            self._exchanges.move_to_end(key)
            return entry
        self._assign_whole_list([(p, group, self.chains[self.route(p, group)]) for p in matrix])
        layouts = [layout(p) for p in matrix]
        flat = [
            type(l)(l.shape[:1] + (math.prod(l.shape[1:]),), l.ranges, l.holders, l.coords, l.index, l.shard_group)
            for l in layouts
        ]
        if self._sharding_mode == "world":
            exchange: AnyExchange = Exchange(flat, [self._owners[id(p)] for p in matrix])
        elif self._sharding_mode == "shard":
            exchange = ShardExchange(flat, [self._owners[id(p)] for p in matrix])
        else:
            exchange = AllGatherExchange(flat)
        entry = (next(_EXCHANGE_SEQ), exchange)
        self._exchanges[key] = entry
        if len(self._exchanges) > _EXCHANGE_CACHE:
            self._exchanges.popitem(last=False)
        return entry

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
    ) -> dict[str, Tensor]:
        state: dict[str, Tensor] = {"step": torch.zeros((), dtype=torch.int64, device=param.device)}
        if not owned:
            return state
        storage = group.get("storage_dtype", "float32")
        wide_dtype = wide(param.dtype)
        narrow_dtype, correction = STORAGE[storage], CORRECTION.get(storage)
        key_maps = chain_storage_keys(chain, group, full_param)
        for fn, key_map in zip(chain, key_maps):
            made = fn.init(full_param, full_grad, group, wide_dtype) if fn.init else {}
            wide_keys = wide_of(fn, group, full_param)
            for logical_key, storage_key in key_map:
                raw = made[logical_key] if logical_key in made else torch.zeros_like(full_param, dtype=wide_dtype)
                if raw is None:
                    continue
                if (
                    narrow_dtype is not None
                    and raw.ndim > 0
                    and logical_key not in wide_keys
                    and raw.is_floating_point()
                ):
                    value = torch.zeros_like(raw, dtype=narrow_dtype)
                    if correction is not None:
                        ecc = torch.zeros_like(value, dtype=correction)
                        if raw.numel() and not raw.is_meta:
                            store(Stored(local(value), local(ecc)), local(raw))
                        state[storage_key] = value
                        state[storage_key + ".ecc"] = ecc
                    else:
                        if raw.numel() and not raw.is_meta:
                            store(local(value), local(raw))
                        state[storage_key] = value
                else:
                    state[storage_key] = raw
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
                for lm in gp.leaf_meta:
                    param, grad, step = flat_args[pos], flat_args[pos + 1], flat_args[pos + 2]
                    pos += 3
                    if lm.same_clock:
                        clock = step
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
                    leaves.append(Leaf(param, grad, step, clock, lm.mesh_group, lm.size, lm.offset, False, extra_stats))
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

                whole_leaves = list(leaves)
                if gp.reads and gp.parameters is not None:
                    for i, full in zip(
                        gp.reads, gp.parameters.gather([rows(leaves[i].param) for i in gp.reads], gp.param_dtypes)
                    ):
                        if full is not None:
                            whole_leaves[i] = whole_leaves[i]._replace(param=full.view(gp.shapes[i]))
                for sk, readers, stat_ex, stat_dtypes in gp.stat_exchanges:
                    for i, full in zip(
                        readers, stat_ex.gather([rows(leaves[i].stats[sk]) for i in readers], stat_dtypes)
                    ):
                        if full is not None:
                            updated = dict(whole_leaves[i].stats)
                            updated[sk] = full.view(gp.shapes[i])
                            whole_leaves[i] = whole_leaves[i]._replace(stats=updated)
                whole_set = set(gp.whole)
                for i in range(len(gp.chains)):
                    if i not in whole_set:
                        leaves[i].step.add_(1)
                        if i not in gp.skip:
                            chain_step(gp.chains[i], leaves[i], states[i], cells)
                if not gp.whole or gp.exchange is None:
                    continue
                for i in gp.whole:
                    leaves[i].step.add_(1)
                flats = [rows(leaves[i].grad) for i in gp.whole]
                gathered = gp.exchange.gather(flats, gp.grad_dtypes)
                updates: list[Tensor | None] = [None] * len(gp.whole)
                for pos_idx, i in enumerate(gp.whole):
                    full = gathered[pos_idx]
                    if full is not None and i in gp.skip:
                        updates[pos_idx] = torch.zeros(full.shape, dtype=gp.update_dtypes[pos_idx], device=full.device)
                for bucket in gp.buckets:
                    if len(bucket) == 1:
                        pos_idx = bucket[0]
                        i = gp.whole[pos_idx]
                        full = gathered[pos_idx]
                        leaf = whole_leaves[i]._replace(grad=full.view(gp.shapes[i]))
                        update = chain_update(gp.chains[i], leaf, states[i], cells)
                        updates[pos_idx] = (leaf.param if update is None else update).reshape(full.shape)
                        continue
                    idxs = [gp.whole[p_idx] for p_idx in bucket]
                    i0 = idxs[0]
                    shape = gp.shapes[i0]
                    chain = gp.chains[i0]
                    full_grad = torch.stack([gathered[p_idx].view(shape) for p_idx in bucket])
                    full_param = (
                        torch.stack([whole_leaves[i].param for i in idxs])
                        if any(fn.parameter for fn in chain)
                        else whole_leaves[i0].param
                    )
                    batched_stats: Mapping[StatKey, Tensor] = (
                        {sk: torch.stack([whole_leaves[i].stats[sk] for i in idxs]) for sk in whole_leaves[i0].stats}
                        if whole_leaves[i0].stats
                        else _EMPTY_STATS
                    )
                    batched_leaf = Leaf(
                        full_param,
                        full_grad,
                        torch.stack([whole_leaves[i].step for i in idxs]),
                        torch.stack([whole_leaves[i].clock for i in idxs]),
                        None,
                        whole_leaves[i0].size,
                        0,
                        True,
                        batched_stats,
                    )
                    batched_states = []
                    entries = []
                    for t_idx in range(len(chain)):
                        b_st = {}
                        for k in states[i0][t_idx]:
                            orig = [states[i][t_idx][k] for i in idxs]
                            if isinstance(orig[0], Stored):
                                buf: Tensor | Stored = Stored(
                                    torch.stack([o.value for o in orig]),
                                    torch.stack([o.correction for o in orig]),
                                )
                            else:
                                buf = torch.stack(orig)
                            entry = _BatchEntry(buf)
                            b_st[k] = entry
                            entries.append((orig, entry))
                        batched_states.append(b_st)
                    update = chain_update(chain, batched_leaf, batched_states, cells)
                    for orig, entry in entries:
                        if entry.dirty:
                            _copy_batch_back(orig, entry.buf)
                    out_batch = batched_leaf.param if update is None else update
                    for k, p_idx in enumerate(bucket):
                        updates[p_idx] = out_batch[k].reshape(gathered[p_idx].shape)
                for i, shard in zip(gp.whole, gp.exchange.scatter(updates, flats, gp.update_dtypes)):
                    if i not in gp.skip:
                        if gp.chains[i][-1].applies:
                            store(leaves[i].param, shard.view_as(leaves[i].param))
                        else:
                            apply(leaves[i], shard.view_as(leaves[i].param), cells)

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
            grad = param.grad
            if grad.shape != param.shape or grad.device != param.device:
                raise ValueError("gradient shape and device must match the parameter")
            if isinstance(param, DTensor) and (not isinstance(grad, DTensor) or grad.placements != param.placements):
                raise ValueError("gradient placements must match the parameter")
            if grad_key is not None:
                alt = getattr(param, grad_key.name, None)
                if alt is None:
                    raise ValueError(
                        f"parameter of shape {tuple(param.shape)} is missing required gradient stat {grad_key.name!r}"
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
                    raise ValueError(f"parameter of shape {tuple(param.shape)} is missing required stat {sk.name!r}")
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
    ) -> list[int]:
        """Initialize state for uninitialized leaves: whole leaves from gathered parameter and gradient
        on their owner, elementwise leaves from their local shard. `grads=None` uses zero gradients
        without compiling or modifying parameters (for `init_state`)."""
        fresh = [i for i in range(len(params)) if not self.state[params[i]]]
        if not fresh:
            return fresh
        fresh_whole = [i for i in fresh if i in whole]
        if fresh_whole:
            sub = self._exchange(group, [params[i] for i in fresh_whole])
            param_flats = [rows(local(params[i])) for i in fresh_whole]
            if grads is None:
                grad_flats = [torch.zeros_like(f) for f in param_flats]
                grad_dtypes = [params[i].dtype for i in fresh_whole]
            else:
                grad_flats = [rows(grads[i]) for i in fresh_whole]
                grad_dtypes = [g.dtype for g in grad_flats]
            param_dtypes = [params[i].dtype for i in fresh_whole]
            fulls = sub.gather(param_flats, param_dtypes)
            full_grads = sub.gather(grad_flats, grad_dtypes)
            for i, full_param, full_grad in zip(fresh_whole, fulls, full_grads):
                shape, owned = tuple(params[i].shape), full_param is not None
                full_param, full_grad = (full_param.view(shape), full_grad.view(shape)) if owned else (None, None)
                self.state[params[i]].update(self._init(params[i], group, chains[i], full_param, full_grad, owned))
        grad_key = resolve_stat_key(group.get("gradient"))
        for i in fresh:
            if i not in whole:
                source = (
                    torch.zeros_like(params[i])
                    if grads is None
                    else (params[i].grad if grad_key is None else getattr(params[i], grad_key.name))
                )
                self.state[params[i]].update(self._init(params[i], group, chains[i], params[i], source, True))
        return fresh

    @torch.no_grad()
    def init_state(self) -> None:
        """Allocate optimizer state buffers without modifying parameters or compiling kernels.
        Call before `torch.distributed.checkpoint.state_dict.get_optimizer_state_dict(model, opt)` on a
        fresh optimizer so DCP does not invoke `_init_optim_state` -> `opt.step()` on live weights."""
        for group in self.param_groups:
            params = list(group["params"])
            if not params:
                continue
            chains = [self.chains[self.route(param, group)] for param in params]
            whole = [i for i, chain in enumerate(chains) if any(fn.whole for fn in chain)]
            self.prepare(group)
            self._seed_params(group, params, chains, whole, grads=None)
        self._clear_fast_grads()

    @torch.no_grad()
    def summary(
        self, shapes: Sequence[tuple[int, ...]] | Mapping[int, tuple[int, ...]] | None = None
    ) -> ExecutionSummary:
        """Zero-GPU-memory execution and persistent-state summary traced on `meta` tensors.
        `estimated_workspace_bytes` is an analytical estimate; `persistent_state_bytes` matches exact
        per-rank allocated `state[p]` bytes."""
        routes: dict[int, str] = {}
        owner_map: dict[int, int] = {}
        per_param_bytes: list[int] = []
        required_stats: set[StatKey] = set()
        whole_count = 0
        elem_count = 0
        peak_workspace = 0
        local_rank = rank()
        p_idx = 0
        for group in self.param_groups:
            gcopy = dict(group)
            self.prepare(gcopy)
            grad_key = resolve_stat_key(gcopy.get("gradient"))
            if grad_key is not None:
                required_stats.add(grad_key)
            for param in group["params"]:
                if isinstance(shapes, Mapping):
                    full_shape = tuple(shapes.get(p_idx, param.shape))
                    local_shape = full_shape
                elif shapes is not None:
                    full_shape = tuple(shapes[p_idx])
                    local_shape = full_shape
                else:
                    full_shape = tuple(param.shape)
                    local_shape = tuple(local(param).shape)
                p_idx += 1
                name = self.route(param, group)
                chain = self.chains[name]
                routes[id(param)] = name
                required_stats.update(self._chain_reads(chain, gcopy))
                is_whole = any(fn.whole for fn in chain)
                owned = (
                    (self._owners.get(id(param), local_rank) == local_rank)
                    if (is_whole and self._sharding_mode != "replicated")
                    else True
                )
                if is_whole:
                    whole_count += 1
                    owner_map[id(param)] = (
                        self._owners.get(id(param), local_rank) if self._sharding_mode != "replicated" else local_rank
                    )
                else:
                    elem_count += 1
                meta_local = torch.empty(local_shape, dtype=param.dtype, device="meta")
                meta_full = torch.empty(full_shape, dtype=param.dtype, device="meta")
                target = meta_full if is_whole else meta_local
                st = self._init(meta_local, gcopy, chain, target, target, owned)
                nbytes = sum(t.numel() * t.element_size() for t in st.values())
                per_param_bytes.append(nbytes)
                ws = 0
                if owned:
                    wide_el = torch.empty((), dtype=wide(param.dtype), device="meta").element_size()
                    ws = math.prod(full_shape if is_whole else local_shape) * wide_el * 2
                    if is_whole:
                        key_maps = chain_storage_keys(chain, gcopy, target)
                        wide_storage: set[str] = set()
                        for fn, key_map in zip(chain, key_maps):
                            logical_wide = wide_of(fn, gcopy, target)
                            for logical_key, storage_key in key_map:
                                if logical_key in logical_wide:
                                    wide_storage.add(storage_key)
                            if fn.workspace is not None:
                                fn_state = {
                                    logical_key: st[storage_key]
                                    for logical_key, storage_key in key_map
                                    if storage_key in st
                                }
                                ws = max(ws, int(fn.workspace(full_shape, fn_state, gcopy)))
                        for k, t in st.items():
                            if k in wide_storage:
                                ws = max(ws, t.numel() * t.element_size() * 4)
                peak_workspace = max(peak_workspace, ws)
        return ExecutionSummary(
            routes=routes,
            owners=owner_map,
            owner_loads=tuple(self._loads),
            persistent_state_bytes=sum(per_param_bytes),
            per_param_state_bytes=tuple(per_param_bytes),
            estimated_workspace_bytes=peak_workspace,
            required_stats=tuple(sorted(required_stats, key=lambda k: k.name)),
            whole_leaf_count=whole_count,
            elementwise_leaf_count=elem_count,
            compile_mode=MODE,
        )

    def _shard_info(self, param: Tensor) -> tuple[str | None, int]:
        info = self._shard_meta.get(id(param))
        if info is not None:
            return info
        mesh_group, offset = None, 0
        if isinstance(param, DTensor):
            dim = next((d for d, placement in enumerate(param.placements) if isinstance(placement, Shard)), None)
            if dim is not None:
                mesh_group = param.device_mesh.get_group(dim).group_name
                chunk = math.ceil(param.shape[0] / param.device_mesh.size(dim))
                offset = min(param.shape[0], param.device_mesh.get_coordinate()[dim] * chunk) * math.prod(
                    param.shape[1:]
                )
        info = self._shard_meta[id(param)] = (mesh_group, offset)
        return info

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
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
            whole = tuple(i for i, chain in enumerate(chains) if any(fn.whole for fn in chain))
            ex_id, exchange = self._exchange_entry(group, [active[i] for i in whole]) if whole else (0, None)
            grad_key = resolve_stat_key(group.get("gradient"))
            grad_attr = "grad" if grad_key is None else grad_key.name
            live_grads = [self.gradient(param, group) for param in active]
            fresh = self._seed_params(group, active, chains, whole, grads=live_grads)
            skip = frozenset(i for i in fresh if any(fn.seeds for fn in chains[i]))
            constants = self.constants(group)
            cell_map = {**self._cells_for(index, group, device, values), **constants}
            cell_names = tuple(cell_map)
            flat_args.extend(cell_map.values())
            leaves = []
            leaf_meta = []
            grad_slots_by_id: dict[int, int] = {}
            stat_slots_by_id: dict[int, tuple[tuple[str, int, tuple[Any, ...]], ...]] = {}
            for i, param in enumerate(active):
                mesh_group, offset = self._shard_info(param)
                step_t = self.state[param]["step"]
                lp = local(param)
                lg = live_grads[i]
                clock_t = self.clock(param, group, step_t, cell_map)
                same_clock = clock_t is step_t
                extra_keys = tuple(sorted(self._chain_reads(chains[i], group), key=lambda sk: sk.name))
                leaves.append((lp, lg, step_t, clock_t, mesh_group, param.numel(), offset))
                leaf_meta.append(_LeafMeta(same_clock, extra_keys, mesh_group, param.numel(), offset))
                grad_slot = len(flat_args) + 1
                grad_slots_by_id[id(param)] = grad_slot
                c_clear_slots.append(grad_slot)
                flat_args.extend((lp, lg, step_t))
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
                    leaf[1].dtype,
                    stat_sigs[i],
                    leaf[4],
                    leaf[6] if leaf[4] is not None else 0,
                )
                for i, leaf in enumerate(leaves)
            )
            # Group owned, non-skipped, batchable whole leaves by identical shape, chain, dtypes, stats, and state layout.
            buckets_map: dict[Any, list[int]] = {}
            buckets: list[tuple[int, ...]] = []
            local_rank = rank()
            for pos_idx, i in enumerate(whole):
                if (
                    exchange is not None
                    and self._sharding_mode != "replicated"
                    and self._owners[id(active[i])] != local_rank
                ):
                    continue
                if i in skip:
                    continue
                chain = chains[i]
                if not all(fn.batchable for fn in chain):
                    buckets.append((pos_idx,))
                    continue
                b_key = (
                    names[i],
                    shapes[i],
                    leaves[i][0].dtype,
                    leaves[i][1].dtype,
                    stat_sigs[i],
                    state_layout[i],
                )
                buckets_map.setdefault(b_key, []).append(pos_idx)
            for group_pos in buckets_map.values():
                buckets.append(tuple(group_pos))
            buckets_t = tuple(buckets)
            reads = tuple(i for i in whole if any(fn.parameter for fn in chains[i]))
            param_ex_id, parameters = self._exchange_entry(group, [active[i] for i in reads]) if reads else (0, None)
            whole_stat_keys = sorted(
                {sk for i in whole for sk in leaf_meta[i].stat_keys if sk.sharded}, key=lambda sk: sk.name
            )
            stat_exchanges = []
            stat_ex_ids = []
            for sk in whole_stat_keys:
                readers = tuple(i for i in whole if sk in leaf_meta[i].stat_keys)
                s_ex_id, s_ex = self._exchange_entry(group, [active[i] for i in readers])
                s_dtypes = tuple(local(getattr(active[i], sk.name)).dtype for i in readers)
                stat_exchanges.append((sk, readers, s_ex, s_dtypes))
                stat_ex_ids.append((sk.name, s_ex_id, s_dtypes))
            grad_dtypes = tuple(leaves[i][1].dtype for i in whole)
            param_dtypes = tuple(leaves[i][0].dtype for i in reads)
            update_dtypes = tuple(
                leaves[i][0].dtype if chains[i][-1].applies else wide(leaves[i][1].dtype) for i in whole
            )
            opts = tuple((name, group.get(name)) for name in self.options)
            key = (
                index,
                opts,
                tuple(sorted(constants.items())),
                tuple(sorted(skip)),
                ex_id,
                param_ex_id,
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
                    shapes=shapes,
                    whole=whole,
                    skip=skip,
                    exchange=exchange,
                    reads=reads,
                    parameters=parameters,
                    stat_exchanges=tuple(stat_exchanges),
                    grad_dtypes=grad_dtypes,
                    param_dtypes=param_dtypes,
                    update_dtypes=update_dtypes,
                    cell_names=cell_names,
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


def _perturb(
    groups: Sequence[tuple[Sequence[tuple[Tensor, Tensor]], Tensor]], adaptive: Sequence[bool]
) -> list[Tensor]:
    """Every leaf saved, then moved by `ball` times its gradient, times the squared leaf where adaptive."""
    saved = []
    for (leaves, ball), squared in zip(groups, adaptive):
        for param, grad in leaves:
            saved.append(param.clone())
            p = promote(param)
            g = promote(grad)
            step = (g * p.square() if squared else g) * ball.to(p.dtype)
            param.copy_((p + step).to(param.dtype))
    return saved


def _restore(params: Sequence[Tensor], saved: Sequence[Tensor]) -> None:
    for param, old in zip(params, saved):
        param.copy_(old)


class SAM(torch.optim.Optimizer):
    """Sharpness-Aware Minimization (ASAM by default): take the gradient at the base point (with
    backward observations paused), move each leaf `ball` times it (times the squared leaf when
    `adaptive`), take the gradient there with the closure, restore the saved base point, and let
    the wrapped optimizer step with that gradient. A closure that raises in its second pass gets
    the same restore, and its gradient and observations are cleared. The perturbation, the restore
    and the inner step are one compiled graph each; `ball` travels through a cell, so changing it
    never recompiles. Checkpoints are the wrapped optimizer's."""

    def __init__(self, optimizer: torch.optim.Optimizer, ball: float = 0.1, adaptive: bool = True) -> None:
        self.optimizer = optimizer
        super().__init__(
            [{"params": group["params"]} for group in optimizer.param_groups],
            dict(ball=float(ball), adaptive=bool(adaptive)),
        )
        self._cells: dict[int, list[Any]] = {}
        self._compiled: OrderedDict[Any, Callable[..., Any]] = OrderedDict()

    def _plan(self) -> list[tuple[bool, list[tuple[Tensor, Tensor]], Tensor]]:
        """Each group's active leaves as (parameter, gradient) on their local shards, with a `ball` cell."""
        plans = []
        for index, group in enumerate(self.param_groups):
            leaves = [(local(param), local(param.grad)) for param in group["params"] if param.grad is not None]
            if not leaves:
                continue
            cell = self._cells.get(index)
            if cell is None or cell[0].device != leaves[0][0].device:
                cell = self._cells[index] = [torch.zeros((), dtype=torch.float64, device=leaves[0][0].device), None]
            if cell[1] != group["ball"]:
                cell[0].fill_(group["ball"])
                cell[1] = group["ball"]
            plans.append((group["adaptive"], leaves, cell[0]))
        return plans

    def _graph(
        self,
        phase: str,
        plans: Sequence[tuple[bool, list[tuple[Tensor, Tensor]], Tensor]],
        body: Callable[..., Any],
        inputs: tuple[Any, ...],
        *extra: Any,
    ) -> Any:
        """`body(*inputs, *extra)` as one compiled graph, reused while the leaves' shapes and the groups'
        `adaptive` flags hold."""
        shapes = tuple(
            (squared, tuple((param.shape, param.dtype) for param, _ in leaves)) for squared, leaves, _ in plans
        )
        key = (phase, shapes)
        compiled = self._compiled.get(key)
        if compiled is not None:
            self._compiled.move_to_end(key)
        flat_args: list[Any] = []
        if phase == "perturb":
            meta = []
            for leaves, cell in inputs[0]:
                meta.append(len(leaves))
                flat_args.append(cell)
                for p, g in leaves:
                    flat_args.extend((p, g))
            if compiled is None:

                def run(*args: Any) -> Any:
                    pos, groups = 0, []
                    for count_leaves in meta:
                        cell = args[pos]
                        pos += 1
                        leaves = [(args[pos + 2 * k], args[pos + 2 * k + 1]) for k in range(count_leaves)]
                        pos += 2 * count_leaves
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
    def step(self, closure: Callable[[], Tensor]) -> Tensor:
        with pause_observation(), torch.enable_grad():
            closure()
        plans = self._plan()
        params = [param for _, leaves, _ in plans for param, _ in leaves]
        saved = (
            self._graph(
                "perturb",
                plans,
                _perturb,
                ([(leaves, cell) for _, leaves, cell in plans],),
                [squared for squared, _, _ in plans],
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
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.optimizer.load_state_dict(state_dict)

    def init_state(self) -> None:
        if hasattr(self.optimizer, "init_state"):
            self.optimizer.init_state()

    def summary(self, *args: Any, **kwargs: Any) -> Any:
        if hasattr(self.optimizer, "summary"):
            return self.optimizer.summary(*args, **kwargs)
        raise AttributeError(f"{type(self.optimizer).__name__} does not implement summary()")

    def train(self, mode: bool = True) -> "SAM":
        if hasattr(self.optimizer, "train"):
            self.optimizer.train(mode)
        return self

    def eval(self) -> "SAM":
        return self.train(False)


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
        super().__init__([group for optimizer in self.optimizers for group in optimizer.param_groups], {})

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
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
        return {"optimizers": [optimizer.state_dict() for optimizer in self.optimizers]}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        for optimizer, saved in zip(self.optimizers, state_dict["optimizers"], strict=True):
            optimizer.load_state_dict(saved)

    def init_state(self) -> None:
        for optimizer in self.optimizers:
            if hasattr(optimizer, "init_state"):
                optimizer.init_state()

    def summary(self, *args: Any, **kwargs: Any) -> ExecutionSummary:
        parts = [opt.summary(*args, **kwargs) for opt in self.optimizers]
        routes: dict[int, str] = {}
        owners: dict[int, int] = {}
        per_param: list[int] = []
        req: set[StatKey] = set()
        n_loads = max(len(s.owner_loads) for s in parts)
        loads = [0] * n_loads
        for s in parts:
            routes.update(s.routes)
            owners.update(s.owners)
            per_param.extend(s.per_param_state_bytes)
            req.update(s.required_stats)
            for i, load in enumerate(s.owner_loads):
                loads[i] += load
        return ExecutionSummary(
            routes=routes,
            owners=owners,
            owner_loads=tuple(loads),
            persistent_state_bytes=sum(s.persistent_state_bytes for s in parts),
            per_param_state_bytes=tuple(per_param),
            estimated_workspace_bytes=max(s.estimated_workspace_bytes for s in parts),
            required_stats=tuple(sorted(req, key=lambda k: k.name)),
            whole_leaf_count=sum(s.whole_leaf_count for s in parts),
            elementwise_leaf_count=sum(s.elementwise_leaf_count for s in parts),
            compile_mode=MODE,
        )

    def train(self, mode: bool = True) -> "SplitOpt":
        for optimizer in self.optimizers:
            if hasattr(optimizer, "train"):
                optimizer.train(mode)
        return self

    def eval(self) -> "SplitOpt":
        return self.train(False)
