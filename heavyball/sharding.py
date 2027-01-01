"""Native PyTorch DTensor/DeviceMesh cross-layer sharding: whole leaves travel from the ranks holding
their shards (1D FSDP2/HSDP, sub-meshes inside PP/EP, TP `Shard(1)`, or 2D `(Shard(0), Shard(1))`)
to one owner rank inside their mesh and their updates travel back. Tables are static, so `gather`
and `scatter` trace cleanly into the caller's compiled graph."""

import itertools
import math
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed._functional_collectives import all_gather_tensor, all_to_all_single, wait_tensor
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard

_FLAT_GROUP_CACHE: weakref.WeakKeyDictionary[Any, dict[tuple[int, ...], str]] = weakref.WeakKeyDictionary()
_GROUP_RANKS: dict[str, tuple[int, ...]] = {}
_EXCHANGE_MODES = ("shard", "world", "group")


def _register_group(pg: Any) -> str:
    name = pg.group_name
    _GROUP_RANKS[name] = tuple(int(r) for r in dist.get_process_group_ranks(pg))
    return name


def is_shard(placement: Any) -> bool:
    """True for PyTorch `Shard` and 2D FSDP2+TP `_StridedShard` placements."""
    return isinstance(placement, (Shard, _StridedShard))


def reduce_shards(local_val: Tensor, template: Tensor, op: str = "sum") -> Tensor:
    """Reduce a scalar local tensor across `template`'s `Shard`/`_StridedShard` dimensions (`"sum"` or `"max"`)."""
    if not isinstance(template, DTensor):
        return local_val
    partial = [Partial(op) if is_shard(pl) else pl for pl in template.placements]
    return (
        DTensor.from_local(local_val.reshape(1), template.device_mesh, partial, run_check=False)
        .full_tensor()
        .reshape(())
    )


def world() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def _flat_group_name(mesh: Any) -> str:
    """Return a ProcessGroup name spanning every rank in `mesh` (recording actual PG rank order)."""
    if mesh.ndim == 1:
        return _register_group(mesh.get_group(0))
    flat_ranks = tuple(int(r) for r in mesh.mesh.flatten().tolist())
    if dist.is_initialized() and list(flat_ranks) == list(range(world())):
        return _register_group(dist.group.WORLD)
    by_ranks = _FLAT_GROUP_CACHE.setdefault(mesh, {})
    if flat_ranks not in by_ranks:
        by_ranks[flat_ranks] = _register_group(mesh._flatten().get_group())
    return by_ranks[flat_ranks]


def _submesh_flat_group_name(mesh: Any, dims: tuple[int, ...]) -> str:
    """Return a ProcessGroup name spanning the sub-mesh along `dims`."""
    if len(dims) == 1:
        return _register_group(mesh.get_group(dims[0]))
    if len(dims) == mesh.ndim:
        return _flat_group_name(mesh)
    dim_names = getattr(mesh, "mesh_dim_names", None)
    if dim_names is not None:
        return _flat_group_name(mesh[tuple(dim_names[d] for d in dims)])
    raise ValueError("multi-axis sharding on a strict sub-mesh requires mesh_dim_names on the DeviceMesh")


def _box_empty(box: tuple[tuple[int, int], ...]) -> bool:
    return any(b <= a for a, b in box)


def _box_shape(box: tuple[tuple[int, int], ...]) -> tuple[int, ...]:
    return tuple(b - a for a, b in box)


def _box_slice(box: tuple[tuple[int, int], ...]) -> tuple[slice, ...]:
    return tuple(slice(a, b) for a, b in box)


def _norm_iv(iv: tuple[int, int]) -> tuple[int, int]:
    return (0, 0) if iv[1] <= iv[0] else iv


def _slice_intervals(intervals: Sequence[tuple[int, int]], start: int, end: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    pos = 0
    for a, b in intervals:
        length = b - a
        lo, hi = max(start, pos), min(end, pos + length)
        if hi > lo:
            off = a - pos
            if out and out[-1][1] == lo + off:
                out[-1] = (out[-1][0], hi + off)
            else:
                out.append((lo + off, hi + off))
        pos += length
    return out


def _chunk_intervals(intervals: Sequence[tuple[int, int]], num_chunks: int) -> list[list[tuple[int, int]]]:
    """Match PyTorch `Shard._custom_chunk(tensor, num_chunks)` symbolically on global `[a, b)` intervals."""
    total = sum(b - a for a, b in intervals)
    cs = math.ceil(total / num_chunks) if total > 0 else 0
    return [_slice_intervals(intervals, min(total, i * cs), min(total, (i + 1) * cs)) for i in range(num_chunks)]


def _apply_placement_intervals(
    intervals: Sequence[tuple[int, int]], placement: Any, num_chunks: int, coord: int
) -> list[tuple[int, int]]:
    if not isinstance(placement, _StridedShard):
        return _chunk_intervals(intervals, num_chunks)[coord]
    sf = int(placement.split_factor)
    second = [_chunk_intervals(piece, num_chunks) for piece in _chunk_intervals(intervals, sf)]
    merged: list[tuple[int, int]] = []
    for j in range(sf):
        for a, b in second[j][coord]:
            if merged and merged[-1][1] == a:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
    return merged


@dataclass(frozen=True, slots=True)
class Layout:
    """Exact shard geometry of a plain `Tensor` or `DTensor` on any PyTorch `DeviceMesh`."""

    shape: tuple[int, ...]
    boxes: tuple[tuple[tuple[int, int], ...], ...]
    holders: tuple[tuple[int, ...], ...]
    coords: dict[int, tuple[int, ...]]
    index: int
    shard_groups: tuple[str, ...] = ()
    shard_dims: tuple[int, ...] = ()
    mesh_group: str | None = None
    shard_flat_group: str | None = None

    @property
    def mesh_ranks(self) -> tuple[int, ...]:
        return tuple(self.coords)

    @property
    def shard_tensor_dims(self) -> tuple[int, ...]:
        return tuple(dict.fromkeys(self.shard_dims))

    @property
    def dim0_groups(self) -> tuple[str, ...]:
        return tuple(sg for td, sg in zip(self.shard_dims, self.shard_groups) if td == 0)

    @property
    def axis_ranges(self) -> tuple[tuple[tuple[int, int], ...], ...]:
        """Standard per-axis `Shard` chunk ranges when each tensor dim is sharded at most once and
        boxes match row-major `Shard._custom_chunk` partitioning; empty tuple otherwise."""
        n = len(self.shard_dims)
        if n == 0 or n != len(self.shard_tensor_dims):
            return ()
        ks = (
            (len(self.boxes),)
            if n == 1
            else tuple(len({_norm_iv(b[td]) for b in self.boxes}) for td in self.shard_dims)
        )
        if math.prod(ks) != len(self.boxes):
            return ()
        ranges = tuple(
            tuple((min(s, i * math.ceil(s / k)), min(s, (i + 1) * math.ceil(s / k))) for i in range(k))
            for td, k in zip(self.shard_dims, ks)
            for s in (self.shape[td],)
        )
        for idx, g_coord in enumerate(itertools.product(*map(range, ks))):
            if any(
                _norm_iv(self.boxes[idx][td]) != _norm_iv(ranges[j][g_coord[j]]) for j, td in enumerate(self.shard_dims)
            ):
                return ()
        return ranges

    @property
    def local_box(self) -> tuple[tuple[int, int], ...]:
        return self.boxes[self.index]

    @property
    def local_shape(self) -> tuple[int, ...]:
        return _box_shape(self.local_box)

    @property
    def local_slice(self) -> tuple[slice, ...]:
        return _box_slice(self.local_box)

    @property
    def rows(self) -> tuple[int, int]:
        return self.local_box[0] if self.local_box else (0, 1)

    @property
    def replicated(self) -> bool:
        return len(self.boxes) == 1

    @property
    def contiguous_offset(self) -> int | None:
        """Exact global linear element offset if contiguous in global row-major order, else `None`."""
        if self.replicated or not self.shape:
            return 0
        return self.local_box[0][0] * math.prod(self.shape[1:]) if self.shard_tensor_dims == (0,) else None

    def source(self, shard: int, owner: int) -> int:
        holders = self.holders[shard]
        return owner if owner in holders else next(r for r in holders if self.coords[r] == self.coords[owner])

    def group_members(self, member_rank: int) -> tuple[int, ...]:
        """Global ranks sharing `member_rank`'s shard group, ordered by shard index."""
        if self.replicated:
            return (member_rank,)
        coord = self.coords[member_rank]
        return tuple(next(r for r in holders if self.coords[r] == coord) for holders in self.holders)


def layout(param: Tensor) -> Layout:
    shape = tuple(param.shape)
    full_box = tuple((0, s) for s in shape)
    if not isinstance(param, DTensor):
        w_ranks = tuple(range(world()))
        mg = _register_group(dist.group.WORLD) if dist.is_initialized() else None
        return Layout(shape, (full_box,), (w_ranks,), {r: () for r in w_ranks}, 0, mesh_group=mg)
    mesh = param.device_mesh
    ranks = mesh.mesh
    mesh_ranks = tuple(int(r) for r in ranks.flatten().tolist())
    placements = tuple(param.placements)
    if not all(is_shard(p) or isinstance(p, Replicate) for p in placements):
        raise ValueError(f"unsupported placements {placements}: expected Shard, _StridedShard, or Replicate")
    shard_mesh_dims = tuple(m_dim for m_dim, p in enumerate(placements) if is_shard(p))
    mesh_group = _flat_group_name(mesh)
    if not shard_mesh_dims:
        return Layout(shape, (full_box,), (mesh_ranks,), {r: () for r in mesh_ranks}, 0, mesh_group=mesh_group)
    shard_dims = tuple(placements[m_dim].dim for m_dim in shard_mesh_dims)
    if any(td < 0 or td >= len(shape) for td in shard_dims):
        raise ValueError(f"unsupported Shard placements {placements} for shape {shape}")
    rep_mesh_dims = tuple(m_dim for m_dim in range(ranks.ndim) if m_dim not in shard_mesh_dims)
    shard_grid = tuple(ranks.shape[m_dim] for m_dim in shard_mesh_dims)
    perm_ranks = ranks.permute(*shard_mesh_dims, *rep_mesh_dims)
    boxes_list: list[tuple[tuple[int, int], ...]] = []
    holders_list: list[tuple[int, ...]] = []
    for g_coord in itertools.product(*map(range, shard_grid)):
        axis_ivs: list[list[tuple[int, int]]] = [[(0, s)] for s in shape]
        for m_dim, c in zip(shard_mesh_dims, g_coord):
            pl = placements[m_dim]
            axis_ivs[pl.dim] = _apply_placement_intervals(axis_ivs[pl.dim], pl, ranks.shape[m_dim], c)
        box_axes: list[tuple[int, int]] = []
        for ivs in axis_ivs:
            if not ivs:
                box_axes.append((0, 0))
            elif len(ivs) == 1:
                box_axes.append(ivs[0])
            else:
                raise ValueError(f"unsupported non-contiguous shard placements {placements} for shape {shape}")
        boxes_list.append(tuple(box_axes))
        holders_list.append(tuple(int(r) for r in perm_ranks[g_coord].flatten().tolist()))
    if sum(math.prod(_box_shape(b)) for b in boxes_list) != math.prod(shape):
        raise ValueError(f"placements {placements} do not form an exact partition of shape {shape}")
    coords = {
        int(ranks[idx]): tuple(idx[d] for d in rep_mesh_dims) for idx in itertools.product(*map(range, ranks.shape))
    }
    my_coord = mesh.get_coordinate()
    if my_coord is None:
        raise ValueError("current rank is not a member of the parameter's device_mesh")
    index = 0
    for d, sz in zip(shard_mesh_dims, shard_grid):
        index = index * sz + my_coord[d]
    expected_local = _box_shape(boxes_list[index])
    actual_local = tuple(param.to_local().shape)
    if actual_local != expected_local:
        raise ValueError(
            f"local shard shape {actual_local} differs from expected {placements} chunking {expected_local}"
        )
    shard_groups = tuple(_register_group(mesh.get_group(d)) for d in shard_mesh_dims)
    return Layout(
        shape,
        tuple(boxes_list),
        tuple(holders_list),
        coords,
        index,
        shard_groups,
        shard_dims,
        mesh_group,
        _submesh_flat_group_name(mesh, shard_mesh_dims),
    )


def assign_owners(
    costs: Sequence[float],
    candidates_per_leaf: Sequence[tuple[int, ...]],
    loads: dict[tuple[int, ...], dict[int, float]] | None = None,
) -> list[int]:
    """Assign each leaf to the least-loaded rank in its candidate domain (LPT order)."""
    dom_loads: dict[tuple[int, ...], dict[int, float]] = loads if loads is not None else {}
    result = [0] * len(costs)
    for i in sorted(range(len(costs)), key=lambda i: (-costs[i], i)):
        dom_key = tuple(sorted(candidates_per_leaf[i]))
        bucket = dom_loads.setdefault(dom_key, {r: 0.0 for r in dom_key})
        owner = min(dom_key, key=lambda r: (bucket[r], r))
        result[i] = owner
        bucket[owner] += costs[i]
    return result


def owners(costs: Sequence[int], world_size: int) -> list[int]:
    return assign_owners(costs, [tuple(range(world_size))] * len(costs))


def _exchange_start(
    send_buckets: Sequence[Sequence[tuple[object, Tensor]]],
    recv_specs: Sequence[Sequence[tuple[object, tuple[int, ...]]]],
    dtype: torch.dtype,
    group: str,
    device: torch.device,
) -> tuple[Tensor, Sequence[Sequence[tuple[object, tuple[int, ...]]]]]:
    in_splits = [sum(t.numel() for _, t in bucket) for bucket in send_buckets]
    out_splits = [sum(math.prod(shape) for _, shape in bucket) for bucket in recv_specs]
    flat = [t.to(dtype).reshape(-1) for bucket in send_buckets for _, t in bucket]
    payload = flat[0] if len(flat) == 1 else (torch.cat(flat) if flat else torch.empty(0, dtype=dtype, device=device))
    return all_to_all_single(payload, out_splits, in_splits, group), recv_specs


def _exchange_finish(
    pending: Tensor, recv_specs: Sequence[Sequence[tuple[object, tuple[int, ...]]]]
) -> dict[object, Tensor]:
    received = wait_tensor(pending)
    out: dict[object, Tensor] = {}
    offset = 0
    for bucket in recv_specs:
        for key, shape in bucket:
            n = math.prod(shape)
            out[key] = received[offset : offset + n].view(shape)
            offset += n
    return out


def exchange_tensors(
    send_buckets: Sequence[Sequence[tuple[object, Tensor]]],
    recv_specs: Sequence[Sequence[tuple[object, tuple[int, ...]]]],
    dtype: torch.dtype,
    group: str,
    device: torch.device,
) -> dict[object, Tensor]:
    """Pack and transfer arbitrary tensor pieces across `group` in one `all_to_all_single` call."""
    return _exchange_finish(*_exchange_start(send_buckets, recv_specs, dtype, group, device))


def _reassemble(lay: Layout, pieces: Sequence[Tensor | None]) -> Tensor:
    """Reassemble a full tensor of shape `lay.shape` from per-shard pieces via functional `torch.cat`."""
    t_dims = lay.shard_tensor_dims
    if lay.replicated or not t_dims:
        assert pieces[0] is not None
        return pieces[0].view(lay.shape)
    live = [(lay.boxes[s], p) for s, p in enumerate(pieces) if p is not None]
    if len(live) == 1:
        return live[0][1].view(lay.shape)
    live.sort(key=lambda item: tuple(item[0][td][0] for td in t_dims))
    if len(t_dims) == 1:
        return torch.cat([p for _, p in live], dim=t_dims[0])
    counts = [len({box[td][0] for box, _ in live}) for td in t_dims]
    cur = [p for _, p in live]
    for t_dim, k in zip(reversed(t_dims), reversed(counts)):
        if k > 1:
            cur = [torch.cat(cur[i : i + k], dim=t_dim) for i in range(0, len(cur), k)]
    return cur[0]


def gather_owner_state_to_rank0(sd: dict[str, Any]) -> None:
    """Gather owner-only non-DTensor whole-leaf state tensors from ranks 1..world-1 onto rank 0 via
    batched `exchange_tensors` (one collective per dtype), respecting CPU offload / actual devices."""
    w, r, state_map = world(), rank(), sd["state"]
    local_meta = {
        pid: [
            (k, tuple(v.shape), v.dtype, v.device.type)
            for k, v in entry.items()
            if isinstance(v, Tensor) and not isinstance(v, DTensor) and k != "step"
        ]
        for pid, entry in state_map.items()
    }
    local_meta = {pid: items for pid, items in local_meta.items() if items}
    all_meta: list[dict[Any, list[tuple[str, tuple[int, ...], torch.dtype, str]]]] = [{} for _ in range(w)]
    dist.all_gather_object(all_meta, local_meta)
    seen = {(pid, k) for pid, items in all_meta[0].items() for k, _, _, _ in items}
    transfers: list[tuple[int, Any, str, tuple[int, ...], torch.dtype, str]] = []
    for src in range(1, w):
        for pid in sorted(all_meta[src], key=str):
            for k, shape, dtype, dev_type in all_meta[src][pid]:
                if (pid, k) not in seen:
                    seen.add((pid, k))
                    transfers.append((src, pid, k, shape, dtype, dev_type))
    if not transfers:
        return
    backend = dist.get_backend()
    all_cpu = all(dev_type == "cpu" for _, _, _, _, _, dev_type in transfers)
    if all_cpu and "gloo" in backend:
        comm_dev = torch.device("cpu")
    elif torch.cuda.is_available() and ("nccl" in backend or not all_cpu):
        comm_dev = torch.device(f"cuda:{torch.cuda.current_device()}")
    else:
        comm_dev = torch.device("cpu")
    world_group, copied_pids = dist.group.WORLD.group_name, set()
    for dtype in sorted({dt for _, _, _, _, dt, _ in transfers}, key=str):
        send_b: list[list[tuple[object, Tensor]]] = [[] for _ in range(w)]
        recv_s: list[list[tuple[object, tuple[int, ...]]]] = [[] for _ in range(w)]
        dst_meta: list[tuple[Any, str, str]] = []
        for src, pid, k, shape, dt, dev_type in transfers:
            if dt != dtype:
                continue
            if r == src:
                send_b[0].append(((pid, k), state_map[pid][k].detach().contiguous().to(device=comm_dev).reshape(-1)))
            if r == 0:
                recv_s[src].append(((pid, k), shape))
                dst_meta.append((pid, k, dev_type))
        received = exchange_tensors(send_b, recv_s, dtype, world_group, comm_dev)
        if r == 0:
            for pid, k, dev_type in dst_meta:
                buf = received[(pid, k)]
                if dev_type == "cpu" and buf.device.type != "cpu":
                    buf = buf.cpu()
                if pid not in copied_pids:
                    state_map[pid] = dict(state_map.get(pid, {}))
                    copied_pids.add(pid)
                state_map[pid][k] = buf


@dataclass(slots=True)
class _Domain:
    idxs: list[int]
    layouts: tuple[Layout, ...]
    owners: tuple[int, ...]
    group: str
    pull: tuple[list[list[tuple[int, int]]], list[list[tuple[int, int]]], bool]
    push: tuple[list[list[tuple[int, int]]], list[list[tuple[int, int]]], bool]


class Exchange:
    """Owner-based cross-layer exchange over `all_to_all_single` (grouped deterministically by dtype).
    `mode`: `"shard"` (shard-group scoped), `"world"` (full `DeviceMesh`), or `"group"` (explicit `(group, members)`)."""

    def __init__(
        self,
        layouts: Sequence[Layout],
        leaf_owners: Sequence[int],
        *,
        mode: Literal["shard", "world", "group"] = "group",
        group: str | None = None,
        members: Sequence[int] | None = None,
    ) -> None:
        if mode not in _EXCHANGE_MODES:
            raise ValueError(f"invalid Exchange mode={mode!r}; expected one of {_EXCHANGE_MODES}")
        self.layouts = tuple(layouts)
        self.owners = tuple(leaf_owners)
        self.rank, self.world = rank(), world()
        self._local_only: list[int] = []
        grouped: dict[tuple[str, tuple[int, ...]], list[int]] = {}
        if mode == "group":
            dom_members = (
                tuple(members)
                if members is not None
                else (
                    self.layouts[0].mesh_ranks
                    if self.layouts and self.layouts[0].mesh_ranks
                    else tuple(range(self.world))
                )
            )
            dom_group = (
                group
                if group is not None
                else (
                    self.layouts[0].mesh_group
                    if self.layouts and self.layouts[0].mesh_group is not None
                    else (_register_group(dist.group.WORLD) if dist.is_initialized() else None)
                )
            )
            if dom_group is None or len(dom_members) <= 1:
                self._local_only = list(range(len(self.layouts)))
            else:
                grouped[(dom_group, dom_members)] = list(range(len(self.layouts)))
        else:
            for i, lay in enumerate(self.layouts):
                dom: tuple[str | None, tuple[int, ...]] | None = (
                    (lay.mesh_group, lay.mesh_ranks)
                    if mode == "world"
                    else (
                        None
                        if (lay.replicated or lay.shard_flat_group is None)
                        else (lay.shard_flat_group, lay.group_members(self.rank))
                    )
                )
                if dom is None or dom[0] is None or len(dom[1]) <= 1:
                    self._local_only.append(i)
                else:
                    grouped.setdefault((dom[0], dom[1]), []).append(i)
        # Launch larger meshes before disjoint smaller sub-meshes so mixed 1D+2D models never invert collective order.
        self._domains = [
            self._build_domain(grouped[(grp, mem)], grp, mem)
            for grp, mem in sorted(grouped, key=lambda item: (-len(item[1]), item[1], item[0]))
        ]

    def _build_domain(self, idxs: list[int], grp: str, members: tuple[int, ...]) -> _Domain:
        # Use the ProcessGroup's actual rank ordering (PyTorch 2.16 may return WORLD for transposed meshes).
        members = _GROUP_RANKS.get(grp, members)
        pos = {r: i for i, r in enumerate(members)}
        my_pos, n = pos[self.rank], len(members)
        sub_layouts = tuple(self.layouts[i] for i in idxs)
        sub_owners = tuple(self.owners[i] for i in idxs)
        pull: dict[tuple[int, int], list[tuple[int, int]]] = {}
        push: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for leaf, (lay, owner) in enumerate(zip(sub_layouts, sub_owners)):
            for shard, (holders, box) in enumerate(zip(lay.holders, lay.boxes)):
                if _box_empty(box):
                    continue
                source = lay.source(shard, owner)
                if source != owner and source in pos and owner in pos:
                    pull.setdefault((pos[source], pos[owner]), []).append((leaf, shard))
                if owner in pos:
                    for holder in holders:
                        if holder != owner and holder in pos:
                            push.setdefault((pos[owner], pos[holder]), []).append((leaf, shard))

        def tbl(
            routes: dict[tuple[int, int], list[tuple[int, int]]],
        ) -> tuple[list[list[tuple[int, int]]], list[list[tuple[int, int]]], bool]:
            return (
                [routes.get((my_pos, d), []) for d in range(n)],
                [routes.get((s, my_pos), []) for s in range(n)],
                bool(routes),
            )

        return _Domain(idxs, sub_layouts, sub_owners, grp, tbl(pull), tbl(push))

    @staticmethod
    def _run_table(
        dom: _Domain,
        piece: Callable[[int, int], Tensor],
        dtypes: Sequence[torch.dtype],
        device: torch.device,
        table: Any,
    ) -> dict[object, Tensor]:
        pending = Exchange._start_table(dom, piece, dtypes, device, table)
        out: dict[object, Tensor] = {}
        for buf, specs in pending:
            out.update(_exchange_finish(buf, specs))
        return out

    @staticmethod
    def _start_table(
        dom: _Domain,
        piece: Callable[[int, int], Tensor],
        dtypes: Sequence[torch.dtype],
        device: torch.device,
        table: Any,
    ) -> list[tuple[Tensor, Sequence[Sequence[tuple[object, tuple[int, ...]]]]]]:
        send, recv, live = table
        if not live:
            return []
        # Deterministic dtype order so every rank participates in identical collectives.
        return [
            _exchange_start(
                [[((l, s), piece(l, s)) for l, s in b if dtypes[l] == dt] for b in send],
                [[((l, s), _box_shape(dom.layouts[l].boxes[s])) for l, s in b if dtypes[l] == dt] for b in recv],
                dt,
                dom.group,
                device,
            )
            for dt in sorted(set(dtypes), key=str)
        ]

    def gather_async(self, locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None) -> tuple[Any, ...]:
        """Launch non-blocking `all_to_all_single` collectives; complete with `finish_gather`."""
        dt = [t.dtype for t in locals] if dtypes is None else list(dtypes)
        handles = [
            (
                dom,
                [locals[i] for i in dom.idxs],
                [dt[i] for i in dom.idxs],
                self._start_table(
                    dom,
                    lambda l, _s, _d=dom: locals[_d.idxs[l]],
                    [dt[i] for i in dom.idxs],
                    locals[dom.idxs[0]].device,
                    dom.pull,
                ),
            )
            for dom in self._domains
            if dom.idxs
        ]
        return (locals, dt, handles)

    def finish_gather(self, handle: tuple[Any, ...]) -> list[Tensor | None]:
        """Wait on `gather_async` and assemble full leaves (exact `lay.shape`) on their owners, None elsewhere."""
        locals, dt, handles = handle
        out: list[Tensor | None] = [None] * len(self.layouts)
        for i in self._local_only:
            out[i] = locals[i].to(dt[i]).view(self.layouts[i].shape)
        for dom, sub_locals, sub_dt, pending in handles:
            received: dict[object, Tensor] = {}
            for buf, specs in pending:
                received.update(_exchange_finish(buf, specs))
            for leaf, (g_idx, lay, owner) in enumerate(zip(dom.idxs, dom.layouts, dom.owners)):
                if owner == self.rank:
                    pieces = [
                        None
                        if _box_empty(box)
                        else (
                            sub_locals[leaf].to(sub_dt[leaf]).view(_box_shape(box))
                            if s == lay.index
                            else received[(leaf, s)]
                        )
                        for s, box in enumerate(lay.boxes)
                    ]
                    out[g_idx] = _reassemble(lay, pieces)
        return out

    def gather(self, locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None) -> list[Tensor | None]:
        """Local shards in; full leaves out on their owners, None elsewhere."""
        return self.finish_gather(self.gather_async(locals, dtypes))

    def scatter(
        self, fulls: Sequence[Tensor | None], locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None
    ) -> list[Tensor]:
        """Full leaves in on their owners; each rank's own shard out, shaped like `locals` with `dtypes`."""
        dt = [t.dtype for t in locals] if dtypes is None else list(dtypes)
        out: list[Tensor | None] = [None] * len(self.layouts)
        for i in self._local_only:
            assert fulls[i] is not None
            out[i] = fulls[i].to(dt[i]).view(locals[i].shape)
        for dom in self._domains:
            if not dom.idxs:
                continue
            sub_fulls = [fulls[i] for i in dom.idxs]
            sub_locals = [locals[i] for i in dom.idxs]
            sub_dt = [dt[i] for i in dom.idxs]
            device = sub_locals[0].device
            received = self._run_table(
                dom,
                lambda l, s, _d=dom, _sf=sub_fulls: _sf[l][_box_slice(_d.layouts[l].boxes[s])],  # type: ignore[index]
                sub_dt,
                device,
                dom.push,
            )
            for leaf, (g_idx, lay, owner) in enumerate(zip(dom.idxs, dom.layouts, dom.owners)):
                if _box_empty(lay.local_box):
                    out[g_idx] = torch.empty(sub_locals[leaf].shape, dtype=sub_dt[leaf], device=device)
                elif owner == self.rank:
                    assert sub_fulls[leaf] is not None
                    out[g_idx] = (
                        sub_fulls[leaf][lay.local_slice].contiguous().to(sub_dt[leaf]).view(sub_locals[leaf].shape)
                    )
                else:
                    out[g_idx] = received[(leaf, lay.index)].view(sub_locals[leaf].shape)
        return out  # type: ignore[return-value]


class AllGatherExchange:
    """Replicated whole-leaf exchange (`cross_layer_sharding=False`): every rank gathers every leaf
    along its sharded mesh dims (padding uneven/empty shards) and slices back its own shard on scatter."""

    def __init__(self, layouts: Sequence[Layout]) -> None:
        self.layouts = tuple(layouts)

    @staticmethod
    def _launch_axis_gather(x: Tensor, lay: Layout, stage: int) -> Tensor:
        t_dim = lay.shard_tensor_dims[stage]
        max_len = max(b - a for a, b in lay.axis_ranges[stage])
        moved = x.movedim(t_dim, 0).contiguous()
        if moved.shape[0] < max_len:
            moved = torch.cat([moved, moved.new_zeros((max_len - moved.shape[0], *moved.shape[1:]))], dim=0)
        return all_gather_tensor(moved, 0, lay.shard_groups[stage])

    @staticmethod
    def _finish_axis(
        leaf: int,
        lay: Layout,
        buf: Tensor,
        stage: int,
        fulls: list[Tensor | None],
        next_axes: list[tuple[int, Layout, Tensor, int]],
    ) -> None:
        t_dim = lay.shard_tensor_dims[stage]
        x = wait_tensor(buf)[: lay.shape[t_dim]].movedim(0, t_dim).contiguous()
        if stage + 1 == len(lay.shard_tensor_dims):
            fulls[leaf] = x.view(lay.shape)
        else:
            next_axes.append((leaf, lay, x, stage + 1))

    def gather_async(self, locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None) -> tuple[Any, ...]:
        dt = [t.dtype for t in locals] if dtypes is None else list(dtypes)
        fulls: list[Tensor | None] = [None] * len(self.layouts)
        packed_dim0: dict[tuple[str, torch.dtype], list[int]] = {}
        general: list[int] = []
        for leaf, lay in enumerate(self.layouts):
            if lay.replicated or not lay.shard_groups:
                fulls[leaf] = locals[leaf].to(dt[leaf]).view(lay.shape)
            elif lay.shard_tensor_dims == (0,) and len(lay.shard_groups) == 1 and lay.axis_ranges:
                packed_dim0.setdefault((lay.shard_groups[0], dt[leaf]), []).append(leaf)
            else:
                general.append(leaf)
        pending = []
        # Launch larger shard groups before disjoint smaller sub-meshes so mixed 1D/sub-mesh models never invert order.
        for (sg, dtype), idxs in sorted(
            packed_dim0.items(), key=lambda kv: (-len(self.layouts[kv[1][0]].boxes), kv[0][0], str(kv[0][1]))
        ):
            pieces: list[Tensor] = []
            meta: list[tuple[int, Layout, tuple[int, ...], int]] = []
            for leaf in idxs:
                lay = self.layouts[leaf]
                x = locals[leaf].to(dtype)
                max_rows = max(b - a for a, b in lay.axis_ranges[0])
                if x.shape[0] < max_rows:
                    x = torch.cat([x, x.new_zeros((max_rows - x.shape[0], *x.shape[1:]))], dim=0)
                flat = x.reshape(-1)
                pieces.append(flat)
                meta.append((leaf, lay, (max_rows, *x.shape[1:]), flat.numel()))
            packed = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
            pending.append((all_gather_tensor(packed, 0, sg), len(self.layouts[idxs[0]].axis_ranges[0]), meta))
        general_pending: list[tuple[str, int, Layout, Tensor, int]] = []
        for leaf in sorted(
            general,
            key=lambda i: (
                -len(self.layouts[i].boxes),
                self.layouts[i].shard_groups
                if self.layouts[i].axis_ranges
                else (self.layouts[i].shard_flat_group or "",),
                str(dt[i]),
                i,
            ),
        ):
            lay = self.layouts[leaf]
            x = locals[leaf].to(dt[leaf])
            if lay.axis_ranges:
                general_pending.append(("axis", leaf, lay, self._launch_axis_gather(x, lay, 0), 0))
            else:
                assert lay.shard_flat_group is not None
                max_numel = max(math.prod(_box_shape(b)) for b in lay.boxes)
                flat = x.reshape(-1)
                if flat.numel() < max_numel:
                    flat = torch.cat([flat, flat.new_zeros(max_numel - flat.numel())], dim=0)
                general_pending.append(("flat", leaf, lay, all_gather_tensor(flat, 0, lay.shard_flat_group), max_numel))
        return (fulls, pending, general_pending)

    def finish_gather(self, handle: tuple[Any, ...]) -> list[Tensor]:
        fulls, pending, general_pending = handle
        for buf, n_shards, meta in pending:
            gathered = wait_tensor(buf).view(n_shards, -1)
            offset = 0
            for leaf, lay, shard_shape, size in meta:
                chunks = gathered[:, offset : offset + size].reshape(n_shards, *shard_shape)
                fulls[leaf] = chunks.reshape(-1, *shard_shape[1:])[: lay.shape[0]].view(lay.shape)
                offset += size
        next_axes: list[tuple[int, Layout, Tensor, int]] = []
        for kind, leaf, lay, buf, info in general_pending:
            if kind == "flat":
                gathered = wait_tensor(buf).view(len(lay.boxes), info)
                pieces: list[Tensor | None] = [
                    None if _box_empty(b) else gathered[s, : math.prod(_box_shape(b))].view(_box_shape(b))
                    for s, b in enumerate(lay.boxes)
                ]
                fulls[leaf] = _reassemble(lay, pieces)
            else:
                self._finish_axis(leaf, lay, buf, info, fulls, next_axes)
        while next_axes:
            next_axes.sort(
                key=lambda item: (-len(item[1].boxes), item[1].shard_groups[item[3]], str(item[2].dtype), item[0])
            )
            wave = [(leaf, lay, self._launch_axis_gather(x, lay, stage), stage) for leaf, lay, x, stage in next_axes]
            next_axes = []
            for leaf, lay, buf, stage in wave:
                self._finish_axis(leaf, lay, buf, stage, fulls, next_axes)
        return fulls  # type: ignore[return-value]

    def gather(self, locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None) -> list[Tensor]:
        return self.finish_gather(self.gather_async(locals, dtypes))

    def scatter(
        self, fulls: Sequence[Tensor], locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None
    ) -> list[Tensor]:
        dtypes = [t.dtype for t in locals] if dtypes is None else list(dtypes)
        return [
            torch.empty(locals[leaf].shape, dtype=dtypes[leaf], device=locals[leaf].device)
            if _box_empty(lay.local_box)
            else fulls[leaf][lay.local_slice].contiguous().to(dtypes[leaf]).view(locals[leaf].shape)
            for leaf, lay in enumerate(self.layouts)
        ]
