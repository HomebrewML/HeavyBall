"""Native PyTorch DTensor/DeviceMesh cross-layer sharding: whole leaves travel from the ranks holding
their shards (1D FSDP2/HSDP, sub-meshes inside PP/EP, TP `Shard(1)`, or 2D `(Shard(0), Shard(1))`)
to one owner rank inside their mesh and their updates travel back. Tables are static, so `gather`
and `scatter` trace cleanly into the caller's compiled graph."""

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed._functional_collectives import all_gather_tensor, all_to_all_single, wait_tensor
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard

_FLAT_GROUP_CACHE: dict[tuple[int, tuple[int, ...]], str] = {}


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
    """Return a ProcessGroup name spanning every rank in `mesh` without assuming `mesh == WORLD`."""
    if mesh.ndim == 1:
        return mesh.get_group(0).group_name
    flat_ranks = tuple(int(r) for r in mesh.mesh.flatten().tolist())
    if dist.is_initialized() and sorted(flat_ranks) == list(range(world())):
        return dist.group.WORLD.group_name
    key = (id(mesh), flat_ranks)
    cached = _FLAT_GROUP_CACHE.get(key)
    if cached is not None:
        return cached
    name = mesh._flatten().get_group().group_name
    _FLAT_GROUP_CACHE[key] = name
    return name


def _submesh_flat_group_name(mesh: Any, dims: tuple[int, ...]) -> str:
    """Return a ProcessGroup name spanning the sub-mesh along `dims`."""
    if len(dims) == 1:
        return mesh.get_group(dims[0]).group_name
    if len(dims) == mesh.ndim:
        return _flat_group_name(mesh)
    dim_names = getattr(mesh, "mesh_dim_names", None)
    if dim_names is not None:
        sub = mesh[tuple(dim_names[d] for d in dims)]
        return _flat_group_name(sub)
    raise ValueError("multi-axis sharding on a strict sub-mesh requires mesh_dim_names on the DeviceMesh")


def _box_empty(box: tuple[tuple[int, int], ...]) -> bool:
    return any(b <= a for a, b in box)


def _box_shape(box: tuple[tuple[int, int], ...]) -> tuple[int, ...]:
    return tuple(b - a for a, b in box)


def _box_slice(box: tuple[tuple[int, int], ...]) -> tuple[slice, ...]:
    return tuple(slice(a, b) for a, b in box)


def _slice_intervals(intervals: Sequence[tuple[int, int]], start: int, end: int) -> list[tuple[int, int]]:
    """Slice local coordinate range `[start, end)` out of ordered global `[a, b)` intervals."""
    out: list[tuple[int, int]] = []
    pos = 0
    for a, b in intervals:
        length = b - a
        lo = max(start, pos)
        hi = min(end, pos + length)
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
    chunk_size = math.ceil(total / num_chunks) if total > 0 else 0
    return [
        _slice_intervals(intervals, min(total, i * chunk_size), min(total, (i + 1) * chunk_size))
        for i in range(num_chunks)
    ]


def _apply_placement_intervals(
    intervals: Sequence[tuple[int, int]], placement: Any, num_chunks: int, coord: int
) -> list[tuple[int, int]]:
    """Apply `Shard` or `_StridedShard` to an axis's global `[a, b)` intervals for mesh coordinate `coord`."""
    if isinstance(placement, _StridedShard):
        sf = int(placement.split_factor)
        first = _chunk_intervals(intervals, sf)
        second = [_chunk_intervals(piece, num_chunks) for piece in first]
        merged: list[tuple[int, int]] = []
        for j in range(sf):
            for a, b in second[j][coord]:
                if merged and merged[-1][1] == a:
                    merged[-1] = (merged[-1][0], b)
                else:
                    merged.append((a, b))
        return merged
    return _chunk_intervals(intervals, num_chunks)[coord]


@dataclass(frozen=True, slots=True)
class Layout:
    """Exact shard geometry of a plain `Tensor` or `DTensor` on any PyTorch `DeviceMesh`."""

    shape: tuple[int, ...]
    boxes: tuple[tuple[tuple[int, int], ...], ...]
    holders: tuple[tuple[int, ...], ...]
    coords: dict[int, tuple[int, ...]]
    index: int
    shard_groups: tuple[str, ...] = ()
    dim0_groups: tuple[str, ...] = ()
    shard_tensor_dims: tuple[int, ...] = ()
    axis_ranges: tuple[tuple[tuple[int, int], ...], ...] = ()
    mesh_ranks: tuple[int, ...] = ()
    mesh_group: str | None = None
    shard_flat_group: str | None = None
    has_strided: bool = False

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
    def shard_group(self) -> str | None:
        return self.shard_flat_group

    @property
    def replicated(self) -> bool:
        return len(self.boxes) == 1

    @property
    def contiguous_offset(self) -> int | None:
        """Exact global linear element offset if this shard is contiguous in global row-major order,
        else `None` (signals non-leading sharding like `Shard(1)` or 2D `(Shard(0), Shard(1))`)."""
        if self.replicated or not self.shape:
            return 0
        if self.shard_tensor_dims == (0,):
            return self.local_box[0][0] * math.prod(self.shape[1:])
        return None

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
        mg = dist.group.WORLD.group_name if dist.is_initialized() else None
        return Layout(
            shape=shape,
            boxes=(full_box,),
            holders=(w_ranks,),
            coords={r: () for r in w_ranks},
            index=0,
            mesh_ranks=w_ranks,
            mesh_group=mg,
        )
    mesh = param.device_mesh
    ranks = mesh.mesh
    mesh_ranks = tuple(int(r) for r in ranks.flatten().tolist())
    placements = tuple(param.placements)
    if not all(is_shard(p) or isinstance(p, Replicate) for p in placements):
        raise ValueError(f"unsupported placements {placements}: expected Shard, _StridedShard, or Replicate")
    shard_mesh_dims = tuple(m_dim for m_dim, p in enumerate(placements) if is_shard(p))
    mesh_group = _flat_group_name(mesh)
    if not shard_mesh_dims:
        return Layout(
            shape=shape,
            boxes=(full_box,),
            holders=(mesh_ranks,),
            coords={r: () for r in mesh_ranks},
            index=0,
            mesh_ranks=mesh_ranks,
            mesh_group=mesh_group,
        )
    mesh_tensor_dims = tuple(placements[m_dim].dim for m_dim in shard_mesh_dims)
    if any(td < 0 or td >= len(shape) for td in mesh_tensor_dims):
        raise ValueError(f"unsupported Shard placements {placements} for shape {shape}")
    shard_tensor_dims = tuple(dict.fromkeys(mesh_tensor_dims))
    has_strided = any(isinstance(placements[m_dim], _StridedShard) for m_dim in shard_mesh_dims)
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
    if not has_strided and len(shard_mesh_dims) == len(shard_tensor_dims):
        axis_ranges: tuple[tuple[tuple[int, int], ...], ...] = tuple(
            tuple(
                (
                    min(shape[t_dim], i * math.ceil(shape[t_dim] / ranks.shape[m_dim])),
                    min(shape[t_dim], (i + 1) * math.ceil(shape[t_dim] / ranks.shape[m_dim])),
                )
                for i in range(ranks.shape[m_dim])
            )
            for m_dim, t_dim in zip(shard_mesh_dims, shard_tensor_dims)
        )
    else:
        axis_ranges = ()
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
    shard_groups = tuple(mesh.get_group(d).group_name for d in shard_mesh_dims)
    dim0_groups = tuple(sg for m_dim, sg in zip(shard_mesh_dims, shard_groups) if placements[m_dim].dim == 0)
    shard_flat_group = _submesh_flat_group_name(mesh, shard_mesh_dims)
    return Layout(
        shape=shape,
        boxes=tuple(boxes_list),
        holders=tuple(holders_list),
        coords=coords,
        index=index,
        shard_groups=shard_groups,
        dim0_groups=dim0_groups,
        shard_tensor_dims=shard_tensor_dims,
        axis_ranges=axis_ranges,
        mesh_ranks=mesh_ranks,
        mesh_group=mesh_group,
        shard_flat_group=shard_flat_group,
        has_strided=has_strided,
    )


def owners(costs: Sequence[int], world_size: int) -> list[int]:
    loads = [0] * world_size
    result = [0] * len(costs)
    for i in sorted(range(len(costs)), key=lambda i: (-costs[i], i)):
        result[i] = min(range(world_size), key=lambda r: (loads[r], r))
        loads[result[i]] += costs[i]
    return result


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
    pending: Tensor,
    recv_specs: Sequence[Sequence[tuple[object, tuple[int, ...]]]],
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
    pending, specs = _exchange_start(send_buckets, recv_specs, dtype, group, device)
    return _exchange_finish(pending, specs)


def _reassemble(lay: Layout, pieces: Sequence[Tensor | None]) -> Tensor:
    """Reassemble a full tensor of shape `lay.shape` from per-shard pieces via functional `torch.cat`."""
    if lay.replicated or not lay.shard_tensor_dims:
        piece = pieces[0]
        assert piece is not None
        return piece.view(lay.shape)
    live = [(lay.boxes[s], p) for s, p in enumerate(pieces) if p is not None]
    if len(live) == 1:
        return live[0][1].view(lay.shape)
    live.sort(key=lambda item: tuple(item[0][td][0] for td in lay.shard_tensor_dims))
    if len(lay.shard_tensor_dims) == 1:
        return torch.cat([p for _, p in live], dim=lay.shard_tensor_dims[0])
    # Multi-axis sharding (e.g. 2D FSDP+TP): fold sorted non-empty pieces from innermost to outermost axis.
    counts = [len({box[td][0] for box, _ in live}) for td in lay.shard_tensor_dims]
    cur = [p for _, p in live]
    for t_dim, k in zip(reversed(lay.shard_tensor_dims), reversed(counts)):
        if k > 1:
            cur = [torch.cat(cur[i : i + k], dim=t_dim) for i in range(0, len(cur), k)]
    return cur[0]


class Exchange:
    """Owner-based cross-layer exchange: each whole leaf is gathered to one owner rank via
    `all_to_all_single` (grouped deterministically by dtype) and its update is scattered back.
    Communication stays strictly inside `(group, members)`."""

    def __init__(
        self,
        layouts: Sequence[Layout],
        leaf_owners: Sequence[int],
        *,
        group: str | None = None,
        members: Sequence[int] | None = None,
    ) -> None:
        self.layouts = tuple(layouts)
        self.owners = tuple(leaf_owners)
        self.rank = rank()
        self.world = world()
        if members is not None:
            self.members = tuple(members)
        elif self.layouts and self.layouts[0].mesh_ranks:
            self.members = self.layouts[0].mesh_ranks
        else:
            self.members = tuple(range(self.world))
        self.pos = {r: i for i, r in enumerate(self.members)}
        self.my_pos = self.pos[self.rank]
        if group is not None:
            self.group: str | None = group
        elif self.layouts and self.layouts[0].mesh_group is not None:
            self.group = self.layouts[0].mesh_group
        else:
            self.group = dist.group.WORLD.group_name if dist.is_initialized() else None
        pull: dict[tuple[int, int], list[tuple[int, int]]] = {}
        push: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for leaf, (lay, owner) in enumerate(zip(self.layouts, self.owners)):
            for shard, (holders, box) in enumerate(zip(lay.holders, lay.boxes)):
                if _box_empty(box):
                    continue
                source = lay.source(shard, owner)
                if source != owner:
                    pull.setdefault((self.pos[source], self.pos[owner]), []).append((leaf, shard))
                for holder in holders:
                    if holder != owner and holder in self.pos:
                        push.setdefault((self.pos[owner], self.pos[holder]), []).append((leaf, shard))
        self.pull = self._table(pull)
        self.push = self._table(push)

    def _shape(self, leaf: int, shard: int) -> tuple[int, ...]:
        return _box_shape(self.layouts[leaf].boxes[shard])

    def _table(
        self, routes: dict[tuple[int, int], list[tuple[int, int]]]
    ) -> tuple[list[list[tuple[int, int]]], list[list[tuple[int, int]]], bool]:
        n = len(self.members)
        send = [routes.get((self.my_pos, d), []) for d in range(n)]
        recv = [routes.get((s, self.my_pos), []) for s in range(n)]
        return (send, recv, bool(routes))

    def _exchange_async(
        self,
        piece: Callable[[int, int], Tensor],
        dtypes: Sequence[torch.dtype],
        device: torch.device,
        table: tuple[list[list[tuple[int, int]]], list[list[tuple[int, int]]], bool],
    ) -> list[tuple[Tensor, list[list[tuple[object, tuple[int, ...]]]]]]:
        send, recv, live = table
        if not live or self.group is None:
            return []
        pending = []
        # Group exchanges deterministically by dtype so mixed-dtype groups issue one collective per dtype.
        # Every rank participates in every dtype present in `dtypes` to prevent cross-rank deadlocks.
        for dtype in sorted(set(dtypes), key=str):
            send_d = [
                [((leaf, shard), piece(leaf, shard)) for leaf, shard in bucket if dtypes[leaf] == dtype]
                for bucket in send
            ]
            recv_d = [
                [((leaf, shard), self._shape(leaf, shard)) for leaf, shard in bucket if dtypes[leaf] == dtype]
                for bucket in recv
            ]
            pending.append(_exchange_start(send_d, recv_d, dtype, self.group, device))
        return pending

    @staticmethod
    def _exchange_wait(
        pending: Sequence[tuple[Tensor, Sequence[Sequence[tuple[object, tuple[int, ...]]]]]],
    ) -> dict[object, Tensor]:
        out: dict[object, Tensor] = {}
        for buf, specs in pending:
            out.update(_exchange_finish(buf, specs))
        return out

    def gather_async(self, locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None) -> tuple[Any, ...]:
        """Launch non-blocking `all_to_all_single` collectives; complete with `finish_gather`."""
        dt = [t.dtype for t in locals] if dtypes is None else list(dtypes)
        pending = self._exchange_async(lambda leaf, shard: locals[leaf], dt, locals[0].device, self.pull)
        return (locals, dt, pending)

    def finish_gather(self, handle: tuple[Any, ...]) -> list[Tensor | None]:
        """Wait on `gather_async` and assemble full leaves (exact `lay.shape`) on their owners, None elsewhere."""
        locals, dtypes, pending = handle
        received = self._exchange_wait(pending)
        fulls: list[Tensor | None] = []
        for leaf, (lay, owner) in enumerate(zip(self.layouts, self.owners)):
            if owner != self.rank:
                fulls.append(None)
                continue
            pieces: list[Tensor | None] = []
            for shard, box in enumerate(lay.boxes):
                if _box_empty(box):
                    pieces.append(None)
                elif shard == lay.index:
                    pieces.append(locals[leaf].to(dtypes[leaf]).view(_box_shape(box)))
                else:
                    pieces.append(received[(leaf, shard)])
            fulls.append(_reassemble(lay, pieces))
        return fulls

    def gather(self, locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None) -> list[Tensor | None]:
        """Local shards in; full leaves out on their owners, None elsewhere."""
        return self.finish_gather(self.gather_async(locals, dtypes))

    def scatter(
        self, fulls: Sequence[Tensor | None], locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None
    ) -> list[Tensor]:
        """Full leaves in on their owners; each rank's own shard out, shaped like `locals` with `dtypes`."""
        dtypes = [t.dtype for t in locals] if dtypes is None else list(dtypes)
        device = locals[0].device
        pending = self._exchange_async(
            lambda leaf, shard: fulls[leaf][_box_slice(self.layouts[leaf].boxes[shard])],  # type: ignore[index]
            dtypes,
            device,
            self.push,
        )
        received = self._exchange_wait(pending)
        shards: list[Tensor] = []
        for leaf, (lay, owner) in enumerate(zip(self.layouts, self.owners)):
            if _box_empty(lay.local_box):
                shards.append(torch.empty(locals[leaf].shape, dtype=dtypes[leaf], device=device))
            elif owner == self.rank:
                full = fulls[leaf]
                assert full is not None
                shards.append(full[lay.local_slice].contiguous().to(dtypes[leaf]).view(locals[leaf].shape))
            else:
                shards.append(received[(leaf, lay.index)].view(locals[leaf].shape))
        return shards


class _GroupedExchange:
    """Partitions leaves by communication domain `(group_name, members)` and delegates each domain
    to one `Exchange`, keeping single-domain models at one collective and supporting heterogeneous
    sub-meshes cleanly."""

    def __init__(
        self,
        layouts: Sequence[Layout],
        leaf_owners: Sequence[int],
        domain_fn: Callable[[Layout, int], tuple[str | None, tuple[int, ...]] | None],
    ) -> None:
        self.layouts = tuple(layouts)
        self.owners = tuple(leaf_owners)
        self.rank = rank()
        self._local_only: list[int] = []
        grouped: dict[tuple[str, tuple[int, ...]], list[int]] = {}
        for i, lay in enumerate(self.layouts):
            dom = domain_fn(lay, self.rank)
            if dom is None or dom[0] is None or len(dom[1]) <= 1:
                self._local_only.append(i)
            else:
                grouped.setdefault((dom[0], dom[1]), []).append(i)
        self._groups: list[tuple[list[int], Exchange]] = []
        # Launch larger meshes before disjoint smaller sub-meshes so mixed 1D+2D models never invert collective order.
        for grp, members in sorted(grouped, key=lambda item: (-len(item[1]), item[1], item[0])):
            idxs = grouped[(grp, members)]
            sub_layouts = [self.layouts[i] for i in idxs]
            sub_owners = [self.owners[i] for i in idxs]
            self._groups.append((idxs, Exchange(sub_layouts, sub_owners, group=grp, members=members)))

    def gather_async(self, locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None) -> tuple[Any, ...]:
        dt = [t.dtype for t in locals] if dtypes is None else list(dtypes)
        handles = [
            (idxs, ex, ex.gather_async([locals[i] for i in idxs], [dt[i] for i in idxs])) for idxs, ex in self._groups
        ]
        return (locals, dt, handles)

    def finish_gather(self, handle: tuple[Any, ...]) -> list[Tensor | None]:
        locals, dt, handles = handle
        out: list[Tensor | None] = [None] * len(self.layouts)
        for i in self._local_only:
            out[i] = locals[i].to(dt[i]).view(self.layouts[i].shape)
        for idxs, ex, sub_h in handles:
            for i, full in zip(idxs, ex.finish_gather(sub_h)):
                out[i] = full
        return out

    def gather(self, locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None) -> list[Tensor | None]:
        return self.finish_gather(self.gather_async(locals, dtypes))

    def scatter(
        self, fulls: Sequence[Tensor | None], locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None
    ) -> list[Tensor]:
        dtypes = [t.dtype for t in locals] if dtypes is None else list(dtypes)
        out: list[Tensor | None] = [None] * len(self.layouts)
        for i in self._local_only:
            full = fulls[i]
            assert full is not None
            out[i] = full.to(dtypes[i]).view(locals[i].shape)
        for idxs, ex in self._groups:
            sub = ex.scatter(
                [fulls[i] for i in idxs],
                [locals[i] for i in idxs],
                [dtypes[i] for i in idxs],
            )
            for i, shard in zip(idxs, sub):
                out[i] = shard
        return out  # type: ignore[return-value]


class WorldExchange(_GroupedExchange):
    """Mesh-wide cross-layer exchange (`cross_layer_sharding="world"` / `True`): balances whole leaves
    across each parameter's full `DeviceMesh` (single `Exchange` when all leaves share one mesh)."""

    def __init__(self, layouts: Sequence[Layout], leaf_owners: Sequence[int]) -> None:
        super().__init__(layouts, leaf_owners, lambda lay, _r: (lay.mesh_group, lay.mesh_ranks))


class ShardExchange(_GroupedExchange):
    """Shard-group-scoped cross-layer exchange (`cross_layer_sharding="shard"`, default): balances whole
    leaves strictly within each parameter's shard group, avoiding inter-replica communication under HSDP."""

    def __init__(self, layouts: Sequence[Layout], leaf_owners: Sequence[int]) -> None:
        super().__init__(
            layouts,
            leaf_owners,
            lambda lay, r: (
                None
                if (lay.replicated or lay.shard_flat_group is None)
                else (lay.shard_flat_group, lay.group_members(r))
            ),
        )


class AllGatherExchange:
    """Replicated whole-leaf exchange (`cross_layer_sharding=False`): every rank gathers every leaf
    along its sharded mesh dims (handling uneven/empty shards by padding), computes locally, and
    slices back its own shard on scatter."""

    def __init__(self, layouts: Sequence[Layout]) -> None:
        self.layouts = tuple(layouts)

    def gather_async(self, locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None) -> tuple[Any, ...]:
        dt = [t.dtype for t in locals] if dtypes is None else list(dtypes)
        fulls: list[Tensor | None] = [None] * len(self.layouts)
        packed_dim0: dict[tuple[str, torch.dtype], list[int]] = {}
        general: list[int] = []
        for leaf, lay in enumerate(self.layouts):
            if lay.replicated or not lay.shard_groups:
                fulls[leaf] = locals[leaf].to(dt[leaf]).view(lay.shape)
            elif lay.shard_tensor_dims == (0,) and len(lay.shard_groups) == 1 and not lay.has_strided:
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
            n_shards = len(self.layouts[idxs[0]].axis_ranges[0])
            pending.append((all_gather_tensor(packed, 0, sg), n_shards, meta))
        return (fulls, pending, general, locals, dt)

    def finish_gather(self, handle: tuple[Any, ...]) -> list[Tensor]:
        fulls, pending, general, locals, dt = handle
        for buf, n_shards, meta in pending:
            gathered = wait_tensor(buf).view(n_shards, -1)
            offset = 0
            for leaf, lay, shard_shape, size in meta:
                chunks = gathered[:, offset : offset + size].reshape(n_shards, *shard_shape)
                fulls[leaf] = chunks.reshape(-1, *shard_shape[1:])[: lay.shape[0]].view(lay.shape)
                offset += size
        for leaf in general:
            lay = self.layouts[leaf]
            x = locals[leaf].to(dt[leaf])
            if lay.axis_ranges:
                for t_dim, rngs, sg in zip(lay.shard_tensor_dims, lay.axis_ranges, lay.shard_groups):
                    max_len = max(b - a for a, b in rngs)
                    moved = x.movedim(t_dim, 0).contiguous()
                    if moved.shape[0] < max_len:
                        moved = torch.cat([moved, moved.new_zeros((max_len - moved.shape[0], *moved.shape[1:]))], dim=0)
                    gathered = wait_tensor(all_gather_tensor(moved, 0, sg))[: lay.shape[t_dim]]
                    x = gathered.movedim(0, t_dim).contiguous()
                fulls[leaf] = x.view(lay.shape)
            else:
                assert lay.shard_flat_group is not None
                max_numel = max(math.prod(_box_shape(b)) for b in lay.boxes)
                flat = x.reshape(-1)
                if flat.numel() < max_numel:
                    flat = torch.cat([flat, flat.new_zeros(max_numel - flat.numel())], dim=0)
                gathered = wait_tensor(all_gather_tensor(flat, 0, lay.shard_flat_group)).view(len(lay.boxes), max_numel)
                pieces: list[Tensor | None] = [
                    None if _box_empty(b) else gathered[s, : math.prod(_box_shape(b))].view(_box_shape(b))
                    for s, b in enumerate(lay.boxes)
                ]
                fulls[leaf] = _reassemble(lay, pieces)
        return fulls  # type: ignore[return-value]

    def gather(self, locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None) -> list[Tensor]:
        return self.finish_gather(self.gather_async(locals, dtypes))

    def scatter(
        self, fulls: Sequence[Tensor], locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None
    ) -> list[Tensor]:
        dtypes = [t.dtype for t in locals] if dtypes is None else list(dtypes)
        shards: list[Tensor] = []
        for leaf, lay in enumerate(self.layouts):
            if _box_empty(lay.local_box):
                shards.append(torch.empty(locals[leaf].shape, dtype=dtypes[leaf], device=locals[leaf].device))
            else:
                shards.append(fulls[leaf][lay.local_slice].contiguous().to(dtypes[leaf]).view(locals[leaf].shape))
        return shards
