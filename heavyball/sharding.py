"""Whole leaves travel from the ranks holding their shards to one owner rank and their updates travel
back: a whole-leaf optimizer is sharded across layers instead of within them. Tables are static, so
`gather` and `scatter` trace into the caller's compiled graph."""

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed._functional_collectives import all_gather_tensor, all_to_all_single, wait_tensor
from torch.distributed.tensor import DTensor, Replicate, Shard


def world() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


@dataclass(frozen=True, slots=True)
class Layout:
    shape: tuple[int, ...]
    ranges: tuple[tuple[int, int], ...]
    holders: tuple[tuple[int, ...], ...]
    coords: dict[int, tuple[int, ...]]
    index: int
    shard_group: str | None = None

    @property
    def rows(self) -> tuple[int, int]:
        return self.ranges[self.index]

    @property
    def replicated(self) -> bool:
        return len(self.ranges) == 1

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
    shape = tuple(param.shape) or (1,)
    if not isinstance(param, DTensor):
        return Layout(shape, ((0, shape[0]),), (tuple(range(world())),), {r: () for r in range(world())}, 0)
    placements = tuple(param.placements)
    if all(isinstance(p, Replicate) for p in placements):
        ranks = param.device_mesh.mesh
        if sorted(ranks.flatten().tolist()) != list(range(world())):
            raise ValueError("the device mesh must span the world")
        return Layout(shape, ((0, shape[0]),), (tuple(range(world())),), {r: () for r in range(world())}, 0)
    dims = [i for i, p in enumerate(placements) if isinstance(p, Shard)]
    if len(dims) != 1 or placements[dims[0]].dim != 0 or not all(isinstance(p, (Shard, Replicate)) for p in placements):
        raise ValueError(f"unsupported placements {placements}: one Shard(0) with Replicate elsewhere")
    ranks = param.device_mesh.mesh
    if sorted(ranks.flatten().tolist()) != list(range(world())):
        raise ValueError("the device mesh must span the world")
    dim = dims[0]
    chunk = math.ceil(shape[0] / ranks.shape[dim])
    ranges = tuple((min(shape[0], i * chunk), min(shape[0], (i + 1) * chunk)) for i in range(ranks.shape[dim]))
    holders = tuple(tuple(ranks.movedim(dim, 0)[i].flatten().tolist()) for i in range(ranks.shape[dim]))
    coords = {
        int(ranks[idx]): tuple(c for d, c in enumerate(idx) if d != dim)
        for idx in itertools.product(*map(range, ranks.shape))
    }
    index = param.device_mesh.get_coordinate()[dim]
    if param.to_local().shape[0] != ranges[index][1] - ranges[index][0]:
        raise ValueError("local shard rows differ from the Shard(0) chunking")
    shard_group = param.device_mesh.get_group(dim).group_name
    return Layout(shape, ranges, holders, coords, index, shard_group)


def owners(costs: Sequence[int], world_size: int) -> list[int]:
    loads = [0] * world_size
    result = [0] * len(costs)
    for i in sorted(range(len(costs)), key=lambda i: (-costs[i], i)):
        result[i] = min(range(world_size), key=lambda r: (loads[r], r))
        loads[result[i]] += costs[i]
    return result


def exchange_tensors(
    send_buckets: Sequence[Sequence[tuple[object, Tensor]]],
    recv_specs: Sequence[Sequence[tuple[object, tuple[int, ...]]]],
    dtype: torch.dtype,
    group: str,
    device: torch.device,
) -> dict[object, Tensor]:
    """Pack and transfer arbitrary tensor pieces across `group` in one `all_to_all_single` call."""
    in_splits = [sum(t.numel() for _, t in bucket) for bucket in send_buckets]
    out_splits = [sum(math.prod(shape) for _, shape in bucket) for bucket in recv_specs]
    flat = [t.to(dtype).reshape(-1) for bucket in send_buckets for _, t in bucket]
    payload = flat[0] if len(flat) == 1 else (torch.cat(flat) if flat else torch.empty(0, dtype=dtype, device=device))
    received = wait_tensor(all_to_all_single(payload, out_splits, in_splits, group))
    out: dict[object, Tensor] = {}
    offset = 0
    for bucket in recv_specs:
        for key, shape in bucket:
            n = math.prod(shape)
            out[key] = received[offset : offset + n].view(shape)
            offset += n
    return out


class Exchange:
    """Owner-based cross-layer exchange: each whole leaf is gathered to one owner rank via
    `all_to_all_single` (grouped deterministically by dtype) and its update is scattered back.
    When `group` and `members` are given, communication stays strictly inside those ranks."""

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
        self.members = tuple(range(self.world)) if members is None else tuple(members)
        self.pos = {r: i for i, r in enumerate(self.members)}
        self.my_pos = self.pos[self.rank]
        if group is not None:
            self.group: str | None = group
        else:
            self.group = dist.group.WORLD.group_name if dist.is_initialized() else None
        pull: dict[tuple[int, int], list[tuple[int, int]]] = {}
        push: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for leaf, (lay, owner) in enumerate(zip(self.layouts, self.owners)):
            for shard, (holders, (start, stop)) in enumerate(zip(lay.holders, lay.ranges)):
                if stop == start:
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
        lay = self.layouts[leaf]
        return (lay.ranges[shard][1] - lay.ranges[shard][0], *lay.shape[1:])

    def _table(
        self, routes: dict[tuple[int, int], list[tuple[int, int]]]
    ) -> tuple[list[list[tuple[int, int]]], list[list[tuple[int, int]]], bool]:
        n = len(self.members)
        send = [routes.get((self.my_pos, d), []) for d in range(n)]
        recv = [routes.get((s, self.my_pos), []) for s in range(n)]
        return (send, recv, bool(routes))

    def _exchange(
        self,
        piece: Callable[[int, int], Tensor],
        dtypes: Sequence[torch.dtype],
        device: torch.device,
        table: tuple[list[list[tuple[int, int]]], list[list[tuple[int, int]]], bool],
    ) -> dict[object, Tensor]:
        send, recv, live = table
        if not live or self.group is None:
            return {}
        out: dict[object, Tensor] = {}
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
            out.update(exchange_tensors(send_d, recv_d, dtype, self.group, device))
        return out

    def gather(self, locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None) -> list[Tensor | None]:
        """Local shards in; full leaves out on their owners, None elsewhere."""
        dtypes = [t.dtype for t in locals] if dtypes is None else list(dtypes)
        device = locals[0].device
        received = self._exchange(lambda leaf, shard: locals[leaf], dtypes, device, self.pull)
        fulls: list[Tensor | None] = []
        for leaf, (lay, owner) in enumerate(zip(self.layouts, self.owners)):
            if owner != self.rank:
                fulls.append(None)
                continue
            pieces = [
                locals[leaf].to(dtypes[leaf]) if shard == lay.index else received[(leaf, shard)]
                for shard, (a, b) in enumerate(lay.ranges)
                if b > a
            ]
            fulls.append(pieces[0] if len(pieces) == 1 else torch.cat(pieces))
        return fulls

    def scatter(
        self, fulls: Sequence[Tensor | None], locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None
    ) -> list[Tensor]:
        """Full leaves in on their owners; each rank's own shard out, shaped like `locals` with `dtypes`."""
        dtypes = [t.dtype for t in locals] if dtypes is None else list(dtypes)
        device = locals[0].device
        received = self._exchange(
            lambda leaf, shard: fulls[leaf][slice(*self.layouts[leaf].ranges[shard])], dtypes, device, self.push
        )
        shards: list[Tensor] = []
        for leaf, (lay, owner) in enumerate(zip(self.layouts, self.owners)):
            a, b = lay.rows
            if owner == self.rank:
                shards.append(fulls[leaf][a:b].to(dtypes[leaf]))
            elif b > a:
                shards.append(received[(leaf, lay.index)])
            else:
                shards.append(torch.empty(locals[leaf].shape, dtype=dtypes[leaf], device=device))
        return shards


class ShardExchange:
    """Shard-group-scoped cross-layer exchange (`cross_layer_sharding="shard"`): balances whole leaves
    strictly within each parameter's `shard_group`, avoiding inter-replica communication under HSDP."""

    def __init__(self, layouts: Sequence[Layout], leaf_owners: Sequence[int]) -> None:
        self.layouts = tuple(layouts)
        self.owners = tuple(leaf_owners)
        self.rank = rank()
        self._replicated: list[int] = []
        grouped: dict[str, list[int]] = {}
        for i, lay in enumerate(self.layouts):
            if lay.replicated or lay.shard_group is None:
                self._replicated.append(i)
            else:
                grouped.setdefault(lay.shard_group, []).append(i)
        self._groups: list[tuple[list[int], Exchange]] = []
        for sg in sorted(grouped):
            idxs = grouped[sg]
            sub_layouts = [self.layouts[i] for i in idxs]
            sub_owners = [self.owners[i] for i in idxs]
            members = sub_layouts[0].group_members(self.rank)
            self._groups.append((idxs, Exchange(sub_layouts, sub_owners, group=sg, members=members)))

    def gather(self, locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None) -> list[Tensor | None]:
        dtypes = [t.dtype for t in locals] if dtypes is None else list(dtypes)
        out: list[Tensor | None] = [None] * len(self.layouts)
        for i in self._replicated:
            out[i] = locals[i].to(dtypes[i])
        for idxs, ex in self._groups:
            sub = ex.gather([locals[i] for i in idxs], [dtypes[i] for i in idxs])
            for i, full in zip(idxs, sub):
                out[i] = full
        return out

    def scatter(
        self, fulls: Sequence[Tensor | None], locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None
    ) -> list[Tensor]:
        dtypes = [t.dtype for t in locals] if dtypes is None else list(dtypes)
        out: list[Tensor | None] = [None] * len(self.layouts)
        for i in self._replicated:
            out[i] = fulls[i].to(dtypes[i])
        for idxs, ex in self._groups:
            sub = ex.scatter(
                [fulls[i] for i in idxs],
                [locals[i] for i in idxs],
                [dtypes[i] for i in idxs],
            )
            for i, shard in zip(idxs, sub):
                out[i] = shard
        return out  # type: ignore[return-value]


class AllGatherExchange:
    """Replicated whole-leaf exchange (`cross_layer_sharding=False`): every rank gathers every leaf
    along its shard group (handling uneven/empty shards by padding), computes locally, and slices
    back its own rows on scatter."""

    def __init__(self, layouts: Sequence[Layout]) -> None:
        self.layouts = tuple(layouts)

    def gather(self, locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None) -> list[Tensor]:
        dtypes = [t.dtype for t in locals] if dtypes is None else list(dtypes)
        fulls: list[Tensor] = []
        for leaf, lay in enumerate(self.layouts):
            x = locals[leaf].to(dtypes[leaf])
            if lay.replicated or lay.shard_group is None:
                fulls.append(x)
                continue
            max_rows = max(b - a for a, b in lay.ranges)
            cur_rows = x.shape[0]
            if cur_rows < max_rows:
                pad = x.new_zeros((max_rows - cur_rows, *x.shape[1:]))
                padded = torch.cat([x, pad], dim=0)
            else:
                padded = x
            gathered = wait_tensor(all_gather_tensor(padded, 0, lay.shard_group))
            fulls.append(gathered[: lay.shape[0]])
        return fulls

    def scatter(
        self, fulls: Sequence[Tensor], locals: Sequence[Tensor], dtypes: Sequence[torch.dtype] | None = None
    ) -> list[Tensor]:
        dtypes = [t.dtype for t in locals] if dtypes is None else list(dtypes)
        shards: list[Tensor] = []
        for leaf, lay in enumerate(self.layouts):
            a, b = lay.rows
            if b > a:
                shards.append(fulls[leaf][a:b].to(dtypes[leaf]))
            else:
                shards.append(torch.empty(locals[leaf].shape, dtype=dtypes[leaf], device=locals[leaf].device))
        return shards
