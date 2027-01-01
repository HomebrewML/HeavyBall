"""4-GPU distributed verification gates for HeavyBall 4 Elegance Phase 2 fixes.

Run with:
    torchrun --standalone --nproc_per_node=4 heavyball/tests/test_elegance_phase2_dist.py
"""

import faulthandler
import os
import sys
import time
import traceback

import torch
import torch.distributed as dist
from torch import nn
from torch._dynamo.utils import counters
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

import heavyball
import heavyball.optimizer as hb_opt
import heavyball.sharding as hb_sharding
from heavyball.optimizer import _dither_bits, _rounding_scope, _spec_matches, _spec_of
from heavyball.stats import observe

RESULTS: list[bool] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    flag = torch.tensor([int(bool(ok))], device="cuda")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    passed = bool(flag.item())
    RESULTS.append(passed)
    if dist.get_rank() == 0:
        suffix = f" ({detail})" if detail else ""
        print(f"{'PASS' if passed else 'FAIL'} {name}{suffix}", flush=True)


def alone(fn):
    saved = hb_sharding.world, hb_sharding.rank, hb_opt.world, hb_opt.rank
    hb_sharding.world = hb_opt.world = lambda: 1
    hb_sharding.rank = hb_opt.rank = lambda: 0
    try:
        return fn()
    finally:
        hb_sharding.world, hb_sharding.rank, hb_opt.world, hb_opt.rank = saved


def _max_global_err(val: float) -> float:
    t = torch.tensor([val], dtype=torch.float64, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def test_sam_pp_2x2() -> None:
    mesh_2d = init_device_mesh("cuda", (2, 2), mesh_dim_names=("pp", "tp"))
    pp_idx = mesh_2d.get_local_rank("pp")
    tp_mesh = mesh_2d["tp"]
    pp_pg = mesh_2d["pp"].get_group()
    all_ok = True
    details = []
    for dt in (torch.float32, torch.float64):
        torch.manual_seed(10 + pp_idx)
        w0_full = torch.arange(1, 33, device="cuda", dtype=dt).view(8, 4) / 32.0
        w1_full = torch.arange(1, 33, device="cuda", dtype=dt).view(8, 4) / 16.0
        # Deliberately asymmetric stage gradient norms (stage 1 >> stage 0) so missing PP reduction explodes error.
        g0_full = torch.full((8, 4), 0.1, device="cuda", dtype=dt)
        g1_full = torch.full((8, 4), 1.0, device="cuda", dtype=dt)
        w_full = w0_full if pp_idx == 0 else w1_full
        g_full = g0_full if pp_idx == 0 else g1_full

        p_dt = nn.Parameter(distribute_tensor(w_full, tp_mesh, [Shard(0)]))
        base_local = p_dt.to_local().detach().clone()
        ball = 0.1
        sam = heavyball.SAM(
            heavyball.SGD([p_dt], lr=0.0, beta=0.0, weight_decay=0.0),
            ball=ball,
            adaptive=False,
            normalizer="global",
            process_group=pp_pg,
        )
        exact_global_norm = math_global_norm(g0_full, g1_full)
        expected_delta_local = (
            distribute_tensor(g_full, tp_mesh, [Shard(0)]).to_local().double() * (ball / (exact_global_norm + 1e-12))
        ).to(dt)
        call_i = 0
        rel_err_local = 1e9

        def _closure(_p=p_dt, _bl=base_local, _ed=expected_delta_local, _gf=g_full, _dt=dt) -> torch.Tensor:
            nonlocal call_i, rel_err_local
            call_i += 1
            if call_i == 2:
                actual_delta = _p.to_local().detach() - _bl
                rel_err_local = ((actual_delta.double() - _ed.double()).norm() / _ed.double().norm()).item()
            _p.grad = distribute_tensor(_gf, tp_mesh, [Shard(0)])
            return torch.zeros((), device="cuda", dtype=_dt)

        sam.step(_closure)
        s0_err = _max_global_err(rel_err_local if pp_idx == 0 else 0.0)
        s1_err = _max_global_err(rel_err_local if pp_idx == 1 else 0.0)
        all_ok &= s0_err < 1e-5 and s1_err < 1e-5
        details.append(f"{dt}:s0={s0_err:.2e},s1={s1_err:.2e}")
    check(
        "SAM 2x2 PP with process_group=mesh_2d['pp'].get_group() matches exact global norm", all_ok, " ".join(details)
    )


def math_global_norm(g0: torch.Tensor, g1: torch.Tensor) -> float:
    return float(torch.sqrt(g0.double().square().sum() + g1.double().square().sum()).item())


def test_sam_hsdp_2x2() -> None:
    mesh_hsdp = init_device_mesh("cuda", (2, 2), mesh_dim_names=("replicate", "shard"))
    all_ok = True
    details = []
    for dt in (torch.float32, torch.float64):
        torch.manual_seed(22)
        model = nn.Sequential(
            nn.Linear(8, 8, bias=False, device="cuda", dtype=dt),
            nn.Tanh(),
            nn.Linear(8, 4, bias=False, device="cuda", dtype=dt),
        )
        ref = nn.Sequential(
            nn.Linear(8, 8, bias=False, device="cuda", dtype=dt),
            nn.Tanh(),
            nn.Linear(8, 4, bias=False, device="cuda", dtype=dt),
        )
        ref.load_state_dict(model.state_dict())
        fully_shard(model, mesh=mesh_hsdp)
        x = torch.randn(4, 8, device="cuda", dtype=dt)
        ball = 0.1
        sam = heavyball.SAM(
            heavyball.SGD(model.parameters(), lr=0.0, beta=0.0, weight_decay=0.0),
            ball=ball,
            adaptive=False,
            normalizer="global",
            process_group=None,
        )
        ref(x).square().mean().backward()
        ref_sq = sum(p.grad.double().square().sum() for p in ref.parameters())
        ref_norm = float(ref_sq.sqrt().item())
        ref_deltas = {name: p.grad.double() * (ball / (ref_norm + 1e-12)) for name, p in ref.named_parameters()}
        base_full = {name: p.full_tensor().detach().clone() for name, p in model.named_parameters()}
        call_i = 0
        worst_rel = 0.0

        def _closure(_m=model, _bf=base_full, _rd=ref_deltas, _sam=sam, _x=x) -> torch.Tensor:
            nonlocal call_i, worst_rel
            call_i += 1
            if call_i == 2:
                for name, p in _m.named_parameters():
                    actual = p.full_tensor().detach().double() - _bf[name].double()
                    exp_d = _rd[name]
                    rel = ((actual - exp_d).norm() / exp_d.norm().clamp_min(1e-30)).item()
                    worst_rel = max(worst_rel, rel)
            _sam.zero_grad(set_to_none=True)
            loss = _m(_x).square().mean()
            loss.backward()
            return loss

        sam.step(_closure)
        max_rel = _max_global_err(worst_rel)
        all_ok &= max_rel < 1e-5
        details.append(f"{dt}:{max_rel:.2e}")
    check(
        "SAM HSDP 2x2 with process_group=None has exact shard norm (no replicate double-count)",
        all_ok,
        " ".join(details),
    )


def test_splus_load_state_dict_modal_ema() -> None:
    mesh = init_device_mesh("cuda", (4,), mesh_dim_names=("shard",))
    torch.manual_seed(33)
    model = nn.Sequential(nn.Linear(8, 8, bias=False, device="cuda", dtype=torch.float32))
    fully_shard(model, mesh=mesh)
    opt = heavyball.SPlus(model.parameters(), lr=1e-2)
    x = torch.randn(4, 8, device="cuda")
    for _ in range(2):
        model(x).square().mean().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    p = next(model.parameters())
    pre_eval_w = p.full_tensor().detach().clone()
    pre_eval_ema = opt.state[p]["ema"].full_tensor().detach().clone()
    opt.eval()
    eval_w = p.full_tensor().detach().clone()
    sd = opt.state_dict()
    no_pb = all("param_buffer" not in pstate for pstate in sd["state"].values())
    # Reload eval() state into a fresh FSDP2 model+optimizer and verify train()/eval() round-trip exactly.
    model2 = nn.Sequential(nn.Linear(8, 8, bias=False, device="cuda", dtype=torch.float32))
    with torch.no_grad():
        model2[0].weight.copy_(eval_w)
    fully_shard(model2, mesh=mesh)
    opt2 = heavyball.SPlus(model2.parameters(), lr=1e-2)
    opt2.load_state_dict(sd)
    p2 = next(model2.parameters())
    ema2 = opt2.state[p2].get("ema")
    is_dt = isinstance(ema2, DTensor)
    opt2.train()
    w_gap = _max_global_err((p2.full_tensor() - pre_eval_w).abs().max().item())
    ema_gap = _max_global_err((opt2.state[p2]["ema"].full_tensor() - pre_eval_ema).abs().max().item())
    opt2.eval()
    eval_gap = _max_global_err((p2.full_tensor() - eval_w).abs().max().item())
    fin = torch.isfinite(p2.full_tensor()).all().item()
    check(
        "SPlus eval() uses sharded ema (no param_buffer) and round-trips through load_state_dict across 4 ranks",
        no_pb and is_dt and w_gap < 1e-6 and ema_gap < 1e-6 and eval_gap < 1e-6 and fin,
        f"no_pb={no_pb} is_dt={is_dt} w_gap={w_gap:.2e} ema_gap={ema_gap:.2e} eval_gap={eval_gap:.2e} fin={fin}",
    )


def test_allgather_exchange_shard1_and_2d() -> None:
    mesh_1d = init_device_mesh("cuda", (4,), mesh_dim_names=("shard",))
    mesh_2d = init_device_mesh("cuda", (2, 2), mesh_dim_names=("r0", "r1"))
    all_ok = True
    details = []
    for label, mesh, placements in (
        ("Shard(1)", mesh_1d, [Shard(1)]),
        ("2D(Shard0,Shard1)", mesh_2d, [Shard(0), Shard(1)]),
    ):
        for opt_name, kw in (
            ("PSGDKron", dict(lr=1e-2, max_prob=1.0, min_prob=1.0, flat_start=1e9)),
            ("SOAP", dict(lr=1e-2, precondition_frequency=2)),
        ):
            cls = getattr(heavyball, opt_name)
            torch.manual_seed(44)
            w_list = [
                torch.randn(8, 12, device="cuda", dtype=torch.float64) * 0.1,
                torch.randn(16, 12, device="cuda", dtype=torch.float64) * 0.1,
            ]
            p_dist = [nn.Parameter(distribute_tensor(w, mesh, placements)) for w in w_list]
            p_ref = [nn.Parameter(w.clone()) for w in w_list]
            opt_d = cls(p_dist, **kw)
            opt_r = alone(lambda c=cls, pr=p_ref, k=kw: c(pr, **k))
            counters.clear()
            worst_gap = 0.0
            for s in range(4):
                torch.manual_seed(400 + s)
                gs = [torch.randn_like(w) * 0.05 for w in w_list]
                for pd, pr, g in zip(p_dist, p_ref, gs):
                    pd.grad = distribute_tensor(g, mesh, placements)
                    pr.grad = g.clone()
                opt_d.step()
                alone(opt_r.step)
                gap = max((pd.full_tensor() - pr).abs().max().item() for pd, pr in zip(p_dist, p_ref))
                worst_gap = max(worst_gap, gap)
            breaks = len(counters["graph_break"])
            max_gap = _max_global_err(worst_gap)
            cur_ok = max_gap < 1e-9 and breaks == 0
            all_ok &= cur_ok
            details.append(f"{label}/{opt_name}:gap={max_gap:.2e},brk={breaks}")
    check(
        "AllGatherExchange general path handles Shard(1) and 2D (Shard(0),Shard(1)) for PSGDKron/SOAP",
        all_ok,
        " ".join(details),
    )


def test_resolve_pg_mixed_mesh_raises() -> None:
    mesh_full = init_device_mesh("cuda", (4,))
    mesh_2d = init_device_mesh("cuda", (2, 2), mesh_dim_names=("a", "b"))
    sub_mesh = mesh_2d["b"]

    class _MixedMeshModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(4, 4, bias=False)
            self.l2 = nn.Linear(4, 4, bias=False)
            self.l1.weight = nn.Parameter(distribute_tensor(torch.randn(4, 4, device="cuda"), mesh_full, [Shard(0)]))
            self.l2.weight = nn.Parameter(distribute_tensor(torch.randn(4, 4, device="cuda"), sub_mesh, [Shard(0)]))

        def forward(self, x1: DTensor, x2: DTensor) -> torch.Tensor:
            return self.l1(x1).to_local().sum() + self.l2(x2).to_local().sum()

    model = _MixedMeshModel()
    x1 = distribute_tensor(torch.randn(4, 4, device="cuda"), mesh_full, [Replicate()])
    x2 = distribute_tensor(torch.randn(4, 4, device="cuda"), sub_mesh, [Replicate()])
    raised = False
    msg = ""
    try:
        with observe(model, snat=0.1, loss_reduction="sum"):
            model(x1, x2).backward()
    except ValueError as err:
        raised = "multiple DeviceMeshes" in str(err)
        msg = str(err)
    check("_resolve_pg loudly rejects leaves spanning disjoint DeviceMeshes", raised, msg[:80])


def test_psgd_lra_fsdp2_parity() -> None:
    mesh = init_device_mesh("cuda", (4,), mesh_dim_names=("shard",))
    torch.manual_seed(55)
    # 8 identical Linear(32, 32) layers -> 2 owned leaves per rank under world=4, so horizontal batching fires!
    model = nn.Sequential(*[nn.Linear(32, 32, bias=False, device="cuda", dtype=torch.float64) for _ in range(8)])
    ref = nn.Sequential(*[nn.Linear(32, 32, bias=False, device="cuda", dtype=torch.float64) for _ in range(8)])
    ref.load_state_dict(model.state_dict())
    fully_shard(model, mesh=mesh)
    kw = dict(lr=1e-3, rank=8, max_prob=1.0, min_prob=1.0, flat_start=1e9, weight_decay=0.0)
    opt = heavyball.PSGDLRA(model.parameters(), **kw)
    opt_r = alone(lambda: heavyball.PSGDLRA(ref.parameters(), **kw))

    captured_buckets: list[tuple[tuple[int, ...], ...]] = []
    real_gp = hb_opt._GroupPlan

    def _spy_gp(*args, **kwargs):
        if "buckets" in kwargs:
            captured_buckets.append(kwargs["buckets"])
        elif len(args) > 21:
            captured_buckets.append(args[21])
        return real_gp(*args, **kwargs)

    hb_opt._GroupPlan = _spy_gp
    try:
        counters.clear()
        worst_gap = 0.0
        for s in range(4):
            torch.manual_seed(600 + s)
            x = torch.randn(4, 32, device="cuda", dtype=torch.float64)
            model(x).square().mean().backward()
            ref(x).square().mean().backward()
            opt.step()
            alone(opt_r.step)
            model.zero_grad()
            ref.zero_grad()
            gap = max((p.full_tensor() - pr).abs().max().item() for p, pr in zip(model.parameters(), ref.parameters()))
            worst_gap = max(worst_gap, gap)
        breaks = len(counters["graph_break"])
    finally:
        hb_opt._GroupPlan = real_gp
    max_gap = _max_global_err(worst_gap)
    batched_ok = any(len(b) == 2 for buckets in captured_buckets for b in buckets)
    check(
        "PSGDLRA FSDP2 4-GPU parity with single-GPU reference and horizontal batching",
        batched_ok and max_gap < 1e-9 and breaks == 0,
        f"batched={batched_ok} buckets={captured_buckets} max_gap={max_gap:.2e} breaks={breaks}",
    )


def test_dither_bits_shard0() -> None:
    dist.get_rank()
    mesh = init_device_mesh("cuda", (4,), mesh_dim_names=("shard",))
    full_shape = (16, 8)
    p_full = torch.zeros(full_shape, device="cuda", dtype=torch.bfloat16)
    p_dt = nn.Parameter(distribute_tensor(p_full, mesh, [Shard(0)]))
    lay = hb_sharding.layout(p_dt)
    local_shape = lay.local_shape  # (4, 8)
    assert local_shape == (4, 8)
    offset = lay.contiguous_offset
    assert offset is not None
    box_spec = (lay.shape, lay.local_box, lay.local_shape[0] * lay.local_shape[1])
    step = torch.tensor(5, dtype=torch.int64, device="cuda")

    # 1. Non-param-shaped auxiliary state tensor (8, 4) with n=32 <= size=128 -> identical across ranks.
    aux_dummy = torch.empty((8, 4), dtype=torch.int32, device="cuda")
    with _rounding_scope(step, offset, p_dt.numel(), 123, box_spec, local_shape=local_shape):
        aux_bits = _dither_bits(aux_dummy, 0xFF)
    gathered_aux = [torch.empty_like(aux_bits) for _ in range(4)]
    dist.all_gather(gathered_aux, aux_bits)
    aux_identical = all(torch.equal(gathered_aux[0], t) for t in gathered_aux[1:])

    # 2. Small non-param-shaped tensor (16,) -> identical across ranks.
    small_dummy = torch.empty((16,), dtype=torch.int32, device="cuda")
    with _rounding_scope(step, offset, p_dt.numel(), 123, box_spec, local_shape=local_shape):
        small_bits = _dither_bits(small_dummy, 0xFF)
    gathered_small = [torch.empty_like(small_bits) for _ in range(4)]
    dist.all_gather(gathered_small, small_bits)
    small_identical = all(torch.equal(gathered_small[0], t) for t in gathered_small[1:])

    # 3. Param-shaped Shard(0) tensor (4, 8) -> distinct shard-offset dither matching global tensor slices.
    loc_dummy = torch.empty(local_shape, dtype=torch.int32, device="cuda")
    with _rounding_scope(step, offset, p_dt.numel(), 123, box_spec, local_shape=local_shape):
        loc_bits = _dither_bits(loc_dummy, 0xFF)
    with _rounding_scope(step, 0, p_dt.numel(), 123, None, local_shape=full_shape):
        global_bits = _dither_bits(torch.empty(full_shape, dtype=torch.int32, device="cuda"), 0xFF)
    shard_matches_global = torch.equal(loc_bits, global_bits[lay.local_slice])
    gathered_loc = [torch.empty_like(loc_bits) for _ in range(4)]
    dist.all_gather(gathered_loc, loc_bits)
    all_distinct = all(not torch.equal(gathered_loc[i], gathered_loc[j]) for i in range(4) for j in range(i + 1, 4))
    check(
        "_dither_bits Shard(0): auxiliary identical across ranks, param-shaped distinct & slice-exact",
        aux_identical and small_identical and shard_matches_global and all_distinct,
        f"aux_eq={aux_identical} small_eq={small_identical} slice_ok={shard_matches_global} distinct={all_distinct}",
    )


def test_fast_cache_device_mesh_guard_and_hsdp_cls() -> None:
    # 1. _plans rejects DTensor from a different DeviceMesh object with identical shape/placements.
    mesh_a = init_device_mesh("cuda", (4,))
    mesh_b = init_device_mesh("cuda", (4,))
    assert mesh_a is not mesh_b
    w = torch.randn(16, 8, device="cuda")
    g = torch.randn(16, 8, device="cuda") * 0.1
    pa = nn.Parameter(distribute_tensor(w, mesh_a, [Shard(0)]))
    opt_g = heavyball.AdamW([pa], lr=1e-2)
    ga = distribute_tensor(g, mesh_a, [Shard(0)])
    gb = distribute_tensor(g, mesh_b, [Shard(0)])
    pa.grad = ga
    opt_g.step()
    opt_g.step()
    spec_ok = not _spec_matches(gb, _spec_of(ga))
    probe = next(reversed(opt_g._plans.values()))
    pa.grad = gb
    group = opt_g.param_groups[0]
    vals = opt_g.hyper(group, hb_opt.wide(pa.dtype))
    consts = opt_g.constants(group)
    cell_map = {**opt_g._cells_for(0, group, pa.device, vals), **consts}
    routes = ((opt_g.route(pa, group),),)
    cache_miss = opt_g._match_plan(probe, [(0, group, [pa])], [cell_map], routes, pa.device) is None
    check(
        "_plans guards on DTensor.device_mesh identity",
        spec_ok and cache_miss,
        f"spec_ok={spec_ok} cache_miss={cache_miss}",
    )

    # 2. cross_layer_sharding='world' vs 'shard' on HSDP 2x2.
    mesh_hsdp = init_device_mesh("cuda", (2, 2), mesh_dim_names=("replicate", "shard"))
    all_ok = True
    details = []
    for cls_mode in ("shard", "world"):
        torch.manual_seed(88)
        model = nn.Sequential(*[nn.Linear(8, 8, bias=False, device="cuda", dtype=torch.float64) for _ in range(8)])
        ref = nn.Sequential(*[nn.Linear(8, 8, bias=False, device="cuda", dtype=torch.float64) for _ in range(8)])
        ref.load_state_dict(model.state_dict())
        fully_shard(model, mesh=mesh_hsdp)
        opt = heavyball.SOAP(model.parameters(), lr=1e-2, precondition_frequency=2, cross_layer_sharding=cls_mode)
        opt_r = alone(lambda _r=ref: heavyball.SOAP(_r.parameters(), lr=1e-2, precondition_frequency=2))
        worst_gap = 0.0
        for s in range(4):
            torch.manual_seed(880 + s)
            x = torch.randn(4, 8, device="cuda", dtype=torch.float64)
            model(x).square().mean().backward()
            ref(x).square().mean().backward()
            opt.step()
            alone(opt_r.step)
            model.zero_grad()
            ref.zero_grad()
            gap = max((p.full_tensor() - pr).abs().max().item() for p, pr in zip(model.parameters(), ref.parameters()))
            worst_gap = max(worst_gap, gap)
        max_gap = _max_global_err(worst_gap)
        owner_set = set(opt._owners.values())
        if cls_mode == "shard":
            rank = dist.get_rank()
            in_shard = all(opt._owners[id(p)] in hb_sharding.layout(p).group_members(rank) for p in model.parameters())
            owner_ok = in_shard and len(owner_set) <= 2
        else:
            owner_ok = len(owner_set) == 4
        all_ok &= max_gap < 1e-9 and owner_ok
        details.append(f"{cls_mode}:gap={max_gap:.2e},owners={sorted(owner_set)}")
    check("HSDP 2x2 cross_layer_sharding='shard' vs 'world' parity and ownership", all_ok, " ".join(details))


def main() -> None:
    started = time.monotonic()
    faulthandler.dump_traceback_later(900, exit=True)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    assert torch.cuda.is_available() and torch.ones((), device="cuda").is_cuda
    assert dist.get_world_size() == 4
    try:
        for fn in (
            test_sam_pp_2x2,
            test_sam_hsdp_2x2,
            test_splus_load_state_dict_modal_ema,
            test_allgather_exchange_shard1_and_2d,
            test_resolve_pg_mixed_mesh_raises,
            test_psgd_lra_fsdp2_parity,
            test_dither_bits_shard0,
            test_fast_cache_device_mesh_guard_and_hsdp_cls,
        ):
            try:
                fn()
            except Exception as err:
                traceback.print_exc()
                check(fn.__name__, False, f"{type(err).__name__}: {err}")
    finally:
        passed = sum(RESULTS)
        total = len(RESULTS)
        if dist.get_rank() == 0:
            print(
                f"SUMMARY passed={passed} failed={total - passed} total={total} skipped=0 "
                f"world={dist.get_world_size()} device={torch.cuda.get_device_name()} "
                f"torch={torch.__version__} cuda={torch.version.cuda} mode={heavyball.MODE} "
                f"wall_s={time.monotonic() - started:.3f}",
                flush=True,
            )
        dist.destroy_process_group()
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
