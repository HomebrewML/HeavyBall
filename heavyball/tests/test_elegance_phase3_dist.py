"""4-GPU distributed verification gates for HeavyBall 4 Elegance Phase 3 fixes.

Run with:
    torchrun --standalone --nproc_per_node=4 heavyball/tests/test_elegance_phase3_dist.py
"""

import faulthandler
import os
import sys
import time
import traceback
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch._dynamo.utils import counters
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

import heavyball
import heavyball.optimizer as hb_opt
import heavyball.sharding as hb_sharding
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


def alone(fn: Any) -> Any:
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


def test_transposed_2d_mesh_world_exchange() -> None:
    mesh = DeviceMesh("cuda", [[0, 2], [1, 3]], mesh_dim_names=("r0", "r1"))
    flat_name = hb_sharding._flat_group_name(mesh)
    pg_ranks = tuple(dist.get_process_group_ranks(mesh._flatten().get_group()))
    name_distinct = hb_sharding._GROUP_RANKS.get(flat_name) == pg_ranks

    # Direct Exchange(mode="world") gather/scatter sanity on transposed mesh order.
    torch.manual_seed(11)
    full_t = torch.arange(1, 65, device="cuda", dtype=torch.float64).view(8, 8)
    dt_t = distribute_tensor(full_t, mesh, [Shard(0), Shard(1)])
    lay = hb_sharding.layout(dt_t)
    ex = hb_sharding.Exchange([lay], [2], mode="world")
    gathered = ex.gather([dt_t.to_local()])
    g_err = (gathered[0] - full_t).abs().max().item() if dist.get_rank() == 2 else 0.0
    scattered = ex.scatter(gathered, [dt_t.to_local()])
    s_err = (scattered[0] - dt_t.to_local()).abs().max().item()
    direct_ok = _max_global_err(max(g_err, s_err)) == 0.0

    # SOAP and PSGDKron parity with single-GPU oracle across the transposed 2D mesh.
    all_ok = name_distinct and direct_ok
    details = [f"distinct={name_distinct}", f"direct={direct_ok}"]
    for opt_name, kw in (
        ("SOAP", dict(lr=1e-2, precondition_frequency=2, cross_layer_sharding="world")),
        ("PSGDKron", dict(lr=1e-2, max_prob=1.0, min_prob=1.0, flat_start=1e9, cross_layer_sharding="world")),
    ):
        cls = getattr(heavyball, opt_name)
        torch.manual_seed(12)
        w_list = [
            torch.randn(8, 12, device="cuda", dtype=torch.float64) * 0.1,
            torch.randn(16, 12, device="cuda", dtype=torch.float64) * 0.1,
            torch.randn(8, 8, device="cuda", dtype=torch.float64) * 0.1,
            torch.randn(12, 8, device="cuda", dtype=torch.float64) * 0.1,
        ]
        p_dist = [nn.Parameter(distribute_tensor(w, mesh, [Shard(0), Shard(1)])) for w in w_list]
        p_ref = [nn.Parameter(w.clone()) for w in w_list]
        ref_kw = {k: v for k, v in kw.items() if k != "cross_layer_sharding"}
        opt_d = cls(p_dist, **kw)
        opt_r = alone(lambda c=cls, pr=p_ref, rk=ref_kw: c(pr, **rk))
        counters.clear()
        worst_gap = 0.0
        for s in range(4):
            torch.manual_seed(120 + s)
            gs = [torch.randn_like(w) * 0.05 for w in w_list]
            for pd, pr, g in zip(p_dist, p_ref, gs):
                pd.grad = distribute_tensor(g, mesh, [Shard(0), Shard(1)])
                pr.grad = g.clone()
            opt_d.step()
            alone(opt_r.step)
            gap = max((pd.full_tensor() - pr).abs().max().item() for pd, pr in zip(p_dist, p_ref))
            worst_gap = max(worst_gap, gap)
        breaks = len(counters["graph_break"])
        max_gap = _max_global_err(worst_gap)
        cur_ok = max_gap < 1e-9 and breaks == 0
        all_ok &= cur_ok
        details.append(f"{opt_name}:gap={max_gap:.2e},brk={breaks}")
    check(
        "transposed 2D DeviceMesh [[0,2],[1,3]] avoids WORLD alias and matches SOAP/PSGDKron oracle",
        all_ok,
        " ".join(details),
    )


def test_sam_hsdp_bf16_plus_8_replica_determinism() -> None:
    rank = dist.get_rank()
    mesh_hsdp = init_device_mesh("cuda", (2, 2), mesh_dim_names=("replicate", "shard"))
    rep_pg = mesh_hsdp["replicate"].get_group()
    torch.manual_seed(202)
    model = nn.Sequential(
        nn.Linear(16, 16, bias=False, device="cuda", dtype=torch.bfloat16),
        nn.Tanh(),
        nn.Linear(16, 8, bias=False, device="cuda", dtype=torch.bfloat16),
    )
    init_full = [p.detach().clone() for p in model.parameters()]
    fully_shard(model, mesh=mesh_hsdp)
    sam = heavyball.SAM(
        heavyball.AdamW(model.parameters(), lr=2e-2, master_weights="bfloat16+8"),
        ball=0.1,
        adaptive=True,
        normalizer="global",
    )
    for s in range(3):
        # Identical inputs on both replicas, intentionally diverging global PyTorch RNG per rank.
        gen = torch.Generator(device="cuda").manual_seed(220 + s)
        x = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16, generator=gen)
        torch.manual_seed(9000 + rank * 777 + s)

        def _closure(inp: torch.Tensor = x) -> torch.Tensor:
            sam.zero_grad(set_to_none=True)
            loss = model(inp).square().mean()
            loss.backward()
            return loss

        sam.step(_closure)

    worst_w_diff = 0.0
    worst_ecc_diff = 0.0
    saw_ecc = False
    moved = False
    for p, p0 in zip(model.parameters(), init_full):
        w_full = p.full_tensor().detach()
        moved |= (w_full.float() - p0.float()).abs().max().item() > 0.0
        peers_w = [torch.empty_like(w_full) for _ in range(2)]
        dist.all_gather(peers_w, w_full, group=rep_pg)
        worst_w_diff = max(worst_w_diff, (peers_w[0].float() - peers_w[1].float()).abs().max().item())

        ecc = sam.optimizer.state[p].get("param.ecc")
        if ecc is not None and ecc.dtype is torch.int8:
            saw_ecc = True
            e_full = ecc.full_tensor().detach()
            peers_e = [torch.empty_like(e_full) for _ in range(2)]
            dist.all_gather(peers_e, e_full, group=rep_pg)
            worst_ecc_diff = max(worst_ecc_diff, float((peers_e[0] != peers_e[1]).sum().item()))
    max_w = _max_global_err(worst_w_diff)
    max_e = _max_global_err(worst_ecc_diff)
    check(
        "SAM master_weights='bfloat16+8' on HSDP (2,2) keeps weights and param.ecc bit-identical across replicas",
        saw_ecc and moved and max_w == 0.0 and max_e == 0.0,
        f"saw_ecc={saw_ecc} moved={moved} w_diff={max_w:.2e} ecc_diff={max_e:.0f}",
    )


def test_splus_eval_checkpoint_continuation() -> None:
    all_ok = True
    details = []
    for label, mesh, dtype, mw in (
        ("FSDP2/fp32", init_device_mesh("cuda", (4,), mesh_dim_names=("shard",)), torch.float32, False),
        (
            "HSDP/bf16+16",
            init_device_mesh("cuda", (2, 2), mesh_dim_names=("replicate", "shard")),
            torch.bfloat16,
            "bfloat16+16",
        ),
    ):
        torch.manual_seed(303)
        m1 = nn.Sequential(
            nn.Linear(8, 8, bias=False, device="cuda", dtype=dtype),
            nn.Linear(8, 8, bias=False, device="cuda", dtype=dtype),
        )
        torch.manual_seed(309)
        m2 = nn.Sequential(
            nn.Linear(8, 8, bias=False, device="cuda", dtype=dtype),
            nn.Linear(8, 8, bias=False, device="cuda", dtype=dtype),
        )
        fully_shard(m1, mesh=mesh)
        opt1 = heavyball.SPlus(m1.parameters(), lr=5e-2, ema_rate=0.9, master_weights=mw)
        for s in range(2):
            torch.manual_seed(320 + s)
            x = torch.randn(4, 8, device="cuda", dtype=dtype)
            m1(x).square().mean().backward()
            opt1.step()
            opt1.zero_grad(set_to_none=True)

        opt1.eval()
        sd_opt = opt1.state_dict()
        sd_mod = {k: v.detach().clone() for k, v in m1.state_dict().items()}
        no_pb = all("param_buffer" not in entry for entry in sd_opt["state"].values())
        eval_flag = all(g["train_mode"] is False for g in sd_opt["param_groups"])

        fully_shard(m2, mesh=mesh)
        m2.load_state_dict(sd_mod)
        opt2 = heavyball.SPlus(m2.parameters(), lr=5e-2, ema_rate=0.9, master_weights=mw)
        opt2.load_state_dict(sd_opt)
        eval_blocked = False
        try:
            opt2.step()
        except RuntimeError:
            eval_blocked = True

        opt1.train()
        opt2.train()
        worst_gap = 0.0
        for s in range(3):
            torch.manual_seed(350 + s)
            x = torch.randn(4, 8, device="cuda", dtype=dtype)
            m1(x).square().mean().backward()
            m2(x).square().mean().backward()
            opt1.step()
            opt2.step()
            opt1.zero_grad(set_to_none=True)
            opt2.zero_grad(set_to_none=True)
            gap = max(
                (p1.full_tensor().float() - p2.full_tensor().float()).abs().max().item()
                for p1, p2 in zip(m1.parameters(), m2.parameters())
            )
            worst_gap = max(worst_gap, gap)
        max_gap = _max_global_err(worst_gap)
        no_pb_after = all(
            "param_buffer" not in opt1.state[p] and "param_buffer" not in opt2.state[p2]
            for p, p2 in zip(m1.parameters(), m2.parameters())
        )
        tol = 1e-6 if dtype is torch.float32 else 1e-3
        cur_ok = no_pb and no_pb_after and eval_flag and eval_blocked and max_gap < tol
        all_ok &= cur_ok
        details.append(f"{label}:no_pb={no_pb},blk={eval_blocked},gap={max_gap:.2e}")
    check(
        "SPlus FSDP2/HSDP eval-mode checkpoint save/reload continues cleanly with zero param_buffer",
        all_ok,
        " ".join(details),
    )


def test_stats_global_guard_2d_mesh() -> None:
    # 1. Multi-dim mesh with TP dim name must loudly raise ValueError under distributed='global'.
    mesh_tp = init_device_mesh("cuda", (2, 2), mesh_dim_names=("dp", "tp"))
    lin_tp = nn.Linear(8, 8, bias=False)
    lin_tp.weight = nn.Parameter(distribute_tensor(torch.randn(8, 8, device="cuda"), mesh_tp, [Replicate(), Shard(0)]))
    x_tp = distribute_tensor(torch.randn(4, 8, device="cuda"), mesh_tp, [Replicate(), Replicate()])
    tp_raised, tp_msg = False, ""
    try:
        with observe(lin_tp, snat=0.1, distributed="global", loss_reduction="mean"):
            lin_tp(x_tp).to_local().square().mean().backward()
    except ValueError as err:
        tp_raised = "distributed='global'" in str(err)
        tp_msg = str(err)

    # 2. Multi-dim mesh without TP name but with non-DP Shard(1) must loudly raise ValueError.
    mesh_ab = init_device_mesh("cuda", (2, 2), mesh_dim_names=("a", "b"))
    lin_s1 = nn.Linear(8, 8, bias=False)
    lin_s1.weight = nn.Parameter(distribute_tensor(torch.randn(8, 8, device="cuda"), mesh_ab, [Replicate(), Shard(1)]))
    x_s1 = distribute_tensor(torch.randn(4, 8, device="cuda"), mesh_ab, [Replicate(), Replicate()])
    s1_raised, s1_msg = False, ""
    try:
        with observe(lin_s1, snat=0.1, distributed="global", loss_reduction="mean"):
            lin_s1(x_s1).to_local().square().mean().backward()
    except ValueError as err:
        s1_raised = "distributed='global'" in str(err)
        s1_msg = str(err)

    # 3. HSDP (replicate, shard) with (Replicate(), Shard(0)) works cleanly and matches global batch oracle.
    rank = dist.get_rank()
    mesh_hsdp = init_device_mesh("cuda", (2, 2), mesh_dim_names=("replicate", "shard"))
    torch.manual_seed(404)
    m_hsdp = nn.Linear(8, 8, bias=False, device="cuda", dtype=torch.float64)
    m_ref = nn.Linear(8, 8, bias=False, device="cuda", dtype=torch.float64)
    m_ref.load_state_dict(m_hsdp.state_dict())
    fully_shard(m_hsdp, mesh=mesh_hsdp)
    xs = [torch.randn(3, 8, device="cuda", dtype=torch.float64) for _ in range(4)]
    x_local = xs[rank]
    x_global = torch.cat(xs, dim=0)
    with observe(m_hsdp, snat=0.1, distributed="global", loss_reduction="mean"):
        m_hsdp(x_local).square().mean().backward()
        actual_snat = m_hsdp.weight.snat.full_tensor()
    with observe(m_ref, snat=0.1, distributed="local", loss_reduction="mean"):
        m_ref(x_global).square().mean().backward()
        expected_snat = m_ref.weight.snat
    hsdp_gap = _max_global_err((actual_snat - expected_snat).abs().max().item())
    check(
        "stats distributed='global' rejects TP/Shard(1) 2D meshes and matches HSDP (Replicate, Shard(0)) oracle",
        tp_raised and s1_raised and hsdp_gap < 1e-10,
        f"tp_err={tp_raised} ({tp_msg[:40]}) s1_err={s1_raised} ({s1_msg[:40]}) hsdp_gap={hsdp_gap:.2e}",
    )


def test_gather_owner_state_to_rank0_mixed_dtypes() -> None:
    rank = dist.get_rank()
    mesh = init_device_mesh("cuda", (4,), mesh_dim_names=("shard",))
    all_ok = True
    details = []
    for label, make_opt, expected_dtypes in (
        (
            "SOAP",
            lambda m: heavyball.SOAP(m.parameters(), lr=1e-2, precondition_frequency=2, storage_dtype="bfloat16"),
            {torch.bfloat16, torch.float32},
        ),
        (
            "PSGDKron",
            lambda m: heavyball.PSGDKron(
                [
                    {"params": list(m[:4].parameters()), "precond_dtype": "float32"},
                    {"params": list(m[4:].parameters()), "precond_dtype": "bfloat16"},
                ],
                lr=1e-2,
                max_prob=1.0,
                min_prob=1.0,
                flat_start=1e9,
            ),
            {torch.bfloat16, torch.float32, torch.float64},
        ),
    ):
        torch.manual_seed(505)
        model = nn.Sequential(*[nn.Linear(16, 16, bias=False, device="cuda", dtype=torch.float32) for _ in range(8)])
        fully_shard(model, mesh=mesh)
        opt = make_opt(model)
        for s in range(2):
            torch.manual_seed(520 + s)
            x = torch.randn(4, 16, device="cuda", dtype=torch.float32)
            model(x).square().mean().backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

        sd = opt.state_dict()
        # Independent ground-truth snapshot of owner-only non-DTensor tensors per rank.
        local_gt = {
            pid: {
                k: v.detach().cpu().clone()
                for k, v in entry.items()
                if isinstance(v, torch.Tensor) and not isinstance(v, dist.tensor.DTensor) and k != "step"
            }
            for pid, entry in sd["state"].items()
        }
        local_gt = {pid: d for pid, d in local_gt.items() if d}
        all_gt: list[dict[Any, dict[str, torch.Tensor]]] = [{} for _ in range(4)]
        dist.all_gather_object(all_gt, local_gt)

        missing_before = 0
        if rank == 0:
            for src in range(1, 4):
                for pid, items in all_gt[src].items():
                    for k in items:
                        if k not in sd["state"].get(pid, {}):
                            missing_before += 1
        foreign_before = set()
        if rank != 0:
            foreign_before = {(pid, k) for pid, entry in sd["state"].items() for k in entry}

        called_dtypes: list[torch.dtype] = []
        real_ex = hb_sharding.exchange_tensors

        def _spy_ex(
            send_b: Any,
            recv_s: Any,
            dtype: torch.dtype,
            group: str,
            device: torch.device,
            _log: list[torch.dtype] = called_dtypes,
            _real: Any = real_ex,
        ) -> Any:
            _log.append(dtype)
            return _real(send_b, recv_s, dtype, group, device)

        hb_sharding.exchange_tensors = _spy_ex  # type: ignore[assignment]
        try:
            hb_sharding.gather_owner_state_to_rank0(sd)
        finally:
            hb_sharding.exchange_tensors = real_ex  # type: ignore[assignment]

        ok_here = True
        if rank == 0:
            ok_here &= missing_before > 0
            for src in range(4):
                for pid, items in all_gt[src].items():
                    for k, expected_t in items.items():
                        got = sd["state"].get(pid, {}).get(k)
                        ok_here &= (
                            got is not None
                            and got.is_cuda
                            and got.dtype is expected_t.dtype
                            and tuple(got.shape) == tuple(expected_t.shape)
                            and torch.equal(got.cpu(), expected_t)
                        )
        else:
            after_keys = {(pid, k) for pid, entry in sd["state"].items() for k in entry}
            ok_here &= after_keys == foreign_before
        dtypes_ok = set(called_dtypes) == expected_dtypes
        cur_ok = ok_here and dtypes_ok
        all_ok &= cur_ok
        details.append(f"{label}:dtypes={sorted(str(d) for d in called_dtypes)},miss0={missing_before},ok={cur_ok}")
    check(
        "gather_owner_state_to_rank0 gathers mixed-dtype owner state via sharding.exchange_tensors",
        all_ok,
        " ".join(details),
    )


def main() -> None:
    started = time.monotonic()
    faulthandler.dump_traceback_later(900, exit=True)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    assert torch.cuda.is_available() and torch.ones((), device="cuda").is_cuda
    assert dist.get_world_size() == 4
    try:
        for fn in (
            test_transposed_2d_mesh_world_exchange,
            test_sam_hsdp_bf16_plus_8_replica_determinism,
            test_splus_eval_checkpoint_continuation,
            test_stats_global_guard_2d_mesh,
            test_gather_owner_state_to_rank0_mixed_dtypes,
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
