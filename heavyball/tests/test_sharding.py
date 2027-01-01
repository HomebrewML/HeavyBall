"""World-4 gate for heavyball.sharding: HSDP 2x2, FSDP 4, replication, empty owners, mixed dtypes,
AllGatherExchange, sub-mesh FSDP2 (PP/EP), TP Shard(1), 2D (Shard(0), Shard(1)), and deterministic SR."""

import os
import sys
import time

import torch
import torch.distributed as dist
from torch._dynamo.utils import counters
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module
from torch.distributed.tensor.placement_types import _StridedShard

import heavyball
from heavyball.optimizer import compile_step
from heavyball.sharding import AllGatherExchange, Exchange, layout, owners

SHAPES = [(5, 3), (8, 4), (7, 7), (2, 9), (1, 6)]
RESULTS = []


class _LeafModule(torch.nn.Module):
    def __init__(self, shape, dtype):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(shape, dtype=dtype))

    def forward(self):
        return self.weight.float().sum()


class Leaves(torch.nn.Module):
    def __init__(self, shapes=SHAPES, dtypes=None):
        super().__init__()
        dtypes = dtypes or [torch.float32] * len(shapes)
        self.items = torch.nn.ModuleList([_LeafModule(shape, dt) for shape, dt in zip(shapes, dtypes)])

    def forward(self):
        return torch.stack([item() for item in self.items])


def check(name, ok):
    flag = torch.tensor([int(bool(ok))], device="cuda")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    RESULTS.append(bool(flag.item()))
    if dist.get_rank() == 0:
        print("PASS" if flag.item() else "FAIL", name, flush=True)


def local(t):
    return t.to_local() if isinstance(t, DTensor) else t


def setting(name, mesh_shape, shapes=SHAPES, dtypes=None, use_all_gather=False):
    torch.manual_seed(0)
    model = Leaves(shapes, dtypes).cuda()
    if mesh_shape:
        names = ("replicate", "shard") if len(mesh_shape) == 2 else ("shard",)
        mesh = init_device_mesh("cuda", mesh_shape, mesh_dim_names=names)
        if dtypes and len(set(dtypes)) > 1:
            for item in model.items:
                fully_shard(item, mesh=mesh)
        else:
            fully_shard(model, mesh=mesh)
    torch.manual_seed(1)
    (model() * torch.randn(len(shapes), device="cuda")).sum().backward()
    params = list(model.parameters())
    layouts = [layout(p) for p in params]
    grads = [local(p.grad) for p in params]
    gdtypes = [g.dtype for g in grads]
    fulls = [p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad for p in params]
    rank = dist.get_rank()
    if use_all_gather:
        exchange = AllGatherExchange(layouts)
        assigned = [rank] * len(params)
    else:
        costs = [r * c * min(r, c) for r, c in shapes]
        assigned = owners(costs, dist.get_world_size())
        table = torch.tensor(assigned, device="cuda")
        gathered = [torch.empty_like(table) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, table)
        loads = [sum(c for c, o in zip(costs, assigned) if o == r) for r in range(dist.get_world_size())]
        check(
            f"{name} owners",
            all(torch.equal(gathered[0], t) for t in gathered)
            and max(loads) <= sum(costs) / dist.get_world_size() + max(costs),
        )
        exchange = Exchange(layouts, assigned)

    def expect_gather(out):
        return all(
            (o is None) if owner != rank else (o is not None and torch.equal(o, full))
            for o, owner, full in zip(out, assigned, fulls)
        )

    def expect_scatter(out):
        return all(torch.equal(o, (2 * full + 1)[slice(*lay.rows)]) for o, lay, full in zip(out, layouts, fulls))

    got = exchange.gather(grads, gdtypes)
    check(f"{name} gather", expect_gather(got))
    updates = [None if g is None else 2 * g + 1 for g in got]
    check(f"{name} scatter", expect_scatter(exchange.scatter(updates, grads, gdtypes)))

    def step(grads):
        got = exchange.gather(grads, gdtypes)
        return exchange.scatter([None if g is None else 2 * g + 1 for g in got], grads, gdtypes)

    compiled = compile_step(step, combo=True)
    ok = False
    try:
        ok = expect_scatter(compiled(grads)) and expect_scatter(compiled(grads))
    except Exception as error:
        if rank == 0:
            print("compile error", type(error).__name__, str(error).splitlines()[0][:300], flush=True)
    check(f"{name} compiled fullgraph", ok)


def hsdp_deterministic_rounding():
    """Verify HSDP 2x2 replicas stay bit-identical under bfloat16/bfloat16+8 (init, modal swaps,
    master_weights='bfloat16+8', and SophiaG.update_hessian) with divergent per-rank RNG."""
    mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("replicate", "shard"))
    rep_group = mesh.get_group("replicate")
    for label, cls, dtype, kw, toggle_eval, do_hess in (
        ("AdamW_bf16", heavyball.AdamW, torch.bfloat16, dict(storage_dtype="bfloat16"), False, False),
        ("AdamW_bf16ecc", heavyball.AdamW, torch.bfloat16, dict(storage_dtype="bfloat16+8"), False, False),
        ("MuonAdamW_bf16ecc", heavyball.MuonAdamW, torch.bfloat16, dict(storage_dtype="bfloat16+8"), False, False),
        ("ADOPT_fp32_bf16ecc", heavyball.ADOPT, torch.float32, dict(storage_dtype="bfloat16+8"), False, False),
        ("SFAdamW_fp32_bf16ecc", heavyball.SFAdamW, torch.float32, dict(storage_dtype="bfloat16+8"), True, False),
        (
            "SFAdamW_bf16_mw8",
            heavyball.SFAdamW,
            torch.bfloat16,
            dict(storage_dtype="bfloat16+8", master_weights="bfloat16+8"),
            True,
            False,
        ),
        ("MSAM_fp32_bf16ecc", heavyball.MSAM, torch.float32, dict(storage_dtype="bfloat16+8"), True, False),
        (
            "MSAMLaProp_bf16_mw8",
            heavyball.MSAMLaProp,
            torch.bfloat16,
            dict(storage_dtype="bfloat16+8", master_weights="bfloat16+8"),
            True,
            False,
        ),
        (
            "SPlus_bf16_mw8",
            heavyball.SPlus,
            torch.bfloat16,
            dict(storage_dtype="bfloat16+8", master_weights="bfloat16+8"),
            True,
            False,
        ),
        ("SophiaG_fp32_bf16ecc_hess", heavyball.SophiaG, torch.float32, dict(storage_dtype="bfloat16+8"), False, True),
    ):
        torch.manual_seed(0)
        net = torch.nn.Sequential(
            torch.nn.Linear(16, 16, bias=True, device="cuda", dtype=dtype),
            torch.nn.Linear(16, 16, bias=True, device="cuda", dtype=dtype),
        )
        for layer in net:
            fully_shard(layer, mesh=mesh)
        opt = cls(net.parameters(), lr=0.05, **kw)
        # Deliberately diverge per-rank global PyTorch RNG before stepping.
        torch.manual_seed(1000 + dist.get_rank() * 97)
        for step in range(4):
            # Identical input across replicas so gradients match; only stochastic rounding could drift replicas.
            gen = torch.Generator(device="cuda").manual_seed(50 + step)
            x = torch.randn(4, 16, generator=gen, device="cuda", dtype=dtype)
            net(x).float().square().sum().backward()
            if do_hess:
                opt.update_hessian()
            opt.step()
            if toggle_eval and step == 1:
                opt.eval()
                with torch.no_grad():
                    _ = net(x)
                opt.train()
            opt.zero_grad()
        # Compare full gathered parameters across replicate group: must be bit-identical (0 ULP drift).
        bit_exact = True
        for p in net.parameters():
            mine = p.full_tensor() if isinstance(p, DTensor) else p.detach()
            peers = [torch.empty_like(mine) for _ in range(dist.get_world_size(rep_group))]
            dist.all_gather(peers, mine, group=rep_group)
            bit_exact = bit_exact and all(torch.equal(peers[0], t) for t in peers[1:])
        check(f"hsdp2x2 deterministic rounding {label} zero replica drift", bit_exact)


def submesh_pp_fsdp():
    """Verify 1D FSDP2 sub-meshes inside a 2D (pp=2, dp=2) mesh: stage 0 on [0,1], stage 1 on [2,3]."""
    mesh_2d = init_device_mesh("cuda", (2, 2), mesh_dim_names=("pp", "dp"))
    dp_sub = mesh_2d["dp"]
    rank = dist.get_rank()
    stage = rank // 2
    sub_members = (0, 1) if stage == 0 else (2, 3)

    # 1. Exchange(mode="shard"|"world") / AllGatherExchange strictly on the 2-rank sub-mesh.
    torch.manual_seed(10 + stage)
    shapes = [(5, 4), (7, 3), (3, 6)]
    model = Leaves(shapes).cuda()
    fully_shard(model, mesh=dp_sub)
    torch.manual_seed(20 + stage)
    (model() * torch.randn(len(shapes), device="cuda")).sum().backward()
    params = list(model.parameters())
    layouts = [layout(p) for p in params]
    grads = [local(p.grad) for p in params]
    gdtypes = [g.dtype for g in grads]
    fulls = [p.grad.full_tensor() for p in params]
    sub_owners = [sub_members[i % len(sub_members)] for i in range(len(params))]
    ex_ok = True
    for ex in (
        Exchange(layouts, sub_owners, mode="shard"),
        Exchange(layouts, sub_owners, mode="world"),
        AllGatherExchange(layouts),
    ):

        def _run(gs, _ex=ex):
            got = _ex.gather(gs, gdtypes)
            return _ex.scatter([None if g is None else 2 * g + 1 for g in got], gs, gdtypes)

        compiled = compile_step(_run, combo=True)
        out = compiled(grads)
        ex_ok &= all(torch.equal(o, (2 * f + 1)[lay.local_slice]) for o, lay, f in zip(out, layouts, fulls))
    check("submesh_pp_fsdp Exchange(shard/world)/AllGatherExchange compiled", ex_ok)

    # 2. Optimizers (AdamW, SOAP, MuonAdamW, SPlus) on each independent 2-rank sub-mesh match single-GPU.
    opt_ok = True
    for cls, kw in (
        (heavyball.AdamW, dict(lr=0.05, eps=1e-6)),
        (heavyball.SOAP, dict(lr=0.05, eps=1e-6, precondition_frequency=2)),
        (heavyball.MuonAdamW, dict(lr=0.05, eps=1e-6)),
        (heavyball.SPlus, dict(lr=0.05, inverse_every=2)),
    ):
        torch.manual_seed(30 + stage)
        net = torch.nn.Sequential(
            torch.nn.Linear(6, 5, device="cuda", dtype=torch.float64),
            torch.nn.Tanh(),
            torch.nn.Linear(5, 4, device="cuda", dtype=torch.float64),
        )
        ref = torch.nn.Sequential(
            torch.nn.Linear(6, 5, device="cuda", dtype=torch.float64),
            torch.nn.Tanh(),
            torch.nn.Linear(5, 4, device="cuda", dtype=torch.float64),
        )
        ref.load_state_dict(net.state_dict())
        fully_shard(net, mesh=dp_sub)
        opt = cls(net.parameters(), **kw)
        ref_opt = cls(ref.parameters(), cross_layer_sharding=False, **kw)
        # Verify all owners stay inside this rank's 2-rank sub-mesh!
        opt_ok &= all(o in sub_members for o in opt._owners.values())
        for step_i in range(3):
            torch.manual_seed(40 + stage * 10 + step_i)
            x = torch.randn(4, 6, device="cuda", dtype=torch.float64)
            net(x).square().sum().backward()
            ref(x).square().sum().backward()
            opt.step()
            ref_opt.step()
            opt.zero_grad()
            ref_opt.zero_grad()
        opt_ok &= all(
            torch.allclose(p.full_tensor(), q, rtol=1e-9, atol=1e-9) for p, q in zip(net.parameters(), ref.parameters())
        )
    check("submesh_pp_fsdp AdamW/SOAP/MuonAdamW/SPlus match single-GPU inside [0,1] and [2,3]", opt_ok)

    # 3. TrueGrad and global SNAT strictly scoped to each 2-rank sub-mesh (different batch sizes per stage!).
    torch.manual_seed(50 + stage)
    m_sub = torch.nn.Sequential(
        torch.nn.Linear(6, 5, device="cuda", dtype=torch.float64),
        torch.nn.Linear(5, 4, device="cuda", dtype=torch.float64),
    )
    m_ref = torch.nn.Sequential(
        torch.nn.Linear(6, 5, device="cuda", dtype=torch.float64),
        torch.nn.Linear(5, 4, device="cuda", dtype=torch.float64),
    )
    m_ref.load_state_dict(m_sub.state_dict())
    fully_shard(m_sub, mesh=dp_sub)
    # Two ranks inside this stage get different inputs; ref gets concatenated stage batch.
    torch.manual_seed(60 + stage)
    x0 = torch.randn(2 + stage, 6, device="cuda", dtype=torch.float64)
    x1 = torch.randn(3 + stage, 6, device="cuda", dtype=torch.float64)
    x_local = x0 if rank == sub_members[0] else x1
    x_cat = torch.cat([x0, x1], dim=0)
    h_sub = heavyball.observe(m_sub, truegrad=True, snat=0.1, distributed="global", loss_reduction="mean")
    (m_sub(x_local).square().sum() / x_local.shape[0]).backward()
    h_sub.remove()
    # Compute independent per-sample vmap(grad) oracle on x_cat strictly locally (no collectives).
    from torch.func import functional_call, grad as func_grad, vmap

    def _one(params, xi):
        return functional_call(m_ref, params, (xi.unsqueeze(0),)).square().sum() / x_cat.shape[0]

    psg_ref = vmap(func_grad(_one), in_dims=(None, 0))(dict(m_ref.named_parameters()), x_cat)
    stat_ok = True
    for pname, p_sub in m_sub.named_parameters():
        gs = psg_ref[pname]
        flat = gs.flatten(1)
        gram = flat @ flat.T
        s = flat.shape[0]
        reg = gram + (0.1 * gram.trace() / s) * torch.eye(s, dtype=flat.dtype, device=flat.device)
        alpha = torch.linalg.solve(reg, torch.ones(s, dtype=flat.dtype, device=flat.device))
        exp_snat = (gs * alpha.view(s, *(1,) * (gs.ndim - 1))).sum(0)
        exp_tg = gs.square().sum(0)
        stat_ok &= torch.allclose(p_sub.sum_grad_squared.full_tensor(), exp_tg, rtol=1e-9, atol=1e-9)
        stat_ok &= torch.allclose(p_sub.snat.full_tensor(), exp_snat, rtol=1e-9, atol=1e-9)
    check("submesh_pp_fsdp TrueGrad + global SNAT scoped to 2-rank sub-mesh", stat_ok)


def tp_and_2d_sharding():
    """Verify native TP Shard(1) and 2D (Shard(0), Shard(1)) placements across exchanges, optimizers,
    SAM normalizers, constraints, master_weights, and deterministic bit-exact SR."""
    mesh_1d = init_device_mesh("cuda", (4,), mesh_dim_names=("tp",))
    mesh_2d = init_device_mesh("cuda", (2, 2), mesh_dim_names=("fsdp", "tp"))
    rank = dist.get_rank()

    for label, mesh, placements, shapes in (
        ("tp_shard1", mesh_1d, (Shard(1),), [(5, 7), (4, 5), (3, 1)]),
        ("2d_fsdp_tp", mesh_2d, (Shard(0), Shard(1)), [(5, 7), (3, 5), (4, 4)]),
    ):
        # 1. Exchange(mode="shard"|"world") / AllGatherExchange with uneven & empty shards.
        torch.manual_seed(70)
        full_tensors = [torch.randn(s, device="cuda", dtype=torch.float64) for s in shapes]
        dts = [distribute_tensor(t.clone(), mesh, placements) for t in full_tensors]
        layouts = [layout(dt) for dt in dts]
        locals_ = [dt.to_local() for dt in dts]
        dtypes = [t.dtype for t in locals_]
        assigned = owners([t.numel() for t in full_tensors], dist.get_world_size())
        ex_ok = True
        for ex in (
            Exchange(layouts, assigned, mode="shard"),
            Exchange(layouts, assigned, mode="world"),
            AllGatherExchange(layouts),
        ):

            def _fn(ls, _ex=ex, _dt=dtypes):
                got = _ex.gather(ls, _dt)
                return _ex.scatter([None if g is None else 2 * g + 1 for g in got], ls, _dt)

            compiled = compile_step(_fn, combo=True)
            out = compiled(locals_)
            ex_ok &= all(torch.equal(o, (2 * f + 1)[lay.local_slice]) for o, lay, f in zip(out, layouts, full_tensors))
        check(f"{label} Exchange(shard/world)/AllGatherExchange compiled", ex_ok)

        # 2. Optimizers + constraints + master_weights match single-GPU exactly with 0 graph breaks.
        opt_ok = True
        for opt_label, cls, kw, dtype in (
            ("AdamW", heavyball.AdamW, dict(lr=0.05, eps=1e-6), torch.float64),
            (
                "AdamW_mw",
                heavyball.AdamW,
                dict(lr=0.05, eps=1e-5, storage_dtype="bfloat16+8", master_weights=True),
                torch.bfloat16,
            ),
            ("SOAP", heavyball.SOAP, dict(lr=0.05, eps=1e-6, precondition_frequency=2), torch.float64),
            ("MuonAdamW", heavyball.MuonAdamW, dict(lr=0.05, eps=1e-6), torch.float64),
            ("SPlus", heavyball.SPlus, dict(lr=0.05, inverse_every=2), torch.float64),
            ("Oblique", heavyball.Oblique, dict(lr=0.05), torch.float64),
            ("row_ball", heavyball.AdamW, dict(lr=0.2, eps=1e-6, post=(heavyball.row_ball(1.5),)), torch.float64),
        ):
            torch.manual_seed(80)
            w0s = [torch.randn(s, device="cuda", dtype=dtype) * 0.5 for s in [(6, 8), (5, 7)]]
            ps_dist = [torch.nn.Parameter(distribute_tensor(w.clone(), mesh, placements)) for w in w0s]
            ps_ref = [torch.nn.Parameter(w.clone()) for w in w0s]
            opt_d = cls(ps_dist, **kw)
            opt_r = cls(ps_ref, cross_layer_sharding=False, **kw)
            counters.clear()
            for step_i in range(3):
                torch.manual_seed(90 + step_i)
                gs = [torch.randn(w.shape, device="cuda", dtype=dtype) * 0.2 for w in w0s]
                for pd, pr, g in zip(ps_dist, ps_ref, gs):
                    pd.grad = distribute_tensor(g.clone(), mesh, placements)
                    pr.grad = g.clone()
                opt_d.step()
                opt_r.step()
            breaks = len(counters["graph_break"])
            tol = 1e-9 if dtype is torch.float64 else 1e-2
            ok_one = breaks == 0 and all(
                torch.allclose(pd.full_tensor().float(), pr.float(), rtol=tol, atol=tol)
                for pd, pr in zip(ps_dist, ps_ref)
            )
            if not ok_one and rank == 0:
                print(f"  MISMATCH {label}/{opt_label} breaks={breaks}", flush=True)
            opt_ok &= ok_one
        check(f"{label} AdamW/master_weights/SOAP/MuonAdamW/SPlus/Oblique/row_ball match single (0 breaks)", opt_ok)

        # 3. SAM normalizers ("global", "leaf", "rms") on Shard(1) / 2D match single-GPU.
        sam_ok = True
        for norm in ("global", "leaf", "rms"):
            torch.manual_seed(110)
            w0 = torch.randn(6, 8, device="cuda", dtype=torch.float64)
            p_d = torch.nn.Parameter(distribute_tensor(w0.clone(), mesh, placements))
            p_r = torch.nn.Parameter(w0.clone())
            s_d = heavyball.SAM(heavyball.AdamW([p_d], lr=0.05, eps=1e-6), ball=0.05, normalizer=norm)
            s_r = heavyball.SAM(
                heavyball.AdamW([p_r], lr=0.05, eps=1e-6, cross_layer_sharding=False), ball=0.05, normalizer=norm
            )
            target = torch.randn(6, 8, device="cuda", dtype=torch.float64)
            target_d = distribute_tensor(target.clone(), mesh, placements)

            def _cd(_s=s_d, _p=p_d, _t=target_d):
                _s.zero_grad()
                loss = (_p - _t).square().sum().full_tensor()
                loss.backward()
                return loss

            def _cr(_s=s_r, _p=p_r, _t=target):
                _s.zero_grad()
                loss = (_p - _t).square().sum()
                loss.backward()
                return loss

            s_d.step(_cd)
            s_r.step(_cr)
            sam_ok &= torch.allclose(p_d.full_tensor(), p_r, rtol=1e-9, atol=1e-9)
        check(f"{label} SAM normalizer=global|leaf|rms matches single-GPU", sam_ok)

        # 4. Deterministic SR bit-identity vs single-GPU under divergent per-rank RNG (verifies box_spec!).
        sr_ok = True
        for storage, dt in (("bfloat16", torch.bfloat16), ("float16", torch.float16)):
            torch.manual_seed(120)
            w0 = torch.randn(7, 9, device="cuda", dtype=dt)
            g0 = torch.randn(7, 9, device="cuda", dtype=dt) * 0.1
            p_d = torch.nn.Parameter(distribute_tensor(w0.clone(), mesh, placements))
            p_d.grad = distribute_tensor(g0.clone(), mesh, placements)
            p_r = torch.nn.Parameter(w0.clone())
            p_r.grad = g0.clone()
            opt_d = heavyball.AdamW([p_d], lr=0.05, storage_dtype=storage)
            opt_r = heavyball.AdamW([p_r], lr=0.05, storage_dtype=storage, cross_layer_sharding=False)
            torch.manual_seed(500 + rank * 73)
            opt_d.step()
            torch.manual_seed(999)
            opt_r.step()
            sr_ok &= torch.equal(p_d.full_tensor(), p_r)
        check(f"{label} deterministic SR (bfloat16 & float16) bit-identical to single-GPU", sr_ok)

    # 5. Real PyTorch 2D FSDP2+TP (parallelize_module + fully_shard) producing (_StridedShard(0, sf=2), Shard(0)).
    class _TPMLP(torch.nn.Module):
        def __init__(self, d=32, h=34):
            super().__init__()
            self.norm = torch.nn.RMSNorm(d)
            self.w1 = torch.nn.Linear(d, h, bias=False)
            self.w2 = torch.nn.Linear(h, d, bias=False)

        def forward(self, x):
            return self.w2(torch.nn.functional.gelu(self.w1(self.norm(x))))

    # Verify exchanges (Exchange(mode="shard"|"world"), AllGatherExchange) on _StridedShard shapes.
    strided_pl = (_StridedShard(0, split_factor=2), Shard(0))
    torch.manual_seed(130)
    strided_fulls = [torch.randn(s, device="cuda", dtype=torch.float64) for s in [(12, 7), (8, 5), (16, 6)]]
    strided_dts = [distribute_tensor(t.clone(), mesh_2d, strided_pl) for t in strided_fulls]
    strided_lays = [layout(dt) for dt in strided_dts]
    strided_locs = [dt.to_local() for dt in strided_dts]
    strided_dts_t = [t.dtype for t in strided_locs]
    strided_owners = owners([t.numel() for t in strided_fulls], dist.get_world_size())
    s_ex_ok = True
    for ex in (
        Exchange(strided_lays, strided_owners, mode="shard"),
        Exchange(strided_lays, strided_owners, mode="world"),
        AllGatherExchange(strided_lays),
    ):

        def _sfn(ls, _ex=ex, _dt=strided_dts_t):
            got = _ex.gather(ls, _dt)
            return _ex.scatter([None if g is None else 2 * g + 1 for g in got], ls, _dt)

        out = compile_step(_sfn, combo=True)(strided_locs)
        s_ex_ok &= all(
            torch.equal(o, (2 * f + 1)[lay.local_slice]) for o, lay, f in zip(out, strided_lays, strided_fulls)
        )
    check("2d_strided_shard uneven Exchange(shard/world)/AllGatherExchange compiled", s_ex_ok)

    # Full parallelize_module + fully_shard parity across AdamW, MuonAdamW, SOAP, PSGDKron, Oblique, row_ball.
    for opt_label, cls, kw in (
        ("AdamW_mw", heavyball.AdamW, dict(lr=1e-2, storage_dtype="bfloat16+8", master_weights=True)),
        ("MuonAdamW_mw", heavyball.MuonAdamW, dict(lr=1e-2, storage_dtype="bfloat16+8", master_weights=True)),
        (
            "SOAP_mw",
            heavyball.SOAP,
            dict(lr=1e-2, precondition_frequency=2, storage_dtype="bfloat16+8", master_weights=True),
        ),
        (
            "PSGDKron_mw",
            heavyball.PSGDKron,
            dict(lr=1e-2, max_size_triangular=64, storage_dtype="bfloat16+8", master_weights=True),
        ),
        ("Oblique", heavyball.Oblique, dict(lr=1e-2)),
        ("row_ball_init", heavyball.AdamW, dict(lr=1e-2, post=(heavyball.row_ball(),))),
    ):
        dt = torch.bfloat16 if "_mw" in opt_label else torch.float64
        torch.manual_seed(140)
        m_2d = _TPMLP(32).to("cuda", dt)
        m_ref = _TPMLP(32).to("cuda", dt)
        m_ref.load_state_dict(m_2d.state_dict())
        parallelize_module(m_2d, mesh_2d["tp"], {"w1": ColwiseParallel(), "w2": RowwiseParallel()})
        fully_shard(m_2d, mesh=mesh_2d["fsdp"])
        assert any(isinstance(pl, _StridedShard) for pl in m_2d.w1.weight.placements)
        opt_2d = cls(m_2d.parameters(), **kw)
        opt_r = cls(m_ref.parameters(), cross_layer_sharding=False, **kw)
        counters.clear()
        for step_i in range(3):
            gen = torch.Generator("cuda").manual_seed(150 + step_i)
            x = torch.randn(4, 8, 32, device="cuda", dtype=dt, generator=gen)
            opt_2d.zero_grad(set_to_none=True)
            opt_r.zero_grad(set_to_none=True)
            m_2d(x).float().square().mean().backward()
            # Feed the exact gathered 2D gradients to the single-GPU reference so parity tests
            # HeavyBall's _StridedShard/2D optimizer math without bf16 split-K matmul noise.
            for p, q in zip(m_2d.parameters(), m_ref.parameters()):
                q.grad = p.grad.full_tensor().clone()
            opt_2d.step()
            opt_r.step()
        breaks = len(counters["graph_break"])
        tol = 1e-3 if dt is torch.bfloat16 else 1e-8
        ok_2d = breaks == 0 and all(
            torch.allclose(p.full_tensor().float(), q.float(), rtol=tol, atol=tol)
            for p, q in zip(m_2d.parameters(), m_ref.parameters())
        )
        check(f"2d_fsdp2_tp_parallelize_module {opt_label} matches single (0 breaks)", ok_2d)

    # 6. Empty trailing shard on Shard(1) with row_ball and row_sphere must NOT deadlock and match single-GPU.
    rb_ok = True
    for _cname, make_c in (
        ("row_ball_fixed", lambda: heavyball.row_ball(1.0)),
        ("row_ball_init", lambda: heavyball.row_ball()),
        ("row_sphere_fixed", lambda: heavyball.row_sphere(1.0)),
        ("row_sphere_init", lambda: heavyball.row_sphere()),
    ):
        torch.manual_seed(160)
        w0 = torch.randn(4, 1, device="cuda", dtype=torch.float64) * 2.0
        g0 = torch.randn(4, 1, device="cuda", dtype=torch.float64) * 3.0
        p_d = torch.nn.Parameter(distribute_tensor(w0.clone(), mesh_1d, (Shard(1),)))
        p_d.grad = distribute_tensor(g0.clone(), mesh_1d, (Shard(1),))
        p_r = torch.nn.Parameter(w0.clone())
        p_r.grad = g0.clone()
        heavyball.SGD([p_d], lr=0.5, beta=0.0, post=make_c()).step()
        heavyball.SGD([p_r], lr=0.5, beta=0.0, post=make_c(), cross_layer_sharding=False).step()
        rb_ok &= torch.allclose(p_d.full_tensor(), p_r, rtol=1e-9, atol=1e-9)
    check("Shard(1) empty trailing shard row_ball/row_sphere no deadlock & matches single", rb_ok)

    # 7. Mixed 1D FSDP2 (embed/head on dp=2 sub-mesh) + 2D FSDP2+TP (blocks on 2x2 mesh): owners must agree on all 4 ranks!
    class _Mixed2DLM(torch.nn.Module):
        def __init__(self, d=32, vocab=65):
            super().__init__()
            self.embed = torch.nn.Embedding(vocab, d)
            self.block = torch.nn.Sequential(
                torch.nn.RMSNorm(d),
                torch.nn.Linear(d, 2 * d, bias=False),
                torch.nn.GELU(),
                torch.nn.Linear(2 * d, d, bias=False),
            )
            self.head = torch.nn.Linear(d, vocab, bias=False)

        def forward(self, idx):
            x = self.embed(idx)
            return self.head(x + self.block(x))

    mixed_ok = True
    for cls, kw in (
        (heavyball.PSGDKron, dict(lr=1e-2, max_size_triangular=64, storage_dtype="bfloat16+8", master_weights=True)),
        (
            heavyball.SOAP,
            dict(lr=1e-2, precondition_frequency=2, storage_dtype="bfloat16+8", master_weights=True),
        ),
        (heavyball.MuonAdamW, dict(lr=1e-2, storage_dtype="bfloat16+8", master_weights=True)),
    ):
        torch.manual_seed(170)
        m_mix = _Mixed2DLM().to("cuda", torch.bfloat16)
        parallelize_module(m_mix.block, mesh_2d["tp"], {"1": ColwiseParallel(), "3": RowwiseParallel()})
        fully_shard(m_mix.block, mesh=mesh_2d["fsdp"])
        fully_shard(m_mix, mesh=mesh_2d["fsdp"])
        opt_mix = cls(m_mix.parameters(), **kw)
        # Verify all 4 ranks agree on owners of 2D block weights!
        for bp in (m_mix.block[1].weight, m_mix.block[3].weight):
            own_t = torch.tensor([opt_mix._owners[id(bp)]], device="cuda")
            all_own = [torch.empty_like(own_t) for _ in range(dist.get_world_size())]
            dist.all_gather(all_own, own_t)
            mixed_ok &= all(torch.equal(all_own[0], o) for o in all_own[1:])
        toks = torch.randint(0, 65, (2, 8), device="cuda", generator=torch.Generator("cuda").manual_seed(180))
        for _ in range(2):
            opt_mix.zero_grad(set_to_none=True)
            m_mix(toks).float().square().mean().backward()
            opt_mix.step()
        mixed_ok &= all(torch.isfinite(p.to_local()).all().item() for p in m_mix.parameters())
    check("mixed 1D FSDP2 (embed/head) + 2D FSDP2+TP (blocks) PSGDKron/SOAP/MuonAdamW owner agreement & step", mixed_ok)


def main():
    started = time.monotonic()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    for name, mesh_shape in (("hsdp2x2", (2, 2)), ("fsdp4", (4,)), ("replicated", ())):
        setting(name, mesh_shape)
    # Fewer leaves than ranks (empty owner ranks) in bf16.
    setting("empty_owner_bf16_fsdp4", (4,), shapes=[(5, 4), (3, 6)], dtypes=[torch.bfloat16, torch.bfloat16])
    # Mixed-dtype leaves in one exchange group.
    setting(
        "mixed_dtype_hsdp2x2",
        (2, 2),
        shapes=[(5, 4), (6, 3), (2, 7)],
        dtypes=[torch.bfloat16, torch.float32, torch.float64],
    )
    # AllGatherExchange (cross_layer_sharding=False) under uneven/empty shards.
    setting("all_gather_fsdp4", (4,), use_all_gather=True)
    setting("all_gather_hsdp2x2", (2, 2), use_all_gather=True)
    # Counter-hashed stochastic rounding stays bit-identical across HSDP replicas under divergent RNG.
    hsdp_deterministic_rounding()
    # Native PyTorch sub-mesh FSDP2 (PP/EP) and TP Shard(1) / 2D (Shard(0), Shard(1)) sharding.
    submesh_pp_fsdp()
    tp_and_2d_sharding()
    dist.barrier()
    if dist.get_rank() == 0:
        print(
            f"SUMMARY passed={sum(RESULTS)} failed={len(RESULTS) - sum(RESULTS)} total={len(RESULTS)} "
            f"skipped=0 device={torch.cuda.get_device_name()} torch={torch.__version__} mode={heavyball.MODE} "
            f"wall_s={time.monotonic() - started:.3f}",
            flush=True,
        )
    dist.destroy_process_group()
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
