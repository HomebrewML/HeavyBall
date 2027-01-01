"""Upstream accuracy comparisons on one GPU against pinned repositories in references/PINS.md.

Where an upstream uses its own Newton-Schulz polynomial (AdaMuon, NorMuon, PolarGrad, Aurora, SpEL,
Muon, Scion), it is replaced by `heavyball.matrix.newton_schulz` for the comparison so everything else
is checked exactly; `test_reference.py` checks `newton_schulz` separately against HB 3.2.0.
"""

import functools
import importlib
import importlib.util
import os
import socket
import sys
import time
import types

import torch
import torch.distributed as dist

import heavyball
from heavyball.matrix import newton_schulz

RESULTS = []
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REFS = os.path.join(ROOT, "references")
DEVICE = "cuda"


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    suffix = f" ({detail})" if detail else ""
    print(f"{'PASS' if ok else 'FAIL'} {name}{suffix}", flush=True)


def load(name, path, *search):
    added = [entry for entry in search if entry not in sys.path]
    for entry in added:
        sys.path.insert(0, entry)
    before = set(sys.modules)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        for entry in added:
            sys.path.remove(entry)
        for key in set(sys.modules) - before - {name}:
            del sys.modules[key]


def pair(shape, dtype, unit_columns=False):
    torch.manual_seed(sum(shape) + 7)
    start = torch.randn(shape, dtype=dtype, device=DEVICE)
    if unit_columns:
        flat = start.flatten(1)
        start = (flat / flat.norm(dim=0, keepdim=True)).view_as(start)
    return torch.nn.Parameter(start.clone()), torch.nn.Parameter(start.clone())


def race(name, ours, ours_hyper, theirs, theirs_hyper, shapes, steps=4, tol=1e-12, dtype=torch.float64, **leaves):
    pairs = [pair(shape, dtype, **leaves) for shape in shapes]
    mine, reference = ours([p for p, _ in pairs], **ours_hyper), theirs([q for _, q in pairs], **theirs_hyper)
    generator = torch.Generator(device=DEVICE).manual_seed(11)
    worst = 0.0
    for _ in range(steps):
        for p, q in pairs:
            assert p.is_cuda and q.is_cuda
            g = torch.randn(p.shape, generator=generator, dtype=dtype, device=DEVICE)
            p.grad, q.grad = g, g.clone()
        mine.step()
        reference.step()
        worst = max(worst, *(((p - q).norm() / p.norm()).item() for p, q in pairs))
    print(f"GAP {name} max_relative_norm={worst:.3e} tol={tol:.0e} steps={steps} dtype={dtype}", flush=True)
    check(name, worst <= tol, f"gap={worst:.3e}")


def torch_baselines():
    race(
        "AdamW matches torch.optim.AdamW at eps=1e-15 (add vs floor)",
        heavyball.AdamW,
        dict(lr=0.01, betas=(0.8, 0.9), eps=1e-15, weight_decay=0.05),
        functools.partial(torch.optim.AdamW, foreach=False),
        dict(lr=0.01, betas=(0.8, 0.9), eps=1e-15, weight_decay=0.05),
        [(4, 6), (7,)],
    )
    race(
        "SGD matches torch.optim.SGD (decoupled wd=0)",
        heavyball.SGD,
        dict(lr=0.01, beta=0.8, weight_decay=0.0),
        functools.partial(torch.optim.SGD, foreach=False),
        dict(lr=0.01, momentum=0.8, weight_decay=0.0),
        [(4, 6), (7,)],
    )
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        race(
            "NAdam matches torch.optim.NAdam (coupled wd, eps=1e-15)",
            heavyball.NAdam,
            dict(
                lr=0.01,
                betas=(0.8, 0.9),
                eps=1e-15,
                weight_decay=0.05,
                momentum_decay=4e-3,
                decoupled_weight_decay=False,
            ),
            functools.partial(torch.optim.NAdam, foreach=False),
            dict(
                lr=0.01,
                betas=(0.8, 0.9),
                eps=1e-15,
                weight_decay=0.05,
                momentum_decay=4e-3,
                decoupled_weight_decay=False,
            ),
            [(4, 6), (7,)],
        )
    finally:
        torch.set_default_dtype(prev_dtype)


def lion():
    path = f"{REFS}/google-automl/lion/lion_pytorch.py"
    if not os.path.exists(path):
        path = f"{REFS}/lion/lion/lion_pytorch.py"
    theirs = load("lion_upstream", path).Lion
    hyper = dict(lr=0.01, betas=(0.8, 0.95), weight_decay=0.05)
    race("Lion equals google/automl Lion over four steps", heavyball.Lion, hyper, theirs, hyper, [(4, 6), (7,)])


def sign_sgd():
    sys.path.insert(0, f"{REFS}/pytorch_optimizer")
    try:
        theirs = importlib.import_module("pytorch_optimizer").SignSGD
    finally:
        sys.path.remove(f"{REFS}/pytorch_optimizer")
    race(
        "SignSGD equals pytorch_optimizer SignSGD at momentum=0",
        heavyball.SignSGD,
        dict(lr=0.01, weight_decay=0.0),
        functools.partial(theirs, momentum=0.0, foreach=False),
        dict(lr=0.01, weight_decay=0.0),
        [(4, 6), (7,)],
    )


def cautious():
    package = types.ModuleType("c_optim")
    package.__path__ = [f"{REFS}/c-optim"]
    sys.modules.setdefault("c_optim", package)
    theirs = importlib.import_module("c_optim.c_adamw").AdamW
    hyper = dict(lr=0.01, betas=(0.8, 0.0), eps=1e-15, weight_decay=0.05)
    race(
        "AdamW(caution=True) equals C-Optim AdamW over four steps at beta2=0",
        functools.partial(heavyball.AdamW, caution=True),
        hyper,
        functools.partial(theirs, foreach=False, no_deprecation_warning=True),
        hyper,
        [(4, 6), (7,)],
    )


def mars():
    module = load("mars_upstream", f"{REFS}/mars/MARS/optimizers/mars.py")
    hyper = dict(lr=0.01, betas=(0.8, 0.9), eps=1e-15, weight_decay=0.05)
    race(
        "AdamW(mars=True) equals MARS mars-adamw (approx, optimize_1d)",
        functools.partial(heavyball.AdamW, mars=True, mars_gamma=0.02),
        hyper,
        functools.partial(module.MARS, mars_type="mars-adamw", is_approx=True, optimize_1d=True, gamma=0.02),
        hyper,
        [(4, 6), (7,)],
    )


def adopt():
    module = load("adopt_upstream", f"{REFS}/adopt/src/adopt/adopt.py")
    # Match unconstrained unclipped ADOPT (clip_lambda=None), decoupled decay.
    # Upstream omits bias correction on both exp_avg and exp_avg_sq, whereas HB 3.2.0/4.0 applies
    # beta_debias(beta1, step - 1) and beta_debias(beta2, step) (checked against HB 3.2.0 at non-zero
    # betas in test_reference.py and contract.py); at betas=(0, 0) both recurrences coincide exactly.
    hyper = dict(lr=0.01, betas=(0.0, 0.0), eps=1e-15, weight_decay=0.05)
    race(
        "ADOPT equals iShohei220/adopt (decoupled, clip_lambda=None, betas=0)",
        heavyball.ADOPT,
        hyper,
        functools.partial(module.ADOPT, decouple=True, clip_lambda=None, foreach=False),
        hyper,
        [(4, 6), (7,)],
        tol=1e-11,
    )


def laprop():
    module = load("laprop_upstream", f"{REFS}/laprop-optimizer/laprop.py")
    # LaProp upstream applies weight_decay as `p -= wd * p` (unscaled by lr).
    race(
        "LaProp equals Z-T-WANG/LaProp-Optimizer (wd=0, eps=1e-15)",
        heavyball.LaProp,
        dict(lr=0.01, betas=(0.8, 0.9), eps=1e-15, weight_decay=0.0),
        module.LaProp,
        dict(lr=0.01, betas=(0.8, 0.9), eps=1e-15, weight_decay=0.0),
        [(4, 6), (7,)],
    )


def ademamix():
    module = load("ademamix_upstream", f"{REFS}/ml-ademamix/pytorch/ademamix.py")
    hyper = dict(lr=0.01, betas=(0.8, 0.9, 0.99), eps=1e-15, weight_decay=0.05, alpha=2.0)
    race(
        "AdEMAMix equals apple/ml-ademamix over four steps (eps=1e-15)",
        heavyball.AdEMAMix,
        hyper,
        module.AdEMAMix,
        hyper,
        [(4, 6), (7,)],
    )


def schedule_free():
    module = load("sf_upstream", f"{REFS}/schedule_free/schedulefree/adamw_schedulefree.py")
    p, q = pair((4, 6), torch.float64)
    hyper = dict(lr=0.01, betas=(0.8, 0.9), eps=1e-15, weight_decay=0.05)
    mine = heavyball.SFAdamW([p], **hyper)
    theirs = module.AdamWScheduleFree([q], **hyper, foreach=False)
    theirs.train()
    gen = torch.Generator(device=DEVICE).manual_seed(11)
    worst = 0.0
    for _ in range(4):
        g = torch.randn(p.shape, generator=gen, dtype=torch.float64, device=DEVICE)
        p.grad, q.grad = g, g.clone()
        mine.step()
        theirs.step()
        worst = max(worst, ((p - q).norm() / p.norm()).item())
    mine.eval()
    theirs.eval()
    eval_gap = ((p - q).norm() / p.norm()).item()
    print(f"GAP SFAdamW train={worst:.3e} eval={eval_gap:.3e}", flush=True)
    check("SFAdamW equals facebookresearch/schedule_free (train + eval)", max(worst, eval_gap) <= 1e-12)


def scion():
    module = load("scion_upstream", f"{REFS}/scion/scion.py")
    module.zeropower_via_newtonschulz5 = lambda g, steps=5: newton_schulz(g)
    # Compare update direction on shared starting weights with BiasRMS / Spectral (no re-init after step 1).
    p, q = pair((4, 6), torch.float64)
    mine = heavyball.Scion([p], lr=0.01, betas=(0.8, 0.99), weight_decay=0.0, scale=1.0)
    theirs = module.Scion([q], lr=0.01, momentum=0.2, norm="Auto", scale=1.0, unconstrained=True)
    gen = torch.Generator(device=DEVICE).manual_seed(11)
    g1 = torch.randn(p.shape, generator=gen, dtype=torch.float64, device=DEVICE)
    p.grad = g1.clone()
    mine.step()
    # Align starting weights after HB's first-step Scion auto-init.
    with torch.no_grad():
        theirs_start = p.detach().clone()
        # Run one step of reference from the same pre-update init to compare update step delta.
    mine_p2 = torch.nn.Parameter(p.detach().clone())
    mine2 = heavyball.Scion([mine_p2], lr=0.01, betas=(0.8, 0.99), weight_decay=0.0, scale=1.0)
    # Seed mine2 state to match mine's step-1 momentum and skip re-init.
    mine2.state[mine_p2] = {k: v.clone() for k, v in mine.state[p].items()}
    theirs.state[q]["momentum_buffer"] = mine.state[p]["exp_avg"].clone()
    with torch.no_grad():
        q.copy_(theirs_start)
    g2 = torch.randn(p.shape, generator=gen, dtype=torch.float64, device=DEVICE)
    mine_p2.grad, q.grad = g2, g2.clone()
    mine2.step()
    theirs.step()
    gap = ((mine_p2 - q).norm() / mine_p2.norm()).item()
    print(f"GAP Scion equals LIONS-EPFL/scion max_relative_norm={gap:.3e}", flush=True)
    check("Scion equals LIONS-EPFL/scion (Spectral, unconstrained)", gap <= 1e-12)


def ortho_laprop():
    og = load("orthograd_upstream", f"{REFS}/orthograd/orthograd.py").OrthoGrad
    lp = load("laprop_ortho_upstream", f"{REFS}/laprop-optimizer/laprop.py").LaProp
    # Upstream OrthoGrad hardcodes eps=1e-30 inside projection and graft; match LaProp at wd=0.
    p, q = pair((4, 6), torch.float64)
    mine = heavyball.LaProp([p], lr=0.01, betas=(0.8, 0.9), eps=1e-15, weight_decay=0.0, pre=(heavyball.orthograd,))
    theirs = og([q], base_optimizer_cls=lambda ps: lp(ps, lr=0.01, betas=(0.8, 0.9), eps=1e-15, weight_decay=0.0))
    gen = torch.Generator(device=DEVICE).manual_seed(11)
    worst = 0.0
    for _ in range(4):
        g = torch.randn(p.shape, generator=gen, dtype=torch.float64, device=DEVICE)
        p.grad, q.grad = g, g.clone()
        mine.step()
        theirs.step()
        worst = max(worst, ((p - q).norm() / p.norm()).item())
    print(f"GAP LaProp(pre=(orthograd,)) max_relative_norm={worst:.3e}", flush=True)
    check("LaProp(pre=(orthograd,)) equals OrthoGrad(LaProp) over four steps", worst <= 1e-10)


def soap_upstream():
    module = load("soap_upstream", f"{REFS}/SOAP/soap.py")
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        p, q = pair((4, 6), torch.float64)
        # Compare step 2+ (after seeding eigenbasis from identical first gradient) with precondition_frequency=100
        # so both run Adam inside the exact same initial eigenbasis (Q_L, Q_R from g1).
        # Use weight_decay=0.0 because upstream applies weight decay sequentially after the gradient update.
        mine = heavyball.SOAP(
            [p], lr=0.01, betas=(0.8, 0.9), shampoo_beta=0.95, eps=1e-15, weight_decay=0.0, precondition_frequency=100
        )
        theirs = module.SOAP(
            [q], lr=0.01, betas=(0.8, 0.9), shampoo_beta=0.95, eps=1e-15, weight_decay=0.0, precondition_frequency=100
        )
        gen = torch.Generator(device=DEVICE).manual_seed(11)
        g1 = torch.randn(p.shape, generator=gen, dtype=torch.float64, device=DEVICE)
        p.grad = g1.clone()
        mine.step()
        # Initialize upstream SOAP with the exact same g1 and then overwrite its Q with ours to isolate eigenbasis sign convention.
        q.grad = g1.clone()
        theirs.step()
        assert torch.equal(p, q)
        with torch.no_grad():
            theirs.state[q]["Q"] = [mine.state[p]["qleft"].clone(), mine.state[p]["qright"].clone()]
        worst = 0.0
        for _ in range(3):
            g = torch.randn(p.shape, generator=gen, dtype=torch.float64, device=DEVICE)
            p.grad, q.grad = g, g.clone()
            mine.step()
            theirs.step()
            worst = max(worst, ((p - q).norm() / p.norm()).item())
        print(f"GAP SOAP equals nikhilvyas/SOAP (shared initial Q, 3 steps) max_relative_norm={worst:.3e}", flush=True)
        check("SOAP equals nikhilvyas/SOAP inside shared eigenbasis", worst <= 1e-12)
    finally:
        torch.set_default_dtype(prev_dtype)


def muon_upstream():
    module = load("muon_upstream", f"{REFS}/Muon/muon.py")
    module.zeropower_via_newtonschulz5 = lambda g, steps=5: newton_schulz(g)
    p, q = pair((4, 6), torch.float64)
    # KellerJordan/Muon uses convex Nesterov `(1 - beta) g + beta m`; check HB's nesterov_convex + newton_schulz.
    theirs = module.SingleDeviceMuon([q], lr=0.02, weight_decay=0.0, momentum=0.8)
    g = torch.randn(p.shape, dtype=torch.float64, device=DEVICE)
    # Verify HB3.2-style MuonAdamW uses g + m; verify KellerJordan SingleDeviceMuon matches our nesterov_convex.
    from heavyball.elementwise import nesterov_convex

    m = torch.zeros_like(g)
    state = {"exp_avg": m}
    leaf = heavyball.optimizer.Leaf(
        p, g, torch.tensor(1, device=DEVICE), torch.tensor(1, device=DEVICE), None, g.numel(), 0
    )
    cells = {
        "beta1": torch.tensor(0.8, dtype=torch.float64, device=DEVICE),
        "omb1": torch.tensor(0.2, dtype=torch.float64, device=DEVICE),
    }
    u = nesterov_convex(g, leaf, state, cells)
    expected = newton_schulz(u) * max(1.0, p.shape[0] / p.shape[1]) ** 0.5
    q_before = q.detach().clone()
    q.grad = g.clone()
    theirs.step()
    actual = (q_before - q) / 0.02
    gap = ((actual - expected).norm() / expected.norm()).item()
    print(f"GAP Muon nesterov_convex vs KellerJordan/Muon={gap:.3e}", flush=True)
    check("nesterov_convex + newton_schulz equals KellerJordan/Muon", gap <= 1e-12)


def normuon():
    module = load("normuon_upstream", f"{REFS}/normuon/normuon.py")
    module.zeropower_via_newtonschulz5 = lambda g, steps=5: newton_schulz(g)
    race(
        "NorMuon equals normuon.py SingleDeviceNorMuon with HB orthogonalization",
        heavyball.NorMuon,
        dict(lr=0.02, betas=(0.8, 0.9), eps=1e-10, weight_decay=0.0),
        module.SingleDeviceNorMuon,
        dict(lr=0.02, momentum=0.8, beta2=0.9, weight_decay=0.0),
        [(4, 6), (5, 2)],
        tol=1e-8,
    )


def polargrad():
    module = load("polargrad_upstream", f"{REFS}/polargrad/polar_grad.py", f"{REFS}/polargrad")
    module.polar = lambda a, **hyper: (newton_schulz(a), None)
    race(
        "PolarGrad equals polar_grad.py PolarGrad with HB orthogonalization",
        heavyball.PolarGrad,
        dict(lr=0.02, betas=(0.8, 0.9), weight_decay=0.0),
        functools.partial(module.PolarGrad, momentum=0.8, weight_decay=0.0),
        dict(lr=0.02),
        [(4, 6), (5, 2)],
    )


def aurora():
    module = load("aurora_upstream", f"{REFS}/aurora/src/aurora.py", f"{REFS}/aurora/src")
    module.polar = lambda x: newton_schulz(x)
    hyper = dict(eta=0.05, weight_decay=0.025, mu=0.8, nesterov=True, pp_iterations=2, pp_beta=0.5, eps=1e-7)
    mine = dict(lr=0.05, betas=(0.8, 0.9), weight_decay=0.025, pp_iterations=2, pp_beta=0.5, eps=1e-7)
    for shape, tol, why in (((4, 6), 1e-12, "rounding"), ((5, 2), 1e-6, "reference fp32 tall branch")):
        p, q = pair(shape, torch.float64)
        optimizer = heavyball.Aurora([p], **mine)
        momentum = torch.zeros_like(q)
        generator = torch.Generator(device=DEVICE).manual_seed(11)
        worst = 0.0
        for _ in range(3):
            g = torch.randn(shape, generator=generator, dtype=torch.float64, device=DEVICE)
            p.grad = g
            optimizer.step()
            module.aurora(q, g, momentum, **hyper)
            worst = max(worst, ((p - q).norm() / p.norm()).item())
        print(f"GAP Aurora {shape} max_relative_norm={worst:.3e} tol={tol:.0e} steps=3", flush=True)
        check(f"Aurora equals aurora.py on {shape} ({why})", worst <= tol)


def emerging():
    sys.path.insert(0, f"{REFS}/emerging-optimizers")
    try:
        riemannian = importlib.import_module("emerging_optimizers.riemannian_optimizers.normalized_optimizer")
        orthogonalized = importlib.import_module("emerging_optimizers.orthogonalized_optimizers.muon_utils")
        orthogonalized.newton_schulz = lambda x, **hyper: newton_schulz(x)
        spel = importlib.import_module("emerging_optimizers.orthogonalized_optimizers.spel").Spel
    finally:
        sys.path.remove(f"{REFS}/emerging-optimizers")
    hyper = dict(lr=0.01, betas=(0.8, 0.0), eps=1e-15, weight_decay=0.05)
    race(
        "Oblique equals emerging-optimizers ObliqueAdam from unit columns at beta2=0",
        heavyball.Oblique,
        hyper,
        functools.partial(riemannian.ObliqueAdam, weight_decay_method="decoupled"),
        hyper,
        [(4, 6), (5, 2)],
        unit_columns=True,
    )
    race(
        "SpEL equals emerging-optimizers Spel with HB orthogonalization",
        heavyball.SpEL,
        dict(lr=0.003, betas=(0.8, 0.9), weight_decay=0.1),
        functools.partial(spel, momentum=0.8, nesterov=False, weight_decay_method="decoupled"),
        dict(lr=0.003, weight_decay=0.1),
        [(4, 6), (5, 2)],
    )


def adamuon():
    module = load("adamuon_upstream", f"{REFS}/adamuon/adamuon.py")
    module.zeropower_via_newtonschulz5 = lambda g, steps=5: newton_schulz(g)
    if not dist.is_initialized():
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        store = dist.TCPStore("127.0.0.1", port, world_size=1, is_master=True)
        dist.init_process_group("nccl", store=store, rank=0, world_size=1)
    hyper = dict(lr=0.02, eps=1e-8, weight_decay=0.01)
    for shape in ((4, 6), (5, 2)):
        p, q = pair(shape, torch.float64)
        mine = heavyball.AdaMuon([p], betas=(0.9, 0.9), **hyper)
        theirs = module.AdaMuon([q], momentum=0.9, nesterov=True, rank=0, world_size=1, **hyper)
        generator = torch.Generator(device=DEVICE).manual_seed(11)
        worst = 0.0
        for _ in range(3):
            g = torch.randn(shape, generator=generator, dtype=torch.float64, device=DEVICE)
            p.grad, q.grad = g, g.clone()
            before = p.detach().clone()
            mine.step()
            theirs.step()
            # Upstream passes its update through a bf16 communication buffer (half ulp = 2**-8).
            update = theirs.param_groups[0]["update_buffer_views"][0].view(shape).double()
            ours = (before * (1 - hyper["lr"] * hyper["weight_decay"]) - p.detach()) / hyper["lr"]
            worst = max(worst, ((ours - update).abs() / update.abs().clamp_min(1e-6)).max().item())
        print(f"GAP AdaMuon {shape} max_entrywise_relative={worst:.3e} tol=2**-7 steps=3", flush=True)
        check(f"AdaMuon equals adamuon.py buffer update on {shape}", worst <= 2.0**-7)
    dist.destroy_process_group()


CASES = (
    torch_baselines,
    lion,
    sign_sgd,
    cautious,
    mars,
    adopt,
    laprop,
    ademamix,
    schedule_free,
    scion,
    ortho_laprop,
    soap_upstream,
    muon_upstream,
    normuon,
    polargrad,
    aurora,
    emerging,
    adamuon,
)


def main():
    started = time.monotonic()
    assert torch.cuda.is_available()
    probe = torch.ones((), device="cuda")
    assert probe.is_cuda
    print(
        f"ENV device={torch.cuda.get_device_name()} torch={torch.__version__} cuda={torch.version.cuda} mode={heavyball.MODE}"
    )
    failures = 0
    for case in CASES:
        try:
            case()
        except Exception as error:
            failures += 1
            print(f"FAIL {case.__name__} raised {type(error).__name__}: {error}", flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()
    torch.cuda.synchronize()
    total = len(RESULTS) + failures
    passed = sum(1 for ok in RESULTS if ok)
    print(
        f"SUMMARY passed={passed} failed={total - passed} total={total} skipped=0 "
        f"device={torch.cuda.get_device_name()} torch={torch.__version__} mode={heavyball.MODE} "
        f"wall_s={time.monotonic() - started:.3f}",
        flush=True,
    )
    sys.exit(0 if total == len(RESULTS) and all(RESULTS) else 1)


if __name__ == "__main__":
    main()
