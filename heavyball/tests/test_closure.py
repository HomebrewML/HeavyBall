"""Closure, modal (including bfloat16/bfloat16+8), SplitOpt, and composable options gate on CUDA."""

import copy
import sys
import time

import torch

import heavyball

RESULTS = []
DEVICE = "cuda"


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    suffix = f" ({detail})" if detail else ""
    print(f"{'PASS' if ok else 'FAIL'} {name}{suffix}", flush=True)


def model(seed, dtype=torch.float64):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.Tanh(), torch.nn.Linear(6, 2)).to(DEVICE, dtype)


def run(net, optimizer, steps):
    for step in range(steps):
        torch.manual_seed(100 + step)
        x = torch.randn(8, 4, device=DEVICE, dtype=torch.float64)

        def closure(x=x):
            optimizer.zero_grad()
            loss = (net(x).square() * torch.linspace(0.5, 1.5, 2, device=DEVICE, dtype=torch.float64)).mean()
            loss.backward()
            return loss

        optimizer.step(closure)


def modal_hb32():
    import heavyball32
    import heavyball32.utils

    heavyball32.utils.compile_mode = None
    for name, hyper in (
        ("SFAdamW", dict(lr=0.05, betas=(0.8, 0.9), eps=1e-6, weight_decay=0.05)),
        ("MSAMLaProp", dict(lr=0.05, betas=(0.8, 0.9), eps=1e-6, weight_decay=0.05, sam_step_size=0.2)),
    ):
        ours, theirs = model(3), model(3)
        mine = getattr(heavyball, name)(ours.parameters(), **hyper)
        reference = getattr(heavyball32, name)(theirs.parameters(), **hyper)
        for step in range(3):
            torch.manual_seed(300 + step)
            x = torch.randn(8, 4, device=DEVICE, dtype=torch.float64)
            for net, opt in ((ours, mine), (theirs, reference)):
                opt.zero_grad()
                net(x).square().mean().backward()
                opt.step()
        mine.eval()
        reference.eval()
        after_eval = all(
            torch.allclose(p, q, rtol=1e-6, atol=1e-6) for p, q in zip(ours.parameters(), theirs.parameters())
        )
        mine.train()
        reference.train()
        after_train = all(
            torch.allclose(p, q, rtol=1e-6, atol=1e-6) for p, q in zip(ours.parameters(), theirs.parameters())
        )
        check(f"{name} eval() and train() match HB 3.2.0", after_eval and after_train)
        mine.eval()
        state = mine.state_dict()
        check(f"{name} checkpoint carries the mode", state["param_groups"][0]["train_mode"] is False)
        ours, theirs = model(4), model(4)
        mine = getattr(heavyball, name)(ours.parameters(), **hyper)
        reference = getattr(heavyball32, name)(theirs.parameters(), **hyper)
        for step in range(4):
            torch.manual_seed(400 + step)
            x = torch.randn(8, 4, device=DEVICE, dtype=torch.float64)
            for net, opt in ((ours, mine), (theirs, reference)):
                opt.zero_grad()
                net(x).square().mean().backward()
                skip = list(net.parameters())[step % 4]
                skip.grad = None
                opt.step()
        same = all(torch.allclose(p, q, rtol=1e-6, atol=1e-6) for p, q in zip(ours.parameters(), theirs.parameters()))
        check(f"{name} with a leaf skipping each step matches HB 3.2.0", same)


def modal_precision_and_guards():
    """SFAdamW, MSAMLaProp, and MSAM across float32, bfloat16, and bfloat16+8: eval/train round-trip,
    checkpoint save in eval() -> load -> train() -> step, and RuntimeError on step() while in eval()."""
    specs = (
        ("SFAdamW", heavyball.SFAdamW, dict(lr=0.05, betas=(0.8, 0.9), eps=1e-6, weight_decay=0.05)),
        (
            "MSAMLaProp",
            heavyball.MSAMLaProp,
            dict(lr=0.05, betas=(0.8, 0.9), eps=1e-6, weight_decay=0.05, sam_step_size=0.2),
        ),
        ("MSAM", heavyball.MSAM, dict(lr=0.05, beta=0.8, weight_decay=0.05, sam_step_size=0.2)),
    )
    for name, cls, hyper in specs:
        for dtype, storage in ((torch.float32, "float32"), (torch.bfloat16, "bfloat16"), (torch.float32, "bfloat16+8")):
            net = model(5, dtype=dtype)
            opt = cls(net.parameters(), **hyper, storage_dtype=storage)
            for step in range(2):
                torch.manual_seed(500 + step)
                x = torch.randn(8, 4, device=DEVICE, dtype=dtype)
                opt.zero_grad()
                net(x).square().mean().backward()
                opt.step()
            before_eval = [p.detach().clone() for p in net.parameters()]
            opt.eval()
            eval_params = [p.detach().clone() for p in net.parameters()]
            # Stepping in eval mode with gradients must raise RuntimeError.
            next(net.parameters()).grad = torch.ones_like(next(net.parameters()))
            raised = False
            try:
                opt.step()
            except RuntimeError:
                raised = True
            opt.zero_grad()
            # Save checkpoint in eval mode, load into fresh optimizer, call train(), and step.
            saved = copy.deepcopy(opt.state_dict())
            restored_net = model(5, dtype=dtype)
            with torch.no_grad():
                for rp, ep in zip(restored_net.parameters(), eval_params):
                    rp.copy_(ep)
            restored = cls(restored_net.parameters(), **hyper, storage_dtype=storage)
            restored.load_state_dict(saved)
            has_ecc = (
                all(
                    "z.ecc" in restored.state[p] and restored.state[p]["z.ecc"].dtype is torch.int8
                    for p in restored_net.parameters()
                )
                if storage == "bfloat16+8"
                else True
            )
            opt.train()
            restored.train()
            if dtype == torch.float32 and storage == "bfloat16+8":
                # MSAM swap stores param through bfloat16+8 (15 fraction bits -> <= 2^-14).
                tol = 2e-4
            elif dtype == torch.bfloat16:
                tol = 2e-2
            elif name == "SFAdamW":
                # Two non-dyadic fp32 lerps (1 - 1/beta1, then 1 - beta1) incur a few fp32 ulps.
                tol = 8 * torch.finfo(torch.float32).eps
            else:
                # MSAM/MSAMLaProp in fp32 swap exact tensors.
                tol = 0.0
            roundtrip = all(torch.allclose(p, b, rtol=tol, atol=tol) for p, b in zip(net.parameters(), before_eval))
            x = torch.randn(8, 4, device=DEVICE, dtype=dtype)
            restored_net(x).square().mean().backward()
            restored.step()
            finite = all(torch.isfinite(p).all().item() for p in restored_net.parameters())
            check(
                f"{name} ({dtype}, {storage}) modal eval/ckpt/train/guard",
                raised and has_ecc and roundtrip and finite and saved["param_groups"][0]["train_mode"] is False,
                f"raised={raised} ecc={has_ecc} rt={roundtrip} fin={finite}",
            )


def splitopt_and_composable():
    net = model(9)
    opt = heavyball.SplitOpt(
        [
            {"params": [net[0].weight, net[0].bias], "optimizer": heavyball.AdamW, "lr": 0.02, "caution": True},
            {"params": [net[2].weight, net[2].bias], "optimizer": heavyball.SGD, "lr": 0.02, "mars": True},
        ]
    )
    x = torch.randn(4, 4, device=DEVICE, dtype=torch.float64)
    for _ in range(2):
        opt.zero_grad()
        net(x).square().mean().backward()
        opt.step()
    saved = copy.deepcopy(opt.state_dict())
    net2 = model(9)
    with torch.no_grad():
        net2.load_state_dict(net.state_dict())
    opt2 = heavyball.SplitOpt(
        [
            {"params": [net2[0].weight, net2[0].bias], "optimizer": heavyball.AdamW, "lr": 0.5, "caution": True},
            {"params": [net2[2].weight, net2[2].bias], "optimizer": heavyball.SGD, "lr": 0.5, "mars": True},
        ]
    )
    opt2.load_state_dict(saved)
    opt.zero_grad()
    opt2.zero_grad()
    for n in (net, net2):
        n(x).square().mean().backward()
    opt.step()
    opt2.step()
    check(
        "SplitOpt step and checkpoint round-trip exact",
        all(torch.equal(p, q) for p, q in zip(net.parameters(), net2.parameters())),
    )
    # Exercise all 6 clipping policies, caution, mars, and palm cleanly on CUDA.
    clips = ("l2_clip", "rmsnorm_clip", "trust_region_clip", "a_law_compress", "mu_law_compress", "softsign_compress")
    for clip_name in clips:
        p = torch.nn.Parameter(torch.full((6,), 1.0, device=DEVICE, dtype=torch.float32))
        o = heavyball.AdamW(
            [p],
            lr=0.01,
            caution=True,
            mars=True,
            palm=True,
            gradient_clipping=clip_name,
            update_clipping=clip_name,
        )
        p.grad = torch.tensor([-2.0, -0.5, 0.0, 0.25, 1.0, 5.0], device=DEVICE)
        o.step()
        check(f"composable AdamW clipping={clip_name}", torch.isfinite(p).all().item() and p.is_cuda)


def wrapper_delegation():
    net = model(21, dtype=torch.float32)
    sam_sf = heavyball.SAM(heavyball.SFAdamW(net.parameters(), lr=0.05), ball=0.1)
    before_init = [p.detach().clone() for p in net.parameters()]
    sam_sf.init_state()
    init_ok = all(bool(sam_sf.optimizer.state[p]) for p in net.parameters()) and all(
        torch.equal(p, b) for p, b in zip(net.parameters(), before_init)
    )
    check("SAM delegates init_state() without mutating parameters", init_ok)
    sam_sf.eval()
    x = torch.randn(4, 4, device=DEVICE, dtype=torch.float32)

    def sam_closure():
        loss = net(x).square().mean()
        loss.backward()
        return loss

    raised_sam = False
    try:
        sam_sf.step(sam_closure)
    except RuntimeError:
        raised_sam = True
    sam_sf.train()
    check("SAM delegates eval()/train() to modal optimizer", raised_sam)

    net2 = model(22, dtype=torch.float32)
    split = heavyball.SplitOpt(
        [
            {"params": [net2[0].weight, net2[0].bias], "optimizer": heavyball.SFAdamW, "lr": 0.05},
            {"params": [net2[2].weight, net2[2].bias], "optimizer": heavyball.AdamW, "lr": 0.05},
        ]
    )
    split.init_state()
    states_ready = all(bool(o.state[p]) for o in split.optimizers for g in o.param_groups for p in g["params"])
    split.eval()
    net2(x).square().mean().backward()
    raised_split = False
    try:
        split.step()
    except RuntimeError:
        raised_split = True
    split.train()
    check("SplitOpt delegates init_state(), eval(), and train()", states_ready and raised_split)


def main():
    started = time.monotonic()
    import heavyball32
    import heavyball32.utils

    heavyball32.utils.compile_mode = None
    hyper = dict(lr=0.05, betas=(0.8, 0.9), eps=1e-6, weight_decay=0.05)
    for adaptive in (True, False):
        # Legacy unnormalized mode (normalizer=None) matches HB 3.2.0 SAMWrapper and unnormalized two-pass formula.
        ours, theirs = model(0), model(0)
        sam = heavyball.SAM(heavyball.AdamW(ours.parameters(), **hyper), ball=0.2, adaptive=adaptive, normalizer=None)
        reference = heavyball32.SAMWrapper(
            list(theirs.parameters()), heavyball32.AdamW(theirs.parameters(), **hyper), ball=0.2
        )
        run(ours, sam, 4)
        if adaptive:
            run(theirs, reference, 4)
            same = all(
                torch.allclose(p, q, rtol=1e-6, atol=1e-6) for p, q in zip(ours.parameters(), theirs.parameters())
            )
            check("SAM(AdamW, normalizer=None) adaptive equals HB 3.2.0 SAMWrapper(AdamW) over four steps", same)
        else:
            twin = model(0)
            inner = heavyball.AdamW(twin.parameters(), **hyper)
            for step in range(4):
                torch.manual_seed(100 + step)
                x = torch.randn(8, 4, device=DEVICE, dtype=torch.float64)
                weights = torch.linspace(0.5, 1.5, 2, device=DEVICE, dtype=torch.float64)
                inner.zero_grad()
                (twin(x).square() * weights).mean().backward()
                old = [p.detach().clone() for p in twin.parameters()]
                with torch.no_grad():
                    for p in twin.parameters():
                        p.add_(p.grad, alpha=0.2)
                inner.zero_grad()
                (twin(x).square() * weights).mean().backward()
                with torch.no_grad():
                    for p, o in zip(twin.parameters(), old):
                        p.copy_(o)
                inner.step()
            same = all(
                torch.allclose(p, q, rtol=1e-12, atol=1e-12) for p, q in zip(ours.parameters(), twin.parameters())
            )
            check("SAM(AdamW, normalizer=None) non-adaptive equals the unnormalized two-pass formula", same)

        # Default global-norm SAM/ASAM matches the exact two-pass global-norm formula.
        ours_g, twin_g = model(0), model(0)
        sam_g = heavyball.SAM(heavyball.AdamW(ours_g.parameters(), **hyper), ball=0.2, adaptive=adaptive)
        run(ours_g, sam_g, 4)
        inner_g = heavyball.AdamW(twin_g.parameters(), **hyper)
        for step in range(4):
            torch.manual_seed(100 + step)
            x = torch.randn(8, 4, device=DEVICE, dtype=torch.float64)
            weights = torch.linspace(0.5, 1.5, 2, device=DEVICE, dtype=torch.float64)
            inner_g.zero_grad()
            (twin_g(x).square() * weights).mean().backward()
            old = [p.detach().clone() for p in twin_g.parameters()]
            with torch.no_grad():
                g_norm = (
                    torch.sqrt(
                        sum(((p.grad * p.abs()) if adaptive else p.grad).square().sum() for p in twin_g.parameters())
                    )
                    + 1e-12
                )
                for p in twin_g.parameters():
                    step_dir = p.grad * p.square() if adaptive else p.grad
                    p.add_(step_dir * (0.2 / g_norm))
            inner_g.zero_grad()
            (twin_g(x).square() * weights).mean().backward()
            with torch.no_grad():
                for p, o in zip(twin_g.parameters(), old):
                    p.copy_(o)
            inner_g.step()
        same_g = all(
            torch.allclose(p, q, rtol=1e-12, atol=1e-12) for p, q in zip(ours_g.parameters(), twin_g.parameters())
        )
        check(f"SAM(AdamW, normalizer='global') adaptive={adaptive} equals global-norm formula", same_g)
    sam = heavyball.SAM(heavyball.AdamW(model(1).parameters(), lr=0.1), ball=0.1)
    inner_state = sam.optimizer.state_dict()
    check(
        "SAM checkpoints are the wrapped optimizer's",
        sam.state_dict() is not None and set(sam.state_dict()) == set(inner_state),
    )
    modal_hb32()
    modal_precision_and_guards()
    splitopt_and_composable()
    wrapper_delegation()
    torch.cuda.synchronize()
    print(
        f"SUMMARY passed={sum(RESULTS)} failed={len(RESULTS) - sum(RESULTS)} total={len(RESULTS)} skipped=0 "
        f"device={torch.cuda.get_device_name()} torch={torch.__version__} mode={heavyball.MODE} "
        f"wall_s={time.monotonic() - started:.3f}",
        flush=True,
    )
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
