"""Independence check: HB 3.2.0 optimizers (references/hb32, importable as `heavyball32`) on one model."""

import sys
import time

import torch

import heavyball

RESULTS = []
FP64 = (
    "AdamW",
    "SGD",
    "RMSprop",
    "LaProp",
    "NAdam",
    "AdEMAMix",
    "AdamC",
    "UnscaledAdamW",
    "SignLaProp",
    "OrthoLaProp",
    "LaPropOrtho",
    "HyperBallAdamW",
    "Scion",
    "Muon",
    "MuonAdamW",
    "MuonLaProp",
    "SFAdamW",
    "MSAMLaProp",
)
FP32 = ("ADOPT",)
HYPER = {
    "default": dict(lr=0.02, weight_decay=0.05),
    "NAdam": dict(lr=0.02, weight_decay=0.05, betas=(0.9, 0.99), decoupled_weight_decay=True),
    "AdEMAMix": dict(lr=0.02, weight_decay=0.05, betas=(0.9, 0.99, 0.999), alpha=1.5),
}


def check(name, ok):
    RESULTS.append(bool(ok))
    print("PASS" if ok else "FAIL", name, flush=True)


def model(dtype):
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(6, 5), torch.nn.Tanh(), torch.nn.Linear(5, 3)).to("cuda", dtype)


def main():
    started = time.monotonic()
    import heavyball32
    import heavyball32.utils

    heavyball32.utils.compile_mode = None
    for name in FP64 + FP32:
        dtype = torch.float64 if name in FP64 else torch.float32
        ours, theirs = model(dtype), model(dtype)
        hyper = HYPER.get(name, HYPER["default"])
        try:
            mine = getattr(heavyball, name)(ours.parameters(), **hyper)
            reference = getattr(heavyball32, name)(theirs.parameters(), **hyper)
            for step in range(4):
                torch.manual_seed(100 + step)
                x = torch.randn(8, 6, device="cuda", dtype=dtype)
                for net, opt in ((ours, mine), (theirs, reference)):
                    opt.zero_grad()
                    net(x).square().mean().backward()
                    opt.step()
            gap = max((p - q).abs().max().item() for p, q in zip(ours.parameters(), theirs.parameters()))
            bound = 1e-6 if name in FP64 else 1e-4
            check(f"{name} matches HB 3.2.0 within {bound:g} (max gap {gap:.2e})", gap <= bound)
        except Exception as error:
            check(f"{name} matches HB 3.2.0 ({type(error).__name__}: {str(error).splitlines()[0][:160]})", False)
    # Verify Newton-Schulz polynomial matches HB 3.2.0's zeropower_via_newtonschulz5 in fp64
    # (in fp32, HB 3.2.0 stochastically rounds to bf16 by design; HB 4 runs in the wide dtype).
    torch.manual_seed(13)
    for shape in ((6, 4), (4, 6), (5, 5)):
        g = torch.randn(shape, device="cuda", dtype=torch.float64)
        ours_ns = heavyball.matrix.newton_schulz(g)
        theirs_ns = heavyball32.utils.zeropower_via_newtonschulz5(g, steps=5)
        gap = (ours_ns - theirs_ns).abs().max().item()
        check(f"newton_schulz {shape} matches HB 3.2.0 fp64 (max gap {gap:.2e})", gap <= 1e-12)
    # Verify QSGD square-root preconditioning (sqrt=True) matches HB main psgd_precond_grad.
    import heavyball_main.utils

    heavyball_main.utils.compile_mode = None

    torch.manual_seed(17)
    u = torch.randn(5, 4, device="cuda", dtype=torch.float64)
    q0 = torch.randn(5, 5, device="cuda", dtype=torch.float64).triu()
    q1 = torch.randn(4, 4, device="cuda", dtype=torch.float64).triu()
    ours_qsgd = heavyball.matrix.kron_precondition(u, {"q0": q0, "q1": q1}, 2, use_cache=False, sqrt=True)
    # heavyball_main expects a leading batch dim (ndim == 3 for matrix factors and 2D grads).
    theirs_qsgd = heavyball_main.utils.psgd_precond_grad(
        u.unsqueeze(0), [q0.unsqueeze(0), q1.unsqueeze(0)], sqrt=True
    ).squeeze(0)
    gap = (ours_qsgd - theirs_qsgd).abs().max().item()
    check(f"QSGD sqrt preconditioning matches HB main (max gap {gap:.2e})", gap <= 1e-12)
    print(
        f"SUMMARY passed={sum(RESULTS)} failed={len(RESULTS) - sum(RESULTS)} total={len(RESULTS)} skipped=0 "
        f"device={torch.cuda.get_device_name()} torch={torch.__version__} mode={heavyball.MODE} "
        f"wall_s={time.monotonic() - started:.3f}",
        flush=True,
    )
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
