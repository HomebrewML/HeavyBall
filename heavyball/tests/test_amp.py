"""CUDA AMP autocast (fp16/bf16) and GradScaler overflow/skip tests, including observe(..., scaler=...)."""

import copy
import sys
import time
import traceback

import torch
from torch import nn

import heavyball

RESULTS = []
DEVICE = "cuda"


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    suffix = f" ({detail})" if detail else ""
    print(f"{'PASS' if ok else 'FAIL'} {name}{suffix}", flush=True)


def clone_state(state):
    out = {}
    for k, v in state.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().clone()
        elif isinstance(v, dict):
            out[k] = clone_state(v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def same_state(a, b):
    if set(a) != set(b):
        return False
    for k in a:
        va, vb = a[k], b[k]
        if isinstance(va, torch.Tensor):
            if not torch.equal(va, vb):
                return False
        elif isinstance(va, dict):
            if not same_state(va, vb):
                return False
        elif va != vb:
            return False
    return True


def make_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(8, 12), nn.GELU(), nn.Linear(12, 4)).to(DEVICE)


def test_grad_scaler_normal_and_overflow():
    configs = (
        ("AdamW", heavyball.AdamW, dict(lr=1e-2, eps=1e-6)),
        ("MuonAdamW", heavyball.MuonAdamW, dict(lr=1e-2, eps=1e-6)),
        ("SOAP", heavyball.SOAP, dict(lr=1e-2, eps=1e-6)),
        ("PSGDKron", heavyball.PSGDKron, dict(lr=1e-2)),
        ("SFAdamW", heavyball.SFAdamW, dict(lr=1e-2, eps=1e-6)),
    )
    for name, cls, kwargs in configs:
        model = make_model()
        opt = cls(model.parameters(), **kwargs)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
        x = torch.randn(6, 8, device=DEVICE)
        # Warm up 2 finite steps (seeds matrix optimizers).
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = model(x).square().mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        before_params = [p.detach().clone() for p in model.parameters()]
        before_state = clone_state(opt.state_dict())
        before_scale = scaler.get_scale()
        # Forced overflow step: inject inf into one gradient; GradScaler must skip without mutating params/state.
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = model(x).square().mean()
        scaler.scale(loss).backward()
        with torch.no_grad():
            next(model.parameters()).grad.fill_(float("inf"))
        scaler.step(opt)
        scaler.update()
        after_scale = scaler.get_scale()
        params_unchanged = all(torch.equal(p, b) for p, b in zip(model.parameters(), before_params))
        state_unchanged = same_state(opt.state_dict(), before_state)
        check(
            f"amp fp16 overflow skips {name}",
            params_unchanged and state_unchanged and after_scale < before_scale,
            f"scale {before_scale} -> {after_scale}",
        )
        # Recovery finite step must succeed and update parameters.
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = model(x).square().mean()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        moved = any(not torch.equal(p, b) for p, b in zip(model.parameters(), before_params))
        finite = all(torch.isfinite(p).all().item() for p in model.parameters())
        check(f"amp fp16 recovers after overflow {name}", moved and finite)


def test_observe_with_grad_scaler():
    torch.manual_seed(3)
    damping = 0.125
    scale_val = 256.0
    m_ref = nn.Sequential(nn.Linear(6, 5), nn.RMSNorm(5), nn.Linear(5, 3)).to(DEVICE, dtype=torch.float32)
    m_amp = copy.deepcopy(m_ref)
    x = torch.randn(4, 6, device=DEVICE, dtype=torch.float32)
    w = torch.randn(4, 3, device=DEVICE, dtype=torch.float32)

    obs_ref = heavyball.observe(m_ref, truegrad=True, snat=damping, granularity="token", loss_reduction="sum")
    (m_ref(x) * w).sum().backward()
    obs_ref.remove()

    scaler = torch.amp.GradScaler("cuda", init_scale=scale_val)
    obs_amp = heavyball.observe(
        m_amp, truegrad=True, snat=damping, granularity="token", loss_reduction="sum", scaler=scaler
    )
    scaler.scale((m_amp(x) * w).sum()).backward()
    for name, p_ref in m_ref.named_parameters():
        p_amp = m_amp.get_parameter(name)
        assert p_amp.sum_grad_squared.is_cuda and p_amp.snat.is_cuda
        tg_ok = torch.allclose(p_amp.sum_grad_squared, p_ref.sum_grad_squared, rtol=1e-4, atol=1e-5)
        sn_ok = torch.allclose(p_amp.snat, p_ref.snat, rtol=1e-4, atol=1e-5)
        check(f"observe scaler unscaling {name}", tg_ok and sn_ok)

    # Overflow backward with observe + scaler must not raise LinAlgError, and must recover after zero_grad.
    opt = heavyball.SGD(m_amp.parameters(), lr=1e-2, beta=0.0, gradient="snat")
    opt.zero_grad(set_to_none=True)
    before = [p.detach().clone() for p in m_amp.parameters()]
    crashed = False
    try:
        scaler.scale((m_amp(x * float("inf")) * w).sum()).backward()
        scaler.step(opt)
        scaler.update()
    except torch.linalg.LinAlgError:
        crashed = True
    unchanged = all(torch.equal(p, b) for p, b in zip(m_amp.parameters(), before))
    check("observe fp16 overflow does not crash linalg.solve and skips step", not crashed and unchanged)
    opt.zero_grad(set_to_none=True)
    scaler.scale((m_amp(x) * w).sum()).backward()
    scaler.step(opt)
    scaler.update()
    recovered = any(not torch.equal(p, b) for p, b in zip(m_amp.parameters(), before))
    finite = all(torch.isfinite(p).all().item() for p in m_amp.parameters())
    check("observe fp16 recovers after overflow", recovered and finite)
    obs_amp.remove()


def test_bf16_autocast():
    model = make_model()
    obs = heavyball.observe(model, truegrad=True, snat=0.125)
    opt = heavyball.AdamW(model.parameters(), lr=1e-2, second_moment="truegrad")
    x = torch.randn(4, 8, device=DEVICE)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x).square().mean()
        loss.backward()
        opt.step()
    ok = all(torch.isfinite(p).all().item() for p in model.parameters())
    check("autocast bf16 with observe + AdamW truegrad", ok)
    obs.remove()


def main():
    started = time.monotonic()
    assert torch.cuda.is_available()
    for fn in (test_grad_scaler_normal_and_overflow, test_observe_with_grad_scaler, test_bf16_autocast):
        try:
            fn()
        except Exception as error:
            RESULTS.append(False)
            print(f"FAIL {fn.__name__}: {type(error).__name__}: {error}", flush=True)
            traceback.print_exc()
    torch.cuda.synchronize()
    passed = sum(RESULTS)
    total = len(RESULTS)
    print(
        f"SUMMARY passed={passed} failed={total - passed} total={total} skipped=0 "
        f"device={torch.cuda.get_device_name()} torch={torch.__version__} mode={heavyball.MODE} "
        f"wall_s={time.monotonic() - started:.3f}",
        flush=True,
    )
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
