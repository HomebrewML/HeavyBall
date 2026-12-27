"""Basis refresh under rank deficiency, against origin/main's get_orthogonal_matrix_QR on one GPU.

A SOAP eigenbasis is refined by one QR power iteration. On a rank-deficient Gram QR's completion of
the new basis is decided by rounding noise; origin/main (44b4bb4, heavyball/utils.py) lifts the null
space first and takes each column's sign from R's diagonal, so the new basis is a function of the old
one. heavyball.matrix.refine is that rule. This gate runs both on the same Grams and bases, in fp64
and fp32: a tall leaf's Gram, one with repeated eigenvalues, a zero Gram and a full-rank one."""

import sys
import time

import torch

import heavyball
from heavyball.matrix import refine

RESULTS = []


def check(name, ok):
    RESULTS.append(bool(ok))
    print("PASS" if ok else "FAIL", name)


def orthogonal(n):
    q, r = torch.linalg.qr(torch.randn(n, n, dtype=torch.float64, device="cuda"))
    return q * r.diagonal().sign()


def case(name, gram):
    import heavyball_main.utils

    heavyball_main.utils.compile_mode = None
    q = orthogonal(gram.shape[0])
    for dtype in (torch.float64, torch.float32):
        gg, basis = gram.to(dtype), q.to(dtype)
        assert gg.is_cuda and basis.is_cuda
        floor = 1e-8
        ours = refine(gg, basis, torch.full((), floor, dtype=dtype, device="cuda"))
        theirs = basis.clone()
        heavyball_main.utils.get_orthogonal_matrix_QR([gg], [theirs], floor=floor)
        tol = 64 * torch.finfo(dtype).eps
        if name == "zero Gram":
            # A zero Gram must preserve the existing orthonormal basis to machine precision
            # (origin/main scales Q by floor * finfo.tiny, losing mantissa bits to subnormals).
            check(f"{name} {dtype}: preserves basis", torch.allclose(ours, basis, rtol=tol, atol=tol))
        else:
            check(f"{name} {dtype}: equals origin/main", torch.allclose(ours, theirs, rtol=tol, atol=tol))
        eye = torch.eye(gg.shape[0], dtype=dtype, device="cuda")
        check(f"{name} {dtype}: orthogonal", bool(((ours.T @ ours - eye).abs().amax() <= tol * gg.shape[0]).item()))


def main():
    started = time.monotonic()
    assert torch.cuda.is_available()
    torch.manual_seed(0)
    tall = torch.randn(12, 3, dtype=torch.float64, device="cuda")
    vectors = orthogonal(7)
    repeated = (vectors * torch.tensor([3.0, 3.0, 2.0, 1.0, 0.5, 0.5, 0.5], device="cuda")[:, None]) @ vectors.T
    dense = torch.randn(9, 9, dtype=torch.float64, device="cuda")
    for name, gram in (
        ("tall leaf, rank 3 of 12", tall @ tall.T),
        ("repeated eigenvalues", repeated),
        ("zero Gram", torch.zeros(5, 5, dtype=torch.float64, device="cuda")),
        ("full rank", dense @ dense.T + torch.eye(9, dtype=torch.float64, device="cuda")),
    ):
        case(name, gram)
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
