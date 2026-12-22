"""PSGD Kron property gate on one GPU: with gradients g = L Z R^T (Z iid normal, L and R fixed and
badly conditioned), a whitening preconditioner makes preconditioned gradients isotropic. heavyball's
factors after 4000 updates on one gradient stream must whiten at least as well as kron_torch's
(references/kron_torch, the lineage of HB 3.2.0's Kron) on the same stream, and both must cut the raw
anisotropy by more than half. This checks the optimizer is the preconditioner it claims to be against
an outside implementation, without needing the two to share a probe."""

import sys

import torch

import heavyball

RESULTS = []


def check(name, ok):
    RESULTS.append(bool(ok))
    print("PASS" if ok else "FAIL", name)


def isotropy(samples):
    cov = samples @ samples.T / samples.shape[1]
    cov = cov / cov.diagonal().mean()
    off = (cov - torch.diag(cov.diagonal())).norm() / cov.shape[0] ** 0.5
    spread = (cov.diagonal() - 1).abs().max()
    return off.item(), spread.item()


def conditioned_by(q0, q1, probes):
    return torch.stack([(q0.T @ q0) @ g @ (q1.T @ q1) for g in probes])


def report(name, conditioned, rows, cols):
    row_off, row_spread = isotropy(conditioned.permute(1, 0, 2).reshape(rows, -1))
    col_off, col_spread = isotropy(conditioned.permute(2, 0, 1).reshape(cols, -1))
    print(
        f"PSGD {name} row_offdiag={row_off:.3f} row_spread={row_spread:.3f} col_offdiag={col_off:.3f} col_spread={col_spread:.3f}"
    )
    return row_off, col_off


def main():
    torch.manual_seed(0)
    rows, cols = 24, 16
    L = (
        torch.linalg.qr(torch.randn(rows, rows, device="cuda"))[0]
        @ torch.diag(torch.logspace(0, 1.5, rows, device="cuda")).float()
    )
    R = (
        torch.linalg.qr(torch.randn(cols, cols, device="cuda"))[0]
        @ torch.diag(torch.logspace(0, 1.0, cols, device="cuda")).float()
    )
    torch.manual_seed(1)
    stream = [L @ torch.randn(rows, cols, device="cuda") @ R.T for _ in range(4000)]
    probes = torch.stack([L @ torch.randn(rows, cols, device="cuda") @ R.T for _ in range(512)]).double()
    raw_off, _ = isotropy(probes.permute(1, 0, 2).reshape(rows, -1))
    param = torch.nn.Parameter(torch.zeros(rows, cols, device="cuda"))
    opt = heavyball.PSGDKron(
        [param], lr=0.0, betas=(0.0, 0.999), max_prob=1.0, min_prob=1.0, flat_start=1e9, update_clipping=None
    )
    for g in stream:
        param.grad = g
        opt.step()
    ours = report(
        "heavyball after 4000 updates",
        conditioned_by(opt.state[param]["q0"].double(), opt.state[param]["q1"].double(), probes),
        rows,
        cols,
    )
    from kron_torch import Kron

    twin = torch.nn.Parameter(torch.zeros(rows, cols, device="cuda"))
    reference = Kron([twin], lr=0.0, b1=0.0, preconditioner_update_probability=1.0)
    for g in stream:
        twin.grad = g
        reference.step()
    q0, q1 = (q.double() for q in reference.state[twin]["Q"])
    theirs = report("kron_torch after 4000 updates", conditioned_by(q0, q1, probes), rows, cols)
    print(f"PSGD raw_row_offdiag={raw_off:.3f}")
    check(
        "heavyball whitens at least as well as kron_torch on the same gradient stream",
        ours[0] <= 1.2 * theirs[0] + 0.02 and ours[1] <= 1.2 * theirs[1] + 0.02,
    )
    check("both cut the raw anisotropy by more than half", ours[0] < raw_off / 2 and theirs[0] < raw_off / 2)
    print(f"SUMMARY passed={sum(RESULTS)} failed={len(RESULTS) - sum(RESULTS)} total={len(RESULTS)}")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
