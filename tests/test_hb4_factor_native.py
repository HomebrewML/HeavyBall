import unittest
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import torch

import heavyball as hb
from heavyball.observations import (
    Contributions,
    FramedContributions,
    LinearContributions,
    _EmbeddingFactors,
    _ScaledContributions,
)
from heavyball.registration import AdjointContributions, IdentifiedContributions, MaskedContributions


class TiedLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 2, bias=False, device="cuda", dtype=torch.float64)

    def forward(self, value):
        return self.linear(value) + self.linear(value.flip(1))


def forbidden_rows(*args, **kwargs):
    raise AssertionError("native factor consumers must not request parameter-gradient rows or row blocks")


@unittest.skipUnless(torch.cuda.is_available(), "HeavyBall execution checks require CUDA")
class FactorNativeContracts(unittest.TestCase):
    def test_public_truegrad_and_snat_preserve_tied_atoms_without_rows(self):
        for method in (hb.TrueGrad, hb.SNAT):
            with self.subTest(method=method.__name__):
                model = TiedLinear()
                with torch.no_grad():
                    model.linear.weight.copy_(torch.tensor([[0.2, -0.3, 0.1], [-0.1, 0.4, 0.2]],
                                                           device="cuda", dtype=torch.float64))
                options = {"betas": (0., 0.), "eps": 1e-8} if method is hb.TrueGrad else {"damping": hb.Relative(0.2)}
                optimizer = method(model, lr=0.01, **options)
                before = model.linear.weight.detach().cpu().numpy().copy()
                first = (torch.arange(18, device="cuda", dtype=torch.float64).reshape(3, 2, 3) - 8) / 10
                windows = ((first, 1.0), (first.flip(0) * 0.7, -0.25))
                rows = np.zeros((3, 2, 3), dtype=np.float64)
                try:
                    optimizer.zero_grad(set_to_none=True)
                    for value, weight in windows:
                        with optimizer.examples([5, 17, 23]):
                            model(value).square().sum().mul(weight / 6).backward()
                        x = value.cpu().numpy()
                        effective = x + x[:, ::-1]
                        y = effective @ before.T
                        rows += np.einsum("bso,bsi->boi", y * (weight / 3), effective)
                    gradient = model.linear.weight.grad
                    np.testing.assert_allclose(gradient.cpu().numpy(), rows.sum(0), rtol=1e-12, atol=1e-12)
                    if method is hb.TrueGrad:
                        direction = rows.sum(0) / (np.hypot.reduce(rows, axis=0) + 1e-8)
                    else:
                        flat = rows.reshape(3, 6)
                        gram = flat @ flat.T
                        damping = 0.2 * np.trace(gram) / 3
                        direction = (flat.T @ np.linalg.solve(gram + damping * np.eye(3), np.ones(3))).reshape(2, 3)
                    classes = (Contributions, LinearContributions, _EmbeddingFactors, AdjointContributions,
                               IdentifiedContributions, MaskedContributions, _ScaledContributions, FramedContributions)
                    with ExitStack() as guards:
                        for producer in classes:
                            guards.enter_context(patch.object(producer, "row_block", forbidden_rows, create=True))
                        optimizer.step()
                    np.testing.assert_allclose(model.linear.weight.detach().cpu().numpy(), before - 0.01 * direction,
                                               rtol=1e-10, atol=1e-12)
                    self.assertIs(model.linear.weight.grad, gradient)
                    self.assertTrue(bool(optimizer.last_step_accepted))
                finally:
                    optimizer.close()


if __name__ == "__main__":
    unittest.main()
