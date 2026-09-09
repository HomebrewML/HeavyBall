import unittest
from unittest.mock import patch

import numpy as np
import torch
from test_hb4_blocks import contractions, host, reference

import heavyball as hb
from heavyball import compiler
from heavyball.observations import LinearContributions, _EmbeddingFactors, _ScaledContributions, bind_observations
from heavyball.registration import IdentifiedContributions, MaskedContributions


@unittest.skipUnless(torch.cuda.is_available(), "HeavyBall execution checks require CUDA")
class ObservationViewContracts(unittest.TestCase):
    @torch.no_grad()
    def check(self, source, rows, valid, vector=None, coefficients=None):
        if vector is None:
            vector = torch.ones(source.shape, device="cuda", dtype=torch.float64)
        if coefficients is None:
            coefficients = torch.ones(source.capacity, device="cuda", dtype=torch.float64)
        expected = reference(rows, valid, host(vector), host(coefficients))
        source, = bind_observations((source,))
        actual = compiler.compile_phase(contractions)(source, vector, coefficients)
        for value, target in zip(actual, expected):
            np.testing.assert_allclose(host(value), target, rtol=1e-11, atol=1e-12)

    def test_parameter_backed_rows_and_fresh_storage_binding(self):
        p = torch.nn.Parameter(torch.tensor([[1., -2., 3.], [-4., 5., -6.]], device="cuda", dtype=torch.float64))
        rows = p.detach().unsqueeze(0).expand(17, -1, -1)
        source = hb.DenseContributions(rows)
        optimizer = hb.TrueGrad([p], lr=0.1, betas=(0., 0.), eps=1e-8)
        for replacement in (None, torch.full((17, 2, 3), 2., device="cuda", dtype=torch.float64)):
            if replacement is not None:
                rows.set_(replacement)
            before, values = host(p).copy(), host(rows).copy()
            gradient = values.sum(0)
            expected = before - 0.1 * gradient / (np.hypot.reduce(values, axis=0) + 1e-8)
            p.grad = torch.as_tensor(gradient, device="cuda")
            optimizer.step(observations={p: source})
            np.testing.assert_allclose(host(p), expected, rtol=1e-11, atol=1e-12)
            self.assertTrue(bool(optimizer.last_step_accepted))
            self.assertIs(source.rows, rows)
            self.assertIs(source.prototype, rows)

    def test_aliased_dense_and_tied_linear_rows(self):
        raw = torch.arange(17 * 3 * 3, device="cuda", dtype=torch.float64).reshape(17, 3, 3) / 100
        a, b = hb.DenseContributions(raw), hb.DenseContributions(raw.transpose(1, 2))
        source = IdentifiedContributions([[(a, i), (b, i)] for i in range(17)])
        self.check(source, host(raw) + host(raw.transpose(1, 2)), np.ones(17, dtype=bool))
        uses = ((raw[:, :2], raw[:, 1:]), (raw[:, 1:], torch._neg_view(raw[:, :2])))
        expected = sum(np.einsum("bso,bsi->boi", host(d), host(x)) for x, d in uses)
        self.check(LinearContributions(uses), expected, np.ones(17, dtype=bool))

    def test_embedding_views_and_wrapper_operands(self):
        tokens = torch.tensor([[0, 1, 1, 2]], device="cuda", dtype=torch.int32).expand(17, -1)
        values = torch.arange(17 * 4 * 2, device="cuda", dtype=torch.float64).reshape(17, 4, 2) / 100
        uses = ((tokens[:, :2], values[:, :2]), (tokens[:, 2:], values[:, 2:]))
        expected = np.zeros((17, 3, 2))
        for ids, adjoints in uses:
            for atom in range(17):
                for site in range(2):
                    expected[atom, int(ids[atom, site])] += host(adjoints)[atom, site]
        self.check(_EmbeddingFactors(uses, 3), expected, np.ones(17, dtype=bool))

        raw = torch.arange(1, 17 * 2 * 2 + 1, device="cuda", dtype=torch.float64).reshape(17, 2, 2) / 100
        valid = torch.ones(17, device="cuda", dtype=torch.bool)
        source = hb.DenseContributions(raw, valid)
        source = MaskedContributions(source.in_frame(raw[0], axes=(1,)), valid[0])
        source = _ScaledContributions(source, raw[0, 0, 0])
        expected = (host(raw) @ host(raw[0])) / float(raw[0, 0, 0])
        self.check(source, expected, np.ones(17, dtype=bool), raw[0], raw[:, 0, 0])



    def test_wrappers_retain_their_captured_validity_for_snat(self):
        rows = torch.tensor([[1., 2.]], device="cuda", dtype=torch.float64).expand(17, -1)
        original_valid = torch.ones(17, device="cuda", dtype=torch.bool)
        leaf = hb.DenseContributions(rows, original_valid)
        framed = leaf.in_frame(torch.eye(2, device="cuda", dtype=rows.dtype))
        scaled = _ScaledContributions(framed, torch.ones((), device="cuda", dtype=rows.dtype))
        leaf.valid = torch.arange(17, device="cuda") == 0
        values = np.zeros((17, 2))
        values[0] = [1., 2.]
        gram = values @ values.T
        damping = 0.2 * np.trace(gram) / 17
        direction = values.T @ np.linalg.solve(gram + damping * np.eye(17), np.ones(17))
        for source in (framed, scaled):
            self.assertIs(source.valid, original_valid)
            p = torch.nn.Parameter(torch.zeros(2, device="cuda", dtype=rows.dtype))
            optimizer = hb.SNAT([p], lr=0.1, damping=hb.Relative(0.2))
            p.grad = torch.tensor([1., 2.], device="cuda", dtype=rows.dtype)
            optimizer.step(observations={p: source})
            np.testing.assert_allclose(host(p), -0.1 * direction, rtol=1e-11, atol=1e-12)

    def test_phase_created_wrappers_preserve_aliased_contraction_arguments(self):
        @hb.transform
        def contract(direction, *, observation, parameter, operation):
            argument = parameter.view_as(parameter)
            if operation == "matvec":
                return observation.matvec(argument)
            return observation.rmatvec(argument)

        for operation in ("matvec", "rmatvec"):
            p = torch.nn.Parameter(torch.arange(1, 18, device="cuda", dtype=torch.float64) / 100)
            rows = p.detach().unsqueeze(0).expand(17, -1)
            source = hb.DenseContributions(rows)
            before, values = host(p).copy(), host(rows).copy()
            direction = values @ before if operation == "matvec" else values.T @ before
            optimizer = hb.Optimizer([p], contract(operation=operation), lr=0.01)
            p.grad = rows.sum(0)
            optimizer.step(observations={p: source})
            np.testing.assert_allclose(host(p), before - 0.01 * direction, rtol=1e-11, atol=1e-12)
            self.assertTrue(bool(optimizer.last_step_accepted))
            self.assertEqual(int(optimizer.state[p]["@updates"]), 1)
            self.assertIs(source.rows, rows)

    def test_phase_failure_clears_registered_window(self):
        model = torch.nn.Linear(2, 2, device="cuda", dtype=torch.float64)
        optimizer = hb.TrueGrad(model)
        model(torch.ones(3, 2, device="cuda", dtype=torch.float64)).sum().backward()
        with patch.object(optimizer, "_phase", side_effect=ValueError("phase probe")):
            with self.assertRaisesRegex(ValueError, "phase probe"):
                optimizer.step()
        self.assertFalse(optimizer._observer.pending)
        optimizer.close()


if __name__ == "__main__":
    unittest.main()
