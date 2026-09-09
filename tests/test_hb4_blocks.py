import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

import heavyball as hb
from heavyball import compiler
from heavyball.observations import LinearContributions, _EmbeddingFactors
from heavyball.registration import IdentifiedContributions


def contractions(source, vector, coefficients):
    return (source.sum(), source.root_square_sum(), source.matvec(vector), source.rmatvec(coefficients),
            source.gram(), source.max_abs(), source.valid)


def reference(rows, valid, vector, coefficients):
    rows = np.where(valid.reshape((-1,) + (1,) * (rows.ndim - 1)), rows, 0)
    flat = rows.reshape(len(rows), math.prod(rows.shape[1:]))
    return (rows.sum(0), np.hypot.reduce(rows, axis=0, initial=0), flat @ vector.reshape(-1),
            (rows * coefficients.reshape((-1,) + (1,) * (rows.ndim - 1))).sum(0), flat @ flat.T,
            np.abs(rows).max(initial=0), valid)


def host(value):
    return value.detach().double().cpu().numpy()


def nodes(graph):
    return sum(len(list(module.graph.nodes)) for module in graph.modules() if isinstance(module, torch.fx.GraphModule))


@unittest.skipUnless(torch.cuda.is_available(), "HeavyBall execution checks require CUDA")
class BlockContracts(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator(device="cuda").manual_seed(83)

    def random(self, *shape, dtype=torch.float64):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=self.generator)

    def check(self, source, rows, valid, *, rtol=1e-11, atol=1e-12):
        vector, coefficients = self.random(*source.shape), self.random(source.capacity)
        expected = reference(rows, valid, host(vector), host(coefficients))
        actual = compiler.compile_phase(contractions)(source, vector, coefficients)
        for value, target in zip(actual, expected):
            np.testing.assert_allclose(host(value), target, rtol=rtol, atol=atol)

    def test_dense_empty_domains_and_row_only_rejection(self):
        for capacity, shape in ((0, (2, 3)), (3, (2, 3)), (17, (2, 3)), (17, (0, 3)), (17, ())):
            rows = self.random(capacity, *shape)
            valid = torch.arange(capacity, device="cuda") % 4 != 0
            self.check(hb.DenseContributions(rows, valid), host(rows), valid.cpu().numpy())

        class RowOnly(hb.Contributions):
            def __init__(self, rows, valid):
                self.rows, self.valid, self.prototype = rows, valid, rows
                self.capacity, self.shape = rows.shape[0], tuple(rows.shape[1:])

            def row_block(self, indices):
                rows = self.rows.index_select(0, indices)
                return torch.where(self.valid.index_select(0, indices)[:, None], rows, torch.zeros_like(rows))

        rows = self.random(5, 3)
        valid = torch.tensor([True, False, True, True, True], device="cuda")
        source = RowOnly(rows, valid)
        for action in (source.sum, source.root_square_sum, source.gram, source.max_abs):
            with self.assertRaisesRegex(NotImplementedError, "must implement this contribution action"):
                action()

    def test_linear_embedding_and_frames_preserve_complete_atoms(self):
        capacity = 17
        uses = [(self.random(capacity, sites, 5), self.random(capacity, sites, 3)) for sites in (2, 3)]
        rows = sum(np.einsum("bso,bsi->boi", host(d), host(x)) for x, d in uses)
        valid = torch.arange(capacity, device="cuda") % 5 != 0
        source = LinearContributions(uses, valid)
        self.check(source, rows, valid.cpu().numpy())
        basis = torch.linalg.qr(self.random(5, 5))[0]
        self.check(source.in_frame(basis, axes=(-1,)), rows @ host(basis), valid.cpu().numpy())

        tokens = torch.tensor([[0, 1, 1, 3, 2]], device="cuda").expand(capacity, -1).clone()
        uses = [(tokens, self.random(capacity, 5, 3)), (tokens.flip(1), self.random(capacity, 5, 3))]
        rows = np.zeros((capacity, 4, 3))
        for indices, adjoint in uses:
            ids, values = indices.cpu().numpy(), host(adjoint)
            for b in range(capacity):
                for site in range(5):
                    if ids[b, site] != 0:
                        rows[b, ids[b, site]] += values[b, site]
        self.check(_EmbeddingFactors(uses, 4, 0, valid), rows, valid.cpu().numpy())

        raw = self.random(capacity, 2, 3, 4)
        bases = (torch.linalg.qr(self.random(2, 2))[0], torch.linalg.qr(self.random(4, 4))[0])
        expected = host(raw)
        for axis, q in zip((0, -1), bases):
            axis = axis % 3 + 1
            expected = np.moveaxis(np.moveaxis(expected, axis, -1) @ host(q), -1, axis)
        self.check(hb.DenseContributions(raw, valid).in_frame(*bases, axes=(0, -1)), expected, valid.cpu().numpy())

    def test_autocast_activation_precision(self):
        activation = self.random(17, 3, 5, dtype=torch.float32)
        adjoint = self.random(17, 3, 2, dtype=torch.bfloat16)
        source = LinearContributions([(activation, adjoint)], activation_dtype=torch.bfloat16)
        rows = np.einsum("bso,bsi->boi", host(adjoint), host(activation.bfloat16()))
        self.check(source, rows, np.ones(17, dtype=bool), rtol=2e-5, atol=2e-6)

    def test_sparse_identity_bindings_and_runtime_mapping_changes(self):
        capacity = 17
        first, second = self.random(2 * capacity, 2, 3), self.random(capacity, 2, 3)
        first[1] = -first[0]
        second[0].zero_()
        valid1 = torch.ones(2 * capacity, dtype=torch.bool, device="cuda")
        valid2 = torch.ones(capacity, dtype=torch.bool, device="cuda")
        valid2[0] = False
        vector, coefficients = self.random(2, 3), self.random(capacity)
        records, backend = [], compiler.heavyball_backend

        def counted(graph, inputs, **kwargs):
            records.append(nodes(graph))
            return backend(graph, inputs, **kwargs)

        with patch.object(compiler, "heavyball_backend", counted):
            compiled = compiler.compile_phase(contractions)
            for shift in (0, 1):
                a, b = hb.DenseContributions(first, valid1), hb.DenseContributions(second, valid2)
                atoms = [[(a, (2 * i + shift) % (2 * capacity)), (a, (2 * i + 1 + shift) % (2 * capacity)),
                          (b, (i + shift) % capacity)] for i in range(capacity)]
                source = IdentifiedContributions(atoms)
                expected_rows, expected_valid = [], []
                for pieces in atoms:
                    expected_rows.append(sum(host(s.rows[index]) if bool(s.valid[index]) else np.zeros(s.shape)
                                             for s, index in pieces))
                    expected_valid.append(any(bool(s.valid[index]) for s, index in pieces))
                expected = reference(np.stack(expected_rows), np.array(expected_valid), host(vector), host(coefficients))
                actual = compiled(source, vector, coefficients)
                for value, target in zip(actual, expected):
                    np.testing.assert_allclose(host(value), target, rtol=1e-11, atol=1e-12)
                if shift == 0:
                    self.assertTrue(bool(actual[-1][0]))
                    self.assertEqual(float(actual[4][0].abs().sum()), 0)
        self.assertEqual(len(records), 1, records)

        disjoint = [hb.DenseContributions(self.random(1, 2, 3)) for _ in range(33)]
        source = IdentifiedContributions([[(part, 0)] for part in disjoint])
        metadata_elements = sum(value.numel() for group in source.groups for value in group[1:])
        self.assertLessEqual(metadata_elements, 6 * len(disjoint))

    def test_range_invalid_padding_and_valid_zero_snat_atoms(self):
        rows = torch.tensor([[1e300, 1e-300]], device="cuda", dtype=torch.float64).expand(17, -1).clone()
        compiled = compiler.compile_phase(lambda source: source.root_square_sum())
        root = compiled(hb.DenseContributions(rows))
        np.testing.assert_allclose(host(root), np.hypot.reduce(host(rows), axis=0), rtol=1e-12, atol=0)
        self.assertGreater(float(root[1]), 0)
        for index in (1, 16):
            rows[:, 0] = 1e300
            rows[0, 0], rows[index, 0] = float("nan"), float("inf")
            root = compiled(hb.DenseContributions(rows))
            self.assertTrue(bool(torch.isinf(root[0])))

        for case in ("valid_zero", "padding", "all_zero", "invalid"):
            values = torch.zeros(17, 2, device="cuda", dtype=torch.float64)
            values[:2] = torch.tensor([[1., 2.], [-0.5, 1.]], device="cuda", dtype=torch.float64)
            valid = torch.ones(17, dtype=torch.bool, device="cuda")
            if case == "padding":
                valid[2:] = False
            elif case == "all_zero":
                values.zero_()
            elif case == "invalid":
                values.fill_(float("nan"))
                valid.zero_()
            source = hb.DenseContributions(values, valid)
            p = torch.nn.Parameter(torch.zeros(2, device="cuda", dtype=torch.float64))
            optimizer = hb.SNAT([p], lr=0.1, damping=hb.Relative(0.2))
            safe = np.where(valid.cpu().numpy()[:, None], host(values), 0)
            gram = safe @ safe.T
            lam = 0.2 * np.trace(gram) / max(1, int(valid.sum())) if np.any(safe) else 1.0
            system = gram + np.diag(np.where(valid.cpu().numpy(), lam, 1.0))
            direction = safe.T @ np.linalg.solve(system, valid.cpu().numpy().astype(float))
            p.grad = torch.as_tensor(safe.sum(0), device="cuda")
            optimizer.step(observations={p: source})
            np.testing.assert_allclose(host(p), -0.1 * direction, rtol=1e-10, atol=1e-12)

    def test_public_registered_graph_body_does_not_unroll_per_atom(self):
        for kind in (hb.TrueGrad, hb.SNAT):
            sizes = []
            for capacity in (3, 17, 65, 129):
                records, backend = [], compiler.heavyball_backend

                def counted(graph, inputs, **kwargs):
                    records.append(nodes(graph))
                    if kind is hb.SNAT:
                        operations = [str(node.target) for node in graph.graph.nodes]
                        self.assertTrue(any("solve_ex" in op for op in operations))
                        self.assertFalse(any("scan" in op or "while_loop" in op for op in operations))
                    return backend(graph, inputs, **kwargs)

                with patch.object(compiler, "heavyball_backend", counted):
                    model = torch.nn.Linear(3, 2, bias=False, device="cuda", dtype=torch.float64)
                    optimizer = kind(model, lr=0.01)
                    for _ in range(2):
                        optimizer.zero_grad(set_to_none=True)
                        model(self.random(capacity, 3)).square().sum().div(capacity).backward()
                        optimizer.step()
                        self.assertTrue(bool(optimizer.last_step_accepted))
                    optimizer.close()
                self.assertEqual(len(records), 1, records)
                sizes.append(records[0])
            self.assertLessEqual(max(sizes) - min(sizes), 12, sizes)


if __name__ == "__main__":
    unittest.main()
