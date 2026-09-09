import unittest
from decimal import Decimal, localcontext
from unittest.mock import patch

import numpy as np
import torch

from heavyball import compiler
from heavyball.factor_ops import prepare
from heavyball.observations import (
    Absolute,
    LinearContributions,
    Relative,
    _EmbeddingFactors,
    _ScaledContributions,
    bind_observations,
    snat_direction,
)
from heavyball.registration import AdjointContributions, IdentifiedContributions, MaskedContributions


def host(value):
    return value.detach().double().cpu().numpy()


@unittest.skipUnless(torch.cuda.is_available(), "HeavyBall execution checks require CUDA")
class FactorContracts(unittest.TestCase):
    def check(self, source, rows, valid, vector=None, coefficients=None):
        vector = torch.ones(source.shape, device="cuda", dtype=torch.float64) if vector is None else vector
        coefficients = torch.ones(source.capacity, device="cuda", dtype=torch.float64) if coefficients is None else coefficients
        safe = np.where(np.asarray(valid).reshape((-1,) + (1,) * len(source.shape)), rows, 0.)
        flat = safe.reshape(source.capacity, vector.numel())

        def contract(value, v, c):
            value = prepare(value)
            return value.root_square_sum(), value.matvec(v), value.rmatvec(c), value.sum(), value.max_abs(), value.gram()

        def forbidden(*args, **kwargs):
            raise AssertionError("native factors accessed a parameter-gradient row")

        source, = bind_observations((source,))
        with patch.object(LinearContributions, "row_block", forbidden, create=True), patch.object(_EmbeddingFactors, "row_block", forbidden, create=True):
            actual = compiler.compile_phase(contract)(source, vector, coefficients)
        targets = (np.hypot.reduce(safe, axis=0, initial=0), flat @ host(vector).reshape(-1),
                   (flat.T @ host(coefficients)).reshape(source.shape), safe.sum(0), np.abs(safe).max(initial=0), flat @ flat.T)
        for value, target in zip(actual, targets):
            self.assertEqual(value.dtype, torch.float64)
            np.testing.assert_allclose(host(value), target, rtol=2e-11, atol=0)

    def test_mixed_tied_producers_padding_identity_and_frame(self):
        x = torch.arange(1, 19, device="cuda", dtype=torch.float64).reshape(3, 2, 3) / 10
        d = x.flip(-1)[:, :, :2]
        linear = LinearContributions(((x, d),))
        tokens = torch.tensor([[0, 1], [1, 1], [0, 0]], device="cuda")
        adjoint = x / 3
        embedding = _EmbeddingFactors(((tokens, adjoint),), 2, padding_idx=0)
        atoms = [[(linear, 2), (embedding, 0)], [(linear, 0), (linear, 0), (embedding, 1)], [(embedding, 2)]]
        source = IdentifiedContributions(atoms)
        lr = np.einsum("bso,bsi->boi", host(d), host(x))
        er = np.zeros((3, 2, 3))
        for atom in range(3):
            for site in range(2):
                token = int(tokens[atom, site])
                if token:
                    er[atom, token] += host(adjoint)[atom, site]
        rows = np.stack((lr[2] + er[0], 2 * lr[0] + er[1], er[2]))
        self.check(source, rows, [True, True, True])
        output = torch.tensor([[0.6, -0.8], [0.8, 0.6]], device="cuda", dtype=torch.float64)
        inner = torch.tensor([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]], device="cuda", dtype=torch.float64)
        self.check(source.in_frame(output, inner), host(output).T @ rows @ host(inner), [True, True, True])

    def test_invalid_atoms_empty_sites_and_extreme_reassociation(self):
        for sites in (0, 2):
            x = torch.full((3, sites, 1), float("nan"), device="cuda", dtype=torch.float64)
            valid = torch.zeros(3, device="cuda", dtype=torch.bool)
            source = LinearContributions(((x, x),), valid)
            self.check(source, np.zeros((3, 1, 1)), [False] * 3)
        for activation, adjoint, vector in ((1e300, 1e-300, 1e300), (1e-300, 1e300, 1e-300)):
            x = torch.tensor([[activation]], device="cuda", dtype=torch.float64)
            d = torch.tensor([[adjoint]], device="cuda", dtype=torch.float64)
            value = torch.tensor([[vector]], device="cuda", dtype=torch.float64)
            self.check(LinearContributions(((x, d),)), np.ones((1, 1, 1)), [True], value, value.reshape(1))

    def test_compensated_atoms_and_empty_parameter_axes(self):
        x = torch.ones(1, 1, device="cuda", dtype=torch.float64)
        uses = [(x, x * value) for value in (1e20, 1., -1e20)]
        self.check(LinearContributions(uses), np.ones((1, 1, 1)), [True])
        for output, inner in ((0, 2), (2, 0), (0, 0)):
            x = torch.empty(3, 2, inner, device="cuda", dtype=torch.float64)
            d = torch.empty(3, 2, output, device="cuda", dtype=torch.float64)
            self.check(LinearContributions(((x, d),)), np.zeros((3, output, inner)), [True] * 3)

    def test_complete_coordinates_survive_intermediate_range_loss(self):
        cases = (
            ([1., 1., 1.], [1e308, 1e308, -1e308], ()),
            ([1e308, 1e308, 1.], [2., -2., 1.], ()),
            ([1e308, 1., 1e308], [1e308, 1., -1e308], ()),
            ([5e-324, 1e308, 1e308], [5e-324, 1e308, -1e308], (5e-324,)),
            ([5e-324, 5e-324], [.5, .5], ()),
            ([5e-324], [1.], (2., 5e-324)),
            ([1e308], [1.], (1e-308, 1e308)),
        )
        for xs, ds, scales in cases:
            with self.subTest(xs=xs, ds=ds, scales=scales), localcontext() as context, np.errstate(over="ignore"):
                context.prec = 1500
                exact = sum(Decimal(x) * Decimal(d) for x, d in zip(xs, ds))
                x = torch.tensor(xs, device="cuda", dtype=torch.float64).reshape(1, -1, 1)
                d = torch.tensor(ds, device="cuda", dtype=torch.float64).reshape_as(x)
                source = LinearContributions(((x, d),))
                for scale in scales:
                    source = _ScaledContributions(source, x.new_tensor(scale))
                    exact /= Decimal(scale)
                self.check(source, np.array([[[float(exact)]]]), [True])

    def test_outer_transpose_action_survives_intermediate_range_loss(self):
        def action(x, d, coefficients, scale):
            source = _ScaledContributions(LinearContributions(((x, d),)), scale)
            return prepare(source).rmatvec(coefficients)

        compiled = compiler.compile_phase(action)
        cases = (
            ([1., 1., 1.], [1e308, 1e308, 1e308], [2., -2., 1.], 1.),
            ([1e-200], [1e-200], [1e200], 1.),
            ([1e308], [1e308], [1e-308], 1.),
            ([1e308], [1e308], [0.], 1.),
            ([5e-324, 5e-324], [1., 1.], [.5, .5], 1.),
            ([1., 1., 1.], [1e308, 1e308, 1e308], [1., 1., -1.], 1.),
            ([1., 1.], [1., 1.], [1e-200, 1e-200], 1e200),
            ([1.], [1e308], [1e-100], 1e-100),
            ([1e308, 1., 1e308], [1e308, 1., 1e308], [1., 1., -1.], 1.),
        )
        for width in (1, 129):
            for xs, ds, coefficients, scale in cases:
                with self.subTest(width=width, xs=xs, ds=ds, coefficients=coefficients), localcontext() as context:
                    context.prec = 1500
                    exact = float(sum(Decimal(x) * Decimal(d) * Decimal(c) / Decimal(scale)
                                      for x, d, c in zip(xs, ds, coefficients)))
                    x = torch.tensor(xs, device="cuda", dtype=torch.float64)[:, None].expand(-1, width).contiguous()
                    d = x.new_tensor(ds)[:, None]
                    c = x.new_tensor(coefficients)
                    value = compiled(x, d, c, x.new_tensor(scale))
                    torch.testing.assert_close(value, torch.full_like(value, exact), rtol=2e-14, atol=0.)

    def test_forward_and_gram_actions_survive_intermediate_range_loss(self):
        def actions(x, d, vector, scale):
            source = prepare(_ScaledContributions(LinearContributions(((x, d),)), scale))
            return source.matvec(vector), source.gram()

        compiled = compiler.compile_phase(actions)
        cross = [-1e308, 1.] + [0.] * 126 + [1e308]
        vector = [1e308, 1.] + [0.] * 126 + [1e308]
        cases = (
            ([[1e308, 1e308, 1.], [2., -2., 1.]], [1., 1.], [2., -2., 1.], 1.),
            ([[1e308, 1., 1e308], [1e308, 1., -1e308]], [1., 1.], [1e308, 1., -1e308], 1.),
            ([[1e308], [1e-308]], [1e308, 1e-308], [1e-308], 1.),
            ([[1e-200, 1e-200]], [1e-200], [1e200, 1e200], 1.),
            ([[5e-324, 5e-324]], [1.], [.5, .5], 1.),
            ([cross, vector], [1., 1.], vector, 1.),
            ([[1e308] * 64 + [-1e308] * 64 + [1.]], [1.], [1.] * 129, 1.),
            ([[1.], [1e-200]], [1e100, 1e-200], [1e-100], 1e-300),
        )
        for index, (xs, ds, vs, scale) in enumerate(cases):
            with self.subTest(case=index), localcontext() as context:
                context.prec = 2200
                rows = [[Decimal(x) * Decimal(d) / Decimal(scale) for x in row] for row, d in zip(xs, ds)]
                forward = [float(sum(x * Decimal(v) for x, v in zip(row, vs))) for row in rows]
                gram = [[float(sum(x * y for x, y in zip(left, right))) for right in rows] for left in rows]
                x = torch.tensor(xs, device="cuda", dtype=torch.float64)
                actual = compiled(x, x.new_tensor(ds)[:, None], x.new_tensor([vs]), x.new_tensor(scale))
                for value, expected in zip(actual, (forward, gram)):
                    torch.testing.assert_close(value, x.new_tensor(expected), rtol=3e-14, atol=0.)
        x = torch.ones(1, 1, device="cuda", dtype=torch.float64)
        for vector, forward in ((1., float("inf")), (0., float("nan"))):
            actual = compiled(x, x.clone(), x.new_full((1, 1), vector), x.new_zeros(()))
            for value, expected in zip(actual, (forward, float("inf"))):
                torch.testing.assert_close(value, torch.full_like(value, expected), equal_nan=True)

    def test_frames_preserve_intermediate_factor_range(self):
        q = torch.tensor([[2 ** -.5, 2 ** -.5], [-2 ** -.5, 2 ** -.5]], device="cuda", dtype=torch.float64)
        with localcontext() as context:
            context.prec = 2200
            large = float(2 * Decimal(1.7e308) * Decimal(1e-308) * Decimal(2 ** -.5))
            for axis in (0, 1):
                x = q.new_full((1, 1, 2 if axis == 1 else 1), 1.7e308 if axis == 1 else 1e-308)
                d = q.new_full((1, 1, 1 if axis == 1 else 2), 1e-308 if axis == 1 else 1.7e308)
                for basis, row in ((q, [0., large]), (torch._neg_view(q.T), [-large, 0.])):
                    expected = np.array(row).reshape(1, d.shape[-1], x.shape[-1])
                    self.check(LinearContributions(((x, d),)).in_frame(basis, axes=(axis,)), expected, [True])
            q3 = torch.eye(3, device="cuda", dtype=torch.float64)
            q3[:2, :2] = q
            x = q.new_tensor([[[1.7e308, 1.7e308, 5e-324], [-1.7e308, -1.7e308, 0.]]])
            d = q.new_ones((1, 2, 1))
            self.check(LinearContributions(((x, d),)).in_frame(q3, axes=(1,)),
                       np.array([[[0., 0., 5e-324]]]), [True])
            for activation, adjoint, bases in ((5e-324, 1e308, (.5,)),
                                                (1e-308, 1e308, (1e-308, 1e308)),
                                                (1e308, 1e-308, (1e308, 1e-308))):
                x, d = q.new_full((1, 1), activation), q.new_full((1, 1), adjoint)
                source = LinearContributions(((x, d),))
                expected = Decimal(activation) * Decimal(adjoint)
                for basis in bases:
                    source = source.in_frame(q.new_full((1, 1), basis), axes=(1,))
                    expected *= Decimal(basis)
                self.check(source, np.array([[[float(expected)]]]), [True])
            for adjoint, first, second in ((1e-308, 1e308, 1e308), (1e308, 5e-324, .5)):
                source = _EmbeddingFactors(((torch.zeros(1, 1, device="cuda", dtype=torch.int64),
                                              q.new_full((1, 1, 1), adjoint)),), 1)
                source = source.in_frame(q.new_full((1, 1), first), axes=(0,))
                source = source.in_frame(q.new_full((1, 1), second), axes=(0,))
                expected = float(Decimal(adjoint) * Decimal(first) * Decimal(second))
                with np.errstate(over="ignore"):
                    self.check(source, np.array([[[expected]]]), [True])
            source = AdjointContributions(q.new_full((1, 1), 1e-308))
            source = source.in_frame(q.new_full((1, 1), 1e-308)).in_frame(q.new_full((1, 1), 1e308))
            self.check(source, np.array([[float(Decimal(1e-308) ** 2 * Decimal(1e308))]]), [True])
        for out, inner in ((0, 2), (2, 0)):
            x, d = q.new_empty((2, 1, inner)), q.new_empty((2, 1, out))
            source = LinearContributions(((x, d),)).in_frame(torch.eye(out, device="cuda", dtype=q.dtype),
                                                            torch.eye(inner, device="cuda", dtype=q.dtype))
            self.check(source, np.zeros((2, out, inner)), [True, True])

    def test_masked_nonfinite_frames_and_scales_are_zero(self):
        d = torch.ones(1, 1, 1, device="cuda", dtype=torch.float64)
        source = _EmbeddingFactors(((torch.zeros(1, 1, device="cuda", dtype=torch.int64), d),), 2)
        basis = d.new_tensor([[float("nan"), 0.], [0., 1.]])
        for inner in (source.in_frame(basis, axes=(0,)), _ScaledContributions(source, d.new_zeros(()))):
            masked = MaskedContributions(inner, d.new_tensor(False, dtype=torch.bool))
            self.check(masked, np.zeros((1, 2, 1)), [False])
            self.check(MaskedContributions(masked, d.new_tensor(True, dtype=torch.bool)),
                       np.zeros((1, 2, 1)), [False])

        masked = MaskedContributions(source, d.new_tensor(False, dtype=torch.bool))
        divided = _ScaledContributions(masked, d.new_zeros(()))
        actual = compiler.compile_phase(lambda value: prepare(value).root_square_sum())(divided)
        self.assertTrue(torch.isnan(actual).all())

    def test_unimplemented_compositions_never_fall_back_to_rows(self):
        x = torch.ones(1, 1, device="cuda", dtype=torch.float64)
        leaf = LinearContributions(((x, x),))
        children = (leaf.in_frame(x, x), _ScaledContributions(leaf, x.reshape(())))
        for child in children:
            source = IdentifiedContributions([[(child, 0)]])
            with self.assertRaisesRegex(NotImplementedError, "identity composition requires native factor leaves"):
                prepare(source)

    def test_narrow_factors_keep_range_after_transformations(self):
        for value in (2. ** -149, torch.finfo(torch.float32).max):
            x = torch.full((1, 1), value, device="cuda", dtype=torch.float32)
            self.check(LinearContributions(((x, x),)), np.array([[[value * value]]]), [True])
        x = torch.ones(1, 3, 1, device="cuda", dtype=torch.float32)
        basis = torch.full((1, 1), 1e-162, device="cuda", dtype=torch.float64)
        framed = LinearContributions(((x, x),)).in_frame(basis, basis)
        for source in (framed, MaskedContributions(framed, torch.tensor(True, device="cuda"))):
            self.check(source, np.array([[[5e-324]]]), [True])
        x = x[:, 0].contiguous()
        scaled = _ScaledContributions(LinearContributions(((x, x),)), basis.new_tensor(1e-320))
        scaled = _ScaledContributions(scaled, basis.new_tensor(1e308))
        with localcontext() as context:
            context.prec = 80
            expected = float(1 / Decimal(1e-320) / Decimal(1e308))
        self.check(scaled, np.array([[[expected]]]), [True])

    def test_operand_dtype_does_not_change_factor_coordinates(self):
        x = torch.tensor([[[4097.], [1.]]], device="cuda", dtype=torch.float32)
        d = torch.tensor([[[4097.], [-16785408.]]], device="cuda", dtype=torch.float32)
        self.check(LinearContributions(((x, d),)), np.ones((1, 1, 1)), [True])
        x = torch.full((1, 1), 2. ** -80, device="cuda", dtype=torch.float32)
        vector = torch.full((1, 1), 2. ** 160, device="cuda", dtype=torch.float64)
        self.check(LinearContributions(((x, x),)), np.full((1, 1, 1), 2. ** -160), [True], vector)

    def test_operand_shapes_are_checked_before_pointer_loads(self):
        x = torch.ones(1, 2, device="cuda", dtype=torch.float64)
        source = prepare(LinearContributions(((x, x),)))
        for vector in (x, x.reshape(-1), x.new_empty((0,)), x.new_ones(())):
            with self.assertRaisesRegex(ValueError, "operand shape"):
                source.matvec(vector)
        with self.assertRaisesRegex(ValueError, "operand shape"):
            source.rmatvec(x.new_ones(()))
        with self.assertRaisesRegex(ValueError, "floating scalar"):
            source.scaled(x)

    def test_snat_large_damping_and_zero_operator(self):
        def solve(x, d, damping):
            return snat_direction(LinearContributions(((x, d),)), Relative(), damping_value=damping)

        compiled = compiler.compile_phase(solve)
        x = torch.ones(2, 1, device="cuda", dtype=torch.float64)
        d = torch.eye(2, device="cuda", dtype=torch.float64)
        for damping in (1e-3, 1e308):
            direction = compiled(x, d, x.new_tensor(damping))
            np.testing.assert_allclose(host(direction), np.full((2, 1), 1 / (1 + damping)), rtol=2e-11, atol=0)
        direction = compiled(torch.zeros_like(x), d, x.new_tensor(1e-3))
        np.testing.assert_array_equal(host(direction), np.zeros((2, 1)))

    def test_direct_solve_at_65_samples(self):
        x = torch.ones(65, 1, device="cuda", dtype=torch.float64)
        d = torch.eye(65, device="cuda", dtype=torch.float64)
        for policy in (Relative(1e-3), Absolute(1e-3)):
            def solve(x, d):
                return snat_direction(LinearContributions(((x, d),)), policy)

            direction = compiler.compile_phase(solve)(x, d)
            np.testing.assert_allclose(host(direction), np.full((65, 1), 1 / 1.001), rtol=2e-11, atol=0)

    def test_relative_damping_range_at_multiple_capacities(self):
        def solve(x, d, damping):
            return snat_direction(LinearContributions(((x, d),)), Relative(), damping_value=damping)

        compiled = compiler.compile_phase(solve)
        for count in (1, 65):
            for amplitude in (5e-324, 1e-300, 1., 1e300):
                with self.subTest(count=count, amplitude=amplitude), localcontext() as context:
                    context.prec = 80
                    damping = 1e308
                    expected = float(Decimal(count) / (2 * Decimal(amplitude) * (count + Decimal(damping))))
                    x = torch.full((count, 2), amplitude, device="cuda", dtype=torch.float64)
                    d = torch.ones(count, 1, device="cuda", dtype=torch.float64)
                    direction = compiled(x, d, x.new_tensor(damping))
                    np.testing.assert_allclose(host(direction), np.full((1, 2), expected), rtol=2e-11, atol=0)
        x = torch.ones(2, 1, device="cuda", dtype=torch.float64)
        d = torch.diag(x.new_tensor([1., 0.5]))
        for amplitude in (1., 0.):
            direction = compiled(x * amplitude, d, x.new_tensor(5e-324))
            np.testing.assert_allclose(host(direction), np.array([[1.], [2.]]) * amplitude, rtol=2e-11, atol=0)

    def test_runtime_scalar_metadata(self):
        x = torch.ones(2, 1, device="cuda", dtype=torch.float64)
        source = LinearContributions(((x, x),))
        invalid = (x.new_ones((2,)), torch.ones((), device="cuda", dtype=torch.int64),
                   torch.empty((), device="meta", dtype=torch.float64))
        for value in invalid:
            with self.assertRaisesRegex(ValueError, "runtime damping must be a floating scalar"):
                snat_direction(source, damping_value=value)

    def test_snat_empty_sample_domain(self):
        def solve(x, d):
            return snat_direction(LinearContributions(((x, d),)))

        x = torch.empty(0, 1, device="cuda", dtype=torch.float64)
        d = torch.empty(0, 2, device="cuda", dtype=torch.float64)
        direction = compiler.compile_phase(solve)(x, d)
        np.testing.assert_array_equal(host(direction), np.zeros((2, 1)))

    def test_framed_snat_preserves_range_at_multiple_capacities(self):
        q = torch.tensor([[2 ** -.5, 2 ** -.5], [-2 ** -.5, 2 ** -.5]], device="cuda", dtype=torch.float64)
        for count in (1, 65):
            x, d = q.new_full((count, 2), 1.7e308), q.new_full((count, 1), 1e-308)
            source = LinearContributions(((x, d),)).in_frame(q, axes=(1,))
            for policy in (Relative(1.), Absolute(1.)):
                def solve(source):
                    return snat_direction(source, policy)

                direction = compiler.compile_phase(solve)(source)
                with localcontext() as context:
                    context.prec = 2200
                    value = 2 * Decimal(1.7e308) * Decimal(1e-308) * Decimal(2 ** -.5)
                    expected = (Decimal(count) / (value * (count + 1)) if isinstance(policy, Relative)
                                else count * value / (count * value ** 2 + 1))
                torch.testing.assert_close(direction, q.new_tensor([[0., float(expected)]]), rtol=3e-12, atol=0.)


if __name__ == "__main__":
    unittest.main()
