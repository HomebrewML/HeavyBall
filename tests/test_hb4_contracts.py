"""Algebraic counterexamples from HeavyBall-4-design.md, independent of production."""

import math
import unittest

import hb4_reference as ref
import numpy as np


class ContributionContracts(unittest.TestCase):
    def test_cancelling_contributions_have_nonzero_energy(self):
        rows = ref.contributions([[1, 1], [-1, -1]], [0, 1])
        np.testing.assert_array_equal(rows.sum(axis=0), [0, 0])
        np.testing.assert_allclose(ref.root_square_sum(rows)**2, [2, 2])

    def test_mean_loss_weights_are_squared(self):
        rows = ref.contributions([[2], [4]], [0, 1], weights=[0.5, 0.5])
        np.testing.assert_array_equal(rows.sum(axis=0), [3])
        np.testing.assert_allclose(ref.root_square_sum(rows)**2, [5])

    def test_shared_uses_and_sequence_sites_merge_before_square(self):
        parts = [[2, 1], [-1, 3], [4, -2]]
        rows = ref.contributions(parts, [7, 7, 8])
        np.testing.assert_array_equal(rows, [[1, 4], [4, -2]])
        self.assertFalse(np.allclose((ref.fp64(parts)**2).sum(0), (rows**2).sum(0)))

    def test_linear_sites_and_tied_uses(self):
        x = np.array([[[1, 2], [3, -1]], [[-2, 1], [1, 1]]])
        d = np.array([[[2], [-1]], [[1], [3]]])
        rows = ref.linear_contributions([(x, d), (2 * x, d)])
        np.testing.assert_array_equal(rows[:, 0], [[-3, 15], [3, 12]])
        np.testing.assert_array_equal(rows.sum(0), 3 * d.reshape(-1, 1).T @ x.reshape(-1, 2))

    def test_embedding_repeated_indices_and_padding(self):
        rows = ref.embedding_contributions([[1, 1, 0], [2, 1, 2]],
                                          [[[2], [-1], [99]], [[1], [4], [3]]], 3, padding_idx=0)
        np.testing.assert_array_equal(rows[..., 0], [[0, 1, 0], [0, 4, 4]])
        np.testing.assert_allclose(ref.root_square_sum(rows)[:, 0]**2, [0, 17, 16])

    def test_linear_empty_batch_and_mismatched_tied_domains(self):
        empty = ref.linear_contributions([(np.zeros((0, 3, 2)), np.zeros((0, 3, 4)))])
        self.assertEqual(empty.shape, (0, 4, 2))
        with self.assertRaisesRegex(ValueError, "domains"):
            ref.linear_contributions([(np.ones((2, 1, 2)), np.ones((2, 1, 4))),
                                      (np.ones((1, 1, 2)), np.ones((1, 1, 4)))])

    def test_accumulation_keeps_repeated_example_identity(self):
        split = ref.contributions([[1, 2], [3, 4], [-1, 1]], [0, 1, 0])
        whole = ref.contributions([[0, 3], [3, 4]], [0, 1])
        np.testing.assert_array_equal(split, whole)

    def test_padding_and_empty_population(self):
        rows = ref.contributions([[1, 2], [99, 99]], [0, 1], [1, 0])
        np.testing.assert_allclose(ref.root_square_sum(rows), [1, 2])
        np.testing.assert_array_equal(ref.root_square_sum(np.zeros((0, 2))), [0, 0])


class GeometryContracts(unittest.TestCase):
    def test_current_truegrad_statistic_is_not_diagonal_transport(self):
        basis = np.array([[1, -1], [1, 1]]) / math.sqrt(2)
        rows = np.array([[1, 1], [-1, -1]])
        current = ref.root_square_sum(ref.in_frame(rows, basis))**2
        transported = ref.transport_diagonal_rms(ref.root_square_sum(rows), np.eye(2), basis)**2
        np.testing.assert_allclose(current, [4, 0], atol=1e-14)
        np.testing.assert_allclose(transported, [2, 2])

    def test_vector_transport_and_diagonal_transport_are_different(self):
        basis = np.array([[1, -1], [1, 1]]) / math.sqrt(2)
        np.testing.assert_allclose(ref.transport_vector([1, 1], np.eye(2), basis),
                                   [math.sqrt(2), 0], atol=1e-14)
        np.testing.assert_allclose(ref.transport_diagonal_rms([1, 1], np.eye(2), basis), [1, 1])

    def test_diagonal_transport_is_not_reversible(self):
        basis = np.array([[1, -1], [1, 1]]) / math.sqrt(2)
        projected = ref.transport_diagonal_rms([2, 0], np.eye(2), basis)
        restored = ref.transport_diagonal_rms(projected, basis, np.eye(2))
        self.assertFalse(np.allclose(restored, [2, 0]))

    def test_row_sharded_left_gram_requires_cross_shard_blocks(self):
        matrix = np.array([[1., 2.], [3., 4.], [-1., 2.]])
        a, b = matrix[:1], matrix[1:]
        np.testing.assert_allclose(a.T @ a + b.T @ b, matrix.T @ matrix)
        self.assertTrue(np.any((matrix @ matrix.T)[:1, 1:] != 0))

    def test_polar_cannot_replace_qr_basis_iteration(self):
        positive = np.array([[3., 1.], [1., 2.]])
        np.testing.assert_allclose(ref.polar_scientific(positive), np.eye(2), atol=1e-14)
        q, _ = np.linalg.qr(positive)
        self.assertGreater(abs(q[1, 0]), 0.1)

    def test_finite_muon_and_scientific_polar_are_distinct_targets(self):
        matrix = np.diag([1., 0.05])
        coefficients = [(3.4445, -4.775, 2.0315)] * 5
        finite = ref.muon_polynomial(matrix, coefficients)
        scientific = ref.polar_scientific(matrix)
        self.assertFalse(np.allclose(finite, scientific, atol=1e-3))
        np.testing.assert_allclose(scientific, np.eye(2))

    def test_polar_rank_cutoff_is_an_explicit_target_policy(self):
        matrix = np.diag([1., 1e-17])
        np.testing.assert_array_equal(ref.polar_scientific(matrix), np.eye(2))
        np.testing.assert_array_equal(ref.polar_scientific(matrix, rank_rtol=1e-15), np.diag([1, 0]))

    def test_execution_batch_axis_never_changes_muon_normalization(self):
        matrices = np.array([[[1., 2.], [3., 4.]], [[100., 0.], [0., 1.]]])
        coefficients = [(3.4445, -4.775, 2.0315)] * 5
        together = ref.muon_polynomial(matrices, coefficients)
        for i in range(len(matrices)):
            np.testing.assert_array_equal(together[i], ref.muon_polynomial(matrices[i], coefficients))

    def test_seed_only_leaf_does_not_skip_initialized_neighbor(self):
        results = [ref.seed_or_update([3], [1], False), ref.seed_or_update([5], [2], True)]
        np.testing.assert_array_equal(results[0][0], [3])
        np.testing.assert_array_equal(results[1][0], [3])
        self.assertEqual([r[2] for r in results], [False, True])

    def test_delayed_operator_is_history(self):
        direction, retained = ref.delayed_operator_step([1, 2], np.eye(2), 2 * np.eye(2))
        np.testing.assert_array_equal(direction, [1, 2])
        np.testing.assert_array_equal(retained, 2 * np.eye(2))


class SNATContracts(unittest.TestCase):
    def test_primal_dual_and_spectral_solutions(self):
        for rows in (np.array([[1., 2., 3.], [2., -1., 0.]]),
                     np.array([[1., 2.], [1., 2.], [-1., -2.]])):
            damping = 0.03 * np.sum(rows**2) / len(rows)
            dual = ref.snat(rows, relative=0.03)
            np.testing.assert_allclose(dual, ref.snat_primal(rows, damping), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(dual, ref.snat_scientific(rows, relative=0.03), rtol=1e-12, atol=1e-12)

    def test_zero_empty_and_padding_have_no_implicit_floor(self):
        np.testing.assert_array_equal(ref.snat(np.zeros((3, 2))), [0, 0])
        np.testing.assert_array_equal(ref.snat(np.zeros((0, 2))), [0, 0])
        rows = np.array([[1., 2.], [3., -1.]])
        padded = np.concatenate([rows, np.zeros((3, 2))])
        np.testing.assert_allclose(ref.snat(rows), ref.snat(padded, valid=[1, 1, 0, 0, 0]))

    def test_relative_damping_objective_scaling(self):
        rows = np.array([[1., 2.], [-2., 3.]])
        np.testing.assert_allclose(ref.snat(7 * rows), ref.snat(rows) / 7)

    def test_absolute_damping_has_squared_gradient_units(self):
        rows = np.array([[1., 2.], [-2., 3.]])
        np.testing.assert_allclose(ref.snat(7 * rows, absolute=49 * 0.2),
                                   ref.snat(rows, absolute=0.2) / 7)

    def test_normalized_system_preserves_relative_metric(self):
        rows = np.array([[1., 2.], [-2., 3.]])
        sigma = float(ref.norm(rows)) / math.sqrt(len(rows))
        normalized = rows / sigma
        result = normalized.T @ np.linalg.solve(normalized @ normalized.T + 0.03 * np.eye(2), np.ones(2)) / sigma
        np.testing.assert_allclose(result, ref.snat(rows, relative=0.03))

    def test_global_samples_are_not_an_average_of_local_solves(self):
        rows = np.array([[1., 0.], [1., 1.], [-1., 2.]])
        local = (ref.snat(rows[:1]) + ref.snat(rows[1:])) / 2
        self.assertFalse(np.allclose(local, ref.snat(rows)))

    def test_rank_deficiency_does_not_promise_per_example_improvement(self):
        rows = np.array([[1.], [-1.]])
        np.testing.assert_allclose(ref.snat(rows), [0], atol=1e-12)


class ClockAndPrecisionContracts(unittest.TestCase):
    def test_time_varying_mass_is_not_current_beta_to_age(self):
        state = ref.Moments.zeros((1,))
        parameter = np.zeros(1)
        for beta in (0.9, 0.5, 0.99):
            parameter, state = ref.adam_step(parameter, [1], state, betas=(beta, beta))
        self.assertAlmostEqual(state.mass1, 1 - 0.9 * 0.5 * 0.99)
        self.assertNotAlmostEqual(state.mass1, 1 - 0.99**3)
        np.testing.assert_allclose(parameter, [-0.003 / (1 + 1e-8)])

    def test_missing_zero_and_rejected_step(self):
        state = ref.Moments.zeros((1,))
        parameter = np.array([1.])
        skipped, same = ref.adam_step(parameter, None, state, weight_decay=0.1)
        np.testing.assert_array_equal(skipped, parameter)
        self.assertIs(same, state)
        rejected, same = ref.adam_step(parameter, [2], state, accepted=False)
        np.testing.assert_array_equal(rejected, parameter)
        self.assertIs(same, state)
        updated, state = ref.adam_step(parameter, [0], state, weight_decay=0.1)
        self.assertEqual(state.updates, 1)
        self.assertLess(updated[0], parameter[0])

    def test_truegrad_reference_uses_contributions_not_aggregate_square(self):
        state = ref.Moments.zeros((1,))
        _, true = ref.adam_step([1], [0], state, rows=[[1], [-1]])
        _, ordinary = ref.adam_step([1], [0], state)
        np.testing.assert_allclose(true.v, [0.002])
        np.testing.assert_array_equal(ordinary.v, [0])

    def test_skip_and_zero_with_populated_histories(self):
        parameter, state = ref.adam_step([1], [2], ref.Moments.zeros((1,)))
        for gradient, accepted in ((None, True), ([9], False)):
            result, unchanged = ref.adam_step(parameter, gradient, state, accepted=accepted, weight_decay=1)
            np.testing.assert_array_equal(result, parameter)
            self.assertIs(unchanged, state)
        result, advanced = ref.adam_step(parameter, [0], state)
        self.assertEqual(advanced.updates, 2)
        self.assertLess(advanced.m[0], state.m[0])
        self.assertLess(advanced.v[0], state.v[0])
        self.assertLess(result[0], parameter[0])

    def test_independently_varying_betas_match_expanded_history(self):
        first, second, gradients = [0.9, 0.5, 0.8], [0.7, 0.99, 0.2], [2., -3., 4.]
        state = ref.Moments.zeros((1,))
        for b1, b2, gradient in zip(first, second, gradients):
            _, state = ref.adam_step([0], [gradient], state, betas=(b1, b2))
        m = sum((1 - b) * g * math.prod(first[i + 1:]) for i, (b, g) in enumerate(zip(first, gradients)))
        v = sum((1 - b) * g**2 * math.prod(second[i + 1:]) for i, (b, g) in enumerate(zip(second, gradients)))
        np.testing.assert_allclose(state.m, [m])
        np.testing.assert_allclose(state.v, [v])
        self.assertAlmostEqual(state.mass1, 1 - math.prod(first))
        self.assertAlmostEqual(state.mass2, 1 - math.prod(second))

    def test_hypot_retains_range_when_square_first_overflows(self):
        gradient = np.float32(1e30)
        with np.errstate(over="ignore"):
            self.assertTrue(np.isinf(gradient * gradient))
        value = math.hypot(math.sqrt(0.9) * float(gradient), math.sqrt(0.1) * float(gradient))
        self.assertTrue(math.isfinite(value))
        self.assertAlmostEqual(value / float(gradient), 1)

    def test_opposing_sign_ema_must_not_form_overflowing_difference(self):
        previous, gradient = np.float32(-3e38), np.float32(3e38)
        with np.errstate(over="ignore"):
            self.assertTrue(np.isinf(gradient - previous))
        self.assertEqual(0.5 * float(previous) + 0.5 * float(gradient), 0)

    def test_tiny_updates_need_absolute_liveness_measurement(self):
        primary, exact = np.float32(1), 1.0
        for _ in range(1000):
            primary = np.float32(primary - np.float32(1e-9))
            exact -= 1e-9
        self.assertEqual(primary, 1)
        self.assertGreater(1 - exact, 9.9e-7)

    def test_range_safe_reduction_zero_subnormal_and_large(self):
        np.testing.assert_array_equal(ref.norm(np.zeros((2, 3)), axis=0), [0, 0, 0])
        np.testing.assert_allclose(ref.norm([3e300, 4e300]), 5e300)
        tiny = np.nextafter(0., 1.)
        self.assertEqual(ref.norm([tiny]), tiny)


if __name__ == "__main__":
    unittest.main()
