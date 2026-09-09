import math
import unittest
from unittest.mock import patch

import hb4_reference as ref
import hb4_test_device  # noqa: F401  sets the default CUDA device
import numpy as np
import torch

import heavyball as hb
from heavyball import numerics
from heavyball.compiler import MODE, compile_phase, heavyball_backend
from heavyball.observations import (
    Absolute,
    DenseContributions,
    LinearContributions,
    Relative,
    _EmbeddingFactors,
    bind_observations,
    snat_direction,
)


def tensor(value, dtype=torch.float64):
    return torch.as_tensor(value, dtype=dtype)


class ObservationOperators(unittest.TestCase):
    def test_contraction_only_provider_through_public_optimizers(self):
        class Diagonal(hb.Contributions):
            def __init__(self, diagonal, valid=None):
                self.diagonal = self.prototype = diagonal
                self.capacity, self.shape = diagonal.numel(), tuple(diagonal.shape)
                self.valid = torch.ones_like(diagonal, dtype=torch.bool) if valid is None else valid

            def sum(self):
                return self.diagonal

            def root_square_sum(self):
                return self.diagonal.abs()

            def gram(self):
                return torch.diag(self.diagonal.square())

            def rmatvec(self, coefficients):
                return self.diagonal * coefficients

            def max_abs(self):
                return self.diagonal.abs().amax()

            def scaled(self, scale):
                return Diagonal(self.diagonal / scale, self.valid)

            def masked(self, active):
                return Diagonal(torch.where(active, self.diagonal, 0.), self.valid & active)

        diagonal = tensor([-1., 0., 2.])
        for method in (hb.TrueGrad, hb.SNAT):
            parameter = torch.nn.Parameter(torch.zeros_like(diagonal))
            options = {"betas": (0., 0.)} if method is hb.TrueGrad else {"damping": Relative(0.2)}
            optimizer = method([parameter], lr=0.1, **options)
            parameter.grad = diagonal.clone()
            source = Diagonal(diagonal)
            self.assertIs(bind_observations((source,))[0], source)
            optimizer.step(observations={parameter: source})
            expected = (diagonal / (diagonal.abs() + 1e-8) if method is hb.TrueGrad else
                        tensor(ref.snat(np.diag(diagonal.cpu().numpy()), relative=0.2)))
            torch.testing.assert_close(parameter, -0.1 * expected, rtol=1e-11, atol=1e-12)

    def assert_operator(self, observation, expected):
        expected = np.asarray(expected)
        shape = expected.shape[1:]
        rows = expected.reshape(len(expected), math.prod(shape))
        hb4_test_device.assert_reference_close(observation.sum().cpu().numpy(), expected.sum(axis=0), atol=1e-13)
        hb4_test_device.assert_reference_close(observation.root_square_sum().cpu().numpy(), ref.root_square_sum(expected), atol=1e-13)
        vector = torch.arange(math.prod(shape), dtype=torch.float64).reshape(shape) + 1
        hb4_test_device.assert_reference_close(observation.matvec(vector).cpu().numpy(), rows @ vector.cpu().numpy().reshape(-1), atol=1e-13)
        coefficients = torch.arange(observation.capacity, dtype=torch.float64) + 1
        hb4_test_device.assert_reference_close(observation.rmatvec(coefficients).cpu().numpy(),
                                   (rows.T @ coefficients.cpu().numpy()).reshape(shape), atol=1e-13)
        hb4_test_device.assert_reference_close(observation.gram().cpu().numpy(), rows @ rows.T, atol=1e-13)

    def test_dense_cancelling_and_zero_weight_atoms(self):
        rows = [[1., 1.], [-1., -1.], [0., 0.]]
        self.assert_operator(DenseContributions(tensor(rows)), rows)

    def test_tied_linear_uses_merge_sites_and_examples(self):
        x = tensor([[[1., 2.], [3., -1.]], [[-2., 1.], [1., 1.]]])
        d = tensor([[[2.], [-1.]], [[1.], [3.]]]) / 2
        uses = [(x, d), (2 * x, d)]
        self.assert_operator(LinearContributions(uses), ref.linear_contributions([(a.cpu().numpy(), b.cpu().numpy()) for a, b in uses]))
        with self.assertRaisesRegex(ValueError, "domains"):
            LinearContributions([(x, d), (x[:1], d[:1])])

    def test_repeated_embedding_indices_and_shared_uses(self):
        indices = torch.tensor([[1, 1, 0], [2, 1, 2]])
        adjoints = tensor([[[2.], [-1.], [99.]], [[1.], [4.], [3.]]])
        expected = 2 * ref.embedding_contributions(indices.cpu().numpy(), adjoints.cpu().numpy(), 3, padding_idx=0)
        observation = _EmbeddingFactors([(indices, adjoints), (indices, adjoints)], 3, padding_idx=0)
        self.assert_operator(observation, expected)

    def test_current_observations_are_rotated_before_reducing(self):
        basis = tensor([[1., -1.], [1., 1.]]) / math.sqrt(2)
        rows = tensor([[1., 1.], [-1., -1.]])
        observation = DenseContributions(rows).in_frame(basis)
        hb4_test_device.assert_reference_close(observation.root_square_sum().square(), [4, 0], atol=1e-14)
        history = numerics.diagonal_transport(tensor([math.sqrt(2)] * 2), basis.T)
        hb4_test_device.assert_reference_close(history.square(), [2, 2])

    def test_two_axis_frame_preserves_each_whole_contribution(self):
        x = torch.arange(12, dtype=torch.float64).reshape(2, 2, 3)
        d = tensor([[[1., 2.], [3., 4.]], [[-1., 2.], [1., -2.]]])
        left = tensor([[1., -1.], [1., 1.]]) / math.sqrt(2)
        right = torch.eye(3, dtype=torch.float64).roll(1, dims=1)
        observation = LinearContributions([(x, d)]).in_frame(left, right)
        expected = np.stack([left.cpu().numpy().T @ row @ right.cpu().numpy() for row in ref.linear_contributions([(x.cpu().numpy(), d.cpu().numpy())])])
        self.assert_operator(observation, expected)

    def test_empty_populations_and_padding(self):
        for observation in (DenseContributions(torch.empty(0, 2, dtype=torch.float64)),
                            LinearContributions([(torch.empty(0, 3, 2, dtype=torch.float64),
                                                  torch.empty(0, 3, 4, dtype=torch.float64))])):
            self.assertEqual(observation.capacity, 0)
            self.assertTrue(torch.equal(observation.sum(), torch.zeros(observation.shape)))
            self.assertEqual(observation.gram().shape, (0, 0))
        observation = DenseContributions(tensor([[1, 2], [float("nan"), float("inf")]]),
                                         valid=torch.tensor([True, False]))
        self.assert_operator(observation, [[1, 2], [0, 0]])

    def test_narrow_rows_are_promoted_before_reduction(self):
        rows = tensor([[1e30, -1e30], [-1e30, 1e30]], dtype=torch.bfloat16)
        result = DenseContributions(rows).root_square_sum()
        self.assertEqual(result.dtype, torch.float32)
        self.assertTrue(torch.isfinite(result).all())
        hb4_test_device.assert_reference_close(result, ref.root_square_sum(rows.float().cpu().numpy()), rtol=1e-6)

    def test_mixed_tied_use_precision_is_not_silently_narrowed(self):
        x, d = torch.ones(1, 1, 1), torch.ones(1, 1, 1)
        with self.assertRaisesRegex(ValueError, "dtype"):
            LinearContributions([(x, d), (x.double(), d.double() * 1e100)])
        indices = torch.zeros(1, 1, dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "floating"):
            _EmbeddingFactors([(indices, d), (indices, d.double() * 1e100)], 1)

    def test_empty_parameter_axes_are_valid_domains(self):
        linear = LinearContributions([(torch.empty(2, 3, 0, dtype=torch.float64),
                                       torch.ones(2, 3, 4, dtype=torch.float64))])
        self.assertEqual(linear.sum().shape, (4, 0))
        self.assertTrue(torch.equal(linear.gram(), torch.zeros(2, 2)))
        embedding = _EmbeddingFactors([(torch.ones(2, 3, dtype=torch.int64),
                                             torch.empty(2, 3, 0, dtype=torch.float64))], 4)
        self.assertEqual(embedding.sum().shape, (4, 0))
        self.assertTrue(torch.equal(embedding.gram(), torch.zeros(2, 2)))


class SNATOperators(unittest.TestCase):
    def test_direct_and_implicit_solutions_match_independent_references(self):
        x = tensor([[[1., 2.]], [[3., -1.]], [[-1., -2.]]])
        d = tensor([[[1., 2.]], [[-2., 1.]], [[-1., -2.]]])
        implicit = LinearContributions([(x, d)])
        rows = ref.linear_contributions([(x.cpu().numpy(), d.cpu().numpy())]).reshape(3, -1)
        for observation in (implicit, DenseContributions(tensor(rows))):
            for policy in (Relative(0.03), Absolute(0.2)):
                direction = snat_direction(observation, policy)
                expected = (ref.snat(hb4_test_device.reference_input(rows), relative=0.03) if isinstance(policy, Relative)
                            else ref.snat(hb4_test_device.reference_input(rows), absolute=0.2))
                hb4_test_device.assert_reference_close(direction.reshape(-1), expected, rtol=1e-11, atol=1e-12)

    def test_zero_empty_rank_deficient_and_padded(self):
        cases = [torch.zeros(3, 2, dtype=torch.float64), torch.empty(0, 2, dtype=torch.float64),
                 tensor([[1, 2], [1, 2], [-1, -2]])]
        for rows in cases:
            direction = snat_direction(DenseContributions(rows))
            hb4_test_device.assert_reference_close(direction, ref.snat(hb4_test_device.reference_input(rows)), atol=1e-11, rtol=1e-11)
        rows = tensor([[1, 2], [2, -1], [99, 99]])
        direction = snat_direction(DenseContributions(rows, torch.tensor([True, True, False])))
        hb4_test_device.assert_reference_close(direction, ref.snat(hb4_test_device.reference_input(rows[:2])), rtol=1e-12)

    def test_extreme_finite_inputs_do_not_form_overflowing_grams(self):
        original = tensor([[1., 2.], [-2., 3.]], dtype=torch.float32)
        for factor in (1e-25, 1e25):
            direction = snat_direction(DenseContributions(original * factor), Relative(0.03))
            expected = ref.snat(original.double().cpu().numpy(), relative=0.03) / factor
            hb4_test_device.assert_reference_close(direction, expected, rtol=2e-6)

    def test_runtime_damping_cell_keeps_the_policy(self):
        rows = tensor([[1, 2], [2, -1]])
        direction = snat_direction(DenseContributions(rows), Relative(), damping_value=tensor(0.1))
        hb4_test_device.assert_reference_close(direction, ref.snat(hb4_test_device.reference_input(rows), relative=0.1))

    def test_damping_policy_validation(self):
        for policy in (Relative, Absolute):
            for value in (-2., 0., float("nan"), float("inf")):
                with self.assertRaisesRegex(ValueError, "finite and positive"):
                    policy(value)
        with self.assertRaisesRegex(ValueError, "scalar"):
            snat_direction(DenseContributions(tensor([[1.]])), damping_value=tensor([1.]))


class CompiledNumerics(unittest.TestCase):
    def test_mode_settings_are_forwarded_without_global_mutation(self):
        from torch import _inductor
        from torch._inductor import compile_fx, config
        from torch.compiler import config as compiler_config

        previous = config.triton.cudagraphs
        previous_tag = compiler_config.cache_key_tag
        expected_options = {**_inductor.list_mode_options(MODE), "emulate_precision_casts": True}
        if torch.version.git_version == "cf30153c4c131c8164ee7798e5022d810682e2cb":
            expected_options["enable_caching_generated_triton_templates"] = False
        with patch.object(compile_fx, "compile_fx", return_value="compiled") as backend:
            graph = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
            self.assertEqual(heavyball_backend(graph, [], mode=MODE), "compiled")
            self.assertEqual(backend.call_args.kwargs["config_patches"],
                             expected_options)
        self.assertEqual(config.triton.cudagraphs, previous)
        self.assertEqual(compiler_config.cache_key_tag, previous_tag)
        with self.assertRaisesRegex(ValueError, "CUDA graph"):
            heavyball_backend(graph, [], options={"triton.cudagraphs": True})

    def test_fullgraph_range_safe_primitives(self):
        def phase(a, b, beta):
            return (numerics.hypot(a, b), numerics.norm(a), numerics.ema(a, b, beta),
                    numerics.rms_ema(a.abs(), b, beta))

        compiled = compile_phase(phase)
        a = tensor([3e38, -3e38, 0, 1e-40], dtype=torch.float32)
        b = tensor([-3e38, 3e38, 0, 1e-40], dtype=torch.float32)
        results = compiled(a, b, tensor(0.5))
        expected = phase(a, b, tensor(0.5))
        for actual, wanted in zip(results, expected):
            torch.testing.assert_close(actual, wanted, rtol=2e-6, atol=0, equal_nan=True)
        self.assertTrue(torch.isfinite(results[2]).all())
        self.assertTrue(torch.isfinite(results[3]).all())
        self.assertEqual(results[2][0].item(), 0)
        self.assertGreater(results[3][-1].item(), 0)

    def test_fullgraph_implicit_observations_and_snat(self):
        def phase(x, d, basis, valid, damping):
            observation = LinearContributions([(x, d)] , valid).in_frame(basis, basis)
            direction = snat_direction(observation, Relative(), damping_value=damping)
            return observation.sum(), observation.root_square_sum(), direction

        x = tensor([[[1., 2.]], [[3., -1.]]])
        d = tensor([[[2., 1.]], [[-1., 2.]]])
        basis = tensor([[1., -1.], [1., 1.]]) / math.sqrt(2)
        valid = torch.tensor([True, True])
        compiled = compile_phase(phase)
        for damping in (0.01, 0.1):
            actual = compiled(x, d, basis, valid, tensor(damping))
            expected = phase(x, d, basis, valid, tensor(damping))
            for result, wanted in zip(actual, expected):
                torch.testing.assert_close(result, wanted, rtol=1e-10, atol=1e-12)

    def test_nonfinite_hypot_and_norm_contracts(self):
        a = tensor([float("inf"), float("nan"), 0, 3e300])
        b = tensor([float("nan"), 1, 0, 4e300])
        result = numerics.hypot(a, b)
        self.assertTrue(torch.isinf(result[0]))
        self.assertTrue(torch.isnan(result[1]))
        self.assertEqual(result[2], 0)
        self.assertAlmostEqual(result[3].item() / 5e300, 1)
        self.assertTrue(torch.isnan(numerics.norm(a)))
        self.assertTrue(torch.isinf(numerics.norm(tensor([float("inf"), 1]))))


if __name__ == "__main__":
    unittest.main()
