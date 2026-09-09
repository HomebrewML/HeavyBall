import copy
import unittest

import hb4_test_device  # noqa: F401  sets the default CUDA device
import numpy as np
import torch

import heavyball as hb
from heavyball.geometry import transport_rms
from heavyball.observations import DenseContributions
from heavyball.state import Vector


def axis_product(value, matrix, axis):
    return np.moveaxis(np.moveaxis(value, axis, -1) @ matrix.T, -1, axis)


class SOAPReference:
    """FP64 oracle with unscaled Gram matrices and ordinary second moments."""

    def __init__(self, parameter, period=2, beta=0.7):
        self.parameter = parameter.copy()
        self.period, self.beta, self.age = period, beta, 0
        self.grams = [np.zeros((n, n)) for n in parameter.shape]
        self.bases = [np.eye(n) for n in parameter.shape]
        self.mean, self.variance = np.zeros_like(parameter), np.zeros_like(parameter)
        self.mass1 = self.mass2 = 0.0

    def step(self, gradient, betas, lr=0.03, decay=0.1, eps=1e-6):
        self.age += 1
        if self.age > 1:
            projected = gradient.copy()
            for axis, basis in enumerate(self.bases):
                projected = axis_product(projected, basis.T, axis)
            beta1, beta2 = betas
            self.mean = beta1 * self.mean + (1 - beta1) * projected
            self.variance = beta2 * self.variance + (1 - beta2) * projected ** 2
            self.mass1 = beta1 * self.mass1 + 1 - beta1
            self.mass2 = beta2 * self.mass2 + 1 - beta2
            direction = np.sqrt(self.mass2) / self.mass1 * self.mean / (np.sqrt(self.variance) + eps)
            for axis, basis in enumerate(self.bases):
                direction = axis_product(direction, basis, axis)
            self.parameter = (self.parameter - lr * direction) * (1 - lr * decay)
        for axis in range(gradient.ndim):
            matrix = np.moveaxis(gradient, axis, 0).reshape(gradient.shape[axis], -1)
            self.grams[axis] = self.beta * self.grams[axis] + (1 - self.beta) * matrix @ matrix.T
        if (self.age - 1) % self.period == 0:
            for axis, gram in enumerate(self.grams):
                old = self.bases[axis]
                if self.age == 1:
                    _, basis = np.linalg.eigh(gram)
                    basis = basis[:, ::-1]
                else:
                    order = np.argsort(-np.sum(old * (gram @ old), axis=0), kind="stable")
                    basis, _ = np.linalg.qr(gram @ old[:, order])
                    self.variance = np.take(self.variance, order, axis=axis)
                    self.mean = axis_product(self.mean, basis.T @ old, axis)
                self.bases[axis] = basis


class GeometryTests(unittest.TestCase):
    def test_frame_fits_declared_gradient_not_preprocessed_direction(self):
        parameter = torch.nn.Parameter(torch.ones(2, 2, dtype=torch.float64))
        optimizer = hb.Optimizer([parameter], hb.chain(lambda value: value.flip(0), hb.soap(beta=0)))
        gradient = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float64)
        parameter.grad = gradient
        optimizer.step()
        state = optimizer.state[parameter]
        actual = state["recipe/1/frame/gram/0"] * state["recipe/1/frame/scale"].square()
        torch.testing.assert_close(actual, gradient @ gradient.T, rtol=1e-12, atol=1e-12)

    def test_registered_truegrad_frame_with_autocast_unscale_and_rejection(self):
        model = torch.nn.Linear(2, 2)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[0.5, -0.25], [0.75, 0.125]]))
            model.bias.copy_(torch.tensor([0.25, -0.5]))
        optimizer = hb.SOAP(model, inner=hb.truegrad(betas=(0., 0.)), weight_decay=0)
        scaler = torch.amp.GradScaler("cuda", init_scale=128, growth_interval=100)
        inputs = torch.tensor([[0.3, -0.7], [1.2, 0.4]])
        for step in range(2):
            optimizer.zero_grad()
            adjoints = []
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(inputs)
                loss = output.square().sum()
            output.register_hook(lambda value: adjoints.append(value.detach().clone()))
            scaler.scale(loss).backward()
            if step:
                scaler.unscale_(optimizer)
            scaler.step(optimizer)
            scaler.update()
        state = optimizer.state[model.weight]
        rows = ((adjoints[0].double() / 128).unsqueeze(-1)
                * inputs.to(torch.bfloat16).double().unsqueeze(-2)).cpu().numpy()
        for axis in (0, 1):
            rows = axis_product(rows, state[f"recipe/frame/basis/{axis}"].double().cpu().numpy().T, axis + 1)
        expected = np.sum(rows ** 2, axis=0)
        actual = state["recipe/inner/r"].square().double().cpu().numpy()
        hb4_test_device.assert_reference_close(actual, expected, rtol=3e-5, atol=1e-6)
        previous = copy.deepcopy(optimizer.state_dict())
        optimizer.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(inputs).square().sum()
        scaler.scale(loss).backward()
        model.weight.grad.fill_(float("inf"))
        scaler.step(optimizer)
        scaler.update()
        self.assertFalse(optimizer.last_step_accepted.item())
        for identity, fields in previous["state"].items():
            for key, value in fields.items():
                torch.testing.assert_close(optimizer.state_dict()["state"][identity][key], value, rtol=0, atol=0)
        optimizer.close()

    def test_identity_rms_transport_keeps_disparate_coordinates(self):
        value = torch.tensor([1e30, 1e-30])
        actual = transport_rms(value, (torch.eye(2),), (0,))
        torch.testing.assert_close(actual, value, rtol=0, atol=0)

    def test_seed_retains_transported_initial_history_without_advancing_chain(self):
        @hb.transform(state={"m": Vector(initial=1)})
        def retained(direction, state):
            return state["m"], state

        parameter = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.float64))
        recipe = hb.chain(hb.momentum(beta=0.5), hb.in_frame(hb.soap_frame(), inner=retained()))
        optimizer = hb.Optimizer([parameter], recipe, lr=1)
        parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        torch.testing.assert_close(parameter, torch.zeros_like(parameter), rtol=0, atol=0)
        torch.testing.assert_close(optimizer.state[parameter]["recipe/0/m"], torch.zeros_like(parameter), rtol=0, atol=0)
        parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        torch.testing.assert_close(parameter, -torch.ones_like(parameter), rtol=1e-12, atol=1e-12)

    def test_unused_seed_candidate_cannot_reject_sibling_update(self):
        parameter = torch.nn.Parameter(torch.full((2, 2), 3e38))
        sibling = torch.nn.Parameter(torch.ones(2))
        optimizer = hb.SOAP([parameter, sibling], lr=3, weight_decay=1)
        sibling.grad = torch.ones_like(sibling)
        optimizer.step()
        self.assertTrue(optimizer.last_step_accepted.item())
        self.assertFalse(optimizer.state[parameter]["@initialized"].item())
        self.assertEqual(optimizer.state[sibling]["@updates"].item(), 0)
        parameter.grad, sibling.grad = torch.ones_like(parameter), torch.ones_like(sibling)
        optimizer.step()
        self.assertTrue(optimizer.last_step_accepted.item())
        torch.testing.assert_close(parameter, torch.full_like(parameter, 3e38), rtol=0, atol=0)
        self.assertEqual(optimizer.state[sibling]["@updates"].item(), 1)

    def test_soap_matches_fp64_reference_through_refresh_and_resume(self):
        initial = np.array([[0.5, -1.0], [2.0, 0.25]])
        parameter = torch.nn.Parameter(torch.tensor(initial))
        options = dict(lr=0.03, weight_decay=0.1, eps=1e-6,
                       refresh=hb.Every(2), shampoo_beta=0.7)
        optimizer = hb.SOAP([parameter], **options)
        reference = SOAPReference(initial)
        gradients = [np.array(value) for value in (
            [[1., 2.], [-0.5, 3.]], [[-2., 1.], [4., 0.5]],
            [[0.25, -3.], [1.5, 2.]], [[3., -0.5], [-1., 1.]],
            [[-1., 2.], [0.5, -4.]])]
        restored = resumed = None
        masses = ((0., 0.), (.7, .35), (.88, .545), (.94, .65875), (.964, .727))
        for index, gradient in enumerate(gradients):
            betas = (0.2 + index * 0.1, 0.6 + index * 0.05)
            optimizer.param_groups[0]["betas"] = betas
            parameter.grad = torch.tensor(gradient)
            optimizer.step()
            reference.step(gradient, betas)
            hb4_test_device.assert_reference_close(parameter.detach().cpu().numpy(), reference.parameter, rtol=2e-10, atol=2e-10)
            state = optimizer.state[parameter]
            actual_mean = (state["recipe/inner/m"] * state["recipe/inner/mass1"]).cpu().numpy()
            expected_mean = reference.mean.copy()
            for axis in (0, 1):
                gram = state[f"recipe/frame/gram/{axis}"] * state["recipe/frame/scale"].square()
                hb4_test_device.assert_reference_close(gram.cpu().numpy(), reference.grams[axis], rtol=2e-10, atol=2e-10)
                basis = state[f"recipe/frame/basis/{axis}"].cpu().numpy()
                hb4_test_device.assert_reference_close(basis.T @ basis, np.eye(basis.shape[1]), rtol=2e-10, atol=2e-10)
                hb4_test_device.assert_reference_close(np.abs(reference.bases[axis].T @ basis), np.eye(basis.shape[1]),
                                                      rtol=2e-10, atol=2e-10)
                actual_mean = axis_product(actual_mean, basis, axis)
                expected_mean = axis_product(expected_mean, reference.bases[axis], axis)
            hb4_test_device.assert_reference_close(actual_mean, expected_mean, rtol=2e-10, atol=2e-10)
            for key, expected in zip(("mass1", "mass2"), masses[index]):
                self.assertAlmostEqual(state[f"recipe/inner/{key}"].item(), expected, places=14)
                self.assertAlmostEqual(getattr(reference, key), expected, places=14)
            hb4_test_device.assert_reference_close((state["recipe/inner/r"].square() * state["recipe/inner/mass2"]).cpu().numpy(), reference.variance,
                                       rtol=2e-10, atol=2e-10)
            self.assertEqual(state["recipe/frame/observations"].item(), index + 1)
            self.assertEqual(state["recipe/frame/refreshes"].item(), index // 2 + 1)
            self.assertEqual(state["@updates"].item(), index)
            if resumed is not None:
                resumed.param_groups[0]["betas"] = betas
                restored.grad = torch.tensor(gradient)
                resumed.step()
                torch.testing.assert_close(restored, parameter, rtol=0, atol=0)
                for key, value in state.items():
                    torch.testing.assert_close(resumed.state[restored][key], value, rtol=0, atol=0)
            if index == 2:
                restored = torch.nn.Parameter(parameter.detach().clone())
                resumed = hb.SOAP([restored], **options)
                resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))

    def test_seed_missing_zero_and_rejection_are_per_parameter(self):
        first = torch.nn.Parameter(torch.ones(2, 2))
        second = torch.nn.Parameter(torch.ones(2, 2))
        vector = torch.nn.Parameter(torch.ones(2))
        optimizer = hb.SOAP([first, second, vector], lr=0.1, weight_decay=0.2)
        first.grad, vector.grad = torch.ones_like(first), torch.ones_like(vector)
        optimizer.step()
        torch.testing.assert_close(first, torch.ones_like(first), rtol=0, atol=0)
        self.assertEqual(optimizer.state[first]["@updates"].item(), 0)
        self.assertEqual(optimizer.state[second]["@initialized"].item(), False)
        self.assertTrue(optimizer.state[vector]["@initialized"].item())
        self.assertEqual(optimizer.state[vector]["@updates"].item(), 0)
        torch.testing.assert_close(vector, torch.ones_like(vector), rtol=0, atol=0)
        first.grad, second.grad, vector.grad = torch.ones_like(first), torch.ones_like(second), None
        optimizer.step()
        torch.testing.assert_close(second, torch.ones_like(second), rtol=0, atol=0)
        self.assertEqual(optimizer.state[first]["@updates"].item(), 1)
        self.assertEqual(optimizer.state[second]["@updates"].item(), 0)
        previous = copy.deepcopy(optimizer.state_dict())
        values = [p.detach().clone() for p in (first, second, vector)]
        first.grad = torch.full_like(first, float("inf"))
        optimizer.step()
        self.assertFalse(optimizer.last_step_accepted.item())
        for parameter, value in zip((first, second, vector), values):
            torch.testing.assert_close(parameter, value, rtol=0, atol=0)
        for identity, fields in previous["state"].items():
            for key, value in fields.items():
                torch.testing.assert_close(optimizer.state_dict()["state"][identity][key], value, rtol=0, atol=0)
        first.grad, second.grad = None, torch.zeros_like(second)
        optimizer.step()
        self.assertEqual(optimizer.state[first]["recipe/frame/observations"].item(), 2)
        self.assertEqual(optimizer.state[second]["recipe/frame/observations"].item(), 2)
        self.assertEqual(optimizer.state[second]["@updates"].item(), 1)

    def test_truegrad_projects_current_rows_before_squaring(self):
        parameter = torch.nn.Parameter(torch.ones(2, 1, dtype=torch.float64))
        optimizer = hb.SOAP([parameter], inner=hb.truegrad(betas=(0., 0.)),
                            axes=(0,), refresh=hb.Every(10), weight_decay=0)
        gradient = torch.ones_like(parameter)
        parameter.grad = gradient.clone()
        optimizer.step(observations={parameter: DenseContributions(gradient.unsqueeze(0))})
        parameter.grad = torch.zeros_like(parameter)
        optimizer.step(observations={parameter: DenseContributions(torch.stack((gradient, -gradient)))})
        state = optimizer.state[parameter]
        current_energy = state["recipe/inner/r"].square()
        torch.testing.assert_close(current_energy, torch.tensor([[4.], [0.]], dtype=torch.float64),
                                   rtol=1e-12, atol=1e-12)

    def test_rms_transport_policy_must_be_explicit(self):
        parameter = torch.nn.Parameter(torch.ones(2, 2))
        with self.assertRaisesRegex(ValueError, "transport policy"):
            hb.Optimizer([parameter], hb.in_frame(hb.soap_frame(), inner=hb.adamw()))

    def test_large_gradients_keep_grams_and_history_finite(self):
        parameter = torch.nn.Parameter(torch.ones(2, 2))
        optimizer = hb.SOAP([parameter], refresh=hb.Every(2), shampoo_beta=0.7)
        gradient = torch.tensor([[1., 2.], [-0.5, 3.]]) * 1e30
        parameter.grad = gradient
        optimizer.step()
        optimizer.step()
        state = optimizer.state[parameter]
        for value in state.values():
            self.assertTrue(torch.isfinite(value).all().item())
        expected = (1 - 0.7 ** 2) * (gradient.double() @ gradient.double().T)
        actual = state["recipe/frame/gram/0"].double() * state["recipe/frame/scale"].square()
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=0)

    def test_normal_step_skips_factorization(self):
        parameter = torch.nn.Parameter(torch.ones(2, 2))
        optimizer = hb.SOAP([parameter], refresh=hb.Every(2))
        parameter.grad = torch.tensor([[1., 2.], [-0.5, 3.]])
        optimizer.step()
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities) as normal:
            optimizer.step()
        with torch.profiler.profile(activities=activities) as refresh:
            optimizer.step()
        self.assertFalse(any("linalg_qr" in event.key or "linalg_eigh" in event.key
                             for event in normal.key_averages()))
        self.assertTrue(any("linalg_qr" in event.key for event in refresh.key_averages()))


if __name__ == "__main__":
    unittest.main()
