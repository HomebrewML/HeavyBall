import copy
import unittest

import hb4_test_device  # noqa: F401  sets the default CUDA device
import torch

import heavyball as hb


class ProgramTests(unittest.TestCase):
    def test_registered_buffer_rebinding_alias_and_none_slots(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(torch.ones(1))
                self.register_buffer("counter", torch.zeros((), dtype=torch.int64))
                self.register_buffer("alias", self.counter)
                self.register_buffer("optional", None)
                self.seen = []
                self.post = None

            def forward(self):
                self.seen.append((self.counter.item(), self.alias.item(), self.optional is None))
                self.counter = self.counter + 1
                self.optional = torch.ones(1)
                if len(self.seen) == 1:
                    self.post = self.counter
                return self.p.square().sum()

        model = Model()
        original_alias = model.alias
        opt = hb.SAM(model, base=hb.sgd(beta=0.0))
        opt.step(loss=model)
        self.assertEqual(model.seen, [(0, 0, True), (0, 0, True)])
        self.assertEqual(model.counter.item(), 1)
        self.assertIs(model.counter, model.post)
        self.assertIs(model.alias, original_alias)
        self.assertIsNotNone(model.optional)

    def test_loss_evaluator_rejects_nested_ordinary_step(self):
        p = torch.nn.Parameter(torch.ones(1))
        opt = hb.Optimizer([p], hb.sgd(beta=0.0))

        def loss():
            p.grad = torch.ones_like(p)
            opt.step()
            return p.square().sum()

        with self.assertRaisesRegex(RuntimeError, "nested optimizer steps"):
            opt.step(loss=loss)
        self.assertEqual(opt.state[p]["@updates"].item(), 0)
        torch.testing.assert_close(p, torch.ones_like(p))

    def test_sam_truegrad_consumes_trial_not_base_observations(self):
        model = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)
        x = torch.tensor([[1., 2.], [-2., 0.5]], dtype=torch.float64)
        opt = hb.SAM(model, base=hb.truegrad(betas=(0., 0.), eps=1e-8), lr=0.03, rho=0.2)
        base = model.weight.detach().clone()
        y = x @ base.T
        gradient = (y * x).sum(0, keepdim=True)
        trial = base + 0.2 * gradient / gradient.norm()
        rows = (x @ trial.T) * x
        expected = base - 0.03 * rows.sum(0, keepdim=True) / (rows.square().sum(0, keepdim=True).sqrt() + 1e-8)
        opt.step(loss=lambda: model(x).square().mean())
        torch.testing.assert_close(model.weight, expected, rtol=1e-12, atol=1e-12)
        self.assertFalse(opt._observer.pending)
        self.assertEqual(opt.state[model.weight]["@updates"].item(), 1)

    def test_sam_norm_preserves_extreme_fp64_coordinates(self):
        p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
        gradient = torch.tensor([1e300, 1e-300], dtype=torch.float64)
        opt = hb.SAM([p], base=hb.sgd(beta=0.), lr=0., rho=1e308)
        trials = []

        def loss():
            if opt.evaluation_role == "trial":
                trials.append(p.detach().clone())
            return (p * gradient).sum()

        opt.step(loss=loss)
        torch.testing.assert_close(trials[0], torch.tensor([1e308, 1e-292], dtype=torch.float64), rtol=1e-12, atol=0.)
        self.assertTrue(torch.equal(p, torch.zeros_like(p)))

    def test_loss_only_and_sam_recurrence(self):
        for adaptive in (False, True):
            p = torch.nn.Parameter(torch.tensor([1.2, -0.8], dtype=torch.float64))
            q = torch.nn.Parameter(torch.tensor([0.4], dtype=torch.float64))
            opt = hb.SAM([p, q], base=hb.sgd(beta=0.0), lr=0.03, weight_decay=0.1,
                         rho=0.2, adaptive=adaptive, eta=0.01)
            base = p.detach().clone()
            gradient = base.pow(3)
            size = base.abs() + 0.01 if adaptive else torch.ones_like(base)
            delta = 0.2 * size.square() * gradient / (size * gradient).norm()
            expected = (1 - 0.03 * 0.1) * base - 0.03 * (base + delta).pow(3)
            result = opt.step(loss=lambda: p.pow(4).sum() / 4)
            torch.testing.assert_close(p, expected)
            torch.testing.assert_close(result, base.pow(4).sum() / 4)
            self.assertEqual(opt.state[p]["@updates"].item(), 1)
            self.assertEqual(opt.state[q]["@updates"].item(), 0)
            torch.testing.assert_close(q, torch.tensor([0.4], dtype=torch.float64))
        plain = hb.Optimizer([p], hb.sgd(beta=0.0), lr=0.1)
        before = p.detach().clone()
        plain.step(loss=lambda: p.square().sum() / 2)
        torch.testing.assert_close(p, before * 0.9)

    def test_pair_replays_rng_buffers_and_restores_after_exception(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(torch.tensor([0.4], dtype=torch.bfloat16))
                self.register_buffer("calls", torch.zeros((), dtype=torch.int64))
                self.samples = []

            def forward(self):
                self.calls.add_(1)
                noise = torch.rand_like(self.p)
                self.samples.append(noise.detach().clone())
                return ((self.p.float() + noise.float()).square()).sum()

        model = Model()
        opt = hb.SAM(model, base=hb.sgd(beta=0.0), lr=0.1)
        opt.step(loss=model)
        self.assertTrue(torch.equal(model.samples[0], model.samples[1]))
        self.assertEqual(model.calls.item(), 1)
        base = model.p.detach().clone()
        history = copy.deepcopy(opt.state_dict())

        def failing():
            value = model()
            if opt.evaluation_role == "trial":
                raise RuntimeError("trial failed")
            return value

        with self.assertRaisesRegex(RuntimeError, "trial failed"):
            opt.step(loss=failing)
        self.assertTrue(torch.equal(model.p, base))
        self.assertEqual(model.calls.item(), 2)
        for key, value in history["state"][0].items():
            self.assertTrue(torch.equal(opt.state[model.p][key], value))

    def test_later_amp_overflow_rejects_all_state(self):
        p = torch.nn.Parameter(torch.tensor([1.0]))
        opt = hb.SAM([p], base=hb.adamw(), lr=0.1)
        scaler = torch.amp.GradScaler("cuda", init_scale=8.0)
        before = p.detach().clone()

        def loss():
            value = p.square().sum()
            return value * float("inf") if opt.evaluation_role == "trial" else value

        opt.step(loss=loss, scaler=scaler)
        self.assertFalse(opt.last_step_accepted.item())
        self.assertTrue(torch.equal(p, before))
        self.assertEqual(opt.state[p]["@updates"].item(), 0)
        scaler.update()
        self.assertEqual(scaler.get_scale(), 4.0)


if __name__ == "__main__":
    unittest.main()
