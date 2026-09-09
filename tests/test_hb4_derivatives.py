import unittest
from unittest.mock import patch

import hb4_test_device  # noqa: F401  sets the default CUDA device
import torch

import heavyball as hb


class DerivativeTests(unittest.TestCase):
    def test_exact_hvp_fresh_loss_and_data_use_one_derivative_graph(self):
        model = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)
        vector = torch.tensor([[0.3, 0.7]], dtype=torch.float64)

        @hb.program
        def probe(context):
            loss = context.evaluate("base")
            context.hvp((vector,))
            context.commit()
            return loss

        graphs = []
        from torch._inductor import compile_fx

        backend = compile_fx.compile_fx

        def counted(graph, examples, **kwargs):
            if kwargs.get("config_patches") is not None:
                graphs.append(graph)
            return backend(graph, examples, **kwargs)

        with patch.object(compile_fx, "compile_fx", counted):
            opt = hb.Optimizer(model, hb.sgd(beta=0.0), lr=0.001, program=probe())
            identity, pointer = id(model.weight), model.weight.data_ptr()
            for factor in (1., 2., 3.):
                x = torch.tensor([[1., 2.], [-2., 0.5], [0.3, -1.]], dtype=torch.float64) * factor
                base = model.weight.detach().clone()
                y = x @ base.T
                expected = (12 * y.square() * (x @ vector.T) * x).sum(0, keepdim=True)
                opt.step(loss=lambda: model(x).pow(4).sum())
                torch.testing.assert_close(opt.last_hvp[0], expected, rtol=1e-12, atol=1e-12)
                self.assertEqual((id(model.weight), model.weight.data_ptr()), (identity, pointer))
        self.assertEqual(len(graphs), 2)
        self.assertFalse(any(str(node.target) == "heavyball.hvp_request.default"
                             for graph in graphs for node in graph.graph.nodes))
        self.assertEqual(opt.state[model.weight]["@updates"].item(), 3)

    def test_default_hg_replays_native_rng_and_buffer_progression(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(torch.tensor([0.2, -0.1], dtype=torch.float64))
                self.register_buffer("counter", torch.zeros((), dtype=torch.int64))

            def forward(self):
                self.counter.add_(1)
                return ((self.p + torch.rand_like(self.p)) * self.counter).pow(4).sum()

        @hb.program
        def probe(context):
            loss = context.evaluate("base")
            context.hvp(random_policy="native")
            context.commit()
            return loss

        model = Model()
        before_rng = torch.cuda.get_rng_state()
        noise = torch.rand_like(model.p)
        after_rng = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(before_rng)
        expected = 48 * (model.p.detach() + noise).pow(5)
        opt = hb.Optimizer(model, hb.sgd(beta=0.0), lr=0.001, program=probe())
        opt.step(loss=model)
        torch.testing.assert_close(opt.last_hvp[0], expected, rtol=1e-12, atol=1e-12)
        self.assertEqual(model.counter.item(), 1)
        self.assertTrue(torch.equal(torch.cuda.get_rng_state(), after_rng))

    def test_probe_does_not_become_truegrad_examples(self):
        @hb.program
        def probe(context):
            loss = context.evaluate("base")
            context.hvp()
            context.commit()
            return loss

        model = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)
        reference = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)
        reference.load_state_dict(model.state_dict())
        opt = hb.Optimizer(model, hb.truegrad(), lr=0.02, program=probe())
        ordinary = hb.TrueGrad(reference, lr=0.02)
        x = torch.tensor([[1., 2.], [-2., 0.5]], dtype=torch.float64)
        opt.step(loss=lambda: model(x).pow(4).mean())
        ordinary.step(loss=lambda: reference(x).pow(4).mean())
        torch.testing.assert_close(model.weight, reference.weight, rtol=1e-12, atol=1e-12)
        self.assertFalse(opt._observer.pending)
        self.assertTrue(opt._observer.enabled)

    def test_user_compiled_model_does_not_require_create_graph(self):
        model = torch.compile(torch.nn.Linear(2, 1, bias=False, dtype=torch.float64), fullgraph=True)
        vector = torch.tensor([[0.2, -0.3]], dtype=torch.float64)

        @hb.program
        def probe(context):
            loss = context.evaluate("base")
            context.hvp((vector,))
            context.commit()
            return loss

        x = torch.tensor([[1., 2.], [-2., 0.5]], dtype=torch.float64)
        base = model.weight.detach().clone()
        expected = (12 * (x @ base.T).square() * (x @ vector.T) * x).sum(0, keepdim=True)
        opt = hb.Optimizer(model, hb.sgd(beta=0.), program=probe())
        opt.step(loss=lambda: model(x).pow(4).sum())
        torch.testing.assert_close(opt.last_hvp[0], expected, rtol=1e-12, atol=1e-12)

    def test_stationary_captured_parameter_contributes_to_hessian(self):
        model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        with torch.no_grad():
            model.weight.fill_(2.)
        captured = model.weight

        @hb.program
        def probe(context):
            loss = context.evaluate("base")
            context.hvp((torch.ones_like(captured),))
            context.commit()
            return loss

        opt = hb.Optimizer(model, hb.sgd(beta=0.), lr=0.01, program=probe())
        x = torch.ones(1, 1, dtype=torch.float64)
        opt.step(loss=lambda: model(x).pow(3).sum() + (captured - 2).square().sum())
        torch.testing.assert_close(opt.last_hvp[0], torch.full_like(captured, 14.), rtol=1e-12, atol=1e-12)

    def test_hg_after_trial_uses_base_gradient_and_base_point(self):
        model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        with torch.no_grad():
            model.weight.fill_(2.)

        @hb.program
        def probe(context):
            loss = context.evaluate("base")
            context.perturb(rho=0.1)
            context.evaluate("trial")
            context.hvp()
            context.commit()
            return loss

        opt = hb.Optimizer(model, hb.sgd(beta=0.), lr=0.01, program=probe())
        opt.step(loss=lambda: model.weight.pow(3).sum())
        torch.testing.assert_close(opt.last_hvp[0], torch.full_like(model.weight, 144.), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(model.weight, torch.full_like(model.weight, 2 - 0.01 * 3 * 2.1**2))

    def test_buffer_storage_aliases_survive_snapshot_and_derivative(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(torch.tensor([2.], dtype=torch.float64))
                root = torch.zeros(2, dtype=torch.float64)
                self.register_buffer("wide", root)
                self.register_buffer("tail", root[1:])

            def forward(self):
                self.wide.add_(1)
                return (self.p.pow(3) * self.tail).sum()

        @hb.program
        def probe(context):
            loss = context.evaluate("base")
            context.hvp((torch.ones_like(context.optimizer.model.p),))
            context.commit()
            return loss

        model = Model()
        opt = hb.Optimizer(model, hb.sgd(beta=0.), lr=0.01, program=probe())
        pointers = model.wide.data_ptr(), model.tail.data_ptr()
        for counter in (1., 2.):
            before = model.p.detach().clone()
            opt.step(loss=model)
            torch.testing.assert_close(opt.last_hvp[0], 6 * before * counter)
            torch.testing.assert_close(model.wide, torch.full_like(model.wide, counter))
            self.assertEqual((model.wide.data_ptr(), model.tail.data_ptr()), pointers)
        model.tail = model.tail.clone()
        before = model.p.detach().clone()
        opt.step(loss=model)
        torch.testing.assert_close(opt.last_hvp[0], 12 * before)
        torch.testing.assert_close(model.wide, torch.full_like(model.wide, 3.))

    def test_no_grad_and_enabled_loss_branch_match_backward_semantics(self):
        model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        with torch.no_grad():
            model.weight.fill_(2.)

        @hb.program
        def probe(context):
            loss = context.evaluate("base")
            context.hvp((torch.ones_like(model.weight),))
            context.commit()
            return loss

        def loss():
            with torch.no_grad():
                coefficient = model.weight.square()
            term = model.weight.pow(3) if torch.is_grad_enabled() else model.weight.pow(4)
            return (term + model.weight * coefficient).sum()

        opt = hb.Optimizer(model, hb.sgd(beta=0.), lr=0.01, program=probe())
        opt.step(loss=loss)
        torch.testing.assert_close(opt.last_hvp[0], torch.full_like(model.weight, 12.))

    def test_captured_nonleaf_and_external_alias_fail_explicitly(self):
        for alias in (False, True):
            model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
            captured = model.weight.detach().view(1, 1) if alias else model.weight.square()

            @hb.program
            def probe(context):
                loss = context.evaluate("base")
                context.hvp((torch.ones_like(model.weight),))
                context.commit()
                return loss

            opt = hb.Optimizer(model, hb.sgd(beta=0.), program=probe())
            before = model.weight.detach().clone()
            with self.assertRaisesRegex(Exception, "HVP (captured nonleaf|external storage aliases)"):
                opt.step(loss=lambda: model.weight.pow(3).sum() + captured.square().sum())
            torch.testing.assert_close(model.weight, before)
            self.assertEqual(opt.state[model.weight]["@updates"].item(), 0)

    def test_custom_backward_is_rejected_instead_of_zero_curvature(self):
        class Rule(torch.autograd.Function):
            @staticmethod
            def forward(ctx, point):
                ctx.save_for_backward(point)
                return point.pow(3)

            @staticmethod
            def backward(ctx, gradient):
                point, = ctx.saved_tensors
                return 4 * point.square() * gradient

        model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)

        @hb.program
        def probe(context):
            loss = context.evaluate("base")
            context.hvp()
            context.commit()
            return loss

        opt = hb.Optimizer(model, hb.sgd(beta=0.), program=probe())
        with self.assertRaisesRegex(Exception, "HVP custom backward"):
            opt.step(loss=lambda: Rule.apply(model.weight).sum())

    def test_unknown_stochastic_policy_is_rejected(self):
        model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)

        @hb.program
        def probe(context):
            loss = context.evaluate("base")
            context.hvp()
            context.commit()
            return loss

        opt = hb.Optimizer(model, hb.sgd(beta=0.), program=probe())
        with self.assertRaisesRegex(Exception, "stochastic HVP requires"):
            opt.step(loss=lambda: (model.weight + torch.rand_like(model.weight)).pow(4).sum())

    def test_nonleaf_vector_and_registered_buffer_cannot_hide_loss_dependency(self):
        for registered in (False, True):
            model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
            captured = model.weight.square()
            if registered:
                model.register_buffer("cached", captured)

            @hb.program
            def probe(context):
                loss = context.evaluate("base")
                context.hvp((torch.ones_like(model.weight) if registered else captured,))
                context.commit()
                return loss

            opt = hb.Optimizer(model, hb.sgd(beta=0.), program=probe())
            with self.assertRaisesRegex(Exception, "HVP captured nonleaf"):
                opt.step(loss=lambda: model.weight.pow(3).sum() + captured.sum())

    def test_warm_derivative_rejects_new_nonleaf_capture(self):
        model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        captured = model.weight.detach().clone().requires_grad_()

        @hb.program
        def probe(context):
            loss = context.evaluate("base")
            context.hvp((torch.ones_like(model.weight),))
            context.commit()
            return loss

        opt = hb.Optimizer(model, hb.sgd(beta=0.), lr=0.01, program=probe())
        def loss():
            return model.weight.pow(3).sum() + captured.square().sum()

        opt.step(loss=loss)
        before = model.weight.detach().clone()
        captured = model.weight.square()
        with self.assertRaisesRegex(Exception, "HVP captured nonleaf"):
            opt.step(loss=loss)
        torch.testing.assert_close(model.weight, before)

    def test_declared_rng_policies_replay_none_buffer_initialization(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(torch.full((16,), 0.2, dtype=torch.float64))
                self.register_buffer("counter", torch.zeros((), dtype=torch.int64))
                self.register_buffer("noise", None)

            def forward(self):
                self.counter.add_(1)
                self.noise = torch.rand_like(self.p)
                return ((self.p + self.noise) * self.counter).pow(4).sum()

        for use_compile in (False, True):
            model = Model()
            if use_compile:
                model = torch.compile(model, fullgraph=True)
            recorded = {}

            @hb.program
            def probe(context):
                loss = context.evaluate("base")
                recorded["rng"] = torch.cuda.get_rng_state()
                gradient = model.p.grad
                context.hvp((torch.ones_like(model.p),),
                            random_policy="inductor" if use_compile else "native")
                self.assertIs(model.p.grad, gradient)
                context.commit()
                return loss

            opt = hb.Optimizer(model, hb.sgd(beta=0.), lr=0.0001, program=probe())
            for counter in (1, 2):
                before = model.p.detach().clone()
                opt.step(loss=model)
                expected = 12 * (before + model.noise).square() * counter**4
                torch.testing.assert_close(opt.last_hvp[0], expected, rtol=1e-12, atol=1e-12)
                self.assertEqual(model.counter.item(), counter)
                self.assertTrue(torch.equal(torch.cuda.get_rng_state(), recorded["rng"]))

    def test_fp16_default_vector_unscales_without_narrowing_the_scale(self):
        model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float16)
        with torch.no_grad():
            model.weight.fill_(0.001)
        recorded = {}

        @hb.program
        def probe(context):
            loss = context.evaluate("base")
            recorded["gradient"] = model.weight.grad
            context.hvp()
            context.commit()
            return loss

        scaler = torch.amp.GradScaler("cuda", init_scale=65536.)
        opt = hb.Optimizer(model, hb.sgd(beta=0.), lr=0.01, program=probe())
        opt.step(loss=lambda: model.weight.float().square().sum() / 2, scaler=scaler)
        expected = (recorded["gradient"].float() / 65536).to(torch.float16)
        torch.testing.assert_close(opt.last_hvp[0], expected, rtol=0, atol=0)
        self.assertTrue(opt.last_step_accepted.item())

    def test_frozen_coordinates_are_constants_not_nonfinite_derivatives(self):
        model = torch.nn.Module()
        model.register_parameter("p", torch.nn.Parameter(torch.tensor([2.], dtype=torch.float64)))
        model.register_parameter("q", torch.nn.Parameter(torch.tensor([0.], dtype=torch.float64), requires_grad=False))

        @hb.program
        def probe(context):
            loss = context.evaluate("base")
            context.hvp()
            context.commit()
            return loss

        opt = hb.Optimizer(model, hb.sgd(beta=0.), lr=0.01, program=probe())
        def loss():
            return model.p.square().sum() + model.q.sqrt().sum()

        opt.step(loss=loss)
        torch.testing.assert_close(opt.last_hvp[0], torch.full_like(model.p, 8.))
        torch.testing.assert_close(opt.last_hvp[1], torch.zeros_like(model.q))
        self.assertTrue(opt.last_step_accepted.item())
        self.assertEqual(opt.state[model.q]["@updates"].item(), 0)
        model.p.requires_grad_(False)
        opt.step(loss=loss)
        for value in opt.last_hvp:
            torch.testing.assert_close(value, torch.zeros_like(value))
        self.assertEqual(opt.state[model.p]["@updates"].item(), 1)

    def test_mutation_only_captured_nonleaf_is_rejected(self):
        model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        captured = model.weight.square()

        @hb.program
        def probe(context):
            loss = context.evaluate("base")
            context.hvp((torch.ones_like(model.weight),))
            context.commit()
            return loss

        def loss():
            temporary = torch.zeros_like(model.weight)
            temporary.add_(captured)
            return (model.weight.pow(3) * temporary).sum()

        opt = hb.Optimizer(model, hb.sgd(beta=0.), program=probe())
        with self.assertRaisesRegex(Exception, "HVP captured nonleaf"):
            opt.step(loss=loss)

    def test_parameter_and_saved_base_point_mutations_are_rejected(self):
        for trial in (False, True):
            model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
            with torch.no_grad():
                model.weight.fill_(2.)

            @hb.program
            def probe(context):
                loss = context.evaluate("base")
                if trial:
                    context.perturb(rho=0.1)
                    context.evaluate("trial")
                context.hvp((torch.ones_like(model.weight),))
                context.commit()
                return loss

            def loss():
                with torch.no_grad():
                    model.weight.add_(0.1)
                return model.weight.pow(3).sum()

            opt = hb.Optimizer(model, hb.sgd(beta=0.), lr=0., program=probe())
            with self.assertRaisesRegex(Exception, "HVP loss cannot mutate"):
                opt.step(loss=loss)
            torch.testing.assert_close(model.weight, torch.full_like(model.weight, 2.1))
            self.assertEqual(opt.state[model.weight]["@updates"].item(), 0)

    def test_commit_closes_evaluations_perturbations_and_probes(self):
        for operation in ("hvp", "evaluate", "perturb", "prepare_pair"):
            model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
            with torch.no_grad():
                model.weight.fill_(1.)

            @hb.program
            def probe(context):
                loss = context.evaluate("base")
                context.commit()
                with self.assertRaisesRegex(RuntimeError, "already committed"):
                    if operation == "evaluate":
                        context.evaluate("trial")
                    elif operation == "perturb":
                        context.perturb(rho=0.1)
                    else:
                        getattr(context, operation)()
                return loss

            opt = hb.Optimizer(model, hb.sgd(beta=0.), lr=2., program=probe())
            opt.step(loss=lambda: model.weight.sqrt().sum())
            torch.testing.assert_close(model.weight, torch.zeros_like(model.weight))
            self.assertTrue(opt.last_step_accepted.item())
            self.assertEqual(opt.state[model.weight]["@updates"].item(), 1)

    def test_linear_zero_curvature_and_nonfinite_hvp_rejection(self):
        for overflow in (False, True):
            model = torch.nn.Linear(1, 1, bias=True, dtype=torch.float64)
            with torch.no_grad():
                model.weight.zero_()

            @hb.program
            def probe(context):
                loss = context.evaluate("base")
                context.hvp(tuple(torch.full_like(p, 2.) for p in context.optimizer._parameters))
                context.commit()
                return loss

            opt = hb.Optimizer(model, hb.sgd(beta=0.), lr=0.01, program=probe())
            loss = (lambda: model.weight.square().sum() * 5e307) if overflow else (lambda: model.weight.sum())
            opt.step(loss=loss)
            self.assertEqual(opt.last_step_accepted.item(), not overflow)
            self.assertEqual(opt.state[model.weight]["@updates"].item(), int(not overflow))
            torch.testing.assert_close(opt.last_hvp[1], torch.zeros_like(model.bias))
            if overflow:
                torch.testing.assert_close(model.weight, torch.zeros_like(model.weight))
            else:
                torch.testing.assert_close(opt.last_hvp[0], torch.zeros_like(model.weight))

    def test_warm_probe_rejects_external_saved_base_point_alias(self):
        model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        external = torch.ones_like(model.weight)
        alias_base = False

        @hb.program
        def probe(context):
            nonlocal external
            loss = context.evaluate("base")
            context.perturb(rho=0.1)
            context.evaluate("trial")
            if alias_base:
                external = context.base[0].view_as(external)
            context.hvp((torch.ones_like(model.weight),))
            context.commit()
            return loss

        opt = hb.Optimizer(model, hb.sgd(beta=0.), lr=0.01, program=probe())
        def loss():
            return model.weight.pow(3).sum() + external.square().sum()

        opt.step(loss=loss)
        before = model.weight.detach().clone()
        alias_base = True
        with self.assertRaisesRegex(Exception, "HVP external storage aliases"):
            opt.step(loss=loss)
        torch.testing.assert_close(model.weight, before)
        self.assertEqual(opt.state[model.weight]["@updates"].item(), 1)


if __name__ == "__main__":
    unittest.main()
