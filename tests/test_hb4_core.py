import copy
import unittest
from unittest.mock import patch

import hb4_reference as ref
import hb4_test_device  # noqa: F401  sets the default CUDA device
import numpy as np
import torch
from torch.testing._internal.two_tensor import TwoTensor

import heavyball as hb
from heavyball import compiler

_STORAGE_PARTITIONS = (
    (0, 1, 2, 3), (0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 1, 0), (0, 0, 1, 1),
    (0, 0, 1, 2), (0, 1, 0, 0), (0, 1, 0, 1), (0, 1, 0, 2), (0, 1, 1, 0),
    (0, 1, 1, 1), (0, 1, 1, 2), (0, 1, 2, 0), (0, 1, 2, 1), (0, 1, 2, 2),
)


class _PartialMutation(TwoTensor):
    @staticmethod
    def __tensor_unflatten__(inner, meta, outer_size, outer_stride):
        return _PartialMutation(inner['a'], inner['b'], outer_size, outer_stride)

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        if func in (torch.ops.aten.add_.Tensor, torch.ops.aten.add_.Scalar):
            value, other = args[:2]
            value.a.add_(value.b * other)
            return value
        return super().__torch_dispatch__(func, types, args, kwargs)


class OptimizerContracts(unittest.TestCase):
    def test_sgd_is_heavy_ball_not_normalized_ema(self):
        p = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))
        opt = hb.SGD([p], lr=0.1, beta=0.5)
        p.grad = torch.tensor([1., -2.], dtype=p.dtype)
        opt.step()
        torch.testing.assert_close(p, torch.tensor([0.9, 1.2], dtype=p.dtype))
        opt.step()
        torch.testing.assert_close(p, torch.tensor([0.75, 1.5], dtype=p.dtype))

    def test_adam_public_step_matches_independent_variable_beta_reference(self):
        p = torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float64))
        opt = hb.AdamW([p], lr=0.03, weight_decay=0.1)
        expected, state = p.detach().cpu().numpy().copy(), ref.Moments.zeros((2,))
        for betas, gradient in zip(((0.9, 0.99), (0.5, 0.7), (0.95, 0.1)), ([2, 3], [-4, 1], [0, -2])):
            opt.param_groups[0]["betas"] = betas
            p.grad = torch.tensor(gradient, dtype=p.dtype)
            expected, state = ref.adam_step(expected, gradient, state, lr=0.03, weight_decay=0.1, betas=betas)
            opt.step()
            hb4_test_device.assert_reference_close(p.detach(), expected, atol=1e-13, rtol=1e-12)
            hb4_test_device.assert_reference_close(opt.state[p]["recipe/m"] * opt.state[p]["recipe/mass1"], state.m, atol=1e-13)
            hb4_test_device.assert_reference_close(opt.state[p]["recipe/r"].square() * opt.state[p]["recipe/mass2"], state.v, atol=1e-13)

    def test_named_composed_parity_and_parameter_groups(self):
        p, q = [torch.nn.Parameter(torch.tensor([1., 2.], dtype=torch.float64)) for _ in range(2)]
        named = hb.AdamW([p], lr=0.03, betas=(0.8, 0.9))
        composed = hb.Optimizer([{"params": [q], "lr": 0.03}], hb.adamw(betas=(0.8, 0.9)))
        for i in range(3):
            p.grad, q.grad = torch.full_like(p, i - 1), torch.full_like(q, i - 1)
            named.step()
            composed.step()
            torch.testing.assert_close(p, q, rtol=0, atol=0)

    def test_custom_transform_occurrences_have_independent_history(self):
        @hb.transform(state={"m": hb.Vector()})
        def custom(direction, state, *, beta=0.5):
            value = beta * state["m"] + (1 - beta) * direction
            return value, {"m": value}

        p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
        opt = hb.Optimizer([p], hb.chain(custom(), custom()), lr=1)
        p.grad = torch.ones_like(p)
        opt.step()
        torch.testing.assert_close(opt.state[p]["recipe/0/m"], torch.full_like(p, 0.5))
        torch.testing.assert_close(opt.state[p]["recipe/1/m"], torch.full_like(p, 0.25))
        torch.testing.assert_close(p, torch.full_like(p, -0.25))

    def test_none_zero_fresh_gradients_and_noncontiguous_parameter_storage(self):
        p = torch.nn.Parameter(torch.arange(6., dtype=torch.float64).reshape(2, 3).T)
        q = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))
        opt = hb.AdamW([p, q], weight_decay=0.1)
        storage, stride, identity = p.data_ptr(), p.stride(), id(p)
        p.grad, q.grad = torch.ones_like(p), torch.ones_like(q)
        first_grad = p.grad
        opt.step()
        self.assertIs(p.grad, first_grad)
        torch.testing.assert_close(first_grad, torch.ones_like(p))
        q_before, q_state = q.detach().clone(), copy.deepcopy(opt.state[q])
        opt.zero_grad(set_to_none=True)
        p.grad = torch.zeros_like(p)
        opt.step()
        self.assertEqual((p.data_ptr(), p.stride(), id(p)), (storage, stride, identity))
        torch.testing.assert_close(q, q_before, rtol=0, atol=0)
        for key, value in q_state.items():
            torch.testing.assert_close(opt.state[q][key], value, rtol=0, atol=0)
        self.assertEqual(opt.state[p]["@updates"].item(), 2)
        opt.zero_grad(set_to_none=False)
        self.assertIsNotNone(p.grad)
        self.assertIsNone(q.grad)
        opt.step()
        self.assertEqual(opt.state[p]["@updates"].item(), 3)

    def test_nonfinite_gradient_rejects_whole_window(self):
        p, q = [torch.nn.Parameter(torch.ones(2, dtype=torch.float64)) for _ in range(2)]
        opt = hb.AdamW([p, q])
        for param in (p, q):
            param.grad = torch.ones_like(param)
        opt.step()
        old = [p.detach().clone(), q.detach().clone(), copy.deepcopy(opt.state_dict())]
        p.grad, q.grad = torch.ones_like(p), torch.full_like(q, float("inf"))
        opt.step()
        self.assertFalse(opt.last_step_accepted.item())
        torch.testing.assert_close(p, old[0], rtol=0, atol=0)
        torch.testing.assert_close(q, old[1], rtol=0, atol=0)
        for key, values in old[2]["state"].items():
            for field, value in values.items():
                torch.testing.assert_close(opt.state_dict()["state"][key][field], value, rtol=0, atol=0)

    def test_checkpoint_resume_preserves_fp32_histories_for_bf16_parameters(self):
        p, q = [torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16)) for _ in range(2)]
        first, resumed = hb.AdamW([p]), hb.AdamW([q])
        p.grad = torch.ones_like(p)
        first.step()
        checkpoint = copy.deepcopy(first.state_dict())
        with torch.no_grad():
            q.copy_(p)
        resumed.load_state_dict(checkpoint)
        self.assertEqual(resumed.state[q]["recipe/m"].dtype, torch.float32)
        p.grad, q.grad = torch.full_like(p, 2), torch.full_like(q, 2)
        first.step()
        resumed.step()
        torch.testing.assert_close(p, q, rtol=0, atol=0)
        for field, value in first.state[p].items():
            torch.testing.assert_close(resumed.state[q][field], value, rtol=0, atol=0)

    def test_new_group_preserves_existing_history(self):
        p, q = [torch.nn.Parameter(torch.ones(2, dtype=torch.float64)) for _ in range(2)]
        opt = hb.AdamW([p])
        p.grad = torch.ones_like(p)
        opt.step()
        prior = opt.state[p]["recipe/m"].clone()
        opt.add_param_group({"params": [q], "lr": 0.01})
        torch.testing.assert_close(opt.state[p]["recipe/m"], prior, rtol=0, atol=0)
        q.grad = torch.ones_like(q)
        opt.step()
        self.assertEqual(opt.state[p]["@updates"].item(), 2)
        self.assertEqual(opt.state[q]["@updates"].item(), 1)

    def test_terminal_settings_follow_scheduler_tensors_and_restore(self):
        p = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))
        opt = hb.SGD([p], lr=0.1, beta=0, weight_decay=0.2)
        expected = p.detach().clone()

        def step(lr, decay):
            nonlocal expected
            expected = expected * (1 - lr * decay) - lr
            p.grad = torch.ones_like(p)
            opt.step()
            torch.testing.assert_close(p, expected, rtol=1e-13, atol=1e-13)

        step(0.1, 0.2)
        cells = opt._configs()[1][0]
        step(0.1, 0.2)
        self.assertTrue(all(a is b for a, b in zip(cells, opt._configs()[1][0])))
        scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
        step(0.1, 0.2)
        scheduler.step()
        step(0.05, 0.2)
        checkpoint = copy.deepcopy(opt.state_dict())
        group = opt.param_groups[0]
        group["lr"] = torch.tensor(0.03, dtype=p.dtype)
        group["weight_decay"] = torch.tensor(0.4, dtype=p.dtype)
        step(0.03, 0.4)
        group["lr"].fill_(0.02)
        group["weight_decay"].fill_(0.3)
        step(0.02, 0.3)
        group["lr"] = torch.tensor(0.04, dtype=p.dtype)
        step(0.04, 0.3)
        opt.load_state_dict(checkpoint)
        step(0.05, 0.2)
        group["weight_decay"] = 0.1
        step(0.05, 0.1)

    def test_public_path_uses_one_graph_with_stores_and_runtime_cells(self):
        graphs = []
        backend = compiler.heavyball_backend

        def counted(graph, examples, **kwargs):
            result = backend(graph, examples, **kwargs)
            graphs.append(graph)
            return result

        p, q = [torch.nn.Parameter(torch.ones(7, dtype=torch.float64)) for _ in range(2)]
        with patch.object(compiler, "heavyball_backend", counted):
            opt = hb.AdamW([p, q])
            for i in range(4):
                opt.zero_grad(set_to_none=True)
                p.grad = torch.ones_like(p)
                q.grad = torch.zeros_like(q) if i % 2 else None
                opt.param_groups[0]["lr"] = 0.001 * (i + 1)
                opt.param_groups[0]["betas"] = (0.5 + 0.1 * i, 0.9)
                opt.step()
        self.assertEqual(len(graphs), 1)
        operations = [str(node.target) for module in graphs[0].modules() if isinstance(module, torch.fx.GraphModule)
                      for node in module.graph.nodes]
        self.assertTrue(any("copy_" in op for op in operations))
        self.assertTrue(any("sqrt" in op for op in operations))

    def test_one_graph_across_changing_missing_gradient_sets(self):
        graphs, backend = [], compiler.heavyball_backend

        def counted(graph, examples, **kwargs):
            result = backend(graph, examples, **kwargs)
            graphs.append(graph)
            return result

        p, q, r = [torch.nn.Parameter(torch.ones(5, dtype=torch.float64)) for _ in range(3)]
        with patch.object(compiler, "heavyball_backend", counted):
            opt = hb.AdamW([p, q, r])
            for missing in ((), (p,), (q, r), (p, q, r), ()):
                for x in (p, q, r):
                    x.grad = None if any(x is m for m in missing) else torch.ones_like(x)
                opt.step()
        self.assertEqual(len(graphs), 1)
        self.assertEqual([opt.state[x]["@updates"].item() for x in (p, q, r)], [3, 3, 3])

    def test_warm_phase_recaptures_storage_alias_changes(self):
        for alias in ('parameter', 'recipe/m', '@updates', '@initialized'):
            with self.subTest(alias=alias):
                p, q = [torch.nn.Parameter(torch.ones(2, dtype=torch.float64)) for _ in range(2)]
                opt = hb.SGD([p, q], lr=0.1, beta=0.)
                p.grad, q.grad = torch.ones_like(p), torch.ones_like(q)
                opt.step()
                a, b = (p, q) if alias == 'parameter' else (opt.state[p][alias], opt.state[q][alias])
                b.data = a.data
                if alias == '@initialized':
                    a.zero_()
                p.grad = torch.full_like(p, 2.)
                q.grad = torch.full_like(q, 2.) if alias == '@updates' else None
                opt.step()
                torch.testing.assert_close(p, torch.full_like(p, 0.7))
                torch.testing.assert_close(q, torch.full_like(q, 0.7 if alias in ('parameter', '@updates') else 0.9))
                if alias == 'recipe/m':
                    torch.testing.assert_close(a, torch.full_like(a, 2.))
                elif alias == '@updates':
                    self.assertEqual(a.item(), 3)
                elif alias == '@initialized':
                    self.assertTrue(a.item())
                b.data = b.detach().clone()
                expected = [value.detach().clone() - 0.1 for value in (p, q)]
                p.grad, q.grad = torch.ones_like(p), torch.ones_like(q)
                opt.step()
                for actual, target in zip((p, q), expected):
                    torch.testing.assert_close(actual, target)

    def test_warm_phase_breaks_alias_to_readonly_input(self):
        def mutate(a, b):
            a.add_(1)
            return b * 2

        a = torch.ones(2)
        b = a.detach()
        compiled = compiler.compile_phase(mutate)
        torch.testing.assert_close(compiled(a, b), torch.full_like(a, 4.))
        b.data = torch.full_like(a, 10.)
        torch.testing.assert_close(compiled(a, b), torch.full_like(a, 20.))

    def test_fresh_gradient_storage_does_not_recompile(self):
        graphs, backend = [], compiler.heavyball_backend

        def counted(graph, examples, **kwargs):
            graphs.append(graph)
            return backend(graph, examples, **kwargs)

        parameters = [torch.nn.Parameter(torch.ones(2, dtype=torch.float64)) for _ in range(4)]
        expected = [p.detach().clone() for p in parameters]
        with patch.object(compiler, 'heavyball_backend', counted):
            opt = hb.SGD(parameters, lr=0.01, beta=0.)
            for offset, partition in enumerate(_STORAGE_PARTITIONS):
                roots = [torch.arange(1. + i, 25. + offset + i, dtype=parameters[0].dtype) for i in range(4)]
                for p, target, group in zip(parameters, expected, partition):
                    p.grad = roots[group][offset:offset + 2]
                    target -= 0.01 * p.grad
                opt.step()
                for p, target in zip(parameters, expected):
                    torch.testing.assert_close(p, target)
        self.assertEqual(len(graphs), 1)

    def test_wrapper_readonly_leaves_do_not_recompile(self):
        graphs, backend = [], compiler.heavyball_backend

        def counted(graph, examples, **kwargs):
            graphs.append(graph)
            return backend(graph, examples, **kwargs)

        def mutate(values):
            for value in values:
                value.add_(1)
            return tuple(value.clone() for value in values)

        values = [_PartialMutation(torch.ones(2), torch.ones(2)) for _ in range(4)]
        with patch.object(compiler, 'heavyball_backend', counted):
            compiled = compiler.compile_phase(mutate)
            for partition in _STORAGE_PARTITIONS:
                roots = [torch.full((2,), float(i + 1)) for i in range(4)]
                for value, group in zip(values, partition):
                    value.b.data = roots[group]
                expected = [value.a.clone() + value.b for value in values]
                result = compiled(values)
                for output, value, target in zip(result, values, expected):
                    torch.testing.assert_close(output.a, target)
                    torch.testing.assert_close(value.a, target)
        self.assertEqual(len(graphs), 1)

    def test_fresh_optimizer_plans_preserve_parameter_aliases(self):
        for shared in (False, True, False, True):
            p, q = [torch.nn.Parameter(torch.ones(2, dtype=torch.float64)) for _ in range(2)]
            if shared:
                q.data = p.data
            opt = hb.SGD([p, q], lr=0.1, beta=0.)
            p.grad, q.grad = torch.full_like(p, 2.), None
            opt.step()
            torch.testing.assert_close(p, torch.full_like(p, 0.8))
            torch.testing.assert_close(q, torch.full_like(q, 0.8 if shared else 1.))
            if shared:
                q.data = q.detach().clone()
                opt.step()
                torch.testing.assert_close(p, torch.full_like(p, 0.6))
                torch.testing.assert_close(q, torch.full_like(q, 0.8))

    def test_fresh_phase_cache_preserves_view_layouts(self):
        def mutate(a, b):
            a.add_(1)
            return b * 2

        for count in (4, 8, 4):
            base = torch.ones(count, dtype=torch.float64)
            a, b = [torch.empty(0, dtype=base.dtype).set_(base.untyped_storage(), 1, (2,), (1,))
                    for _ in range(2)]
            result = compiler.compile_phase(mutate)(a, b)
            torch.testing.assert_close(result, torch.full_like(result, 4.))
        for shape in ((8,), (2, 4), (8,)):
            base = torch.ones(shape, dtype=torch.float64)
            a, b = [base.as_strided((2,), (1,), 1) for _ in range(2)]
            result = compiler.compile_phase(mutate)(a, b)
            torch.testing.assert_close(result, torch.full_like(result, 4.))

        def absolute_view(value):
            return value.as_strided((2,), (1,), 0) * 2

        for offset in (0, 3, 7, 0):
            base = torch.arange(1., 17., dtype=torch.float64)
            result = compiler.compile_phase(absolute_view)(base[offset:offset + 2])
            torch.testing.assert_close(result, base[:2] * 2)

    def test_narrow_state_overflow_is_diagnosed(self):
        @hb.transform(state={"m": hb.Vector(dtype=torch.float16)})
        def narrow(direction, state):
            return direction, {"m": direction * 1e10}

        p = torch.nn.Parameter(torch.ones(2))
        opt = hb.Optimizer([p], narrow())
        before = {key: value.clone() for key, value in opt.state[p].items()}
        p.grad = torch.ones_like(p)
        opt.step()
        self.assertFalse(opt.last_step_accepted)
        self.assertTrue(opt.last_numerical_failure)
        torch.testing.assert_close(p, torch.ones_like(p), rtol=0, atol=0)
        for key, value in opt.state[p].items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        opt.close()

    def test_finite_extreme_clipping_and_grafting_remain_live(self):
        p = torch.nn.Parameter(torch.zeros(2))
        opt = hb.Optimizer([p], hb.clip_norm(maximum=1), lr=1)
        p.grad = torch.full_like(p, 3e38)
        opt.step()
        torch.testing.assert_close(p, torch.full_like(p, -2**-0.5), rtol=1e-6, atol=0)
        q = torch.nn.Parameter(torch.zeros(2))
        grafted = hb.Optimizer([q], hb.graft(hb.chain(), hb.chain()), lr=1)
        q.grad = torch.full_like(q, 3e38)
        grafted.step()
        torch.testing.assert_close(q, torch.full_like(q, -3e38), rtol=1e-6, atol=0)

    def test_laprop_runtime_betas_use_the_public_tuple(self):
        p = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))
        opt = hb.LaProp([p])
        opt.param_groups[0]["betas"] = (0.0, 0.0)
        p.grad = torch.tensor([2., -3.], dtype=p.dtype)
        opt.step()
        self.assertEqual(opt.state[p]["recipe/mass1"].item(), 1)
        self.assertEqual(opt.state[p]["recipe/mass2"].item(), 1)
        torch.testing.assert_close(opt.state[p]["recipe/r"], p.grad.abs())


class NativeObservations(unittest.TestCase):
    def test_registered_layers_accept_standard_keyword_inputs(self):
        model = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)
        opt = hb.TrueGrad(model)
        model(input=torch.ones(2, 2, dtype=torch.float64)).sum().backward()
        opt.step()
        self.assertTrue(opt.last_step_accepted.item())

    def test_truegrad_linear_normal_backward_matches_independent_reference(self):
        model = torch.nn.Linear(2, 1, bias=True, dtype=torch.float64)
        opt = hb.TrueGrad(model, lr=0.02, betas=(0.5, 0.7))
        x = torch.tensor([[1., 2.], [-1., 3.]], dtype=torch.float64)
        expected = {name: p.detach().cpu().numpy().copy() for name, p in model.named_parameters()}
        states = {name: ref.Moments.zeros(p.shape) for name, p in model.named_parameters()}
        for _ in range(2):
            opt.zero_grad()
            loss = model(x).square().mean()
            loss.backward()
            weighted_adjoint = (x.cpu().numpy() @ expected["weight"].T + expected["bias"])
            rows = {"weight": ref.linear_contributions([(x.cpu().numpy()[:, None, :], weighted_adjoint[:, None, :])]),
                    "bias": weighted_adjoint}
            for name, p in model.named_parameters():
                expected[name], states[name] = ref.adam_step(expected[name], p.grad.cpu().numpy(), states[name],
                                                           lr=0.02, betas=(0.5, 0.7), rows=rows[name])
            opt.step()
            for name, p in model.named_parameters():
                hb4_test_device.assert_reference_close(p.detach(), expected[name], rtol=1e-12, atol=1e-13)
        self.assertFalse(opt._observer.pending)

    def test_tied_uses_and_accumulation_match_dense_contributions(self):
        class Tied(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)

            def forward(self, x):
                return self.linear(x) + self.linear(2 * x)

        model = Tied()
        opt = hb.TrueGrad(model, lr=0.01)
        prior = model.linear.weight.detach().cpu().numpy().copy()
        xs = [torch.tensor([[1., 2.], [3., -1.]], dtype=torch.float64),
              torch.tensor([[-2., 1.]], dtype=torch.float64)]
        rows = []
        for x in xs:
            model(x).sum().backward()
            rows.extend((3 * x.cpu().numpy())[:, None, :])
        gradient = model.linear.weight.grad.cpu().numpy().copy()
        expected, _ = ref.adam_step(prior, gradient, ref.Moments.zeros(prior.shape), lr=0.01, rows=np.array(rows))
        with self.assertRaisesRegex(RuntimeError, "completed"):
            opt.state_dict()
        opt.step()
        hb4_test_device.assert_reference_close(model.linear.weight.detach(), expected, rtol=1e-12, atol=1e-13)
        opt.state_dict()

    def test_native_embedding_examples_and_repeated_indices(self):
        for method in (hb.TrueGrad, hb.SNAT):
            for indices in ([1, 1, 0, 2], [[1, 1, 0], [2, 1, 2]]):
                with self.subTest(method=method.__name__, indices=indices):
                    model = torch.nn.Embedding(4, 2, padding_idx=0, dtype=torch.float64)
                    options = {"damping": hb.Relative(0.1)} if method is hb.SNAT else {}
                    opt = method(model, lr=0.03, **options)
                    tokens = torch.tensor(indices)
                    prior = model.weight.detach().cpu().numpy().copy()
                    model(input=tokens).sum().backward()
                    sites = tokens.cpu().numpy().reshape(len(tokens), -1)
                    rows = ref.embedding_contributions(sites, np.ones((*sites.shape, 2)), 4, padding_idx=0)
                    if method is hb.SNAT:
                        expected = prior - 0.03 * ref.snat(rows.reshape(len(tokens), -1), relative=0.1).reshape(4, 2)
                    else:
                        expected, _ = ref.adam_step(prior, rows.sum(0), ref.Moments.zeros(prior.shape),
                                                    lr=0.03, rows=rows)
                    try:
                        opt.step()
                        hb4_test_device.assert_reference_close(model.weight.detach(), expected, rtol=1e-11, atol=1e-12)
                    finally:
                        opt.close()

    def test_amp_rejection_discards_pending_observations_even_after_unscale(self):
        model = torch.nn.Linear(2, 1, bias=False)
        opt = hb.TrueGrad(model)
        scaler = torch.amp.GradScaler("cuda", init_scale=8)
        x = torch.tensor([[1., 2.], [-1., 3.]])
        for explicit_unscale in (False, True):
            opt.zero_grad()
            scaler.scale(model(x).sum()).backward()
            if explicit_unscale:
                scaler.unscale_(opt)
            scaler.step(opt)
            scaler.update()
            self.assertTrue(opt.last_step_accepted.item())
            prior, state = model.weight.detach().clone(), copy.deepcopy(opt.state_dict())
            opt.zero_grad()
            scaler.scale(model(x).sum() * float("inf")).backward()
            if explicit_unscale:
                scaler.unscale_(opt)
            scaler.step(opt)
            scaler.update()
            self.assertFalse(opt.last_step_accepted.item())
            self.assertFalse(opt._observer.pending)
            torch.testing.assert_close(model.weight, prior, rtol=0, atol=0)
            for key, values in state["state"].items():
                for field, value in values.items():
                    torch.testing.assert_close(opt.state_dict()["state"][key][field], value, rtol=0, atol=0)

    def test_external_gradient_edit_is_diagnosed(self):
        hb4_test_device.assert_device_failure('''
            model = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)
            opt = hb.Optimizer(model, hb.truegrad(), validate_observations=True)
            model(torch.ones(2, 2, dtype=torch.float64)).sum().backward()
            model.weight.grad.mul_(2)
            opt.step()
        ''', "gradient and observation disagree")

    def test_autocast_and_scaling_follow_the_actual_forward_precision(self):
        model = torch.nn.Linear(2, 1, bias=False)
        opt = hb.TrueGrad(model, lr=0.01)
        scaler = torch.amp.GradScaler("cuda", init_scale=8)
        x = torch.tensor([[0.1234, 2.345], [-1.123, 3.456]])
        prior = model.weight.detach().cpu().numpy().copy()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x).sum()
        scaler.scale(loss).backward()
        gradient = model.weight.grad.double().cpu().numpy() / 8
        rows = x.to(torch.bfloat16).double().cpu().numpy()[:, None, :]
        expected, _ = ref.adam_step(prior, gradient, ref.Moments.zeros(prior.shape), lr=0.01, rows=rows)
        scaler.step(opt)
        scaler.update()
        self.assertTrue(opt.last_step_accepted.item())
        hb4_test_device.assert_reference_close(model.weight.detach(), expected, rtol=2e-6, atol=1e-7)

    def test_multiple_forwards_need_explicit_identity_and_merge_when_declared(self):
        model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        opt = hb.TrueGrad(model, lr=1)
        x = torch.ones(1, 1, dtype=torch.float64)
        (model(x) + model(2 * x)).sum().backward()
        with self.assertRaisesRegex(ValueError, "ambiguous example identity"):
            opt.step()
        opt.zero_grad()
        prior = model.weight.detach().clone()
        with opt.examples(["example-0"]):
            (model(x) + model(2 * x)).sum().backward()
        opt.step()
        torch.testing.assert_close(opt.state[model.weight]["recipe/r"].square(),
                                   torch.full_like(prior, 9.), rtol=1e-12, atol=1e-13)
        torch.testing.assert_close(model.weight, prior - 3 / (3 + 1e-8), rtol=1e-12, atol=1e-13)


if __name__ == "__main__":
    unittest.main()
