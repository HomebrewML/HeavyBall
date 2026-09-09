import unittest
from dataclasses import dataclass, replace

import hb4_test_device  # noqa: F401  sets the default CUDA device
import torch

import heavyball as hb
from heavyball.state import Scalar


@dataclass(frozen=True)
class _Forward:
    inner: object
    collection = True

    def bind(self, parameters):
        return _Forward(self.inner.bind(parameters))

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def apply(self, direction, state, configs, context, path="recipe"):
        return self.inner.apply(direction, state, configs, context, path)

    def describe(self):
        return {"forward": self.inner.describe()}


@hb.transform(output_dtype=torch.float64, shard_local=True)
def _wide(direction):
    return direction.double()


@hb.transform(shard_local=True)
def _identity(direction):
    return direction


class StateDtypeTests(unittest.TestCase):
    def test_compiled_decoder_preserves_discrete_state_and_promotes_floats(self):
        start = (1 << 53) + 1

        @hb.transform(state={"ticks": Scalar(start, dtype=torch.int64),
                             "flag": Scalar(True, dtype=torch.bool),
                             "value": Scalar(dtype=torch.float16)})
        def advance(direction, state):
            assert state["ticks"].dtype == torch.int64
            assert state["flag"].dtype == torch.bool
            assert state["value"].dtype == torch.float32
            return direction, {"ticks": state["ticks"] + 1,
                               "flag": ~state["flag"], "value": state["value"] + 1}

        parameter = torch.nn.Parameter(torch.ones(1, dtype=torch.float32))
        optimizer = hb.Optimizer([parameter], advance(), lr=0)
        parameter.grad = torch.zeros_like(parameter)
        for step in (1, 2):
            optimizer.step()
            state = optimizer.state[parameter]
            self.assertEqual(state["recipe/ticks"].dtype, torch.int64)
            self.assertEqual(state["recipe/ticks"].item(), start + step)
            self.assertEqual(state["recipe/flag"].dtype, torch.bool)
            self.assertEqual(state["recipe/flag"].item(), step % 2 == 0)
            self.assertEqual(state["recipe/value"].dtype, torch.float16)
            self.assertEqual(state["recipe/value"].item(), step)


    def test_encoded_history_uses_actual_operation_precision(self):
        for route in ("plain", "clip_map", "map"):
            with self.subTest(route=route):
                original = hb.corrected(dtype=torch.float16)

                def decode(primary, auxiliary, *, dtype):
                    expected = torch.float32 if route == "map" and primary.numel() == 1 else torch.float64
                    assert dtype == expected
                    return original.decode(primary, auxiliary, dtype)

                @hb.transform(state={"m": hb.Vector(encoding=replace(original, decode_action=decode))}, shard_local=True)
                def accumulate(direction, state):
                    assert state["m"].dtype == direction.dtype
                    value = state["m"] + direction
                    return value, {"m": value}

                parameters = [torch.nn.Parameter(torch.zeros(size, dtype=dtype))
                              for size, dtype in ((1, torch.float32), (2, torch.float64))]
                if route == "plain":
                    recipe, path = hb.chain(_wide(), accumulate()), "recipe/1/m"
                elif route == "clip_map":
                    recipe, path = hb.chain(hb.clip_norm(maximum=10.), hb.map_parameters(accumulate())), "recipe/1/0/m"
                else:
                    recipe, path = hb.map_parameters(accumulate()), "recipe/0/m"
                optimizer = hb.Optimizer([{"params": [p], "lr": 0.} for p in parameters], recipe)
                for step, value in enumerate((1., 2. ** -25, -1.)):
                    optimizer.param_groups[0]["lr"] = float(step == 2)
                    parameters[0].grad = torch.full_like(parameters[0], value)
                    parameters[1].grad = torch.zeros_like(parameters[1])
                    optimizer.step()
                    self.assertTrue(optimizer.last_step_accepted)
                expected = 0. if route == "map" else 2. ** -25
                self.assertEqual(parameters[0].item(), -expected)
                state = optimizer.state[parameters[0]]
                self.assertEqual((state[path].double() + state[path + "/@correction"].double()).item(), expected)
                optimizer.close()

    def test_cold_history_initializes_in_selected_precision(self):
        for encoding in (None, hb.corrected(dtype=torch.float16)):
            with self.subTest(encoded=encoding is not None):
                @hb.transform(state={"m": hb.Vector(initial=1. + 2. ** -25, encoding=encoding)}, shard_local=True)
                def consume(direction, state):
                    assert direction.dtype == state["m"].dtype == torch.float64
                    return direction + state["m"], state

                parameter = torch.nn.Parameter(torch.zeros(1))
                optimizer = hb.Optimizer([parameter], hb.chain(_wide(), consume()), lr=1.)
                parameter.grad = -torch.ones_like(parameter)
                optimizer.step()
                self.assertTrue(optimizer.last_step_accepted)
                self.assertEqual(parameter.item(), -2. ** -25)
                optimizer.close()

    def test_unencoded_history_promotes_before_matrix_multiplication(self):
        @hb.transform(state={"m": hb.Vector(initial=1.)}, shard_local=True)
        def multiply(direction, state):
            assert direction.dtype == state["m"].dtype == torch.float64
            return state["m"] @ direction, state

        parameter = torch.nn.Parameter(torch.zeros((17, 17)))
        optimizer = hb.Optimizer([parameter], hb.chain(_wide(), multiply()), lr=.25)
        parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        self.assertTrue(optimizer.last_step_accepted)
        torch.testing.assert_close(parameter, torch.full_like(parameter, -4.25), rtol=0, atol=0)
        optimizer.close()

    def test_initializer_receives_existing_logical_parameter_convention(self):
        for route in ("ordinary", "mapped", "parameter_codec"):
            with self.subTest(route=route):
                expected = torch.bfloat16 if route == "ordinary" else torch.float32

                def initialize(parameter):
                    assert parameter.dtype == expected
                    return torch.zeros_like(parameter)

                @hb.transform(state={"m": hb.Vector(initial=initialize, encoding=hb.corrected(dtype=torch.float16))},
                              shard_local=True)
                def accumulate(direction, state):
                    value = state["m"] + direction
                    return value, {"m": value}

                parameter = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
                recipe = hb.map_parameters(accumulate()) if route == "mapped" else accumulate()
                optimizer = hb.Optimizer([parameter], recipe, lr=.25,
                                         parameter_encoding=hb.corrected() if route == "parameter_codec" else None)
                parameter.grad = torch.ones_like(parameter)
                optimizer.step()
                self.assertTrue(optimizer.last_step_accepted)
                self.assertEqual(parameter.item(), -.25)
                optimizer.close()

    def test_encoded_observation_history_uses_real_contributions(self):
        @hb.transform(state={"m": hb.Vector(encoding=hb.corrected(dtype=torch.float16))}, shard_local=True)
        def observed(direction, state, *, observation):
            value = state["m"] + observation.root_square_sum()
            return value, {"m": value}

        parameter = torch.nn.Parameter(torch.zeros(1))
        optimizer = hb.Optimizer([parameter], observed(), lr=.25)
        parameter.grad = torch.ones_like(parameter)
        optimizer.step(observations={parameter: hb.DenseContributions(parameter.grad.unsqueeze(0))})
        self.assertTrue(optimizer.last_step_accepted)
        self.assertEqual(parameter.item(), -.25)
        optimizer.close()

    def test_forwarded_map_keeps_member_precision_and_initializers(self):
        def initialize(parameter):
            return torch.ones_like(parameter)

        @hb.transform(state={"m": hb.Vector(initial=initialize, encoding=hb.corrected(dtype=torch.float16))},
                      shard_local=True)
        def initialized(direction, state):
            assert direction.dtype == state["m"].dtype
            return state["m"], state

        parameters = [torch.nn.Parameter(torch.zeros(size, dtype=dtype))
                      for size, dtype in ((1, torch.float32), (2, torch.float64))]
        optimizer = hb.Optimizer(parameters, _Forward(hb.map_parameters(initialized())), lr=1.)
        for parameter in parameters:
            parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        self.assertTrue(optimizer.last_step_accepted)
        for parameter in parameters:
            torch.testing.assert_close(parameter, -torch.ones_like(parameter), rtol=0, atol=0)
        optimizer.close()

    def test_conditional_inner_widening_requires_declared_history_precision(self):
        for dtype in (torch.float64, None):
            with self.subTest(dtype=dtype):
                @hb.transform(state={"m": hb.Vector(dtype=dtype, encoding=hb.corrected(dtype=torch.float16))},
                              shard_local=True)
                def accumulate(direction, state):
                    value = state["m"] + direction
                    return value, {"m": value}

                parameter = torch.nn.Parameter(torch.zeros(1))
                optimizer = hb.Optimizer([parameter], hb.map_parameters(hb.chain(_wide(), accumulate())), lr=.25)
                parameter.grad = torch.ones_like(parameter)
                if dtype is None:
                    with self.assertRaisesRegex(Exception, "encoded history precision must be declared"):
                        optimizer.step()
                else:
                    optimizer.step()
                    self.assertTrue(optimizer.last_step_accepted)
                    self.assertEqual(parameter.item(), -.25)
                optimizer.close()


    def test_graft_uses_branch_input_precision(self):

        @hb.transform(state={'m': hb.Vector(encoding=hb.corrected(dtype=torch.float16))}, shard_local=True)
        def accumulate(direction, state):
            assert direction.dtype == state['m'].dtype == torch.float64
            m = state['m'] + direction
            return (m, {'m': m})
        p = torch.nn.Parameter(torch.zeros(1))
        opt = hb.Optimizer([p], hb.graft(hb.chain(_wide(), accumulate()), _identity()), lr=0)
        for i, v in enumerate((1.0, 2 ** (-25), -1.0)):
            opt.param_groups[0]['lr'] = float(i == 2)
            p.grad = torch.full_like(p, v)
            opt.step()
            assert bool(opt.last_step_accepted)
        old = opt.state[p]
        path = 'recipe/0/1/m'
        logical = old[path].double() + old[path + '/@correction'].double()
        assert p.item() == -1 and logical.item() == 2 ** (-25), (p, old)


    def test_frame_fit_and_inner_use_separate_precision(self):
        for order in ('before', 'after'):

            @hb.transform(state={'m': hb.Vector(encoding=hb.corrected(dtype=torch.float16))}, shard_local=True)
            def fit(direction, state):
                assert direction.dtype == state['m'].dtype == torch.float32
                return (direction, {'m': state['m'] + direction})

            @hb.transform(state={'m': hb.Vector(encoding=hb.corrected(dtype=torch.float16))}, shard_local=True)
            def recurrence(direction, state):
                assert direction.dtype == state['m'].dtype == torch.float64
                m = state['m'] + direction
                return (m, {'m': m})
            f = hb.Frame(fit(), lambda v, s: v, lambda v, s: v, transport_action=lambda v, s, old, new: v, order=order)
            p = torch.nn.Parameter(torch.zeros(1))
            opt = hb.Optimizer([p], hb.chain(_wide(), hb.in_frame(f, inner=recurrence())), lr=0)
            for i, v in enumerate((1.0, 2 ** (-25), -1.0)):
                opt.param_groups[0]['lr'] = float(i == 2)
                p.grad = torch.full_like(p, v)
                opt.step()
                assert bool(opt.last_step_accepted)
            old = opt.state[p]
            fit_path = 'recipe/1/frame/m'
            inner_path = 'recipe/1/inner/m'
            def decoded(path):
                return (old[path].double() + old[path + '/@correction'].double()).item()
            assert p.item() == -2 ** (-25) and decoded(fit_path) == 0 and (decoded(inner_path) == 2 ** (-25)), (p, old)


    def test_mixed_modes_preserve_untouched_and_inactive_history(self):

        def seed(parameter):
            return parameter.clone()

        def mode(parameter, state, *, training):
            assert parameter.dtype == state['x'].dtype == torch.float64
            return hb.Proposal(iterate=state['x'] + (0 if training else 1), state=state)

        @hb.transform(state={'x': hb.Vector(initial=seed, encoding=hb.corrected(dtype=torch.float16))}, transition=mode, shard_local=True)
        def writer(direction, state, parameter):
            assert state['x'].dtype == parameter.dtype
            return hb.Proposal(iterate=parameter, state=state)

        @hb.transform(state={'m': hb.Vector(initial=1 + 2 ** (-25), dtype=torch.float64, encoding=hb.corrected(dtype=torch.float16))}, shard_local=True)
        def sibling(direction, state):
            return (direction, state)
        model = torch.nn.Module()
        model.register_parameter('mixed_a', torch.nn.Parameter(torch.full((1,), 1.25, dtype=torch.float32)))
        model.register_parameter('mixed_b', torch.nn.Parameter(torch.full((2,), 2.25, dtype=torch.float64)))
        model.register_parameter('other', torch.nn.Parameter(torch.full((3,), 3.25, dtype=torch.float32)))
        recipe = hb.route({'mixed_*': hb.group(hb.map_parameters(hb.chain(sibling(), writer())), name='mixed')}, default=sibling())
        opt = hb.Optimizer(model, recipe, lr=0)
        initial = [p.detach().clone() for p in model.parameters()]
        opt.eval()
        opt.train()
        assert all((torch.equal(p, ref) for p, ref in zip(model.parameters(), initial)))
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        opt.step()
        assert bool(opt.last_step_accepted)
        snapshot = {id(p): {k: v.clone() for k, v in opt.state[p].items() if isinstance(v, torch.Tensor)} for p in model.parameters()}
        for training in (False, True, False, True):
            opt.train(training)
            for i, (p, ref) in enumerate(zip(model.parameters(), initial)):
                expected = ref + (0 if training or i == 2 else 1)
                assert torch.equal(p, expected), (training, i, p, expected)
                for key, old in snapshot[id(p)].items():
                    assert torch.equal(opt.state[p][key], old), (training, i, key, opt.state[p][key], old)


    def test_native_rng_cold_operation_order_and_warm_continuation(self):
        with torch._inductor.config.patch(fallback_random=True):

            def seed(parameter):
                return torch.rand_like(parameter)

            @hb.transform(state={'m': hb.Vector(initial=seed)}, shard_local=True)
            def stochastic(direction, state):
                return (state['m'] + torch.rand_like(direction), state)
            params = [torch.nn.Parameter(torch.zeros(4)) for _ in range(2)]
            opt = hb.Optimizer(params, stochastic(), lr=1)
            for p in params:
                p.grad = torch.zeros_like(p)
            torch.manual_seed(818)
            cold_draws = [torch.rand(4) for _ in range(4)]
            expected_cold_rng = torch.cuda.get_rng_state().clone()
            torch.manual_seed(818)
            opt.step()
            assert bool(opt.last_step_accepted)
            assert torch.equal(torch.cuda.get_rng_state(), expected_cold_rng), 'cold RNG state'
            for i, p in enumerate(params):
                assert torch.equal(opt.state[p]['recipe/m'], cold_draws[2 * i]), (i, 'cold history')
                assert torch.equal(p, -cold_draws[2 * i] - cold_draws[2 * i + 1]), (i, 'cold parameter')
            cold_parameters = [p.clone() for p in params]
            torch.manual_seed(919)
            warm_draws = [torch.rand(4) for _ in range(2)]
            expected_warm_rng = torch.cuda.get_rng_state().clone()
            torch.manual_seed(919)
            opt.step()
            assert bool(opt.last_step_accepted)
            assert torch.equal(torch.cuda.get_rng_state(), expected_warm_rng), 'warm RNG state'
            for i, p in enumerate(params):
                assert torch.equal(opt.state[p]['recipe/m'], cold_draws[2 * i]), (i, 'warm history')
                assert torch.equal(p, cold_parameters[i] - (cold_draws[2 * i] + warm_draws[i])), (i, 'warm parameter')


    def test_native_rng_frame_initializes_inner_after_fitting(self):
        def initialize(parameter):
            return torch.rand_like(parameter)

        @hb.transform(state={'f': hb.Vector(initial=initialize)}, shard_local=True)
        def fit(direction, state):
            return direction, {'f': state['f'] + torch.rand_like(direction)}

        @hb.transform(state={'m': hb.Vector(initial=initialize)}, shard_local=True)
        def recurrence(direction, state):
            return state['m'] + torch.rand_like(direction), state

        with torch._inductor.config.patch(fallback_random=True):
            for order in ('before', 'after'):
                with self.subTest(order=order):
                    frame = hb.Frame(fit(), lambda value, state: value, lambda value, state: value,
                                     transport_action=lambda value, spec, old, new: value, order=order)
                    parameter = torch.nn.Parameter(torch.zeros(4))
                    optimizer = hb.Optimizer([parameter], hb.in_frame(frame, inner=recurrence()), lr=1)
                    parameter.grad = torch.zeros_like(parameter)
                    torch.manual_seed(818)
                    cold = [torch.rand(4) for _ in range(4)]
                    cold_rng = torch.cuda.get_rng_state().clone()
                    torch.manual_seed(818)
                    optimizer.step()
                    state = optimizer.state[parameter]
                    self.assertTrue(bool(optimizer.last_step_accepted))
                    self.assertTrue(torch.equal(state['recipe/frame/f'], cold[0] + cold[1]))
                    self.assertTrue(torch.equal(state['recipe/inner/m'], cold[2]))
                    self.assertTrue(torch.equal(parameter, -(cold[2] + cold[3])))
                    self.assertTrue(torch.equal(torch.cuda.get_rng_state(), cold_rng))
                    previous_parameter = parameter.clone()
                    previous_fit = state['recipe/frame/f'].clone()
                    torch.manual_seed(919)
                    warm = [torch.rand(4) for _ in range(2)]
                    warm_rng = torch.cuda.get_rng_state().clone()
                    torch.manual_seed(919)
                    optimizer.step()
                    self.assertTrue(bool(optimizer.last_step_accepted))
                    self.assertTrue(torch.equal(state['recipe/frame/f'], previous_fit + warm[0]))
                    self.assertTrue(torch.equal(state['recipe/inner/m'], cold[2]))
                    self.assertTrue(torch.equal(parameter, previous_parameter - (cold[2] + warm[1])))
                    self.assertTrue(torch.equal(torch.cuda.get_rng_state(), warm_rng))


    def test_mapped_initializers_run_once_at_staggered_first_use(self):
        def initialize(parameter):
            assert parameter.dtype == torch.float32
            return torch.rand_like(parameter)

        with torch._inductor.config.patch(fallback_random=True):
            for encoded in (False, True):
                @hb.transform(state={'m': hb.Vector(initial=initialize, encoding=(
                    hb.corrected(dtype=torch.float16) if encoded else None))}, shard_local=True)
                def action(direction, state):
                    return state['m'] + torch.rand_like(direction), state

                for wrapped in (False, True):
                    with self.subTest(encoded=encoded, wrapped=wrapped):
                        parameters = [torch.nn.Parameter(torch.zeros(4)),
                                      torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))]
                        recipe = hb.map_parameters(action())
                        optimizer = hb.Optimizer(parameters, _Forward(recipe) if wrapped else recipe, lr=1)
                        expected_parameters = [parameter.clone() for parameter in parameters]
                        expected_history, counts = [None, None], [0, 0]
                        for step, active in enumerate(((True, False), (False, True), (True, True))):
                            seed = 818 + step
                            torch.manual_seed(seed)
                            for index, enabled in enumerate(active):
                                if enabled:
                                    if expected_history[index] is None:
                                        expected_history[index] = torch.rand(4)
                                    draw = torch.rand(4)
                                    expected_parameters[index] = (expected_parameters[index].float() - (
                                        expected_history[index] + draw)).to(parameters[index].dtype)
                                    counts[index] += 1
                            expected_rng = torch.cuda.get_rng_state().clone()
                            for parameter, enabled in zip(parameters, active):
                                parameter.grad = torch.zeros_like(parameter) if enabled else None
                            torch.manual_seed(seed)
                            optimizer.step()
                            self.assertTrue(bool(optimizer.last_step_accepted))
                            self.assertTrue(torch.equal(torch.cuda.get_rng_state(), expected_rng))
                            state = optimizer.state[parameters[0]]
                            for index, parameter in enumerate(parameters):
                                path = f'recipe/{index}/m'
                                history = state[path].float() + (state[path + '/@correction'].float() if encoded else 0)
                                expected = (torch.zeros(4) if expected_history[index] is None
                                            else expected_history[index])
                                self.assertTrue(torch.equal(history, expected))
                                self.assertTrue(torch.equal(parameter, expected_parameters[index]))
                                self.assertEqual(state[f'recipe/{index}/@updates'].item(), counts[index])
                                self.assertEqual(state[f'recipe/{index}/@initialized'].item(),
                                                 expected_history[index] is not None)
                        saved = [parameter.clone() for parameter in parameters]
                        old = {key: value.clone() for key, value in optimizer.state[parameters[0]].items()}
                        for parameter in parameters:
                            parameter.grad = torch.full_like(parameter, float('nan'))
                        torch.manual_seed(999)
                        rng_before = torch.cuda.get_rng_state().clone()
                        optimizer.step()
                        self.assertFalse(bool(optimizer.last_step_accepted))
                        self.assertTrue(torch.equal(torch.cuda.get_rng_state(), rng_before))
                        self.assertTrue(all(torch.equal(parameter, value) for parameter, value in zip(parameters, saved)))
                        self.assertTrue(all(torch.equal(optimizer.state[parameters[0]][key], value)
                                            for key, value in old.items()))


if __name__ == "__main__":
    unittest.main()
