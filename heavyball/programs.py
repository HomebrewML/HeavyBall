"""Loss evaluations and transactions using the ordinary optimizer commit path."""

import functools
import inspect
import math
import random
from dataclasses import dataclass, replace

import torch

from . import compiler, numerics


@dataclass(frozen=True)
class Program:
    function: object
    config: dict

    def describe(self):
        return {"program": f"{self.function.__module__}.{self.function.__qualname__}",
                "version": 1, "config": self.config}


def program(function):
    signature = inspect.signature(function)
    public = signature.replace(parameters=list(signature.parameters.values())[1:])

    @functools.wraps(function)
    def factory(**kwargs):
        bound = public.bind(**kwargs)
        bound.apply_defaults()
        return Program(function, dict(bound.arguments))

    factory.__signature__ = public
    return factory


def buffer_layouts(values):
    groups, dtypes, layouts = {}, {}, []
    for i, value in enumerate(values):
        if value is None:
            layouts.append(None)
            continue
        storage = value.untyped_storage()
        key = storage._cdata
        if key in dtypes and dtypes[key] != value.dtype:
            raise NotImplementedError("paired evaluation buffer aliases must share a dtype")
        dtypes[key] = value.dtype
        root = groups.setdefault(key, i)
        layouts.append((root, storage.nbytes() // value.element_size(),
                        tuple(value.shape), tuple(value.stride()), value.storage_offset()))
    return tuple(layouts)


def _snapshot(values, layouts=None):
    if layouts is None:
        return tuple(value.clone() if value is not None else None for value in values)
    roots, result = {}, []
    for value, layout in zip(values, layouts):
        if layout is None:
            result.append(None)
            continue
        root, extent, shape, stride, offset = layout
        if root not in roots:
            roots[root] = value.as_strided((extent,), (1,), 0).clone()
        result.append(roots[root].as_strided(shape, stride, offset))
    return tuple(result)


def _restore(targets, values):
    for target, value in zip(targets, values):
        if target is not None:
            compiler.store(target, value)


def _perturb(parameters, gradients, active, scale, buffers, replay_buffers, pre_buffers, rho, adaptive, eta,
             parameter_sources):
    point = tuple(torch.where(active[i], p, source) for i, (p, source) in enumerate(zip(parameters, parameter_sources)))
    base, post_buffers = _snapshot(point), _snapshot(buffers)
    accepted = torch.isfinite(scale) & (scale > 0)
    divisor = torch.where(accepted, scale, torch.ones_like(scale))
    parts = []
    largest = torch.full((), -10000, dtype=torch.int32, device=parameters[0].device)
    for i, (p, g) in enumerate(zip(point, gradients)):
        g = torch.where(active[i], g.to(torch.float64) / divisor, 0)
        accepted = accepted & torch.isfinite(g).all()
        g = torch.where(torch.isfinite(g), g, 0)
        size = p.to(torch.float64).abs() + eta if adaptive else torch.ones_like(g)
        accepted = accepted & torch.isfinite(size).all()
        size = torch.where(torch.isfinite(size), size, 0)
        gm, ge = torch.frexp(g)
        sm, se = torch.frexp(size)
        qm, qe = gm * sm, ge + se
        if p.numel():
            largest = torch.maximum(largest, torch.where(qm != 0, qe, -10000).amax())
        parts.append((qm, qe, sm, se))
    largest = torch.where(largest == -10000, 0, largest)
    squared = torch.zeros((), dtype=torch.float64, device=largest.device)
    for qm, qe, _, _ in parts:
        scaled = numerics.ldexp(qm, torch.where(qm != 0, qe - largest, 0))
        squared = squared + scaled.square().sum()
    root = squared.sqrt()
    root = torch.where(root > 0, root, 1)
    rm, re = torch.frexp(rho)
    candidates = []
    for p, (qm, qe, sm, se) in zip(point, parts):
        mantissa = rm * qm / root
        exponent = re + qe - largest
        if adaptive:
            mantissa, exponent = mantissa * sm, exponent + se
        delta = numerics.ldexp(mantissa, torch.where(mantissa != 0, exponent, 0))
        candidate = (p.to(torch.float64) + delta).to(p.dtype)
        accepted = accepted & torch.isfinite(candidate).all()
        candidates.append(candidate)
    for i, (p, candidate) in enumerate(zip(parameters, candidates)):
        compiler.store(p, torch.where(accepted & active[i], candidate, p))
    _restore(replay_buffers, pre_buffers)
    return base, post_buffers, (~accepted).to(torch.float32)


def _rng_state():
    return random.getstate(), torch.random.get_rng_state(), torch.cuda.get_rng_state_all()


@dataclass(frozen=True)
class Surroundings:
    """What a paired evaluation has to be able to put back, captured at one moment.

    Buffers can be rebound, initialized from None, or aliased during a pass, so
    the registry is captured alongside the values, and the random streams that
    produced the pass travel with it.
    """

    modules: tuple
    rng: tuple
    registry: tuple
    persistence: tuple

    @classmethod
    def capture(cls, modules):
        return cls(modules, _rng_state(), tuple(dict(module._buffers) for module in modules),
                   tuple(set(module._non_persistent_buffers_set) for module in modules))

    @property
    def buffers(self):
        return tuple(value for registry in self.registry for value in registry.values())

    def restore_rng(self):
        random.setstate(self.rng[0])
        torch.random.set_rng_state(self.rng[1])
        torch.cuda.set_rng_state_all(self.rng[2])

    def restore_buffers(self):
        for module, registry, names in zip(self.modules, self.registry, self.persistence):
            module._buffers.clear()
            module._buffers.update(registry)
            module._non_persistent_buffers_set.clear()
            module._non_persistent_buffers_set.update(names)

    def restore(self):
        self.restore_buffers()
        self.restore_rng()


class EvaluationContext:
    """A program owns passes; only commit() advances optimizer history."""

    def __init__(self, optimizer, loss, scaler):
        self.optimizer, self.loss, self.scaler = optimizer, loss, scaler
        self.modules = tuple(optimizer.model.modules()) if optimizer.model is not None else ()
        # A pass pair captures the model's surroundings before the base evaluation and after it.
        # A loss-only step never pairs, so it never pays for the capture.
        self.before = self.after = None
        self.snapshot, self.saved, self.layout, self.base = (), (), None, None
        self.parameter_targets = None
        self.device = optimizer._parameters[0].device
        self.committed = False
        self.extra_overflows = ()

    def check_model_structure(self):
        current = tuple(self.optimizer.model.modules()) if self.optimizer.model is not None else ()
        if current != self.modules:
            raise RuntimeError("evaluation programs require a fixed module tree")

    def _open(self):
        if self.committed:
            raise RuntimeError("evaluation program already committed")

    def prepare_pair(self):
        self._open()
        if self.before is not None:
            return
        self.before = Surroundings.capture(self.modules)
        self.layout = buffer_layouts(self.before.buffers)
        self.snapshot = (self.optimizer._evaluation_phases["snapshot"](self.before.buffers, self.layout)
                         if self.before.buffers else ())

    def evaluate(self, role):
        self._open()
        if role == "base" and self.after is not None:
            raise RuntimeError("a paired transaction has one base evaluation")
        if role == "base" and self.optimizer.program is not None:
            self.prepare_pair()
        self.optimizer.zero_grad(set_to_none=True)
        self.optimizer.evaluation_role = role
        with torch.enable_grad():
            value = self.loss()
            if not isinstance(value, torch.Tensor) or value.ndim != 0:
                raise ValueError("loss= must return a scalar tensor")
            scaled = self.scaler.scale(value) if self.scaler is not None else value
            trainable = tuple(p for p in self.optimizer._parameters if p.requires_grad)
            if trainable and scaled.requires_grad:
                # Reentrant checkpoint recomputation requires backward without inputs.
                scaled.backward()
        if role == "base" and self.optimizer.program is not None:
            self.base_gradients = tuple(p.grad for p in self.optimizer._parameters)
            self.after = Surroundings.capture(self.modules)
        return value

    def perturb(self, *, rho, adaptive=False, eta=0.0):
        self._open()
        if not math.isfinite(rho) or rho < 0 or not math.isfinite(eta) or eta < 0:
            raise ValueError("SAM rho and eta must be finite and nonnegative")
        if self.after is None:
            raise RuntimeError("a perturbation requires a completed base evaluation")
        opt = self.optimizer
        # Leaving the base timeline here, so this is the point finish() returns to.
        if self.base is None:
            self.after = replace(self.after, rng=_rng_state())
        self.check_model_structure()
        gradients = tuple(p.grad if p.grad is not None else opt.inactive_slot(i)
                          for i, p in enumerate(opt._parameters))
        self.parameter_targets = tuple(
            p if p.grad is not None or (self.parameter_targets is not None and self.parameter_targets[i] is p)
            else opt.inactive_slot(i, parameter=True) for i, p in enumerate(opt._parameters))
        active = torch.tensor([p.grad is not None for p in opt._parameters], device=self.device)
        scale = self.scaler._get_scale_async() if self.scaler is not None and self.scaler.is_enabled() else torch.ones((), device=self.device)
        base, saved, overflow = opt._evaluation_phases["perturb"](
            self.parameter_targets, gradients, active, scale, self.after.buffers, self.before.buffers, self.snapshot,
            torch.tensor(rho, dtype=torch.float64, device=self.device), adaptive,
            torch.tensor(eta, dtype=torch.float64, device=self.device),
            tuple(opt.inactive_slot(i, parameter=True) if target is p else p
                  for i, (p, target) in enumerate(zip(opt._parameters, self.parameter_targets))))
        if self.base is None:
            self.base, self.saved = base, saved
        self.extra_overflows = (*self.extra_overflows, overflow)
        self.before.restore()

    def hvp(self, vectors=None, *, random_policy=None):
        """Base-point reverse-over-reverse HVP, defaulting to the base H*g.

        Stochastic losses require an explicit homogeneous whole-loss policy:
        ``native`` for eager Torch RNG or ``inductor`` for its default lowering.
        Mixed policies, custom backward rules, and external nonleaf parameter
        dependencies are not supported by this derivative boundary.
        """
        self._open()
        if self.optimizer.model is None or self.after is None:
            raise RuntimeError("exact HVP requires a registered model and a completed base evaluation")
        from .derivatives import LossDerivative

        self.check_model_structure()
        opt = self.optimizer
        if random_policy not in (None, "native", "inductor"):
            raise ValueError("HVP random_policy must be None, 'native', or 'inductor'")
        default_vector = vectors is None
        vectors = (tuple(g if g is not None else opt.inactive_slot(i) for i, g in enumerate(self.base_gradients))
                   if default_vector else tuple(vectors))
        if len(vectors) != len(opt._parameters) or any(
                not isinstance(v, torch.Tensor) or v.shape != p.shape or v.device != p.device or v.dtype != p.dtype
                for p, v in zip(opt._parameters, vectors)):
            raise ValueError("one HVP vector with matching shape, device, and dtype is required per parameter")
        active = torch.tensor([g is not None for g in self.base_gradients], dtype=torch.bool, device=self.device)
        scale = self.scaler._get_scale_async() if self.scaler is not None and self.scaler.is_enabled() else torch.ones((), device=self.device)
        role = opt.evaluation_role
        observer_enabled = opt._observer.enabled if opt._observer is not None else None
        try:
            self.before.restore()
            opt.evaluation_role = "curvature_probe"
            if opt._observer is not None:
                opt._observer.enabled = False
            if not hasattr(opt, "_loss_derivative") or opt._loss_derivative.buffer_layout != self.layout:
                opt._loss_derivative = LossDerivative()
            derivative = opt._loss_derivative
            derivative.buffer_layout = self.layout
            derivative.loss = self.loss
            pairs = tuple((value, snapshot) for value, snapshot in zip(self.before.buffers, self.snapshot)
                          if value is not None)
            _, product, overflow = derivative.phase(
                opt._parameters, opt._parameters if self.base is None else self.base, vectors,
                tuple(value for value, _ in pairs), tuple(snapshot for _, snapshot in pairs),
                active, scale, default_vector, random_policy or "")
            self.extra_overflows = (*self.extra_overflows, overflow)
            opt.last_hvp = product
            return product
        finally:
            self.after.restore()
            opt.evaluation_role = role
            if opt._observer is not None:
                opt._observer.enabled = observer_enabled

    def commit(self):
        if self.committed:
            raise RuntimeError("an evaluation program commits at most once")
        self.check_model_structure()
        restore = ()
        if self.base is not None:
            self.after.restore_buffers()
            restore = tuple((target, saved) for target, saved in zip(self.after.buffers, self.saved)
                            if target is not None)
        self.optimizer._ordinary_step(grad_scaler=self.scaler, base_parameters=self.base,
                                      parameter_targets=self.parameter_targets,
                                      restore_buffers=restore, extra_overflows=self.extra_overflows)
        self.committed = True
        if self.scaler is not None and self.scaler.is_enabled():
            from torch.amp.grad_scaler import OptState

            state = self.scaler._per_optimizer_states[id(self.optimizer)]
            state["found_inf_per_device"] = {self.device: self.optimizer._last_found_inf}
            state["stage"] = OptState.STEPPED

    def finish(self):
        if self.base is not None and not self.committed:
            self.after.restore_buffers()
            self.optimizer._evaluation_phases["restore"](
                (*self.parameter_targets, *self.after.buffers), (*self.base, *self.saved))
        if self.after is not None:
            self.after.restore_rng()
        if self.optimizer._observer is not None:
            self.optimizer._observer.clear()


@program
def sam(context, *, rho=0.05, adaptive=False, eta=0.0):
    context.prepare_pair()
    loss = context.evaluate("base")
    context.perturb(rho=rho, adaptive=adaptive, eta=eta)
    context.evaluate("trial")
    context.commit()
    return loss


def evaluate_step(optimizer, loss, scaler):
    if optimizer._evaluation_pending:
        raise RuntimeError("nested evaluation programs are not supported")
    optimizer._check_parameter_mutations()
    if not hasattr(optimizer, "_evaluation_phases"):
        optimizer._evaluation_phases = {"snapshot": compiler.compile_phase(_snapshot),
                                        "perturb": compiler.compile_phase(_perturb),
                                        "restore": compiler.compile_phase(_restore)}
    optimizer._evaluation_pending = True
    context = EvaluationContext(optimizer, loss, scaler)
    try:
        if optimizer.program is None:
            value = context.evaluate("base")
            context.commit()
            return value
        selected = optimizer.program
        value = selected.function(context, **selected.config)
        if not context.committed:
            raise RuntimeError("evaluation program returned without a commit")
        return value
    finally:
        try:
            context.finish()
        finally:
            optimizer.evaluation_role = None
            optimizer._evaluation_pending = False
            optimizer._remember_parameters()
