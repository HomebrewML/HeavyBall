"""Independent fp64 mathematical oracles sharing zero code with `heavyball/`."""

from __future__ import annotations

import itertools
import math

import torch


def half_life(b: float) -> float:
    return math.log(0.5) / math.log(b + 1e-8) - 1


def coefficients(beta: float, age: int) -> tuple[float, float]:
    """Weights (previous_mass, new_mass) for a debiased EMA after `age` observations."""
    if beta == 0.0:
        return 0.0, 1.0
    denominator = -math.expm1(age * math.log(beta))
    previous_mass = -math.expm1((age - 1) * math.log(beta))
    return beta * previous_mass / denominator, (1.0 - beta) / denominator


def _oracle_hash_normal(like: torch.Tensor, counter: int | torch.Tensor, offset: int = 0, size: int | None = None):
    """Independent splitmix64 + Box-Muller standard normal generator matching the counter-hash spec."""
    total = like.numel() if size is None else size
    step = int(counter.item()) if isinstance(counter, torch.Tensor) else int(counter)
    index = offset + torch.arange(like.numel(), device=like.device, dtype=torch.int64) + step * total

    def mix(x):
        x = x * -7046029254386353131 + 0x9E3779B97F4A7C15
        x = (x ^ (x >> 30)) * -4658895280553007687
        x = (x ^ (x >> 27)) * -7723592293110705685
        return x ^ (x >> 31)

    def uniform(x):
        return ((x >> 11) & ((1 << 53) - 1)).to(torch.float64) / float(1 << 53) + 2.0**-54

    u1, u2 = uniform(mix(index)), uniform(mix(index + 0x632BE59BD9B4E019))
    return ((-2 * u1.log()).sqrt() * (2 * math.pi * u2).cos()).view(like.shape).to(like.dtype)


def _oracle_newton_schulz(g: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    s = g.abs().amax()
    s_safe = torch.where((s > 0) & torch.isfinite(s), s, torch.ones_like(s))
    norm = s * (g / s_safe).norm()
    x = g / torch.where(norm > eps, norm, torch.full_like(norm, eps))
    tall = x.shape[0] > x.shape[1]
    if tall:
        x = x.mT
    for a, b, c in (
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ):
        gram = x @ x.mT
        y = c * gram
        y.diagonal().add_(b)
        y = y @ gram
        y.diagonal().add_(a)
        x = y @ x
    return x.mT if tall else x


def _oracle_scion_init(param: torch.Tensor, scale: float, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    init = torch.zeros(tuple(param.shape), dtype=torch.float64)
    if param.ndim >= 2:
        for index in itertools.product(*(range(n) for n in param.shape[2:])):
            torch.nn.init.orthogonal_(init[(slice(None), slice(None), *index)], generator=generator)
        init *= math.sqrt(param.shape[0] / max(param.shape[1], 1)) / max(math.prod(param.shape[2:]), 1)
    init *= scale
    return init.to(device=param.device, dtype=torch.float64)


def _oracle_kron_diag(shape: tuple[int, ...], group: dict) -> list[bool]:
    mode, k = group["memory_save_mode"], len(shape)
    flags = [size == 1 or size > group["max_size_triangular"] or k < group["min_ndim_triangular"] for size in shape]
    largest = max(range(k), key=lambda i: shape[i])
    if mode == "one_diag" or (mode == "smart_one_diag" and k >= 2 and sorted(shape)[-1] > sorted(shape)[-2]):
        flags[largest] = True
    elif mode == "one_triu":
        smallest = min(range(k), key=lambda i: shape[i])
        flags = [i != smallest for i in range(k)]
    elif mode == "all_diag":
        flags = [True] * k
    elif mode not in (None, "one_diag", "smart_one_diag"):
        raise ValueError(f"invalid memory_save_mode={mode!r}")
    return flags


def _oracle_kron_scale(g: torch.Tensor) -> float:
    ag = g.detach().double().abs()
    top = float(ag.amax().item()) if ag.numel() else 0.0
    if not (math.isfinite(top) and top > 0.0):
        return 1.0
    u = (ag / top).clamp_min(1e-300)
    log_mean4 = float(u.log().mul(4).flatten().logsumexp(0).item()) - math.log(g.numel())
    return math.exp(-(4.0 * math.log(top) + log_mean4) / 16.0)


def _oracle_max_eigenvalue(m: torch.Tensor, iterations: int) -> torch.Tensor:
    top = m.abs().amax().clamp_min(torch.finfo(torch.float64).tiny)
    scaled = m / top
    norms = scaled.norm(dim=-1)
    x = scaled[norms.argmax()] / norms.max().clamp_min(torch.finfo(torch.float64).tiny)
    for _ in range(iterations):
        x = torch.nn.functional.normalize((x @ scaled.T) @ scaled.T, dim=-1)
    return ((x * ((x @ scaled.T) @ scaled.T)).sum()).sqrt() * top


def _oracle_max_singular_value(a: torch.Tensor, iterations: int) -> torch.Tensor:
    top = a.abs().amax().clamp_min(torch.finfo(torch.float64).tiny)
    scaled = a / top
    norms = scaled.norm(dim=-1)
    x = scaled[norms.argmax()] / norms.max().clamp_min(torch.finfo(torch.float64).tiny)
    for _ in range(iterations):
        x = torch.nn.functional.normalize(scaled.T @ (scaled @ x), dim=-1)
    return ((x * (scaled.T @ (scaled @ x))).sum()).sqrt() * top


def _oracle_balance_factors(qs: list[torch.Tensor]) -> list[torch.Tensor]:
    if any(float(q.abs().amax().item()) <= 0.0 or not bool(torch.isfinite(q).all().item()) for q in qs):
        return qs
    logs = [q.abs().amax().log() for q in qs]
    mean = sum(logs) / len(qs)
    return [q * (mean - log).exp() for q, log in zip(qs, logs)]


def _oracle_unit(v: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    s = v.abs().amax()
    s_safe = torch.where((s > 0) & torch.isfinite(s), s, torch.ones_like(s))
    norm = s * (v / s_safe).norm()
    return v / torch.where(norm > eps, norm, torch.full_like(norm, eps))


class Reference:
    keys: tuple[str, ...] = ()

    def __init__(self, param: torch.Tensor):
        self.param = param.detach().double().clone()
        self.age = 0
        for key in self.keys:
            setattr(self, key, torch.zeros_like(self.param))

    @classmethod
    def from_param(cls, param: torch.Tensor, index: int = 0):
        return cls(param)

    def apply(self, direction: torch.Tensor, lr: float, weight_decay: float):
        self.param = self.param * (1.0 - lr * weight_decay) - lr * direction


class HB3AdamReference(Reference):
    keys = ("exp_avg", "exp_avg_sq")

    def step(self, grad, *, lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, count=None):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double()
        h1, o1 = coefficients(betas[0], self.age)
        h2, o2 = coefficients(betas[1], self.age)
        self.exp_avg = self.exp_avg * h1 + g * o1
        self.exp_avg_sq = self.exp_avg_sq * h2 + g.square() * o2
        self.apply(self.exp_avg / self.exp_avg_sq.sqrt().clamp_min(eps), lr, weight_decay)


class HB3RMSpropReference(Reference):
    keys = ("exp_avg_sq",)

    def step(self, grad, *, lr, betas=(0.9, 0.99), eps=1e-6, weight_decay=0.0, count=None):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double()
        h2, o2 = coefficients(betas[1], self.age)
        self.exp_avg_sq = self.exp_avg_sq * h2 + g.square() * o2
        self.apply(g / self.exp_avg_sq.sqrt().clamp_min(eps), lr, weight_decay)


class HB3LaPropReference(Reference):
    keys = ("exp_avg", "exp_avg_sq")

    def step(self, grad, *, lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, count=None):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double()
        h1, o1 = coefficients(betas[0], self.age)
        h2, o2 = coefficients(betas[1], self.age)
        self.exp_avg_sq = self.exp_avg_sq * h2 + g.square() * o2
        self.exp_avg = self.exp_avg * h1 + g / self.exp_avg_sq.sqrt().clamp_min(eps) * o1
        self.apply(self.exp_avg, lr, weight_decay)


def graft(magnitude: torch.Tensor, direction: torch.Tensor, floor: float = 1e-6) -> torch.Tensor:
    return direction * (magnitude.norm() / direction.norm().clamp_min(floor))


class HB3NAdamReference(Reference):
    keys = ("exp_avg", "exp_avg_sq")

    def __init__(self, param):
        super().__init__(param)
        self.mu_product = 1.0

    def step(
        self,
        grad,
        *,
        lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        momentum_decay=4e-3,
        decoupled_weight_decay=False,
        count=None,
    ):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double()
        if not decoupled_weight_decay:
            g = g + self.param * weight_decay
        mu = betas[0] * (1 - 0.5 * 0.96 ** (self.age * momentum_decay))
        mu_next = betas[0] * (1 - 0.5 * 0.96 ** ((self.age + 1) * momentum_decay))
        self.exp_avg = self.exp_avg * betas[0] + g * (1 - betas[0])
        h2, o2 = coefficients(betas[1], self.age)
        self.exp_avg_sq = self.exp_avg_sq * h2 + g.square() * o2
        self.mu_product *= mu
        denom = self.exp_avg_sq.sqrt().clamp_min(eps)
        update = g / denom * ((1 - mu) / (1 - self.mu_product)) + self.exp_avg / denom * (
            mu_next / (1 - self.mu_product * mu_next)
        )
        self.apply(update, lr, weight_decay if decoupled_weight_decay else 0.0)


class HB3AdEMAMixReference(Reference):
    keys = ("exp_avg_fast", "exp_avg_slow", "exp_avg_sq")

    def step(
        self,
        grad,
        *,
        lr,
        betas=(0.9, 0.999, 0.9999),
        eps=1e-8,
        weight_decay=0.0,
        alpha=2.0,
        beta3_warmup=None,
        alpha_warmup=None,
        count=None,
    ):
        if grad is None:
            return
        self.age += 1
        count = self.age if count is None else count
        g = grad.detach().double()
        b1, b2, b3 = betas
        if alpha_warmup and count < alpha_warmup:
            alpha = alpha * count / alpha_warmup
        if beta3_warmup and count < beta3_warmup:
            target = (1 - count / beta3_warmup) * half_life(b1) + count / beta3_warmup * half_life(b3)
            b3 = min(max(0.5 ** (1 / (target + 1)), 0.0), 1 - 1e-8)
        h1, o1 = coefficients(b1, self.age)
        h2, o2 = coefficients(b2, self.age)
        self.exp_avg_fast = self.exp_avg_fast * h1 + g * o1
        self.exp_avg_slow = self.exp_avg_slow * b3 + g * (1 - b3)
        self.exp_avg_sq = self.exp_avg_sq * h2 + g.square() * o2
        self.apply(
            (self.exp_avg_fast + alpha * self.exp_avg_slow) / self.exp_avg_sq.sqrt().clamp_min(eps), lr, weight_decay
        )


class HB3ADOPTReference(Reference):
    keys = ("exp_avg", "exp_avg_sq")

    def step(self, grad, *, lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, count=None):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double()
        if self.age == 1:
            self.exp_avg_sq = g.square()
            return
        h1, o1 = coefficients(betas[0], self.age - 1)
        self.exp_avg = self.exp_avg * h1 + g / self.exp_avg_sq.sqrt().clamp_min(eps) * o1
        self.apply(self.exp_avg, lr, weight_decay)
        h2, o2 = coefficients(betas[1], self.age)
        self.exp_avg_sq = self.exp_avg_sq * h2 + g.square() * o2


class HB3AdamCReference(HB3AdamReference):
    def step(self, grad, *, lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, count=None):
        self.max_lr = getattr(self, "max_lr", lr)
        super().step(grad, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay * lr / self.max_lr)


class HB3UnscaledAdamReference(Reference):
    keys = ("exp_avg", "exp_avg_sq")

    def step(self, grad, *, lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, count=None):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double()
        h1, o1 = coefficients(betas[0], self.age)
        h2, o2 = coefficients(betas[1], self.age)
        self.exp_avg_sq = self.exp_avg_sq * h2 + g.square() * o2
        denom = self.exp_avg_sq.sqrt().clamp_min(eps)
        self.exp_avg = self.exp_avg * h1 + g / denom * o1
        self.apply(self.exp_avg * denom, lr, weight_decay)


class HB3LaPropVariant(HB3LaPropReference):
    before = after = None

    def step(self, grad, *, lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, count=None):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double()
        if self.before:
            g = self.before(self, g, eps)
        h1, o1 = coefficients(betas[0], self.age)
        h2, o2 = coefficients(betas[1], self.age)
        self.exp_avg_sq = self.exp_avg_sq * h2 + g.square() * o2
        self.exp_avg = self.exp_avg * h1 + g / self.exp_avg_sq.sqrt().clamp_min(eps) * o1
        update = self.exp_avg
        if self.after:
            update = self.after(self, update, eps)
        self.apply(update, lr, weight_decay)


def orthogonal_to_param(reference, x, eps):
    w = reference.param
    return graft(x, x - w * ((w * x).sum() / ((w * w).sum() + eps)))


class HB3SignLaPropReference(HB3LaPropVariant):
    after = staticmethod(lambda reference, x, eps: graft(x, x.sign()))


class HB3OrthoLaPropReference(HB3LaPropVariant):
    before = staticmethod(orthogonal_to_param)


class HB3LaPropOrthoReference(HB3LaPropVariant):
    after = staticmethod(orthogonal_to_param)


class LionReference(Reference):
    keys = ("exp_avg",)

    def step(self, grad, *, lr, betas=(0.9, 0.99), weight_decay=0.0, count=None, **hyper):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double()
        self.apply((self.exp_avg * betas[0] + g * (1 - betas[0])).sign(), lr, weight_decay)
        self.exp_avg = self.exp_avg * betas[1] + g * (1 - betas[1])


class SignSGDReference(Reference):
    def step(self, grad, *, lr, weight_decay=0.0, count=None, **hyper):
        if grad is None:
            return
        self.age += 1
        self.apply(grad.detach().double().sign(), lr, weight_decay)


class MSAMReference(Reference):
    keys = ("z", "exp_avg")

    def __init__(self, param):
        super().__init__(param)
        self.z = self.param.clone()

    def step(self, grad, *, lr, beta=0.9, weight_decay=0.0, sam_step_size=0.1, count=None, **hyper):
        if grad is None:
            return
        self.age += 1
        count = self.age if count is None else count
        g = grad.detach().double()
        h1, o1 = coefficients(beta, count)
        self.exp_avg = self.exp_avg * h1 + g * o1
        self.z = self.z * (1 - weight_decay * lr) - lr * self.exp_avg
        self.param = self.z - self.exp_avg / self.exp_avg.norm().clamp_min(1e-8) * sam_step_size


class HB3HyperBallReference(HB3RMSpropReference):
    def __init__(self, param):
        super().__init__(param)
        self.init_norm = self.param.norm()

    def step(self, grad, *, lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, count=None):
        if grad is None or self.param.ndim < 2:
            return super().step(grad, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        self.age += 1
        g = grad.detach().double()
        h2, o2 = coefficients(betas[1], self.age)
        self.exp_avg_sq = self.exp_avg_sq * h2 + g.square() * o2
        u = g / self.exp_avg_sq.sqrt().clamp_min(eps) + self.param * weight_decay
        u = u / u.norm().clamp_min(1e-12)
        p = self.param - lr * u * self.init_norm
        self.param = p * (self.init_norm / p.norm().clamp_min(1e-12))


class HB3MuonLaPropReference(HB3LaPropVariant):
    @staticmethod
    def after(reference, x, eps):
        if x.ndim < 2:
            return x
        flat = x.flatten(1)
        return (_oracle_newton_schulz(flat) * max(1.0, flat.shape[0] / flat.shape[1]) ** 0.5).view_as(x)


class HB3ScionReference(Reference):
    keys = ("exp_avg",)

    @classmethod
    def from_param(cls, param, index=0):
        reference = cls(param)
        reference.index = index
        return reference

    def step(self, grad, *, lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, scale=1.0, count=None):
        if grad is None:
            return
        self.age += 1
        if self.age == 1:
            self.param = _oracle_scion_init(self.param, scale, self.index)
        g = grad.detach().double()
        self.exp_avg = self.exp_avg * betas[0] + g * (1 - betas[0])
        m = self.exp_avg
        if m.ndim >= 2:
            flat = m.flatten(1)
            factor = (
                math.sqrt(m.shape[0] / max(m.shape[1], 1)) / max(math.prod(m.shape[2:]), 1)
                if m.ndim in (3, 4)
                else math.sqrt(m.shape[0] / max(flat.shape[1], 1))
            )
            direction = _oracle_newton_schulz(flat).view_as(m) * factor
        elif m.ndim == 1:
            direction = m / m.square().mean().sqrt().clamp_min(1e-8)
        else:
            direction = m / m.abs().clamp_min(1e-8)
        self.apply(direction * scale, lr, weight_decay)


class HB3EmaReference(Reference):
    keys = ("exp_avg",)

    def step(self, grad, *, lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, count=None):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double()
        self.exp_avg = self.exp_avg * betas[0] + g * (1 - betas[0])
        self.apply(g + self.exp_avg, lr, weight_decay)


class HB3PSGDReference:
    sqrt = False

    def __init__(self, param):
        self.param = param.detach().double().clone()
        self.age = 0
        self.exp_avg = torch.zeros_like(self.param)
        self.q, self.lb, self.cumulative = None, None, 0.0

    @classmethod
    def from_param(cls, param, index=0):
        return cls(param)

    def seed(self, g, group):
        shape = tuple(g.shape) or (1,)
        scale = _oracle_kron_scale(g) ** (1 / len(shape))
        self.q = [
            scale
            * (torch.ones(n, dtype=g.dtype, device=g.device) if diag else torch.eye(n, dtype=g.dtype, device=g.device))
            for n, diag in zip(shape, _oracle_kron_diag(shape, group))
        ]
        self.lb = [torch.zeros((), dtype=torch.float64, device=g.device) for _ in shape]

    def whiten(self, g, group):
        k = len(self.q)
        g = g.reshape(tuple(g.shape) or (1,))
        V = _oracle_hash_normal(g, self.age)
        H = g + (group["dampening"] + torch.finfo(torch.float32).eps * g.abs()) * V
        qs = _oracle_balance_factors(self.q)
        A, B = H, V
        for i, q in enumerate(qs):
            if q.ndim == 1:
                shape = [1] * k
                shape[i] = -1
                A, B = A * q.view(shape), B / q.view(shape)
            else:
                A = (A.movedim(i, -1) @ q.T).movedim(-1, i)
                moved = B.movedim(i, -1)
                B = (
                    torch.linalg.solve_triangular(q, moved.reshape(-1, q.shape[0]), upper=True, left=False)
                    .view(moved.shape)
                    .movedim(-1, i)
                )
        tiny = torch.finfo(g.dtype).tiny
        new = []
        for i, q in enumerate(qs):
            Ai, Bi = A.movedim(i, -1).reshape(-1, q.shape[0]), B.movedim(i, -1).reshape(-1, q.shape[0])
            if q.ndim == 1:
                term1, term2 = Ai.square().sum(0), Bi.square().sum(0)
                ell = (term1 + term2).amax()
            else:
                term1, term2 = Ai.T @ Ai, Bi.T @ Bi
                ell = _oracle_max_eigenvalue(term1 + term2, group["precond_update_power_iterations"])
            ell = torch.maximum(ell, self.lb[i] + (ell - self.lb[i]) * (1 - group["lower_bound_beta"]))
            self.lb[i] = ell
            denom = ell.clamp_min(tiny)
            if q.ndim == 1:
                new.append(q - q * (term1 - term2) / denom * group["precond_lr"])
            else:
                new.append(q - (term1 - term2).triu() @ q / denom * group["precond_lr"])
        self.q = new

    def precondition(self, u):
        k = len(self.q)
        u = u.reshape(tuple(u.shape) or (1,))
        for i, q in enumerate(self.q):
            if q.ndim == 1:
                shape = [1] * k
                shape[i] = -1
                u = u * (q if self.sqrt else q.square()).view(shape)
            else:
                op = q.T if self.sqrt else (q.T @ q)
                u = (u.movedim(i, -1) @ op).movedim(-1, i)
        return u

    def step(self, grad, *, lr, betas=(0.9, 0.999), weight_decay=0.0, count=None, **group):
        group = {
            **dict(
                dampening=1e-9,
                lower_bound_beta=0.9,
                precond_lr=0.1,
                precond_update_power_iterations=2,
                max_size_triangular=2048,
                min_ndim_triangular=2,
                memory_save_mode=None,
                max_prob=1.0,
                min_prob=0.03,
                decay=0.999,
                flat_start=1000.0,
                delayed=False,
                momentum_into_precond_update=True,
            ),
            **group,
        }
        if grad is None:
            return
        self.age += 1
        prob = max(
            group["min_prob"], group["max_prob"] * group["decay"] ** max((count or self.age) - group["flat_start"], 0)
        )
        before, self.cumulative = self.cumulative, self.cumulative + prob
        tick = int(self.cumulative) > int(before)
        g = grad.detach().double()
        if self.q is None:
            self.seed(g, group)
        self.exp_avg = self.exp_avg * betas[0] + g * (1 - betas[0])
        source = self.exp_avg if group["momentum_into_precond_update"] else g
        if tick and not group["delayed"]:
            self.whiten(source, group)
        update = self.precondition(self.exp_avg).view_as(self.param)
        if tick and group["delayed"]:
            self.whiten(source, group)
        x = update / 1.5
        tanh = x.tanh()
        update = ((x.abs().log1p().copysign(tanh) * 0.1 + tanh * 0.9) * 1.5).clamp(-2, 2)
        self.param = self.param * (1 - lr * weight_decay) - lr * update


class HB3PROReference(HB3PSGDReference):
    def whiten(self, g, group):
        k = len(self.q)
        g = g.reshape(tuple(g.shape) or (1,))
        qs = _oracle_balance_factors(self.q)
        probe = g + (group["dampening"] + torch.finfo(torch.float32).eps * g.abs()) * _oracle_hash_normal(g, self.age)
        pg = probe
        for i, q in enumerate(qs):
            if q.ndim == 1:
                shape = [1] * k
                shape[i] = -1
                pg = pg * q.square().view(shape)
            else:
                pg = (pg.movedim(i, -1) @ (q.T @ q)).movedim(-1, i)
        total = g.numel()
        tiny = torch.finfo(g.dtype).tiny
        new = []
        for i, q in enumerate(qs):
            flat = pg.movedim(i, -1).reshape(-1, q.shape[0])
            if q.ndim == 1:
                cov = flat.square().sum(0)
                target = total / q.numel()
                ell = cov.amax() + target
                ell = torch.maximum(ell, self.lb[i] + (ell - self.lb[i]) * (1 - group["lower_bound_beta"]))
                self.lb[i] = ell
                new.append(q - q * (cov - target) / ell.clamp_min(tiny) * group["precond_lr"])
                continue
            cov = flat.T @ flat
            target = total / q.shape[0]
            ell = _oracle_max_eigenvalue(cov, group["precond_update_power_iterations"]) + target
            ell = torch.maximum(ell, self.lb[i] + (ell - self.lb[i]) * (1 - group["lower_bound_beta"]))
            self.lb[i] = ell
            q = q - (cov @ q - target * q) / ell.clamp_min(tiny) * group["precond_lr"]
            r = (q.T - q).contiguous()
            r = r / (
                _oracle_max_singular_value(r, group["precond_update_power_iterations"])
                + torch.finfo(torch.float64).smallest_normal
            )
            rq, rrq = r @ q, r @ (r @ q)
            c1, c2 = rq.diagonal().sum(), rrq.diagonal().sum()
            c2_safe = torch.where(c2 < 0, c2, -torch.ones_like(c2))
            a = torch.where(c2 < 0, (-c1 / c2_safe).clamp(0, 0.5), torch.full_like(c1, 0.5))
            new.append(q + a * rq + (0.5 * a * a) * rrq)
        self.q = new


class HB3QSGDReference(HB3PROReference):
    sqrt = True


class HB3LRAReference:
    def __init__(self, param, param_count=None, rank=None):
        self.param = param.detach().double().clone()
        self.age = 0
        self.exp_avg = torch.zeros_like(self.param)
        self.U = self.V = self.d = None
        self.cumulative, self.precond_step = 0.0, -1

    @classmethod
    def from_param(cls, param, index=0):
        return cls(param)

    def step(self, grad, *, lr, beta=0.9, eps=1e-8, weight_decay=0.0, rank=None, param_count=None, count=None, **group):
        group = {
            **dict(
                dampening=1e-9,
                precond_lr=0.1,
                max_prob=1.0,
                min_prob=0.03,
                decay=0.999,
                flat_start=1000.0,
                delayed=False,
                momentum_into_precond_update=True,
            ),
            **group,
        }
        rank, param_count = getattr(self, "rank", rank), getattr(self, "param_count", param_count)
        count = self.age + 1 if count is None else count
        prob = max(group["min_prob"], group["max_prob"] * group["decay"] ** max(count - group["flat_start"], 0))
        before, self.cumulative = self.cumulative, self.cumulative + prob
        tick = int(self.cumulative) > int(before)
        if tick:
            self.precond_step += 1
        precond_u = bool(self.precond_step % 2)
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double().flatten()
        if self.U is None:
            rank = max(1, round(math.log2(param_count))) if rank is None else rank
            scale = (param_count * (rank + 10)) ** -0.5
            self.U = _oracle_hash_normal(torch.empty(g.numel(), rank, dtype=g.dtype, device=g.device), 1) * scale
            self.V = _oracle_hash_normal(torch.empty(g.numel(), rank, dtype=g.dtype, device=g.device), 2) * scale
            self.d = torch.full_like(g, _oracle_kron_scale(g))
        self.exp_avg = self.exp_avg * beta + g.view_as(self.param) * (1 - beta)
        m = self.exp_avg.flatten()
        source = m if group["momentum_into_precond_update"] else g
        if tick and not group["delayed"]:
            self.update(source, group, eps, precond_u)
        new = self.d * m + self.U @ (self.V.T @ (self.d * m))
        update = self.d * (new + self.V @ (self.U.T @ new))
        if tick and group["delayed"]:
            self.update(source, group, eps, precond_u)
        x = update.view_as(self.param) / 1.5
        tanh = x.tanh()
        update = ((x.abs().log1p().copysign(tanh) * 0.1 + tanh * 0.9) * 1.5).clamp(-2, 2)
        self.param = self.param * (1 - lr * weight_decay) - lr * update

    def update(self, g, group, eps, precond_u):
        U, V, d = self.U, self.V, self.d
        u_sq, v_sq = U.square().sum(), V.square().sum()
        valid = bool((u_sq > 0) & (v_sq > 0) & torch.isfinite(u_sq) & torch.isfinite(v_sq))
        balance = (u_sq / v_sq) ** 0.25 if valid else torch.ones_like(u_sq)
        if not (torch.isfinite(balance) and balance > 1e-6):
            balance = torch.ones_like(balance)
        U, V = U / balance, V * balance
        v = _oracle_hash_normal(g, self.age)
        h = g + (group["dampening"] + torch.finfo(torch.float32).eps * g.abs()) * v
        qh = d * h + U @ (V.T @ (d * h))
        ph = qh + V @ (U.T @ qh)
        ipvtu = torch.eye(U.shape[1], dtype=g.dtype, device=g.device) + V.T @ U
        lu, pivots = torch.linalg.lu_factor(ipvtu)
        d_safe = torch.where(d.abs() >= eps, d, torch.where(d >= 0, torch.full_like(d, eps), torch.full_like(d, -eps)))
        invqtv = v / d_safe
        invqtv = invqtv - V @ torch.linalg.lu_solve(lu, pivots, (U.T @ invqtv).view(-1, 1), adjoint=True).flatten()
        invpv = U @ torch.linalg.lu_solve(lu, pivots, (V.T @ invqtv).view(-1, 1)).flatten()
        inverse = invqtv - invpv
        nabla = d.square() * ph * h - v * inverse
        a0, a1, b0, b1 = d * ph, v, inverse / d_safe, h
        index = ((a0.square() + a1.square()) * (b0.square() + b1.square())).argmax()
        a = a0[index].square() + a1[index].square()
        b = b0[index].square() + b1[index].square()
        step = group["precond_lr"] / (a * b).sqrt().clamp_min(eps)
        self.d = d - step * nabla
        a, b = qh, invqtv
        factor = V if precond_u else U
        atv, btv = factor.T @ a, factor.T @ b
        atvvt, btvvt = factor @ atv, factor @ btv
        precond_step = group["precond_lr"] / (a.norm() * atvvt.norm() + b.norm() * btvvt.norm()).clamp_min(eps)
        if precond_u:
            a, b = a[:, None] * (atv @ ipvtu)[None, :], b[:, None] * (btv @ ipvtu)[None, :]
            self.U, self.V = U + precond_step * (b - a), V
        else:
            a, b = (a + V @ atv)[:, None] * atv[None, :], (b + V @ btv)[:, None] * btv[None, :]
            self.U, self.V = U, V + precond_step * (b - a)


class HB3LATHERReference(HB3PSGDReference):
    def __init__(self, param):
        super().__init__(param)
        self.basis, self.m, self.v = None, None, None

    def step(self, grad, *, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, count=None, **group):
        group = {
            **dict(
                dampening=1e-9,
                lower_bound_beta=0.9,
                precond_lr=0.1,
                precond_update_power_iterations=2,
                max_size_triangular=2048,
                min_ndim_triangular=2,
                memory_save_mode=None,
                max_prob=1.0,
                min_prob=0.03,
                decay=0.999,
                flat_start=1000.0,
                momentum_into_precond_update=True,
            ),
            **group,
        }
        if grad is None:
            return
        self.age += 1
        prob = max(
            group["min_prob"], group["max_prob"] * group["decay"] ** max((count or self.age) - group["flat_start"], 0)
        )
        before, self.cumulative = self.cumulative, self.cumulative + prob
        tick = int(self.cumulative) > int(before)
        g = grad.detach().double()
        if self.q is None:
            self.seed(g, group)
            self.basis = [
                None
                if q.ndim < 2
                else torch.linalg.eigh(
                    q.T @ q / (q.T @ q).abs().amax().clamp_min(1e-300)
                    + 1e-30 * torch.eye(q.shape[0], dtype=q.dtype, device=q.device)
                ).eigenvectors.flip(-1)
                for q in self.q
            ]
            self.m, self.v = torch.zeros_like(g), torch.zeros_like(g)
            return
        projected = g
        for i, b in enumerate(self.basis):
            if b is not None:
                projected = (projected.movedim(i, -1) @ b).movedim(-1, i)
        h1, o1 = coefficients(betas[0], self.age - 1)
        h2, o2 = coefficients(betas[1], self.age - 1)
        self.m = self.m * h1 + projected * o1
        self.v = self.v * h2 + projected.square() * o2
        update = self.m / self.v.sqrt().clamp_min(eps)
        for i, b in enumerate(self.basis):
            if b is not None:
                update = (update.movedim(i, -1) @ b.T).movedim(-1, i)
        x = update / 1.5
        tanh = x.tanh()
        clipped = ((x.abs().log1p().copysign(tanh) * 0.1 + tanh * 0.9) * 1.5).clamp(-2, 2)
        self.param = self.param * (1 - lr * weight_decay) - lr * clipped
        if tick:
            source = self.m
            if group["momentum_into_precond_update"]:
                for i, b in enumerate(self.basis):
                    if b is not None:
                        source = (source.movedim(i, -1) @ b.T).movedim(-1, i)
            else:
                source = g
            self.whiten(source, group)
            for i, (q, old) in enumerate(zip(self.q, self.basis)):
                if old is None:
                    continue
                new = HB3SOAPReference.refine(q.T @ q, old, eps)
                turn = old.T @ new
                self.m = (self.m.movedim(i, -1) @ turn).movedim(-1, i)
                self.v = (self.v.movedim(i, -1) @ turn.square()).movedim(-1, i).clamp_min(0)
                self.basis[i] = new


class HB3SUDSReference(Reference):
    keys = ("exp_avg", "exp_avg_sq")

    def __init__(self, param):
        super().__init__(param)
        self.exp_avg, self.exp_avg_sq = self.exp_avg.flatten(), self.exp_avg_sq.flatten()
        self.fisher = None

    def step(self, grad, *, lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, precond_lr=1e-2, count=None):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double().flatten()
        if self.age == 1:
            self.fisher = _oracle_unit(g, 1e-8)
            return
        v = self.fisher
        e1 = torch.zeros_like(v)
        e1[0] = 1.0
        w = _oracle_unit(e1 - _oracle_unit(v, 1e-12), 1e-12)
        rotated = g - 2.0 * (g @ w) * w
        h1, o1 = coefficients(betas[0], self.age - 1)
        h2, o2 = coefficients(betas[1], self.age - 1)
        self.exp_avg = self.exp_avg * h1 + rotated * o1
        self.exp_avg_sq = self.exp_avg_sq * h2 + rotated.square() * o2
        update = self.exp_avg / self.exp_avg_sq.sqrt().clamp_min(eps)
        update = update - 2.0 * (update @ w) * w
        gv = g @ v
        v = v + precond_lr * (gv * g - (gv * gv) * v)
        self.fisher = _oracle_unit(v, 1e-12)
        self.apply(update.view_as(self.param), lr, weight_decay)


class HB3SGDReference(Reference):
    keys = ("momentum",)

    def step(self, grad, *, lr, beta=0.9, weight_decay=0.0, count=None):
        if grad is None:
            return
        self.age += 1
        self.momentum = self.momentum * beta + grad.detach().double()
        self.apply(self.momentum, lr, weight_decay)


class HB32Reference:
    """HB 3.2.0 itself (references/hb32, importable as `heavyball32`), stepped eagerly in fp64."""

    optimizer = "MuonAdamW"

    def __init__(self, param):
        import heavyball32
        import heavyball32.utils

        heavyball32.utils.compile_mode = None
        self.leaf = torch.nn.Parameter(param.detach().double().clone())
        self.opt = getattr(heavyball32, self.optimizer)([self.leaf], lr=0.0)
        self.age = 0

    @classmethod
    def from_param(cls, param, index=0):
        return cls(param)

    @property
    def param(self):
        return self.leaf.detach()

    def step(self, grad, *, lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, count=None):
        if grad is None:
            return
        self.age += 1
        group = self.opt.param_groups[0]
        group["lr"], group["betas"], group["eps"], group["weight_decay"] = lr, tuple(betas), eps, weight_decay
        self.leaf.grad = grad.detach().double().clone()
        self.opt.step()
        self.leaf.grad = None


def muon_reference(vector):
    class Dispatch:
        @staticmethod
        def from_param(param, index=0):
            return HB32Reference(param) if param.ndim >= 2 else vector(param)

    return Dispatch


class HB3SFReference(Reference):
    keys = ("z", "exp_avg_sq")

    def __init__(self, param):
        super().__init__(param)
        self.z = self.param.clone()
        self.weight_sum = 0.0

    def step(self, grad, *, lr, betas=(0.9, 0.99), eps=1e-6, weight_decay=0.0, r=0.0, weight_lr_power=2.0, count=None):
        count = self.age + 1 if count is None else count
        weight = abs(lr) ** weight_lr_power * max(count, 1) ** r
        self.weight_sum += weight
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double()
        h2, o2 = coefficients(betas[1], count)
        self.exp_avg_sq = self.exp_avg_sq * h2 + g.square() * o2
        u = g / self.exp_avg_sq.sqrt().clamp_min(eps) + self.param * weight_decay
        ckp1 = weight / self.weight_sum
        self.param = self.param + ckp1 * (self.z - self.param) + u * (lr * (betas[0] * (1 - ckp1)) - lr)
        self.z = self.z - lr * u


class HB3MSAMReference(Reference):
    keys = ("z", "exp_avg", "exp_avg_sq")

    def __init__(self, param):
        super().__init__(param)
        self.z = self.param.clone()

    def step(self, grad, *, lr, betas=(0.9, 0.99), eps=1e-6, weight_decay=0.0, sam_step_size=0.1, count=None):
        if grad is None:
            return
        self.age += 1
        count = self.age if count is None else count
        g = grad.detach().double()
        h1, o1 = coefficients(betas[0], count)
        h2, o2 = coefficients(betas[1], count)
        self.exp_avg_sq = self.exp_avg_sq * h2 + g.square() * o2
        self.exp_avg = self.exp_avg * h1 + g / self.exp_avg_sq.sqrt().clamp_min(eps) * o1
        self.z = self.z * (1 - weight_decay * lr) - lr * self.exp_avg
        self.param = self.z - self.exp_avg / self.exp_avg.norm().clamp_min(1e-8) * sam_step_size


class HB3SOAPReference:
    inner = "adam"
    kl = False
    transport_rms = False
    kl_pinv = False

    def __init__(self, param):
        self.param = param.detach().double().clone()
        self.age = 0
        self.left = self.right = self.ql = self.qr = None
        self.state = {}

    @classmethod
    def from_param(cls, param, index=0):
        return cls(param)

    @staticmethod
    def basis(gg):
        s = gg.abs().amax()
        s_safe = torch.where((s > 0) & torch.isfinite(s), s, torch.ones_like(s))
        return torch.linalg.eigh(
            gg / s_safe + 1e-30 * torch.eye(gg.shape[0], dtype=gg.dtype, device=gg.device)
        ).eigenvectors.flip(-1)

    @staticmethod
    def refine(gg, q, floor):
        power = gg @ q
        quotient = (q * power).sum(0)
        noise = min(64 * q.shape[0] * torch.finfo(gg.dtype).eps, 0.125)
        magnitude = quotient.abs().amax().clamp_min(torch.finfo(gg.dtype).tiny)
        lift = max(floor, noise) * magnitude
        work = power + lift * q
        sort_key = torch.where(quotient.abs() > lift, quotient, torch.zeros_like(quotient))
        order = torch.argsort(sort_key, descending=True, stable=True)
        basis_q, triangular = torch.linalg.qr(work[:, order])
        signs = triangular.diagonal().sign()
        return (basis_q * torch.where(signs != 0, signs, torch.ones_like(signs)))[:, torch.argsort(order)]

    def project(self, x, back=False):
        if back:
            x = x if self.ql is None else self.ql @ x
            return x if self.qr is None else x @ self.qr.T
        x = x if self.ql is None else self.ql.T @ x
        return x if self.qr is None else x @ self.qr

    def outer(self, g, eps):
        if not self.kl or (self.ql is None and self.qr is None):
            return g @ g.T, g.T @ g

        def weights(q, gg, n):
            eig = (q.T @ gg @ q).diagonal()
            if self.kl_pinv:
                safe = torch.where(eig > eps, eig, torch.ones_like(eig))
                inv = torch.where(eig > eps, safe.reciprocal(), torch.zeros_like(eig))
            else:
                inv = eig.clamp_min(eps).reciprocal()
            return inv / n

        left = (
            g @ g.T
            if self.qr is None
            else (g @ self.qr) @ (weights(self.qr, self.right, g.shape[1])[:, None] * (g @ self.qr).T)
        )
        right = (
            g.T @ g
            if self.ql is None
            else (self.ql.T @ g).T @ (weights(self.ql, self.left, g.shape[0])[:, None] * (self.ql.T @ g))
        )
        return left, right

    def inner_step(self, gp, count, betas, eps, **hyper):
        s = self.state
        if self.inner == "adam":
            h1, o1 = coefficients(betas[0], count)
            h2, o2 = coefficients(betas[1], count)
            s["exp_avg"] = s["exp_avg"] * h1 + gp * o1
            s["exp_avg_sq"] = s["exp_avg_sq"] * h2 + gp.square() * o2
            return s["exp_avg"] / s["exp_avg_sq"].sqrt().clamp_min(eps)
        if self.inner == "laprop":
            h1, o1 = coefficients(betas[0], count)
            h2, o2 = coefficients(betas[1], count)
            s["exp_avg_sq"] = s["exp_avg_sq"] * h2 + gp.square() * o2
            s["exp_avg"] = s["exp_avg"] * h1 + gp / s["exp_avg_sq"].sqrt().clamp_min(eps) * o1
            return s["exp_avg"]
        if self.inner == "nadam":
            md = hyper.get("momentum_decay", 4e-3)
            mu = betas[0] * (1 - 0.5 * 0.96 ** (count * md))
            mu_next = betas[0] * (1 - 0.5 * 0.96 ** ((count + 1) * md))
            s["exp_avg"] = s["exp_avg"] * betas[0] + gp * (1 - betas[0])
            h2, o2 = coefficients(betas[1], count)
            s["exp_avg_sq"] = s["exp_avg_sq"] * h2 + gp.square() * o2
            s["mu_product"] = s.get("mu_product", 1.0) * mu
            denom = s["exp_avg_sq"].sqrt().clamp_min(eps)
            return gp / denom * ((1 - mu) / (1 - s["mu_product"])) + s["exp_avg"] / denom * (
                mu_next / (1 - s["mu_product"] * mu_next)
            )
        if self.inner == "ademamix":
            b1, b2, b3 = betas
            alpha = hyper.get("alpha", 2.0)
            h1, o1 = coefficients(b1, count)
            h2, o2 = coefficients(b2, count)
            s["exp_avg_fast"] = s["exp_avg_fast"] * h1 + gp * o1
            s["exp_avg_slow"] = s["exp_avg_slow"] * b3 + gp * (1 - b3)
            s["exp_avg_sq"] = s["exp_avg_sq"] * h2 + gp.square() * o2
            return (s["exp_avg_fast"] + alpha * s["exp_avg_slow"]) / s["exp_avg_sq"].sqrt().clamp_min(eps)
        raise ValueError(self.inner)

    def step(
        self,
        grad,
        *,
        lr,
        betas=(0.9, 0.95),
        shampoo_beta=0.95,
        eps=1e-8,
        weight_decay=0.0,
        precondition_frequency=2,
        max_precond_dim=2048,
        count=None,
        **hyper,
    ):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double().flatten(1)
        rows, cols = g.shape
        if self.age == 1:
            if 1 < rows <= max_precond_dim:
                self.left, self.ql = g @ g.T, self.basis(g @ g.T)
            if 1 < cols <= max_precond_dim:
                self.right, self.qr = g.T @ g, self.basis(g.T @ g)
            for key in ("exp_avg", "exp_avg_sq", "exp_avg_fast", "exp_avg_slow"):
                self.state[key] = torch.zeros_like(g)
            return
        update = self.project(self.inner_step(self.project(g), self.age - 1, betas, eps, **hyper), back=True)
        self.param = self.param * (1 - lr * weight_decay) - lr * update.view_as(self.param)
        ws = (1 - shampoo_beta) / (1 - shampoo_beta**self.age)
        left, right = self.outer(g, eps)
        if self.left is not None:
            self.left = self.left + ws * (left - self.left)
        if self.right is not None:
            self.right = self.right + ws * (right - self.right)
        if (self.age if count is None else count) % precondition_frequency == 0:
            for side in ("left", "right"):
                q_name = "ql" if side == "left" else "qr"
                old = getattr(self, q_name)
                if old is None:
                    continue
                new = self.refine(getattr(self, side), old, eps)
                turn = old.T @ new
                for key in ("exp_avg", "exp_avg_fast", "exp_avg_slow"):
                    m = self.state[key]
                    self.state[key] = turn.T @ m if side == "left" else m @ turn
                if self.transport_rms:
                    v = self.state["exp_avg_sq"]
                    self.state["exp_avg_sq"] = (turn.T.square() @ v if side == "left" else v @ turn.square()).clamp_min(
                        0
                    )
                setattr(self, q_name, new)


class HB3KLShampooReference(HB3SOAPReference):
    kl = True

    def step(
        self,
        grad,
        *,
        lr,
        betas=(0.9, 0.95),
        shampoo_beta=0.95,
        eps=1e-8,
        weight_decay=0.0,
        precondition_frequency=2,
        max_precond_dim=2048,
        count=None,
        **hyper,
    ):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double().flatten(1)
        rows, cols = g.shape
        if self.age == 1:
            if 1 < rows <= max_precond_dim:
                self.left, self.ql = g @ g.T, self.basis(g @ g.T)
            if 1 < cols <= max_precond_dim:
                self.right, self.qr = g.T @ g, self.basis(g.T @ g)
            self.state["exp_avg"] = torch.zeros_like(g)
            return
        m = self.state["exp_avg"] = self.state["exp_avg"] * betas[0] + g * (1 - betas[0])
        out = self.project(m)
        if self.ql is not None:
            out = (self.ql.T @ self.left @ self.ql).diagonal().clamp_min(eps).rsqrt()[:, None] * out
        if self.qr is not None:
            out = out * (self.qr.T @ self.right @ self.qr).diagonal().clamp_min(eps).rsqrt()[None, :]
        update = self.project(out, back=True)
        self.param = self.param * (1 - lr * weight_decay) - lr * update.view_as(self.param)
        ws = (1 - shampoo_beta) / (1 - shampoo_beta**self.age)
        left, right = self.outer(g, eps)
        if self.left is not None:
            self.left = self.left + ws * (left - self.left)
        if self.right is not None:
            self.right = self.right + ws * (right - self.right)
        if (self.age if count is None else count) % precondition_frequency == 0:
            if self.ql is not None:
                self.ql = self.refine(self.left, self.ql, eps)
            if self.qr is not None:
                self.qr = self.refine(self.right, self.qr, eps)
        if self.left is not None and self.right is not None:
            lmax, rmax = self.left.abs().amax(), self.right.abs().amax()
            if lmax > 0 and rmax > 0 and torch.isfinite(lmax) and torch.isfinite(rmax):
                logs = [lmax.log(), rmax.log()]
                mean = (logs[0] + logs[1]) / 2
                self.left, self.right = self.left * (mean - logs[0]).exp(), self.right * (mean - logs[1]).exp()


class HB3DecoupledNAdamReference(HB3NAdamReference):
    def step(self, grad, **hyper):
        super().step(grad, **{**hyper, "decoupled_weight_decay": True})


class HB3SGDEmaReference(Reference):
    keys = ("exp_avg",)

    def step(self, grad, *, lr, betas=(0.9, 0.95), weight_decay=0.0, count=None, **hyper):
        if grad is None:
            return
        self.age += 1
        self.exp_avg = self.exp_avg * betas[0] + grad.detach().double() * (1 - betas[0])
        self.apply(self.exp_avg, lr, weight_decay)


def soap_reference(inner="adam", kl=False, transport_rms=False, kl_pinv=False, shampoo=False):
    matrix = type(
        "SOAPRef",
        (HB3KLShampooReference if shampoo else HB3SOAPReference,),
        {"inner": inner, "kl": kl or shampoo, "transport_rms": transport_rms, "kl_pinv": kl_pinv},
    )
    vectors = {
        "adam": HB3AdamReference,
        "laprop": HB3LaPropReference,
        "nadam": HB3DecoupledNAdamReference,
        "ademamix": HB3AdEMAMixReference,
    }

    class Dispatch:
        @staticmethod
        def from_param(param, index=0):
            if param.ndim >= 2:
                return matrix(param)
            return (HB3SGDEmaReference if shampoo else vectors[inner])(param)

    return Dispatch


SOAPReference = soap_reference()


class ConvexEmaReference(Reference):
    keys = ("exp_avg",)

    def step(self, grad, *, lr, betas=(0.95, 0.95), weight_decay=0.0, count=None, **hyper):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double()
        self.exp_avg = self.exp_avg.lerp(g, 1 - betas[0])
        self.apply(g.lerp(self.exp_avg, betas[0]), lr, weight_decay)


class AdaMuonReference(Reference):
    keys = ("momentum", "rms")

    def step(self, grad, *, lr, betas=(0.95, 0.95), eps=1e-8, weight_decay=0.01, nesterov=True, count=None):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double()
        self.momentum = self.momentum * betas[0] + g
        m = g + self.momentum * betas[0] if nesterov else self.momentum
        o = _oracle_newton_schulz(m.flatten(1).sign())
        rms = self.rms.flatten(1) * betas[1] + o.square() * (1 - betas[1])
        self.rms = rms.view_as(self.param)
        out = o / rms.sqrt().clamp_min(eps)
        self.apply((out * (0.2 * o.numel() ** 0.5 / out.norm().clamp_min(eps))).view_as(self.param), lr, weight_decay)


class NorMuonReference(Reference):
    keys = ("exp_avg", "row_ms")

    def __init__(self, param):
        super().__init__(param)
        self.row_ms = self.param.new_zeros((self.param.flatten(1).shape[0], 1), dtype=torch.float64)

    def step(self, grad, *, lr, betas=(0.95, 0.95), eps=1e-10, weight_decay=0.0, count=None):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double()
        self.exp_avg = self.exp_avg.lerp(g, 1 - betas[0])
        o = _oracle_newton_schulz(g.flatten(1).lerp(self.exp_avg.flatten(1), betas[0]))
        self.row_ms = self.row_ms.lerp(o.square().mean(-1, keepdim=True), 1 - betas[1])
        out = o / self.row_ms.sqrt().clamp_min(eps)
        out = out * (o.norm() / out.norm().clamp_min(eps)) * max(1.0, o.shape[0] / o.shape[1]) ** 0.5
        self.apply(out.view_as(self.param), lr, weight_decay)


class PolarGradReference(Reference):
    keys = ("exp_avg",)

    def step(self, grad, *, lr, betas=(0.95, 0.99), weight_decay=0.0, count=None):
        if grad is None:
            return
        self.age += 1
        self.exp_avg = self.exp_avg.lerp(grad.detach().double(), 1 - betas[0])
        m = self.exp_avg.flatten(1)
        u = _oracle_newton_schulz(m)
        self.apply((u * (m * u).sum()).view_as(self.param), lr, weight_decay)


class AuroraReference(Reference):
    keys = ("exp_avg",)

    def step(
        self, grad, *, lr, betas=(0.95, 0.99), eps=1e-7, weight_decay=0.025, pp_iterations=2, pp_beta=0.5, count=None
    ):
        if grad is None:
            return
        self.age += 1
        self.exp_avg = self.exp_avg.lerp(grad.detach().double(), 1 - betas[0])
        flat = grad.detach().double().flatten(1).lerp(self.exp_avg.flatten(1), betas[0])
        rows, cols = flat.shape
        if rows <= cols:
            out = _oracle_newton_schulz(flat)
        else:
            scale = 1.0 / flat.norm(dim=-1, keepdim=True).clamp_min(eps)
            for k in range(pp_iterations):
                out = _oracle_newton_schulz(scale * flat)
                if k < pp_iterations - 1:
                    row_sq = out.square().sum(-1, keepdim=True).clamp_min(eps * eps)
                    scale = scale * ((cols / rows) / row_sq).pow(pp_beta)
        self.apply((out * max(1.0, rows / cols) ** 0.5).view_as(self.param), lr, weight_decay)


class ObliqueReference(Reference):
    keys = ("exp_avg", "exp_avg_sq")

    def step(self, grad, *, lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, count=None):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double()
        h1, o1 = coefficients(betas[0], self.age)
        h2, o2 = coefficients(betas[1], self.age)
        self.exp_avg = self.exp_avg * h1 + g * o1
        self.exp_avg_sq = self.exp_avg_sq * h2 + g.square() * o2
        p = self.param.flatten(1)
        v = (self.exp_avg / self.exp_avg_sq.sqrt().clamp_min(eps)).flatten(1)
        tangent = v - p * ((p * v).sum(0, keepdim=True) / (p * p).sum(0, keepdim=True).clamp_min(eps))
        moved = p * (1.0 - lr * weight_decay) - lr * tangent
        self.param = (moved / moved.norm(dim=0, keepdim=True).clamp_min(eps)).view_as(self.param)


class SpelReference(Reference):
    keys = ("exp_avg",)

    def step(self, grad, *, lr, betas=(0.95, 0.999), weight_decay=0.1, eps=1e-8, count=None):
        if grad is None:
            return
        self.age += 1
        self.exp_avg = self.exp_avg.lerp(grad.detach().double(), 1 - betas[0])
        moved = self.param * (1.0 - lr * weight_decay) - lr * _oracle_newton_schulz(self.exp_avg.flatten(1)).view_as(
            self.param
        )
        self.param = _oracle_newton_schulz(moved.flatten(1)).view_as(self.param)


class ShampooVectorReference(HB3AdamReference):
    def step(self, grad, **hyper):
        hyper = {key: value for key, value in hyper.items() if key not in ("precondition_frequency", "max_precond_dim")}
        super().step(grad, **hyper)


class ShampooReference(Reference):
    keys = ("momentum",)
    sides = ("left", "right")

    def __init__(self, param):
        super().__init__(param)
        for side in self.sides:
            setattr(self, side, None)
            setattr(self, side + "op", None)

    def step(
        self,
        grad,
        *,
        lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        precondition_frequency=10,
        max_precond_dim=2048,
        count=None,
    ):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double().flatten(1)
        if self.leftop is None and self.rightop is None and self.age == 1:
            for side, size in zip(self.sides, g.shape):
                if 1 < size <= max_precond_dim:
                    setattr(self, side, g.new_zeros(size, size, dtype=torch.float64))
                    setattr(self, side + "op", g.new_zeros(size, size, dtype=torch.float64))
        m = self.momentum.flatten(1) * betas[0] + g
        self.momentum = m.view_as(self.param)
        out = m
        tick = (self.age if count is None else count) % precondition_frequency == 1 % precondition_frequency
        products = (lambda x: x @ x.T, lambda x: x.T @ x)
        applied = (lambda x, op: op @ x, lambda x, op: x @ op)
        for side, product, apply_op in zip(self.sides, products, applied):
            gram = getattr(self, side)
            if gram is None:
                continue
            setattr(self, side, gram + product(g))
            if tick:
                values, vectors = torch.linalg.eigh(getattr(self, side))
                setattr(self, side + "op", (vectors * (values.clamp_min(0) + eps).pow(-0.25)) @ vectors.T)
            out = apply_op(out, getattr(self, side + "op"))
        self.apply(out.view_as(self.param), lr, weight_decay)


def matrix_reference(matrix, vector):
    class Dispatch:
        @staticmethod
        def from_param(param, index=0):
            return matrix(param) if param.ndim >= 2 else vector(param)

    return Dispatch


# ---- Independent fp64 oracles for SophiaG, PSGDNS4/PSGDQuad, OnlineKLShampoo, SPlus, Dion/Dion2/Dion3


_ORACLE_POLAR_EXPRESS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)
_ORACLE_CANS = (
    (5.182503604966906, -5.178098480082684),
    (2.586120737395915, -0.6479542005271643),
    (2.567364126726186, -0.6454968804392178),
    (2.520560084348265, -0.6393528082067044),
    (2.410759275435182, -0.6248683598710716),
    (2.1883348130094173, -0.5952022073798908),
    (1.8595760874873613, -0.5504490972723968),
    (1.589020160467417, -0.5126569802066718),
    (1.5051653981684994, -0.5007377068751799),
    (1.5, -0.5),
)


def _oracle_polar_express(g: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = g.double()
    x = x / (x.norm(dim=(-2, -1), keepdim=True) * 1.02 + eps)
    tall = x.shape[-2] > x.shape[-1]
    if tall:
        x = x.mT
    for a, b, c in _ORACLE_POLAR_EXPRESS:
        s = x @ x.mT
        x = a * x + (b * s + c * (s @ s)) @ x
    return x.mT if tall else x


def _oracle_cans_inv_sqrt(s: torch.Tensor) -> torch.Tensor:
    sd = s.double()
    d = sd.shape[-1]
    diag = sd.diagonal(dim1=-2, dim2=-1)
    m = diag.sum(-1) / d
    f_n = sd.norm(dim=(-2, -1)) / math.sqrt(d)
    ws = m + ((f_n + m) * (f_n - m)).clamp_min(0.0).sqrt() * math.sqrt(max(d - 1, 0))
    abs_s = sd.abs()
    ds = abs_s.sum(-1).clamp_min(1e-12)
    minc = ((abs_s @ ds.unsqueeze(-1)).squeeze(-1) / ds).amax(-1)
    l_bound = torch.minimum(ws, minc).clamp_min(1e-300) * 1.01
    y = sd / l_bound.unsqueeze(-1).unsqueeze(-1)
    eye = torch.eye(d, dtype=torch.float64, device=sd.device)
    z = _ORACLE_CANS[0][0] * eye + _ORACLE_CANS[0][1] * y
    y = _ORACLE_CANS[0][0] * y + _ORACLE_CANS[0][1] * (y @ y)
    for a, b in _ORACLE_CANS[1:-1]:
        p = z @ y
        y = a * y + b * (y @ p)
        z = a * z + b * (p @ z)
    a, b = _ORACLE_CANS[-1]
    p = z @ y
    w = (a * z + b * (p @ z)) * torch.rsqrt(l_bound).unsqueeze(-1).unsqueeze(-1)
    return 0.5 * (w + w.mT)


class SophiaGReference(Reference):
    keys = ("exp_avg", "hessian")

    def step(
        self,
        grad,
        *,
        lr,
        betas=(0.965, 0.99),
        rho=0.04,
        eps=1e-15,
        weight_decay=0.1,
        bs=1.0,
        hessian_update_every=None,
        count=None,
    ):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double()
        self.exp_avg = self.exp_avg.lerp(g, 1.0 - betas[0])
        if hessian_update_every is not None:
            step_n = self.age
            if step_n % hessian_update_every == 1 % hessian_update_every:
                self.hessian = self.hessian.lerp(g.square(), 1.0 - betas[1])
        denom = rho * bs * self.hessian + eps
        upd = self.exp_avg.sign() * (self.exp_avg.abs() / denom).clamp(max=1.0)
        self.apply(upd, lr, weight_decay)


class OnlineKLShampooReference(Reference):
    keys = ("exp_avg",)

    def __init__(self, param):
        super().__init__(param)
        self.s_left = None
        self.p_left = None
        self.s_right = None
        self.p_right = None
        self.seeded = False
        self.max_lr = None

    def step(
        self,
        grad,
        *,
        lr,
        betas=(0.9684, 0.9482),
        eps=1e-9,
        weight_decay=0.0303,
        max_precond_dim=2048,
        shape_scaling=True,
        max_lr=None,
        count=None,
    ):
        if grad is None:
            return
        self.age += 1
        g_raw = grad.detach().double()
        if max_lr is not None:
            self.max_lr = max_lr
        elif self.max_lr is None:
            self.max_lr = lr
        if g_raw.ndim < 2:
            h1, o1 = coefficients(betas[0], self.age)
            h2, o2 = coefficients(betas[1], self.age)
            if not hasattr(self, "exp_avg_sq"):
                self.exp_avg_sq = torch.zeros_like(g_raw)
            self.exp_avg = self.exp_avg * h1 + g_raw * o1
            self.exp_avg_sq = self.exp_avg_sq * h2 + g_raw.square() * o2
            eff_wd = weight_decay * lr / self.max_lr
            self.apply(self.exp_avg / self.exp_avg_sq.sqrt().clamp_min(eps), lr, eff_wd)
            return
        if g_raw.ndim == 3:
            n_batch, m, n = g_raw.shape
        else:
            n_batch, m, n = 1, g_raw.shape[0], math.prod(g_raw.shape[1:])
        g = g_raw.reshape(n_batch, m, n)
        if not self.seeded:
            self.seeded = True
            frob_sq = g.square().sum(dim=(-2, -1))
            if 1 < m <= max_precond_dim:
                gg = torch.bmm(g, g.mT)
                s_a = torch.sqrt(m / (n * frob_sq + eps)).view(n_batch, 1, 1) * (0.5 * (gg + gg.mT))
                k_a = s_a.square().sum(dim=(-2, -1)).sqrt() / math.sqrt(m)
                s_a = s_a + (k_a.view(n_batch, 1, 1) + eps) * torch.eye(m, dtype=torch.float64, device=g.device)
                self.s_left = s_a
                self.p_left = _oracle_cans_inv_sqrt(s_a)
            if 1 < n <= max_precond_dim:
                gg = torch.bmm(g.mT, g)
                s_b = torch.sqrt(n / (m * frob_sq + eps)).view(n_batch, 1, 1) * (0.5 * (gg + gg.mT))
                k_b = s_b.square().sum(dim=(-2, -1)).sqrt() / math.sqrt(n)
                s_b = s_b + (k_b.view(n_batch, 1, 1) + eps) * torch.eye(n, dtype=torch.float64, device=g.device)
                self.s_right = s_b
                self.p_right = _oracle_cans_inv_sqrt(s_b)
        b1, b2 = betas
        mom = self.exp_avg.reshape(n_batch, m, n).lerp(g, 1.0 - b1)
        self.exp_avg = mom.view_as(self.param)
        n_t = g.lerp(mom, b1)
        p_a_old, p_b_old = self.p_left, self.p_right
        if self.s_left is not None:
            gpb = torch.bmm(g, p_b_old) if p_b_old is not None else g
            s_a = self.s_left * b2 + torch.bmm(gpb, gpb.mT) * ((1.0 - b2) / n)
            s_a = 0.5 * (s_a + s_a.mT) + eps * torch.eye(m, dtype=torch.float64, device=g.device)
            self.s_left = s_a
            self.p_left = _oracle_cans_inv_sqrt(s_a)
        if self.s_right is not None:
            pag = torch.bmm(p_a_old, g) if p_a_old is not None else g
            s_b = self.s_right * b2 + torch.bmm(pag.mT, pag) * ((1.0 - b2) / m)
            s_b = 0.5 * (s_b + s_b.mT) + eps * torch.eye(n, dtype=torch.float64, device=g.device)
            self.s_right = s_b
            self.p_right = _oracle_cans_inv_sqrt(s_b)
        out = torch.bmm(self.p_left, n_t) if self.p_left is not None else n_t
        out = torch.bmm(out, self.p_right) if self.p_right is not None else out
        c_mom = (((1.0 - b1) / (1.0 + b1)) * (1.0 + 2.0 * b1 - 2.0 * b1**3)) ** -0.5
        s_shape = ((m / n) ** 0.5 / (m**0.5 + n**0.5)) if shape_scaling else 1.0
        eff_wd = weight_decay * lr / self.max_lr
        self.apply((out * (c_mom * s_shape)).view_as(self.param), lr, eff_wd)


class SPlusReference(Reference):
    keys = ("exp_avg", "ema")

    def __init__(self, param):
        super().__init__(param)
        self.left = None
        self.right = None
        self.qleft = None
        self.qright = None
        self.seeded = False

    def step(
        self,
        grad,
        *,
        lr,
        betas=(0.9, 0.999),
        ema_rate=0.999,
        inverse_every=100,
        eps=1e-30,
        weight_decay=0.01,
        max_dim=10000,
        nonstandard_constant=0.001,
        count=None,
    ):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double()
        b1, b2 = betas
        self.exp_avg = self.exp_avg.lerp(g, 1.0 - b1)
        is_mat = (
            g.ndim == 2
            and (g.shape[0] < max_dim or g.shape[1] < max_dim)
            and g.shape[0] <= max_dim
            and g.shape[1] <= max_dim
        )
        if is_mat:
            if not self.seeded:
                self.seeded = True
                if g.shape[0] < max_dim:
                    self.left = torch.zeros(g.shape[0], g.shape[0], dtype=torch.float64, device=g.device)
                    self.qleft = torch.eye(g.shape[0], dtype=torch.float64, device=g.device)
                if g.shape[1] < max_dim:
                    self.right = torch.zeros(g.shape[1], g.shape[1], dtype=torch.float64, device=g.device)
                    self.qright = torch.eye(g.shape[1], dtype=torch.float64, device=g.device)
            m_rot = self.exp_avg
            if self.qleft is not None:
                m_rot = self.qleft.T @ m_rot
                self.left = self.left.lerp(g @ g.T, 1.0 - b2)
            if self.qright is not None:
                m_rot = m_rot @ self.qright
                self.right = self.right.lerp(g.T @ g, 1.0 - b2)
            u = m_rot.sign()
            if self.qleft is not None:
                u = self.qleft @ u
            if self.qright is not None:
                u = u @ self.qright.T
            step_n = self.age if count is None else count
            if step_n == 1 or step_n % inverse_every == 0:
                if self.left is not None:
                    s = torch.maximum(self.left.abs().amax(), torch.tensor(eps, dtype=torch.float64, device=g.device))
                    s_safe = s if (torch.isfinite(s) and s > 0) else torch.ones_like(s)
                    eye = torch.eye(self.left.shape[0], dtype=torch.float64, device=g.device)
                    self.qleft = torch.linalg.eigh(self.left / s_safe + (eps / s_safe) * eye).eigenvectors
                if self.right is not None:
                    s = torch.maximum(self.right.abs().amax(), torch.tensor(eps, dtype=torch.float64, device=g.device))
                    s_safe = s if (torch.isfinite(s) and s > 0) else torch.ones_like(s)
                    eye = torch.eye(self.right.shape[0], dtype=torch.float64, device=g.device)
                    self.qright = torch.linalg.eigh(self.right / s_safe + (eps / s_safe) * eye).eigenvectors
            scaled_lr = lr * (2.0 / (g.shape[0] + g.shape[1]))
        else:
            u = self.exp_avg.sign()
            scaled_lr = lr * nonstandard_constant
        p_new = self.param - scaled_lr * u
        self.ema = self.ema.lerp(p_new, 1.0 - ema_rate)
        self.param = p_new * (1.0 - scaled_lr * weight_decay)


class DionVectorReference(HB3AdamReference):
    def step(self, grad, **hyper):
        drop = ("mu", "rank", "rank_fraction", "fraction", "ef_decay", "muon_beta2", "adjust_lr", "use_polar_express")
        super().step(grad, **{k: v for k, v in hyper.items() if k not in drop})


class DionReference(Reference):
    keys = ("exp_avg",)

    def __init__(self, param):
        super().__init__(param)
        self.Q = None

    def step(
        self,
        grad,
        *,
        lr,
        mu=0.95,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        eps=1e-8,
        rank=None,
        rank_fraction=0.25,
        adjust_lr="spectral_norm",
        count=None,
    ):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double().flatten(1)
        rows, cols = g.shape
        small = min(rows, cols)
        r = min(rank if rank is not None else max(1, math.ceil(rank_fraction * small)), small)
        if self.Q is None:
            q = _oracle_hash_normal(torch.empty(small, r, dtype=torch.float64, device=g.device), 1)
            self.Q = q / q.norm(dim=0, keepdim=True)
        m = self.exp_avg.flatten(1) + g
        trans = rows < cols
        w = m.T if trans else m
        p_raw = w @ self.Q
        p_norm = p_raw.norm()
        if p_norm.item() == 0.0:
            p_orth = torch.zeros_like(p_raw)
        else:
            p_top = p_raw.abs().amax()
            p_scaled = p_raw / p_top
            p_snorm = p_top * p_scaled.norm()
            p_orth, _ = torch.linalg.qr(p_raw / p_snorm)
        r_mat = w.T @ p_orth
        m = m - (1.0 - mu) * ((r_mat @ p_orth.T) if trans else (p_orth @ r_mat.T))
        self.exp_avg = m.view_as(self.param)
        rn = r_mat.norm(dim=0, keepdim=True)
        q_new = torch.where(rn > torch.finfo(torch.float64).tiny, r_mat / (rn + eps), self.Q)
        self.Q = q_new
        out = (q_new @ p_orth.T) if trans else (p_orth @ q_new.T)
        if adjust_lr == "spectral_norm":
            scale = math.sqrt(rows / cols)
        elif adjust_lr == "rms_norm":
            scale = 0.2 * math.sqrt(max(rows, cols))
        else:
            scale = 1.0
        self.apply((out * scale).view_as(self.param), lr, weight_decay)


class Dion2Reference(Reference):
    keys = ("exp_avg",)

    def step(
        self,
        grad,
        *,
        lr,
        fraction=0.25,
        ef_decay=0.95,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        eps=1e-8,
        adjust_lr="spectral_norm",
        use_polar_express=True,
        count=None,
    ):
        if grad is None:
            return
        self.age += 1
        m = (self.exp_avg + grad.detach().double()).flatten(1)
        rows, cols = m.shape
        select_dim = 0 if rows <= cols else 1
        norm_dim = 1 - select_dim
        n_sel = rows if select_dim == 0 else cols
        k = min(max(1, math.ceil(fraction * n_sel)), n_sel)
        _, idx = torch.topk(m.abs().sum(dim=norm_dim), k, sorted=False)
        sub = m.index_select(select_dim, idx)
        m_next = m.clone()
        if select_dim == 0:
            m_next[idx] = sub * ef_decay
        else:
            m_next[:, idx] = sub * ef_decay
        self.exp_avg = m_next.view_as(self.param)
        ortho = _oracle_polar_express(sub) if use_polar_express else _oracle_newton_schulz(sub)
        out = torch.zeros_like(m)
        if select_dim == 0:
            out[idx] = ortho
        else:
            out[:, idx] = ortho
        if adjust_lr == "spectral_norm":
            scale = math.sqrt(rows / cols)
        elif adjust_lr == "rms_norm":
            scale = 0.2 * math.sqrt(max(rows, cols))
        else:
            scale = 1.0
        self.apply((out * scale).view_as(self.param), lr, weight_decay)


class Dion3Reference(Reference):
    keys = ("exp_avg", "row_ms")

    def __init__(self, param):
        super().__init__(param)
        self.row_ms = torch.zeros((param.shape[0], 1), dtype=torch.float64, device=param.device)

    def step(
        self,
        grad,
        *,
        lr,
        fraction=0.25,
        mu=0.95,
        muon_beta2=0.95,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        eps=1e-8,
        adjust_lr="spectral_norm",
        use_polar_express=True,
        count=None,
    ):
        if grad is None:
            return
        self.age += 1
        m = (self.exp_avg + grad.detach().double()).flatten(1)
        rows, cols = m.shape
        k = min(max(1, math.ceil(fraction * rows)), rows)
        _, idx = torch.topk(m.abs().sum(dim=1), k, sorted=False)
        sub = m[idx]
        m_next = m.clone()
        m_next[idx] = sub * mu
        self.exp_avg = m_next.view_as(self.param)
        ortho = _oracle_polar_express(sub) if use_polar_express else _oracle_newton_schulz(sub)
        norm_u = ortho.norm()
        v_sel = self.row_ms[idx].lerp(ortho.square().mean(dim=-1, keepdim=True), 1.0 - muon_beta2)
        self.row_ms[idx] = v_sel
        ortho = ortho / (v_sel.sqrt() + eps)
        ortho = ortho * (norm_u / ortho.norm().clamp_min(eps))
        out = torch.zeros_like(m)
        out[idx] = ortho
        if adjust_lr == "spectral_norm":
            scale = math.sqrt(rows / cols)
        elif adjust_lr == "rms_norm":
            scale = 0.2 * math.sqrt(max(rows, cols))
        else:
            scale = 1.0
        self.apply((out * scale).view_as(self.param), lr, weight_decay)


class PSGDNS4Reference:
    """Independent fp64 oracle for PSGDNS4 / PSGDQuad across all 6 Lie-group geometries."""

    @classmethod
    def from_param(cls, param, index=0):
        return cls(param)

    def __init__(self, param):
        self.param = param.detach().double().clone()
        self.exp_avg = torch.zeros_like(self.param)
        self.qs = None
        self.lbs = None
        self.age = 0
        self.updates = 0
        self.cum_prob = 0.0

    def _norm_lb(self, m, counter, sub_dim, half_iters, spd, offset):
        if sub_dim <= 0:
            top = m.abs().amax().clamp_min(1e-300)
            a = m / top
            rn = a.norm(dim=-1)
            x = a[rn.argmax()] / rn.max().clamp_min(1e-300)
            for _ in range(half_iters):
                v = x @ a.T
                x = torch.nn.functional.normalize(v @ a.T, dim=-1)
            return (x @ a.T).norm() * top
        top = (m.diagonal().amax().clamp_min(0.0) if spd else m.abs().amax()) + torch.finfo(
            torch.float64
        ).smallest_normal
        a = m / top
        d = a.shape[-1]
        idx = offset + torch.arange(sub_dim * d, device=a.device, dtype=torch.int64) + int(counter) * (sub_dim * d)

        def mix(x):
            x = x * -7046029254386353131 + 0x9E3779B97F4A7C15
            x = (x ^ (x >> 30)) * -4658895280553007687
            x = (x ^ (x >> 27)) * -7723592293110705685
            return x ^ (x >> 31)

        def unif(x):
            return ((x >> 11) & ((1 << 53) - 1)).to(torch.float64) / float(1 << 53) + 2.0**-54

        u1, u2 = unif(mix(idx)), unif(mix(idx + 0x632BE59BD9B4E019))
        v = ((-2 * u1.log()).sqrt() * (2 * math.pi * u2).cos()).view(sub_dim, d)
        row = a[a.norm(dim=-1).argmax() : a.norm(dim=-1).argmax() + 1]
        v = row + torch.where((row * v).sum(-1, keepdim=True) >= 0, 1.0, -1.0) * v
        for _ in range(half_iters):
            v = v @ a
            v = v / (v.norm(dim=-1, keepdim=True) + torch.finfo(torch.float64).smallest_normal)
            v = v @ a
        return top * v.norm(dim=-1).amax()

    def step(
        self,
        grad,
        *,
        lr,
        beta=0.95,
        weight_decay=0.3,
        geometry="q0.5eq1.5",
        max_size_triangular=float("inf"),
        min_ndim_triangular=2,
        max_skew=1.0,
        memory_save_mode=None,
        momentum_into_precond_update=True,
        nesterov=True,
        cached=False,
        exp_avg_input=True,
        precond_dtype=None,
        lower_bound_beta=0.9,
        dampening=1e-9,
        relative_damping=None,
        subspace_dim=None,
        precond_update_power_iterations=2,
        precond_lr=0.5,
        precond_lr_min=0.1,
        precond_lr_decay=0.999,
        procrustes_max_step=0.125,
        procrustes_steps=2,
        balance_every=100,
        max_prob=1.0,
        min_prob=0.05,
        decay=0.999,
        flat_start=1000,
        adjust_lr=None,
        update_clipping=None,
        count=None,
    ):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double()
        step_n = self.age if count is None else count
        if self.qs is None:
            scale = _oracle_kron_scale(g)
            if geometry in ("quad4p", "pro4p"):
                scale = scale * scale
            if g.ndim < 2:
                self.qs = [torch.full_like(g, scale)]
                self.lbs = [torch.zeros((), dtype=torch.float64, device=g.device)]
            else:
                shape = tuple(g.shape)
                total = math.prod(shape)
                f_scale = scale ** (1.0 / len(shape))
                self.qs = [
                    f_scale
                    * (
                        torch.ones(s, dtype=torch.float64, device=g.device)
                        if (
                            s == 1
                            or s > max_size_triangular
                            or len(shape) < min_ndim_triangular
                            or (max_skew is not None and s * s > max_skew * total)
                        )
                        else torch.eye(s, dtype=torch.float64, device=g.device)
                    )
                    for s in shape
                ]
                self.lbs = [torch.zeros((), dtype=torch.float64, device=g.device) for _ in shape]
        if exp_avg_input:
            t = self.age - 1
            b_t = min(t / (t + 1.0), beta)
            self.exp_avg = self.exp_avg.lerp(g, 1.0 - b_t)
            u = g.lerp(self.exp_avg, b_t) if nesterov else self.exp_avg
        else:
            u = g
        eff_lr = (
            precond_lr
            if (precond_lr_decay >= 1.0 or precond_lr_min >= precond_lr)
            else max(precond_lr_min, precond_lr * precond_lr_decay ** max(step_n - flat_start, 0))
        )
        rel = torch.finfo(torch.float64).eps if relative_damping is None else relative_damping
        sub_dim = 32 if subspace_dim is None else subspace_dim
        direct_p = geometry in ("quad4p", "pro4p")
        prob = max(min_prob, max_prob * decay ** max(step_n - flat_start, 0))
        before = self.cum_prob
        self.cum_prob = before + prob
        tick = int(self.cum_prob) > int(before)
        if tick:
            self.updates += 1
            src = u if momentum_into_precond_update else g
            v = _oracle_hash_normal(src, self.age)
            h = src + (dampening + rel * src.abs()) * v
            if g.ndim < 2:
                q = self.qs[0]
                if geometry == "eq":
                    t1, t2 = (q * h).square(), (v / q).square()
                    ell = (t1 + t2).max() if t1.numel() else torch.zeros((), dtype=torch.float64, device=g.device)
                    lb = self.lbs[0]
                    ell = torch.maximum(ell, lb + (ell - lb) * (1.0 - lower_bound_beta))
                    self.lbs[0] = ell
                    self.qs[0] = q - q * (t1 - t2) / ell.clamp_min(1e-300) * eff_lr
                else:
                    cov = (h * (q if direct_p else q.square())).square()
                    ell = (cov.max() if cov.numel() else torch.zeros((), dtype=torch.float64, device=g.device)) + 1.0
                    lb = self.lbs[0]
                    ell = torch.maximum(ell, lb + (ell - lb) * (1.0 - lower_bound_beta))
                    self.lbs[0] = ell
                    step_s = eff_lr / ell.clamp_min(1e-300)
                    if geometry == "quad":
                        gain = 1.0 - 0.5 * step_s * (cov - 1.0)
                        self.qs[0] = q * gain * gain
                    elif geometry == "quad4p":
                        gain = 1.0 - step_s * (cov - 1.0)
                        self.qs[0] = q * gain * gain
                    else:
                        self.qs[0] = q * (1.0 - step_s * (cov - 1.0))
            else:
                if self.updates % balance_every == 0:
                    self.qs = _oracle_balance_factors(self.qs)
                ndim = g.ndim
                total = g.numel()
                if geometry == "eq":
                    a, b = h, v
                    for i, q in enumerate(self.qs):
                        if q.ndim == 1:
                            sh = [1] * ndim
                            sh[i] = -1
                            a, b = a * q.view(sh), b / q.view(sh)
                        else:
                            mv = a.movedim(i, -1)
                            a = (mv @ q.T).movedim(-1, i)
                            mv = b.movedim(i, -1)
                            b = (
                                torch.linalg.solve_triangular(q, mv.reshape(-1, q.shape[-1]), upper=True, left=False)
                                .view(mv.shape)
                                .movedim(-1, i)
                            )
                    for i, q in enumerate(self.qs):
                        ai = a.movedim(i, -1).reshape(-1, q.shape[-1])
                        bi = b.movedim(i, -1).reshape(-1, q.shape[-1])
                        lb = self.lbs[i]
                        if q.ndim == 1:
                            t1, t2 = ai.square().sum(0), bi.square().sum(0)
                            ell = torch.maximum((t1 + t2).max(), lb + ((t1 + t2).max() - lb) * (1.0 - lower_bound_beta))
                            self.lbs[i] = ell
                            self.qs[i] = q - q * (t1 - t2) / ell.clamp_min(1e-300) * eff_lr
                        else:
                            t1, t2 = ai.T @ ai, bi.T @ bi
                            bnd = self._norm_lb(
                                t1 + t2, self.age, sub_dim, precond_update_power_iterations, True, 17 + i * 31
                            )
                            ell = torch.maximum(bnd, lb + (bnd - lb) * (1.0 - lower_bound_beta))
                            self.lbs[i] = ell
                            self.qs[i] = q - (t1 - t2).triu() @ q / ell.clamp_min(1e-300) * eff_lr
                else:
                    pg = h
                    for i, q in enumerate(self.qs):
                        if q.ndim == 1:
                            sh = [1] * ndim
                            sh[i] = -1
                            pg = pg * (q if direct_p else q.square()).view(sh)
                        else:
                            mat = q if direct_p else q.T @ q
                            mv = pg.movedim(i, -1)
                            pg = (mv @ mat).movedim(-1, i)
                    for i, q in enumerate(self.qs):
                        fi = pg.movedim(i, -1).reshape(-1, q.shape[-1])
                        target = total / q.shape[-1]
                        lb = self.lbs[i]
                        if q.ndim == 1:
                            cov = fi.square().sum(0)
                            ell = torch.maximum(
                                cov.max() + target, lb + (cov.max() + target - lb) * (1.0 - lower_bound_beta)
                            )
                            self.lbs[i] = ell
                            st_s = eff_lr / ell.clamp_min(1e-300)
                            if geometry == "quad":
                                gn = 1.0 - 0.5 * st_s * (cov - target)
                                self.qs[i] = q * gn * gn
                            elif geometry == "quad4p":
                                gn = 1.0 - st_s * (cov - target)
                                self.qs[i] = q * gn * gn
                            else:
                                self.qs[i] = q * (1.0 - st_s * (cov - target))
                        else:
                            cov = fi.T @ fi
                            bnd = self._norm_lb(
                                cov, self.age, sub_dim, precond_update_power_iterations, True, 17 + i * 31
                            )
                            ell = torch.maximum(bnd + target, lb + (bnd + target - lb) * (1.0 - lower_bound_beta))
                            self.lbs[i] = ell
                            st_s = eff_lr / ell.clamp_min(1e-300)
                            if geometry == "qeq":
                                self.qs[i] = q - st_s * (q @ cov - q * target)
                            elif geometry == "quad":
                                p = q - 0.5 * st_s * (cov @ q - target * q)
                                p = p - 0.5 * st_s * (p @ cov - p * target)
                                self.qs[i] = 0.5 * (p + p.T)
                            elif geometry == "quad4p":
                                p = q - st_s * (cov @ q - target * q)
                                p = p - st_s * (p @ cov - p * target)
                                self.qs[i] = 0.5 * (p + p.T)
                            else:
                                qn = q - st_s * (cov @ q - target * q)
                                r = (qn.T - qn).contiguous()
                                b_r = self._norm_lb(
                                    r, self.age, sub_dim, precond_update_power_iterations, False, 101 + i * 31
                                )
                                r = r / (b_r + torch.finfo(torch.float64).smallest_normal)
                                rq = r @ qn
                                rrq = r @ rq
                                c1, c2 = rq.diagonal().sum(), rrq.diagonal().sum()
                                a = (
                                    (-c1 / c2).clamp(0.0, procrustes_max_step)
                                    if c2 < 0
                                    else torch.tensor(procrustes_max_step, dtype=torch.float64, device=q.device)
                                )
                                self.qs[i] = qn + a * (rq + 0.5 * a * rrq)
        out = u
        if g.ndim < 2:
            out = out * (self.qs[0] if direct_p else self.qs[0].square())
        else:
            for i, q in enumerate(self.qs):
                if q.ndim == 1:
                    sh = [1] * g.ndim
                    sh[i] = -1
                    out = out * (q if direct_p else q.square()).view(sh)
                else:
                    mat = q if direct_p else q.T @ q
                    mv = out.movedim(i, -1)
                    out = (mv @ mat).movedim(-1, i)
            if adjust_lr == "muon":
                out = out * (math.prod(g.shape[1:]) ** -0.5)
        self.param = self.param * (1.0 - lr * weight_decay) - lr * out

    def state_map(self):
        return {f"q{i}": q for i, q in enumerate(self.qs)} if self.qs is not None else {}


class PSGDQuadReference(PSGDNS4Reference):
    def step(self, grad, **kwargs):
        kwargs.setdefault("geometry", "quad")
        super().step(grad, **kwargs)


class ADanaReference:
    """Independent fp64 oracle for ADana / Dana-MK4 (mlexpos/adana src/optim/adana.py)."""

    @classmethod
    def from_param(cls, param, index=0):
        return cls(param)

    def __init__(self, param):
        self.param = param.detach().double().clone()
        self.exp_avg = torch.zeros_like(self.param)
        self.exp_avg_sq = torch.zeros_like(self.param)
        self.age = 0
        self.max_lr = None

    def step(
        self,
        grad,
        *,
        lr,
        delta=8.0,
        kappa=1.0,
        eps=1e-8,
        weight_decay=0.0,
        clipsnr=None,
        wd_decaying=False,
        wd_ts=1.0,
        gamma_3_factor=1.0,
        max_lr=None,
        cautious_weight_decay=False,
        **_,
    ):
        if grad is None:
            return
        g = grad.detach().double()
        if self.max_lr is None:
            self.max_lr = float(lr if max_lr is None else max_lr)
        eff_max_lr = float(max_lr if max_lr is not None else self.max_lr)
        self.age += 1
        t = float(self.age)
        alpha = delta / (delta + t)
        self.exp_avg = (1.0 - alpha) * self.exp_avg + alpha * g
        self.exp_avg_sq = (1.0 - alpha) * self.exp_avg_sq + alpha * g * g
        sqrt_v_eps = self.exp_avg_sq.sqrt() + eps
        norm_term = 1.0 / sqrt_v_eps
        m_norm_term = self.exp_avg.abs() * norm_term
        alpha_factor = ((1.0 + t) ** (1.0 - kappa)) * m_norm_term
        if clipsnr is not None:
            alpha_factor = alpha_factor.clamp(max=clipsnr)
        g3 = gamma_3_factor * (self.exp_avg.sign() * alpha_factor + self.exp_avg * norm_term)
        g2 = g * norm_term
        upd = g2 + g3
        p_new = self.param - lr * upd
        wd_rate = weight_decay / (1.0 + t / wd_ts) if wd_decaying else weight_decay
        wd_eff = wd_rate * (lr / eff_max_lr)
        if cautious_weight_decay:
            mask = (upd * p_new >= 0).double()
            p_new = p_new * (1.0 - wd_eff * mask)
        else:
            p_new = p_new * (1.0 - wd_eff)
        self.param = p_new


class DanaStarMK4Reference:
    """Independent fp64 oracle for Dana-Star / Dana-Star-MK4 (mlexpos/adana src/optim/dana_star_mk4.py)."""

    @classmethod
    def from_param(cls, param, index=0):
        return cls(param)

    def __init__(self, param):
        self.param = param.detach().double().clone()
        self.exp_avg = torch.zeros_like(self.param)
        self.exp_avg_sq = torch.zeros_like(self.param)
        self.tau = torch.zeros_like(self.param)
        self.age = 0
        self.max_lr = None

    def step(
        self,
        grad,
        *,
        lr,
        delta=8.0,
        kappa=1.0,
        eps=1e-8,
        weight_decay=0.0,
        clipsnr=1.0,
        wd_decaying=False,
        wd_ts=1.0,
        gamma_3_factor=1.0,
        max_lr=None,
        cautious_weight_decay=False,
        **_,
    ):
        if grad is None:
            return
        g = grad.detach().double()
        if self.max_lr is None:
            self.max_lr = float(lr if max_lr is None else max_lr)
        eff_max_lr = float(max_lr if max_lr is not None else self.max_lr)
        self.age += 1
        t = float(self.age)
        alpha = delta / (delta + t)
        self.exp_avg = (1.0 - alpha) * self.exp_avg + alpha * g
        self.exp_avg_sq = (1.0 - alpha) * self.exp_avg_sq + alpha * g * g
        sqrt_v_eps = self.exp_avg_sq.sqrt() + eps
        abs_g = g.abs()
        tau_upd = abs_g / (abs_g + sqrt_v_eps).clamp_min(torch.finfo(torch.float64).tiny)
        self.tau = (1.0 - alpha) * self.tau + alpha * tau_upd
        clipped_tau = self.tau.clamp(max=0.5)
        p_est = clipped_tau / (1.0 - clipped_tau)
        tau_reg = torch.maximum(p_est, torch.full_like(p_est, 1.0 / (1.0 + t)))
        effective_time = (self.tau * t).clamp_min(1.0)
        norm_term = tau_reg.sqrt() / sqrt_v_eps
        m_norm_term = self.exp_avg.abs() * norm_term
        mfac = m_norm_term / tau_reg
        alpha_factor = (effective_time ** (1.0 - kappa)) * mfac
        if clipsnr is not None:
            alpha_factor = alpha_factor.clamp(max=clipsnr)
        g3 = gamma_3_factor * self.exp_avg.sign() * (tau_reg * alpha_factor + m_norm_term)
        g2 = g * norm_term
        upd = g2 + g3
        p_new = self.param - lr * upd
        wd_rate = weight_decay / (1.0 + t / wd_ts) if wd_decaying else weight_decay
        wd_eff = wd_rate * (lr / eff_max_lr)
        if cautious_weight_decay:
            mask = (upd * p_new >= 0).double()
            p_new = p_new * (1.0 - wd_eff * mask)
        else:
            p_new = p_new * (1.0 - wd_eff)
        self.param = p_new


class AdanReference:
    """Independent fp64 oracle for Adan (sail-sg/Adan adan.py, arXiv:2208.06677)."""

    @classmethod
    def from_param(cls, param, index=0):
        return cls(param)

    def __init__(self, param):
        self.param = param.detach().double().clone()
        self.exp_avg = torch.zeros_like(self.param)
        self.exp_avg_diff = torch.zeros_like(self.param)
        self.exp_avg_sq = torch.zeros_like(self.param)
        self.prev_grad = torch.zeros_like(self.param)
        self.age = 0

    def step(self, grad, *, lr, betas=(0.98, 0.92, 0.99), eps=1e-8, weight_decay=0.0, no_prox=False, **_):
        if grad is None:
            return
        g = grad.detach().double()
        b1, b2, b3 = betas
        self.age += 1
        diff = torch.zeros_like(g) if self.age == 1 else g - self.prev_grad
        self.exp_avg = b1 * self.exp_avg + (1.0 - b1) * g
        self.exp_avg_diff = b2 * self.exp_avg_diff + (1.0 - b2) * diff
        n_in = g + b2 * diff
        self.exp_avg_sq = b3 * self.exp_avg_sq + (1.0 - b3) * n_in * n_in
        self.prev_grad = g.clone()
        bc1 = 1.0 - b1**self.age
        bc2 = 1.0 - b2**self.age
        bc3_sqrt = (1.0 - b3**self.age) ** 0.5
        denom = self.exp_avg_sq.sqrt() / bc3_sqrt + eps
        upd = (self.exp_avg / bc1 + b2 * self.exp_avg_diff / bc2) / denom
        if no_prox:
            self.param = self.param * (1.0 - lr * weight_decay) - lr * upd
        else:
            self.param = (self.param - lr * upd) / (1.0 + lr * weight_decay)


class SinkGDVectorReference(HB3AdamReference):
    def step(self, grad, *, num_steps=5, **kwargs):
        super().step(grad, **kwargs)


class SinkGDReference:
    """Independent fp64 oracle for stateless SinkGD (arXiv:2502.06742)."""

    @classmethod
    def from_param(cls, param, index=0):
        return cls(param)

    def __init__(self, param):
        self.param = param.detach().double().clone()
        self.age = 0

    def step(self, grad, *, lr, num_steps=5, eps=1e-8, weight_decay=0.0, **_):
        if grad is None:
            return
        g = grad.detach().double()
        self.age += 1
        x = g.reshape(g.shape[0], -1)
        for k in range(num_steps):
            dim = -1 if k % 2 == 0 else -2
            denom = x.norm(dim=dim, keepdim=True) + eps
            x = x / denom
        upd = (x * (x.shape[-1] ** 0.5)).view_as(g)
        self.param = self.param * (1.0 - lr * weight_decay) - lr * upd


class APOLLOVectorReference(HB3AdamReference):
    def step(self, grad, *, rank=128, update_proj_gap=200, scale=1.0, scale_type="channel", disable_nl=False, **kwargs):
        super().step(grad, **kwargs)


class APOLLOReference:
    """Independent fp64 oracle for APOLLO / APOLLO-Mini (zhuhanqing/APOLLO, arXiv:2412.05270)."""

    @classmethod
    def from_param(cls, param, index=0):
        return cls(param)

    def __init__(self, param):
        self.param = param.detach().double().clone()
        self.exp_avg = None
        self.exp_avg_sq = None
        self.prev_norm = None
        self.age = 0

    def step(
        self,
        grad,
        *,
        lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        rank=128,
        update_proj_gap=200,
        scale=1.0,
        scale_type="channel",
        disable_nl=False,
        **_,
    ):
        if grad is None:
            return
        g = grad.detach().double()
        self.age += 1
        mat = g.reshape(g.shape[0], -1)
        rows, cols = mat.shape
        r = min(int(rank), rows, cols)
        right = rows >= cols
        epoch = (self.age - 1) // int(update_proj_gap)
        proj_shape = (r, cols) if right else (rows, r)
        proj = _oracle_hash_normal(torch.empty(proj_shape, dtype=torch.float64, device=g.device), epoch, offset=19) * (
            r**-0.5
        )
        g_low = (mat @ proj.T) if right else (proj.T @ mat)
        norm_dim = -1 if right else -2
        if self.exp_avg is None:
            self.exp_avg = torch.zeros_like(g_low)
            self.exp_avg_sq = torch.zeros_like(g_low)
        b1, b2 = betas
        self.exp_avg = b1 * self.exp_avg + (1.0 - b1) * g_low
        self.exp_avg_sq = b2 * self.exp_avg_sq + (1.0 - b2) * g_low * g_low
        bc1 = 1.0 - b1**self.age
        bc2 = 1.0 - b2**self.age
        norm_grad = (self.exp_avg / bc1) / (self.exp_avg_sq.sqrt() / (bc2**0.5) + eps)
        if scale_type == "channel":
            factor = norm_grad.norm(dim=norm_dim, keepdim=True) / (g_low.norm(dim=norm_dim, keepdim=True) + 1e-8)
        else:
            factor = norm_grad.norm() / (g_low.norm() + 1e-8)
        scaled = mat * factor
        if not disable_nl:
            sn = scaled.norm()
            if self.prev_norm is not None:
                limiter = max((sn / (self.prev_norm + 1e-8)).item(), 1.01) / 1.01
                scaled = scaled / limiter
                if sn > 0:
                    self.prev_norm = sn / limiter
            elif sn > 0:
                self.prev_norm = sn
        upd = (scaled * (scale**0.5)).view_as(g)
        self.param = self.param * (1.0 - lr * weight_decay) - lr * upd


class MuonHReference(Reference):
    """Independent fp64 oracle for MuonH (arXiv:2606.16899): nesterov EMA + Newton-Schulz + Hyperball."""

    keys = ("exp_avg",)

    def __init__(self, param):
        super().__init__(param)
        self.init_norm = self.param.norm()

    def step(self, grad, *, lr, betas=(0.95, 0.99), eps=1e-8, weight_decay=0.0, count=None):
        if grad is None:
            return
        self.age += 1
        g = grad.detach().double()
        self.exp_avg = self.exp_avg * betas[0] + g * (1.0 - betas[0])
        flat = (g + self.exp_avg).flatten(1)
        u = (_oracle_newton_schulz(flat) * max(1.0, flat.shape[0] / flat.shape[1]) ** 0.5).view_as(self.param)
        u = u + self.param * weight_decay
        u = u / u.norm().clamp_min(1e-12)
        p = self.param - lr * self.init_norm * u
        self.param = p * (self.init_norm / p.norm().clamp_min(1e-12))


class ManoReference(Reference):
    """Independent fp64 oracle for Mano (xie-lab-ml/Mano, arXiv:2601.23000)."""

    keys = ("momentum",)

    def step(self, grad, *, lr, betas=(0.95, 0.95), eps=1e-8, weight_decay=0.1, nesterov=False, count=None):
        if grad is None:
            return
        self.age += 1
        dim = (self.age - 1) % 2
        g = grad.detach().double()
        self.momentum = self.momentum * betas[0] + g
        m = (g + self.momentum * betas[0]) if nesterov else self.momentum
        pf, mf = self.param.flatten(1), m.flatten(1)
        p_unit = pf / pf.norm(dim=dim, keepdim=True).clamp_min(eps)
        tangent = mf - (mf * p_unit).sum(dim=dim, keepdim=True) * p_unit
        u = tangent / tangent.norm(dim=dim, keepdim=True).clamp_min(eps)
        upd = (u * (0.2 * math.sqrt(mf.shape[dim]))).view_as(self.param)
        self.param = self.param * (1.0 - lr * weight_decay) - lr * upd
