"""Independent, deliberately eager FP64 oracles for HeavyBall 4.

This module must not import heavyball or its compiler. It evaluates the chosen
recurrences, not a supposedly interchangeable existing optimizer. Dense arrays
and host decisions are intentional in this test-only reference.
"""

import math
from dataclasses import dataclass

import numpy as np


def fp64(value):
    return np.asarray(value, dtype=np.float64)


def norm(value, axis=None):
    """Scaled Euclidean norm, including empty and all-zero domains."""
    value = np.abs(fp64(value))
    scale = np.max(value, axis=axis, keepdims=True, initial=0)
    divisor = np.where((scale == 0) | ~np.isfinite(scale), 1, scale)
    result = scale * np.sqrt(np.sum((value / divisor) ** 2, axis=axis, keepdims=True))
    result = np.where(np.isinf(scale), np.inf, result)
    return np.squeeze(result, axis=axis)


def contributions(parts, identities, weights=None):
    """Merge repeated pieces of each atom BEFORE weighting and squaring.

    `weights` has one entry per distinct identity, in first-occurrence order.
    A batch-mean loss supplies 1/B, not 1/sqrt(B). Zero-weight atoms are padding.
    """
    parts = fp64(parts)
    if parts.ndim < 2 or len(parts) != len(identities):
        raise ValueError("one identity is required per contribution piece")
    unique = list(dict.fromkeys(identities))
    rows = np.zeros((len(unique), *parts.shape[1:]), dtype=np.float64)
    positions = {identity: i for i, identity in enumerate(unique)}
    for identity, part in zip(identities, parts):
        rows[positions[identity]] += part
    if weights is not None:
        weights = fp64(weights)
        if weights.shape != (len(unique),):
            raise ValueError("weights must match the distinct contribution identities")
        rows *= weights.reshape((-1,) + (1,) * (parts.ndim - 1))
    return rows


def linear_contributions(uses):
    """Each use is (activation[B,S,I], weighted_adjoint[B,S,O])."""
    result = None
    for activation, adjoint in uses:
        activation, adjoint = fp64(activation), fp64(adjoint)
        if activation.ndim != 3 or adjoint.ndim != 3 or activation.shape[:2] != adjoint.shape[:2]:
            raise ValueError("linear uses must agree on example and site axes")
        rows = np.empty((activation.shape[0], adjoint.shape[-1], activation.shape[-1]), dtype=np.float64)
        for i, (x, d) in enumerate(zip(activation, adjoint)):
            rows[i] = d.T @ x
        if result is not None and result.shape != rows.shape:
            raise ValueError("tied linear uses must share example and parameter domains")
        result = rows if result is None else result + rows
    if result is None:
        raise ValueError("at least one linear use is required")
    return result


def embedding_contributions(indices, adjoints, vocabulary_size, padding_idx=None):
    indices, adjoints = np.asarray(indices), fp64(adjoints)
    if indices.shape != adjoints.shape[:-1] or indices.ndim != 2:
        raise ValueError("embedding observations require [example, site] indices")
    rows = np.zeros((indices.shape[0], vocabulary_size, adjoints.shape[-1]))
    for example, (tokens, values) in enumerate(zip(indices, adjoints)):
        for token, value in zip(tokens, values):
            if token != padding_idx:
                rows[example, token] += value
    return rows


def root_square_sum(rows):
    return norm(rows, axis=0)


def in_frame(rows, basis):
    """Columns of basis are frame vectors; rows retain contribution identity."""
    return fp64(rows) @ fp64(basis)


def transport_vector(vector, old_basis, new_basis):
    return fp64(new_basis).T @ fp64(old_basis) @ fp64(vector)


def transport_diagonal_rms(rms, old_basis, new_basis):
    overlap = fp64(new_basis).T @ fp64(old_basis)
    return norm(overlap * fp64(rms)[None, :], axis=1)


def snat(rows, *, relative=1e-3, absolute=None, valid=None):
    """Direct sample-space solve. No normalization or production solve code."""
    rows = fp64(rows)
    if rows.ndim != 2:
        raise ValueError("SNAT reference expects [sample, flattened parameter]")
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != (len(rows),):
            raise ValueError("valid mask must match sample capacity")
        rows = rows[valid]
    if absolute is None:
        if not math.isfinite(relative) or relative <= 0:
            raise ValueError("relative damping must be finite and positive")
    elif not math.isfinite(absolute) or absolute <= 0:
        raise ValueError("absolute damping must be finite and positive")
    if len(rows) == 0 or not np.any(rows):
        return np.zeros(rows.shape[1])
    gram = rows @ rows.T
    damping = absolute if absolute is not None else relative * np.trace(gram) / len(rows)
    return rows.T @ np.linalg.solve(gram + damping * np.eye(len(rows)), np.ones(len(rows)))


def snat_primal(rows, damping):
    """Independent parameter-space identity for the same absolute damping."""
    rows = fp64(rows)
    return np.linalg.solve(rows.T @ rows + damping * np.eye(rows.shape[1]), rows.sum(axis=0))


def snat_scientific(rows, *, relative=1e-3):
    """SVD spectral solve, independent of sample-space normal equations."""
    rows = fp64(rows)
    if len(rows) == 0 or not np.any(rows):
        return np.zeros(rows.shape[1])
    u, singular, vh = np.linalg.svd(rows, full_matrices=False)
    damping = relative * np.sum(singular**2) / len(rows)
    return vh.T @ ((singular / (singular**2 + damping)) * (u.T @ np.ones(len(rows))))


@dataclass(frozen=True)
class Moments:
    m: np.ndarray
    v: np.ndarray
    mass1: float = 0.0
    mass2: float = 0.0
    updates: int = 0

    @classmethod
    def zeros(cls, shape):
        return cls(np.zeros(shape, dtype=np.float64), np.zeros(shape, dtype=np.float64))


def adam_step(parameter, gradient, state, *, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
              weight_decay=0.0, accepted=True, rows=None):
    """Raw EMA with accumulated initialization mass and outside-root epsilon.

    `rows` selects the TrueGrad second-moment recurrence; the first moment still
    consumes the supplied aggregate direction. None is inactive; zero is active.
    A rejected transaction advances neither parameter nor any optimizer history.
    """
    parameter = fp64(parameter)
    if gradient is None or not accepted:
        return parameter.copy(), state
    beta1, beta2 = betas
    if not (0 <= beta1 < 1 and 0 <= beta2 < 1):
        raise ValueError("betas must lie in [0, 1)")
    gradient = fp64(gradient)
    square = gradient**2 if rows is None else np.sum(fp64(rows)**2, axis=0)
    m = beta1 * state.m + (1 - beta1) * gradient
    v = beta2 * state.v + (1 - beta2) * square
    mass1 = state.mass1 + (1 - beta1) * (1 - state.mass1)
    mass2 = state.mass2 + (1 - beta2) * (1 - state.mass2)
    direction = (m / mass1) / (np.sqrt(v / mass2) + eps)
    result = (1 - lr * weight_decay) * parameter - lr * direction
    return result, Moments(m, v, mass1, mass2, state.updates + 1)


def muon_polynomial(matrix, coefficients, *, eps=1e-7):
    """An explicitly selected finite polynomial recipe, with no SVD substitution.

    Every leading dimension is an execution batch dimension. Coefficients,
    iteration count, and epsilon are algorithm policy and are supplied by tests.
    """
    matrix = fp64(matrix)
    if matrix.ndim < 2 or eps <= 0:
        raise ValueError("Muon requires matrix axes and positive epsilon")
    if matrix.ndim > 2:
        return np.stack([muon_polynomial(x, coefficients, eps=eps) for x in matrix])
    x = matrix / max(float(norm(matrix)), eps)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    for a, b, c in coefficients:
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.T if transposed else x


def polar_scientific(matrix, *, rank_rtol=0.0):
    """SVD polar target with an explicit relative numerical-rank policy.

    By default only computed zero singular values are discarded. Choosing a
    positive cutoff declares a truncated target, not a more accurate polar.
    """
    if not math.isfinite(rank_rtol) or rank_rtol < 0:
        raise ValueError("rank_rtol must be finite and nonnegative")
    matrix = fp64(matrix)
    u, singular, vh = np.linalg.svd(matrix, full_matrices=False)
    largest = np.max(singular, axis=-1, keepdims=True, initial=0)
    tolerance = rank_rtol * largest
    return (u * (singular > tolerance)[..., None, :]) @ vh


def seed_or_update(parameter, gradient, initialized):
    """SOAP seed-only contract, independent for each logical parameter."""
    if gradient is None:
        return fp64(parameter).copy(), initialized, False
    if not initialized:
        return fp64(parameter).copy(), True, False
    return fp64(parameter) - fp64(gradient), True, True


def delayed_operator_step(gradient, previous_operator, fitted_operator):
    """Apply the retained previous version, then retain the newly fitted one."""
    return fp64(previous_operator) @ fp64(gradient), fp64(fitted_operator).copy()
