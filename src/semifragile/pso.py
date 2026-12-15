"""Particle swarm optimisation over a box-bounded search space."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def maximise(
    objective: Callable[[np.ndarray], float],
    bounds: Sequence[tuple[float, float]],
    particles: int = 6,
    iterations: int = 5,
    inertia: float = 0.7,
    cognitive: float = 1.5,
    social: float = 1.5,
    seed: int = 0,
) -> tuple[np.ndarray, float, list[float]]:
    """Return the best position, its score, and the best score per iteration."""
    rng = np.random.default_rng(seed)
    low, high = np.array(bounds, dtype=float).T
    position = rng.uniform(low, high, (particles, len(low)))
    velocity = rng.uniform(-1, 1, position.shape) * (high - low) * 0.1

    best_position = position.copy()
    best_score = np.array([objective(p) for p in position])
    leader = int(best_score.argmax())
    history = [float(best_score[leader])]

    for _ in range(iterations):
        r1, r2 = rng.random(position.shape), rng.random(position.shape)
        velocity = (
            inertia * velocity
            + cognitive * r1 * (best_position - position)
            + social * r2 * (best_position[leader] - position)
        )
        position = np.clip(position + velocity, low, high)
        score = np.array([objective(p) for p in position])
        improved = score > best_score
        best_position[improved] = position[improved]
        best_score[improved] = score[improved]
        leader = int(best_score.argmax())
        history.append(float(best_score[leader]))

    return best_position[leader].copy(), float(best_score[leader]), history
