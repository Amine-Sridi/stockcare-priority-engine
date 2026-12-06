"""Shared priority-scoring primitives used by the simulator, API and exports.

For pharmacy ``i`` and medicine ``m``::

    priority(i, m) = w0 * criticality(m)
                   + w1 * stockout_risk(i, m)
                   + w2 * irreplaceability(m)
                   + w3 * cold_chain_sensitive(m)
                   + w4 * population_impact(i, m)
                   + w5 * made_in_tunisia(m)

Weights are non-negative and sum to one.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

WEIGHT_NAMES: tuple[str, ...] = (
    "criticality",
    "stockout_risk",
    "irreplaceability",
    "cold_chain",
    "population_impact",
    "local_manufacturing",
)
N_WEIGHTS = len(WEIGHT_NAMES)

EQUAL_WEIGHTS = np.full(N_WEIGHTS, 1.0 / N_WEIGHTS)
# Strongest static heuristic in this project; also the API safety fallback.
CRITICALITY_HEAVY_WEIGHTS = np.array([0.55, 0.15, 0.10, 0.10, 0.05, 0.05])


def softmax(logits: ArrayLike) -> np.ndarray:
    """Numerically stable softmax over a 1-D logit vector."""
    logits = np.asarray(logits, dtype=float)
    exponentials = np.exp(logits - np.max(logits))
    return exponentials / exponentials.sum()


def weights_to_dict(weights: ArrayLike) -> dict[str, float]:
    return {
        name: float(value) for name, value in zip(WEIGHT_NAMES, weights, strict=True)
    }


def priority_score(
    weights: ArrayLike,
    *,
    criticality: ArrayLike,
    stockout_risk: ArrayLike,
    irreplaceability: ArrayLike,
    cold_chain_sensitive: ArrayLike,
    population_impact: ArrayLike,
    made_in_tunisia: ArrayLike,
) -> np.ndarray:
    """Weighted sum of the six priority factors.

    Factor arguments may be scalars or NumPy arrays; standard broadcasting applies,
    so the same function scores a single request or a pharmacy x medicine matrix.
    """
    w = np.asarray(weights, dtype=float)
    if w.shape != (N_WEIGHTS,):
        raise ValueError(f"weights must have shape ({N_WEIGHTS},), got {w.shape}")
    return (
        w[0] * np.asarray(criticality, dtype=float)
        + w[1] * np.asarray(stockout_risk, dtype=float)
        + w[2] * np.asarray(irreplaceability, dtype=float)
        + w[3] * np.asarray(cold_chain_sensitive, dtype=float)
        + w[4] * np.asarray(population_impact, dtype=float)
        + w[5] * np.asarray(made_in_tunisia, dtype=float)
    )
