"""Mapping between depot context dictionaries and the RL observation vector.

The observation is the depot context followed by the policy's *current* weights.
Because actions are deltas on the weight logits, the policy needs to see where the
weights currently are; without them the accumulated state would be hidden.
"""

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike

from stockcare.scoring import N_WEIGHTS

CONTEXT_FIELDS: tuple[str, ...] = (
    "stockout_rate_high",  # share of (pharmacy, medicine) pairs stocked out, by tier
    "stockout_rate_medium",
    "stockout_rate_low",
    "season_sin",
    "season_cos",
    "import_disruption_active",
    "epidemic_active",
)
OBSERVATION_SIZE = len(CONTEXT_FIELDS) + N_WEIGHTS


def build_observation(context: Mapping[str, float], weights: ArrayLike) -> np.ndarray:
    """Concatenate context (fixed field order) and current weights."""
    weights = np.asarray(weights, dtype=np.float32)
    if weights.shape != (N_WEIGHTS,):
        raise ValueError(f"weights must have shape ({N_WEIGHTS},)")
    context_values = np.asarray(
        [context[field] for field in CONTEXT_FIELDS], dtype=np.float32
    )
    return np.concatenate([context_values, weights])
