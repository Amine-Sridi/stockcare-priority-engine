"""Stateful, safety-guarded serving of the PPO weight policy.

Training semantics (see ``PriorityWeightingEnv``): weights start at the audited
classic heuristic; each decision step the policy observes the depot context plus
its current weights and emits a bounded delta on the weight logits; steps that
would breach the single-weight safety cap are rejected. Serving uses the very same
``propose_step`` function, so production weights match what the agent learned.

Each call to :meth:`WeightController.step` is one decision step (one simulated
week in training). Reading :attr:`weights` never advances the policy.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Protocol

import numpy as np

from stockcare.rl_env.priority_weighting_env import (
    DEFAULT_MAX_STEP_SIZE,
    INITIAL_LOGITS,
    MAX_SINGLE_WEIGHT,
    propose_step,
)
from stockcare.rl_env.state_builder import build_observation
from stockcare.scoring import CRITICALITY_HEAVY_WEIGHTS, N_WEIGHTS, softmax

LOGGER = logging.getLogger(__name__)


class Policy(Protocol):
    def predict(self, observation: np.ndarray, deterministic: bool = ...) -> tuple: ...


class WeightController:
    """Holds the accumulated weight logits and applies policy steps safely.

    Two distinct safety mechanisms:

    * **Step rejection** - a valid action that would breach the safety cap is
      ignored and the previous weights are kept (``last_step_rejected=True``),
      exactly as during training.
    * **Fallback** - if the policy errors or returns a malformed/non-finite action,
      the audited ``fallback_weights`` are served with ``fallback_used=True`` until
      the next successful step.
    """

    def __init__(
        self,
        model: Policy,
        *,
        max_step_size: float = DEFAULT_MAX_STEP_SIZE,
        max_single_weight: float = MAX_SINGLE_WEIGHT,
        fallback_weights: np.ndarray = CRITICALITY_HEAVY_WEIGHTS,
    ) -> None:
        self._model = model
        self._max_step_size = max_step_size
        self._max_single_weight = max_single_weight
        self._fallback_weights = np.asarray(fallback_weights, dtype=float).copy()
        self.reset()

    def reset(self) -> None:
        """Return to the classic starting weights, as at the start of an episode."""
        self._logits = INITIAL_LOGITS.copy()
        self._weights = softmax(self._logits)
        self.fallback_used = False
        self.last_step_rejected = False

    @property
    def weights(self) -> np.ndarray:
        return self._weights.copy()

    def step(self, context: Mapping[str, float]) -> np.ndarray:
        """Advance the policy one decision step for ``context``; return new weights."""
        try:
            # The policy observes its own (pre-fallback) weights, as in training.
            observation = build_observation(context, softmax(self._logits))
            action, _ = self._model.predict(observation, deterministic=True)
            action = np.asarray(action, dtype=float).reshape(-1)
            if action.shape != (N_WEIGHTS,) or not np.isfinite(action).all():
                raise ValueError(f"policy returned an invalid action: {action!r}")
        # Safety boundary: any policy failure must degrade to the audited fallback.
        except Exception as error:  # noqa: BLE001
            LOGGER.warning("Policy step failed, serving fallback weights: %s", error)
            self._weights = self._fallback_weights.copy()
            self.fallback_used = True
            self.last_step_rejected = False
            return self.weights

        self._logits, self._weights, accepted = propose_step(
            self._logits, action, self._max_step_size, self._max_single_weight
        )
        if not accepted:
            LOGGER.info("Policy step rejected by the %.2f cap", self._max_single_weight)
        self.fallback_used = False
        self.last_step_rejected = not accepted
        return self.weights
