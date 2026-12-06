"""Gymnasium environment in which an agent adapts priority weights week by week.

Weight dynamics (shared verbatim with the serving layer, see ``propose_step``):

* Each episode starts at the audited classic weights, so "do nothing" equals the
  classic heuristic and the agent learns *adjustments* around it.
* The action is a bounded delta on the weight logits, so a single action cannot
  swing the allocation policy abruptly::

      logits_t = logits_{t-1} + max_step_size * clip(action_t, -1, 1)
      weights_t = softmax(logits_t)

* A step that would put more than ``MAX_SINGLE_WEIGHT`` on one factor is rejected
  and the previous weights are kept. Enforcing the production safety cap during
  training means the agent learns a policy that is actually deployable.

The observation is the depot context plus the current weights. The reward is a
weighted sum of unmet-demand shares (see ``pharmacy_simulator``), already O(1).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from stockcare import paths
from stockcare.digital_twin.pharmacy_simulator import PharmacyDepotSimulator
from stockcare.rl_env.state_builder import OBSERVATION_SIZE, build_observation
from stockcare.scoring import CRITICALITY_HEAVY_WEIGHTS, N_WEIGHTS, softmax

DEFAULT_MAX_STEP_SIZE = 0.3
DEFAULT_EPISODE_LENGTH = 26  # weeks
MAX_SINGLE_WEIGHT = 0.85
INITIAL_LOGITS = np.log(CRITICALITY_HEAVY_WEIGHTS)


def propose_step(
    logits: np.ndarray,
    action: np.ndarray,
    max_step_size: float = DEFAULT_MAX_STEP_SIZE,
    max_single_weight: float = MAX_SINGLE_WEIGHT,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Apply one bounded policy action.

    Returns ``(logits, weights, accepted)``. If the candidate weights breach the
    safety cap, the step is rejected and the input logits are returned unchanged.
    """
    candidate = logits + np.clip(action, -1.0, 1.0) * max_step_size
    weights = softmax(candidate)
    if weights.max() > max_single_weight:
        return logits, softmax(logits), False
    return candidate, weights, True


class PriorityWeightingEnv(gym.Env):
    """Gymnasium wrapper that nudges allocation-weight logits over an episode."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        catalogue_scored_path: Path | str,
        simulator_config: dict[str, Any] | None = None,
        max_step_size: float = DEFAULT_MAX_STEP_SIZE,
        episode_length: int = DEFAULT_EPISODE_LENGTH,
    ) -> None:
        super().__init__()
        self.sim = PharmacyDepotSimulator(catalogue_scored_path, simulator_config)
        self.max_step_size = float(max_step_size)
        self.episode_length = int(episode_length)

        if self.max_step_size <= 0:
            raise ValueError("max_step_size must be positive")
        if self.episode_length <= 0:
            raise ValueError("episode_length must be positive")

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(N_WEIGHTS,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBSERVATION_SIZE,), dtype=np.float32
        )
        self._weight_logits = INITIAL_LOGITS.copy()
        self.t = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.sim.rng = np.random.default_rng(seed)

        self._weight_logits = INITIAL_LOGITS.copy()
        self.t = 0
        weights = softmax(self._weight_logits)
        observation = build_observation(self.sim.reset(), weights)
        info = {"weights": weights.astype(np.float32)}
        return observation, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape:
            raise ValueError(f"action must have shape {self.action_space.shape}")
        if not np.all(np.isfinite(action)):
            raise ValueError("action must contain only finite values")

        self._weight_logits, weights, accepted = propose_step(
            self._weight_logits, action, self.max_step_size
        )

        state, reward, _, kpis = self.sim.step(weights)
        self.t += 1
        observation = build_observation(state, weights)
        truncated = self.t >= self.episode_length
        info = {
            "weights": weights.astype(np.float32),
            "step_rejected": not accepted,
            **kpis,
        }
        return observation, float(reward), False, truncated, info


def main() -> None:
    from gymnasium.utils.env_checker import check_env

    check_env(PriorityWeightingEnv(paths.SCORED_CATALOGUE), skip_render_check=True)
    print("Gymnasium check_env passed")


if __name__ == "__main__":
    main()
