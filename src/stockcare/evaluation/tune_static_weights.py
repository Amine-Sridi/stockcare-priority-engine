"""Find the best *fixed* weight vector by random search on validation episodes.

A learned adaptive policy is only worth deploying if it beats the best static
weighting, not just a hand-picked one. This script builds that stronger baseline.
Candidates obey the same single-weight safety cap as the RL policy, and are scored
on validation seeds disjoint from the test seeds used in the final comparison.
"""

from __future__ import annotations

import json

import numpy as np

from stockcare import paths
from stockcare.evaluation.rollouts import evaluate_fixed_weights
from stockcare.rl_env.priority_weighting_env import (
    MAX_SINGLE_WEIGHT,
    PriorityWeightingEnv,
)
from stockcare.scoring import (
    CRITICALITY_HEAVY_WEIGHTS,
    EQUAL_WEIGHTS,
    N_WEIGHTS,
    weights_to_dict,
)

TUNED_WEIGHTS_PATH = paths.MODELS_DIR / "static_tuned_weights.json"
# Disjoint from RL training (42+), RL validation (1_042+) and test (10_000+) seeds.
VALIDATION_SEED = 5_000
N_VALIDATION_EPISODES = 20
N_RANDOM_CANDIDATES = 300
SEARCH_SEED = 0


def candidate_weights(n_random: int, seed: int) -> list[np.ndarray]:
    """Hand-picked anchors plus Dirichlet samples that respect the safety cap."""
    rng = np.random.default_rng(seed)
    capped_criticality = np.full(N_WEIGHTS, (1 - MAX_SINGLE_WEIGHT) / (N_WEIGHTS - 1))
    capped_criticality[0] = MAX_SINGLE_WEIGHT
    candidates = [EQUAL_WEIGHTS, CRITICALITY_HEAVY_WEIGHTS, capped_criticality]
    while len(candidates) < n_random + 3:
        sample = rng.dirichlet(np.full(N_WEIGHTS, 0.7))
        if sample.max() <= MAX_SINGLE_WEIGHT:
            candidates.append(sample)
    return candidates


def load_tuned_weights() -> np.ndarray:
    data = json.loads(TUNED_WEIGHTS_PATH.read_text(encoding="utf-8"))
    return np.array(list(data["weights"].values()), dtype=float)


def main() -> None:
    env = PriorityWeightingEnv(paths.SCORED_CATALOGUE)
    best_weights, best_reward = None, -np.inf
    candidates = candidate_weights(N_RANDOM_CANDIDATES, SEARCH_SEED)
    for index, weights in enumerate(candidates):
        reward = evaluate_fixed_weights(
            env, weights, N_VALIDATION_EPISODES, VALIDATION_SEED
        )["total_reward"]
        if reward > best_reward:
            best_weights, best_reward = weights, reward
            print(
                f"[{index:>3}/{len(candidates)}] new best {reward:.4f}: "
                f"{np.round(weights, 3).tolist()}"
            )
    env.close()

    TUNED_WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TUNED_WEIGHTS_PATH.write_text(
        json.dumps(
            {
                "weights": weights_to_dict(best_weights),
                "validation_mean_reward": best_reward,
                "n_candidates": len(candidates),
                "n_validation_episodes": N_VALIDATION_EPISODES,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved best static weights to {TUNED_WEIGHTS_PATH}")


if __name__ == "__main__":
    main()
