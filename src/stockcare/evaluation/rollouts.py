"""Episode rollouts for comparing fixed-weight heuristics with a learned policy.

Both helpers reseed the simulator identically per episode (``seed + episode``), so
a fixed-weight baseline and the PPO policy face the same assortment, demand and
shocks. Use evaluation seeds disjoint from the training seeds.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from stockcare.rl_env.priority_weighting_env import PriorityWeightingEnv

# Episode-level unmet-demand share = total unmet volume / total requested volume.
SHARE_KPIS: dict[str, tuple[str, str]] = {
    "high_criticality_unmet_share": (
        "high_criticality_unmet",
        "high_criticality_requested",
    ),
    "cold_chain_unmet_share": ("cold_chain_unmet", "cold_chain_requested"),
    "criticality_weighted_unmet_share": (
        "criticality_weighted_unmet",
        "criticality_weighted_requested",
    ),
    "population_weighted_unmet_share": (
        "population_weighted_unmet",
        "population_weighted_requested",
    ),
    "prolonged_stockout_share": ("prolonged_stockout_pairs", "n_pairs"),
}
VOLUME_KPIS = tuple(name for pair in SHARE_KPIS.values() for name in pair)
METRIC_NAMES: tuple[str, ...] = (*SHARE_KPIS, "total_reward")


class Policy(Protocol):
    def predict(self, observation: np.ndarray, deterministic: bool = ...) -> tuple: ...


def _episode_metrics(totals: dict[str, float]) -> dict[str, float]:
    metrics = {
        name: totals[unmet] / totals[requested] if totals[requested] > 0 else 0.0
        for name, (unmet, requested) in SHARE_KPIS.items()
    }
    metrics["total_reward"] = totals["total_reward"]
    return metrics


def _mean_over_episodes(
    run_episode: Callable[[int], dict[str, float]], n_episodes: int, seed: int
) -> dict[str, float]:
    episodes = [
        _episode_metrics(run_episode(seed + episode)) for episode in range(n_episodes)
    ]
    return {
        name: float(np.mean([episode[name] for episode in episodes]))
        for name in METRIC_NAMES
    }


def evaluate_fixed_weights(
    env: PriorityWeightingEnv, weights: ArrayLike, n_episodes: int, seed: int
) -> dict[str, float]:
    """Mean per-episode metrics when allocation uses a constant weight vector."""
    weights = np.asarray(weights, dtype=float)

    def run_episode(episode_seed: int) -> dict[str, float]:
        env.sim.rng = np.random.default_rng(episode_seed)
        env.sim.reset()
        totals = dict.fromkeys((*VOLUME_KPIS, "total_reward"), 0.0)
        for _ in range(env.episode_length):
            _, raw_reward, _, kpis = env.sim.step(weights)
            for name in VOLUME_KPIS:
                totals[name] += kpis[name]
            totals["total_reward"] += raw_reward
        return totals

    return _mean_over_episodes(run_episode, n_episodes, seed)


def evaluate_policy(
    env: PriorityWeightingEnv, model: Policy, n_episodes: int, seed: int
) -> dict[str, float]:
    """Mean per-episode metrics when a policy adapts the weights each week."""

    def run_episode(episode_seed: int) -> dict[str, float]:
        observation, _ = env.reset(seed=episode_seed)
        totals = dict.fromkeys((*VOLUME_KPIS, "total_reward"), 0.0)
        done = False
        while not done:
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            for name in VOLUME_KPIS:
                totals[name] += info[name]
            totals["total_reward"] += reward
            done = terminated or truncated
        return totals

    return _mean_over_episodes(run_episode, n_episodes, seed)
