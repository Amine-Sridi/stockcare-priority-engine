"""Compare PPO policies with static weightings on held-out test episodes.

Test episodes use simulator seeds 10_000+, disjoint from the training (42-44) and
validation (1_042-1_044) streams, and each episode draws its own medicine
assortment. PPO is reported as mean +/- std across independently trained seeds.

Also runs an adaptivity ablation: each PPO policy's average weights are frozen and
evaluated as a static policy. If PPO only matches its frozen self, the gain comes
from better weight *balance*, not from adapting to conditions.

Writes ``reports/rl_vs_classic_comparison.md`` and ``.png``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

from stockcare import paths
from stockcare.evaluation.rollouts import (
    METRIC_NAMES,
    SHARE_KPIS,
    evaluate_fixed_weights,
    evaluate_policy,
)
from stockcare.evaluation.tune_static_weights import load_tuned_weights
from stockcare.rl_agent.train_ppo import TRAINING_SUMMARY, seed_dir
from stockcare.rl_env.priority_weighting_env import PriorityWeightingEnv
from stockcare.rl_env.state_builder import CONTEXT_FIELDS
from stockcare.scoring import CRITICALITY_HEAVY_WEIGHTS, EQUAL_WEIGHTS, WEIGHT_NAMES

TEST_SEED = 10_000
PROFILE_SEED = 30_000
N_TEST_EPISODES = 50

LABELS = {
    "high_criticality_unmet_share": "High-criticality unmet demand",
    "cold_chain_unmet_share": "Cold-chain unmet demand",
    "criticality_weighted_unmet_share": "Criticality-weighted unmet demand",
    "population_weighted_unmet_share": "Population-weighted unmet demand",
    "prolonged_stockout_share": "Pairs in prolonged stockout (2+ weeks)",
    "total_reward": "Mean episode reward",
}
POLICY_LABELS = {
    "classic": "Classic (hand-picked)",
    "tuned": "Best static (tuned)",
    "ppo": "PPO (adaptive)",
}
TABLE_LABELS = {
    "equal": "Equal weights",
    **POLICY_LABELS,
    "ppo_frozen": "PPO weights frozen (ablation)",
}
REGIMES = ("calm", "import disruption", "epidemic")
COLORS = {"classic": "#257de0", "tuned": "#f47230", "ppo": "#00b894"}
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"

Results = dict[str, dict[str, tuple[float, float]]]
Profile = dict[str, np.ndarray]


def _trained_seeds() -> list[int]:
    summary = json.loads(TRAINING_SUMMARY.read_text(encoding="utf-8"))
    return [int(seed) for seed in summary["validation_best_mean_reward"]]


def weight_profile(
    env: PriorityWeightingEnv, model: PPO, n_episodes: int, seed: int
) -> Profile:
    """Mean weights chosen by ``model`` overall and in each shock regime."""
    records: list[tuple[np.ndarray, str]] = []
    for episode in range(n_episodes):
        observation, _ = env.reset(seed=seed + episode)
        done = False
        while not done:
            # Regime as *observed* by the policy when it chose these weights.
            context = dict(zip(CONTEXT_FIELDS, observation, strict=False))
            if context["epidemic_active"]:
                regime = "epidemic"
            elif context["import_disruption_active"]:
                regime = "import disruption"
            else:
                regime = "calm"
            action, _ = model.predict(observation, deterministic=True)
            observation, _, terminated, truncated, info = env.step(action)
            records.append((info["weights"], regime))
            done = terminated or truncated
    profile = {"all": np.mean([w for w, _ in records], axis=0)}
    for regime in REGIMES:
        weights = [w for w, r in records if r == regime]
        if weights:
            profile[regime] = np.mean(weights, axis=0)
    return profile


def _aggregate(per_seed: list[dict[str, float]]) -> dict[str, tuple[float, float]]:
    return {
        metric: (
            float(np.mean([run[metric] for run in per_seed])),
            float(np.std([run[metric] for run in per_seed])),
        )
        for metric in METRIC_NAMES
    }


def run_evaluation() -> tuple[Results, Profile]:
    """Metrics per policy as ``(mean, std across seeds)``, plus the deployed
    policy's average weights in each shock regime."""
    env = PriorityWeightingEnv(paths.SCORED_CATALOGUE)
    results: Results = {}
    static = [
        ("equal", EQUAL_WEIGHTS),
        ("classic", CRITICALITY_HEAVY_WEIGHTS),
        ("tuned", load_tuned_weights()),
    ]
    for name, weights in static:
        metrics = evaluate_fixed_weights(env, weights, N_TEST_EPISODES, TEST_SEED)
        results[name] = {metric: (value, 0.0) for metric, value in metrics.items()}

    adaptive, frozen = [], []
    for seed in _trained_seeds():
        model = PPO.load(seed_dir(seed) / "best_model.zip")
        adaptive.append(evaluate_policy(env, model, N_TEST_EPISODES, TEST_SEED))
        # Profile on separate seeds so the ablation never peeks at test episodes.
        mean_weights = weight_profile(env, model, 20, PROFILE_SEED)["all"]
        frozen.append(
            evaluate_fixed_weights(env, mean_weights, N_TEST_EPISODES, TEST_SEED)
        )
    results["ppo"] = _aggregate(adaptive)
    results["ppo_frozen"] = _aggregate(frozen)

    profile = weight_profile(env, PPO.load(paths.PPO_MODEL), N_TEST_EPISODES, TEST_SEED)
    profile["tuned static"] = load_tuned_weights()
    env.close()
    return results, profile


def build_profile_table(profile: Profile) -> str:
    header = "| Weights | " + " | ".join(WEIGHT_NAMES) + " |"
    lines = [header, "|---|" + "---:|" * len(WEIGHT_NAMES)]
    rows = [("tuned static", "Best static (tuned)")] + [
        (regime, f"PPO, {regime} weeks") for regime in REGIMES if regime in profile
    ]
    for key, label in rows:
        cells = " | ".join(f"{value:.3f}" for value in profile[key])
        lines.append(f"| {label} | {cells} |")
    return "\n".join(lines)


def _format(metric: str, mean: float, std: float) -> str:
    if metric in SHARE_KPIS:
        return f"{mean * 100:.1f}%" + (f" ± {std * 100:.1f}" if std else "")
    return f"{mean:.3f}" + (f" ± {std:.3f}" if std else "")


def build_table(results: Results) -> str:
    header = "| Metric | " + " | ".join(TABLE_LABELS.values()) + " |"
    lines = [header, "|---|" + "---:|" * len(TABLE_LABELS)]
    for metric in METRIC_NAMES:
        cells = [_format(metric, *results[policy][metric]) for policy in TABLE_LABELS]
        lines.append(f"| {LABELS[metric]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_comparison(results: Results, output: Path) -> None:
    metrics = list(SHARE_KPIS)
    bar_height = 0.26
    fig, ax = plt.subplots(figsize=(10, 6.8))

    for offset, policy in enumerate(POLICY_LABELS):
        y = np.arange(len(metrics)) + (offset - 1) * bar_height
        means = [results[policy][m][0] * 100 for m in metrics]
        stds = [results[policy][m][1] * 100 for m in metrics]
        ax.barh(
            y,
            means,
            height=bar_height - 0.03,
            color=COLORS[policy],
            label=POLICY_LABELS[policy],
            xerr=stds if any(stds) else None,
            error_kw={"ecolor": TEXT_SECONDARY, "capsize": 3, "elinewidth": 1},
        )
        for y_pos, mean, std in zip(y, means, stds, strict=True):
            label = f"{mean:.1f}%" + (f" ± {std:.1f}" if std else "")
            ax.text(
                mean + std + 0.6,
                y_pos,
                label,
                va="center",
                fontsize=8.5,
                color=TEXT_PRIMARY,
            )

    upper = max(r[m][0] + r[m][1] for r in results.values() for m in metrics)
    ax.set_xlim(0, upper * 100 * 1.25)
    ax.set_yticks(np.arange(len(metrics)), [LABELS[m] for m in metrics])
    ax.invert_yaxis()
    ax.set_xlabel(
        "Share of requested volume left unmet (%; lower is better)",
        color=TEXT_SECONDARY,
    )
    ax.set_title(
        f"Unmet demand, {N_TEST_EPISODES} held-out episodes (PPO: mean ± std, 3 seeds)",
        loc="left",
        color=TEXT_PRIMARY,
        fontsize=12,
    )
    ax.legend(frameon=False, loc="lower right")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(axis="x", colors=TEXT_SECONDARY)
    ax.tick_params(axis="y", length=0, labelcolor=TEXT_PRIMARY)
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    results, profile = run_evaluation()
    report = (
        f"## Held-out test episodes (n={N_TEST_EPISODES})\n\n"
        + build_table(results)
        + "\n\n## Weights chosen by the deployed PPO policy, by regime\n\n"
        + build_profile_table(profile)
        + "\n"
    )
    print(report)

    paths.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (paths.REPORTS_DIR / "rl_vs_classic_comparison.md").write_text(
        report, encoding="utf-8"
    )
    plot_comparison(results, paths.REPORTS_DIR / "rl_vs_classic_comparison.png")


if __name__ == "__main__":
    main()
