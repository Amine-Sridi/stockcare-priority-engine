"""Train PPO agents that adapt the six priority weights to depot conditions.

Several seeds are trained because single-seed RL results are unreliable. Each run
checkpoints its best model on a *validation* simulator stream; the deployed model
is the checkpoint with the best validation reward. Test episodes (used in
``stockcare.evaluation``) are never seen during training or model selection.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback

from stockcare import paths
from stockcare.rl_env.priority_weighting_env import PriorityWeightingEnv

TOTAL_TIMESTEPS = 100_000
TRAIN_SEEDS = (42, 43, 44)
VALIDATION_SEED_OFFSET = 1_000  # validation stream: seed + 1000 (test uses 10_000+)
TRAINING_SUMMARY = paths.MODELS_DIR / "training_summary.json"


def seed_dir(seed: int) -> Path:
    return paths.MODELS_DIR / f"seed_{seed}"


def train(
    catalogue_path: Path,
    output_dir: Path,
    seed: int,
    total_timesteps: int = TOTAL_TIMESTEPS,
) -> float:
    """Train one PPO run; return its best validation mean episode reward."""
    output_dir.mkdir(parents=True, exist_ok=True)

    env = PriorityWeightingEnv(catalogue_path, simulator_config={"seed": seed})
    eval_env = PriorityWeightingEnv(
        catalogue_path, simulator_config={"seed": seed + VALIDATION_SEED_OFFSET}
    )
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(output_dir),
        log_path=str(output_dir),
        eval_freq=2_000,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
        verbose=0,
    )

    model = PPO(
        "MlpPolicy",
        env,
        n_steps=512,
        batch_size=64,
        learning_rate=3e-4,
        gamma=0.95,
        seed=seed,
        policy_kwargs={"net_arch": [64, 64]},
        verbose=0,
    )
    model.learn(total_timesteps=total_timesteps, callback=eval_callback)
    model.save(output_dir / "final_model.zip")
    env.close()
    eval_env.close()
    return float(eval_callback.best_mean_reward)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(TRAIN_SEEDS))
    args = parser.parse_args()

    validation = {}
    for seed in args.seeds:
        validation[seed] = train(
            paths.SCORED_CATALOGUE, seed_dir(seed), seed, args.timesteps
        )
        print(f"seed {seed}: best validation reward {validation[seed]:.4f}")

    selected = max(validation, key=validation.get)
    shutil.copyfile(seed_dir(selected) / "best_model.zip", paths.PPO_MODEL)
    TRAINING_SUMMARY.write_text(
        json.dumps(
            {
                "total_timesteps": args.timesteps,
                "validation_best_mean_reward": {
                    str(seed): reward for seed, reward in validation.items()
                },
                "deployed_seed": selected,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Deployed seed {selected} -> {paths.PPO_MODEL}")


if __name__ == "__main__":
    main()
