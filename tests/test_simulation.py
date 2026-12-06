import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from stockcare.digital_twin.pharmacy_simulator import (
    REWARD_COEFFICIENTS,
    PharmacyDepotSimulator,
    greedy_allocate,
)
from stockcare.rl_env.priority_weighting_env import (
    INITIAL_LOGITS,
    MAX_SINGLE_WEIGHT,
    PriorityWeightingEnv,
)
from stockcare.scoring import (
    CRITICALITY_HEAVY_WEIGHTS,
    EQUAL_WEIGHTS,
    N_WEIGHTS,
    priority_score,
    softmax,
)


class TestScoring:
    def test_softmax_is_a_distribution_and_stable(self):
        weights = softmax([1000.0, 1000.0, 0.0])
        assert np.isclose(weights.sum(), 1.0)
        assert np.allclose(weights[:2], 0.5)

    def test_priority_score_broadcasts(self):
        score = priority_score(
            EQUAL_WEIGHTS,
            criticality=np.array([[1.0, 0.0]]),
            stockout_risk=np.zeros((3, 2)),
            irreplaceability=1.0,
            cold_chain_sensitive=np.array([[True, False]]),
            population_impact=0.0,
            made_in_tunisia=0.0,
        )
        assert score.shape == (3, 2)
        assert np.allclose(score[:, 0], 3 / N_WEIGHTS)
        assert np.allclose(score[:, 1], 1 / N_WEIGHTS)

    def test_priority_score_rejects_wrong_shape(self):
        with pytest.raises(ValueError):
            priority_score(
                [1.0],
                criticality=0,
                stockout_risk=0,
                irreplaceability=0,
                cold_chain_sensitive=0,
                population_impact=0,
                made_in_tunisia=0,
            )


def _reference_greedy_allocation(gap, has_request, priority, capacity):
    allocated = np.zeros_like(gap)
    positions = np.flatnonzero(has_request.ravel())
    ranked = positions[np.argsort(-priority.ravel()[positions], kind="stable")]
    remaining = capacity
    for flat in ranked:
        if remaining <= 0:
            break
        index = np.unravel_index(flat, gap.shape)
        allocated[index] = min(gap[index], remaining)
        remaining -= allocated[index]
    return allocated


@pytest.mark.parametrize("seed", range(5))
def test_vectorised_allocation_matches_greedy_loop(seed):
    rng = np.random.default_rng(seed)
    gap = rng.uniform(0, 10, (6, 9))
    has_request = rng.random((6, 9)) > 0.3
    priority = rng.random((6, 9))
    capacity = 0.55 * (gap * has_request).sum()
    expected = _reference_greedy_allocation(gap, has_request, priority, capacity)
    actual = greedy_allocate(gap, has_request, priority, capacity)
    assert np.allclose(actual, expected)
    assert actual.sum() == pytest.approx(capacity)


class TestSimulator:
    def test_same_seed_is_reproducible(self, scored_catalogue_path, small_sim_config):
        runs = []
        for _ in range(2):
            sim = PharmacyDepotSimulator(scored_catalogue_path, small_sim_config)
            runs.append([sim.step(CRITICALITY_HEAVY_WEIGHTS)[1] for _ in range(5)])
        assert runs[0] == runs[1]

    def test_assortment_is_stratified_and_resampled_each_episode(
        self, scored_catalogue_path, small_sim_config
    ):
        sim = PharmacyDepotSimulator(scored_catalogue_path, small_sim_config)
        first = set(sim.medicines["dci"])
        assert (sim.tier == "high").sum() == 5
        assert (sim.tier == "medium").sum() == 8
        assert (sim.tier == "low").sum() == 5
        sim.reset()
        assert set(sim.medicines["dci"]) != first

    def test_kpis_are_non_negative_and_reward_is_penalty(
        self, scored_catalogue_path, small_sim_config
    ):
        sim = PharmacyDepotSimulator(scored_catalogue_path, small_sim_config)
        for _ in range(10):
            state, reward, done, kpis = sim.step(EQUAL_WEIGHTS)
            # Reward is a weighted sum of unmet shares in [0, 1]: bounded below by
            # minus the sum of coefficients.
            assert -sum(REWARD_COEFFICIENTS.values()) <= reward <= 0
            assert 0 <= kpis["high_criticality_unmet_share"] <= 1
            assert not done
            assert all(value >= 0 for value in kpis.values())
            assert 0 <= state["stockout_rate_high"] <= 1

    @pytest.mark.parametrize(
        "weights", [[0.5] * 5, [-0.1, 0.3, 0.2, 0.2, 0.2, 0.2], [np.nan] * 6]
    )
    def test_rejects_invalid_weights(
        self, scored_catalogue_path, small_sim_config, weights
    ):
        sim = PharmacyDepotSimulator(scored_catalogue_path, small_sim_config)
        with pytest.raises(ValueError):
            sim.step(weights)

    def test_rejects_more_medicines_than_available(self, scored_catalogue_path):
        config = {"medicines_per_tier": {"high": 10_000, "medium": 1, "low": 1}}
        with pytest.raises(ValueError, match="scored DCI values"):
            PharmacyDepotSimulator(scored_catalogue_path, config)


class TestPriorityWeightingEnv:
    def test_passes_gymnasium_checks(self, scored_catalogue_path, small_sim_config):
        check_env(
            PriorityWeightingEnv(scored_catalogue_path, small_sim_config),
            skip_render_check=True,
        )

    def test_episode_truncates_and_weights_stay_valid(
        self, scored_catalogue_path, small_sim_config
    ):
        env = PriorityWeightingEnv(
            scored_catalogue_path, small_sim_config, episode_length=4
        )
        observation, info = env.reset(seed=0)
        assert np.allclose(info["weights"], CRITICALITY_HEAVY_WEIGHTS)
        # Observation = context followed by the current weights.
        assert np.allclose(observation[-N_WEIGHTS:], CRITICALITY_HEAVY_WEIGHTS)

        truncated = False
        steps = 0
        while not truncated:
            _, _, terminated, truncated, info = env.step(
                np.ones(N_WEIGHTS, dtype=np.float32)
            )
            steps += 1
            assert not terminated
            assert np.isclose(info["weights"].sum(), 1.0, atol=1e-6)
        assert steps == 4

    def test_action_is_bounded_logit_delta(
        self, scored_catalogue_path, small_sim_config
    ):
        env = PriorityWeightingEnv(
            scored_catalogue_path, small_sim_config, max_step_size=0.3
        )
        env.reset(seed=0)
        action = np.array([100.0, 0, 0, 0, 0, 0], dtype=np.float32)  # clipped to 1.0
        _, _, _, _, info = env.step(action)
        expected = softmax(INITIAL_LOGITS + [0.3, 0, 0, 0, 0, 0])
        assert np.allclose(info["weights"], expected, atol=1e-6)

    def test_safety_cap_is_enforced_during_training(
        self, scored_catalogue_path, small_sim_config
    ):
        env = PriorityWeightingEnv(scored_catalogue_path, small_sim_config)
        env.reset(seed=0)
        action = np.array([1.0, -1, -1, -1, -1, -1], dtype=np.float32)
        infos = [env.step(action)[4] for _ in range(15)]
        assert any(info["step_rejected"] for info in infos)
        assert all(info["weights"].max() <= MAX_SINGLE_WEIGHT + 1e-6 for info in infos)


def test_shocks_persist_and_epidemics_are_seasonal(
    scored_catalogue_path, small_sim_config
):
    sim = PharmacyDepotSimulator(scored_catalogue_path, small_sim_config | {"seed": 3})
    disruption, epidemic, season = [], [], []
    for _ in range(150):
        sim.reset()
        for _ in range(26):
            state = sim.step(EQUAL_WEIGHTS)[0]
            disruption.append(state["import_disruption_active"])
            epidemic.append(state["epidemic_active"])
            season.append(state["season_cos"])
    disruption, epidemic, season = map(np.array, (disruption, epidemic, season))
    # Persistence: an active shock is far more likely to stay active than to start.
    assert disruption[1:][disruption[:-1] == 1].mean() > 0.6
    assert 0.1 < disruption.mean() < 0.3
    assert epidemic[season > 0.5].mean() > epidemic[season < -0.5].mean()
