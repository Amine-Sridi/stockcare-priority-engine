from collections.abc import Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient

from stockcare.api.priority_service import create_app
from stockcare.rl_env.priority_weighting_env import INITIAL_LOGITS, MAX_SINGLE_WEIGHT
from stockcare.rl_env.state_builder import OBSERVATION_SIZE
from stockcare.scoring import CRITICALITY_HEAVY_WEIGHTS, WEIGHT_NAMES, softmax

CONTEXT = {
    "stockout_rate_high": 0.2,
    "stockout_rate_medium": 0.1,
    "stockout_rate_low": 0.05,
    "season_sin": 0.5,
    "season_cos": 0.866,
    "import_disruption_active": 1.0,
    "epidemic_active": 0.0,
}
DCI_LOOKUP = {
    "INSULINE HUMAINE": {
        "criticality": 0.95,
        "irreplaceability": 0.1,
        "cold_chain_sensitive": 1.0,
        "made_in_tunisia": 0.0,
    }
}


class StubPolicy:
    def __init__(self, action):
        self.action = np.asarray(action, dtype=np.float32)
        self.calls = 0

    def predict(self, observation, deterministic=True):
        assert observation.shape == (OBSERVATION_SIZE,)
        self.calls += 1
        return self.action, None


def _client(policy) -> Iterator[TestClient]:
    with TestClient(create_app(model=policy, dci_lookup=DCI_LOOKUP)) as client:
        yield client


@pytest.fixture
def policy() -> StubPolicy:
    return StubPolicy([1.0, 0, 0, 0, 0, -1.0])


@pytest.fixture
def client(policy) -> Iterator[TestClient]:
    yield from _client(policy)


def _as_array(weights: dict) -> np.ndarray:
    return np.array([weights[name] for name in WEIGHT_NAMES])


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "n_dci": 1}


def test_initial_weights_are_the_classic_heuristic(client):
    body = client.get("/weights").json()
    assert np.allclose(_as_array(body["weights"]), CRITICALITY_HEAVY_WEIGHTS)
    assert body["fallback_used"] is False
    assert body["last_step_rejected"] is False


def test_context_steps_policy_with_training_semantics(client, policy):
    first = client.post("/context", json=CONTEXT).json()
    second = client.post("/context", json=CONTEXT).json()

    # Logits accumulate bounded deltas exactly as in PriorityWeightingEnv.
    expected_first = softmax(INITIAL_LOGITS + 0.3 * policy.action)
    expected_second = softmax(INITIAL_LOGITS + 0.6 * policy.action)
    assert np.allclose(_as_array(first["weights"]), expected_first, atol=1e-6)
    assert np.allclose(_as_array(second["weights"]), expected_second, atol=1e-6)

    # Reading weights is side-effect free.
    calls = policy.calls
    assert client.get("/weights").json()["weights"] == second["weights"]
    assert policy.calls == calls


def test_reset_restores_classic_weights(client):
    client.post("/context", json=CONTEXT)
    body = client.post("/weights/reset").json()
    assert np.allclose(_as_array(body["weights"]), CRITICALITY_HEAVY_WEIGHTS)


@pytest.mark.parametrize("action", [[np.nan] * 6, [1.0] * 3])
def test_invalid_policy_output_falls_back(action):
    for client in _client(StubPolicy(action)):
        body = client.post("/context", json=CONTEXT).json()
        assert body["fallback_used"] is True
        assert np.allclose(_as_array(body["weights"]), CRITICALITY_HEAVY_WEIGHTS)


def test_safety_cap_rejects_steps_and_keeps_previous_weights():
    # Repeatedly pushing one logit eventually exceeds the cap.
    for client in _client(StubPolicy([1.0, -1, -1, -1, -1, -1])):
        bodies = [client.post("/context", json=CONTEXT).json() for _ in range(10)]
        assert bodies[0]["last_step_rejected"] is False
        assert bodies[-1]["last_step_rejected"] is True
        assert bodies[-1]["weights"] == bodies[-2]["weights"]
        assert not any(b["fallback_used"] for b in bodies)
        assert all(max(b["weights"].values()) <= MAX_SINGLE_WEIGHT for b in bodies)


def test_priority_scores(client):
    response = client.post(
        "/priority-scores",
        json=[
            {
                "pharmacy_id": "P1",
                "dci": " insuline humaine ",
                "stockout_risk": 0.8,
                "population_impact": 0.7,
            },
            {
                "pharmacy_id": "P1",
                "dci": "UNKNOWN",
                "stockout_risk": 0.1,
                "population_impact": 0.1,
            },
        ],
    )
    assert response.status_code == 200
    known, unknown = response.json()

    expected = np.dot(CRITICALITY_HEAVY_WEIGHTS, [0.95, 0.8, 0.1, 1.0, 0.7, 0.0])
    assert known["priority"] == pytest.approx(expected)
    assert known["note"] is None
    assert unknown["priority"] is None
    assert unknown["note"] == "dci_not_found"


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/context", CONTEXT | {"stockout_rate_high": 1.5}),
        ("/context", {"season_sin": 0.0}),
        (
            "/priority-scores",
            [
                {
                    "pharmacy_id": "P1",
                    "dci": "X",
                    "stockout_risk": -1,
                    "population_impact": 0.5,
                }
            ],
        ),
    ],
)
def test_rejects_invalid_input(client, path, payload):
    assert client.post(path, json=payload).status_code == 422
