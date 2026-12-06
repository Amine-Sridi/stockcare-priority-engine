# StockCare Priority Engine

[![CI](https://github.com/Amine-Sridi/stockcare-priority-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Amine-Sridi/stockcare-priority-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)

**Which pharmacy should get the last box of insulin?** When a medicine depot cannot
fill every order, someone has to decide which requests come first. StockCare turns
Tunisia's national medicine registry (6,058 authorised products, 1,088 active
ingredients) into a **priority score per pharmacy and medicine**. It then trains a
**reinforcement-learning agent** to tune how that score is weighted under scarcity,
shortages, epidemics and import disruptions.

The service is the scoring layer of a larger distribution system. It takes stock
signals from upstream and serves priorities to a downstream routing engine through
a REST API.

> Decision-support prototype evaluated in simulation. It is not a clinical system,
> and the results below are simulator evidence, not real-world outcomes.

![Architecture](docs/priority_engine_diagram_soft.png)

## Key results

| | Mean episode reward (higher is better) | vs. hand-picked weights |
|---|---:|---:|
| Classic weights (hand-picked) | −11.43 | — |
| Best static weights (random search, 303 candidates) | −8.74 | +23.5% |
| **PPO agent (3 seeds)** | **−8.71 ± 0.04** | **+23.8%** |
| PPO's average weights, frozen (ablation) | −8.64 ± 0.02 | +24.4% |

Measured on 50 held-out simulator episodes. Each episode draws a medicine
assortment and shock sequence that the agent never saw in training.

**What the evidence supports:**

1. **Weight balance matters a lot.** Both the tuned static weights and PPO cut the
   overall penalty by about 24% versus the hand-picked weights. Unmet demand
   weighted by criticality drops from 22.5% to 17.3% with tuned static weights,
   and to 12.8% with PPO.
2. **Adaptivity, in this simulator, does not.** Freezing PPO's average weights into
   a static policy performs as well as letting it adapt week by week. The agent
   shifts its weights only slightly between calm, disruption and epidemic weeks
   (see [the report](reports/rl_vs_classic_comparison.md)). The reason is
   structural. Shocks hit *specific* medicines, but the policy only observes
   depot-wide signals. A global re-weighting therefore cannot target the affected
   medicines, and their effect already reaches the score through each pair's own
   `stockout_risk`.
3. **Recommendation:** deploy a static weighting tuned by PPO or by search. Only
   revisit adaptive weighting if the upstream layer can supply medicine-level
   shock signals.

![Results](reports/rl_vs_classic_comparison.png)

The trade-off is visible above. PPO reduces criticality-weighted unmet demand
further than the tuned static policy, at the cost of more population-weighted unmet
demand. That balance is set by the reward coefficients, which are a policy decision
rather than a modelling one.

## How it works

```text
AMM registry (.xlsx)
   │  load_amm                     clean schema, normalise types/dates, data-contract checks
   ▼
feature_engineering                substitutability, cold-chain rules, local manufacturing
   │
train_criticality_regressor        pharmacist labels (authoritative) + ridge model for the rest
   │
   ├──► export_priorities          static catalogue-wide ranking (CSV)
   ▼
pharmacy_simulator                 20 pharmacies, 60-medicine assortment/episode, Markov shocks
   │
priority_weighting_env             Gymnasium env: observe depot state + weights, nudge logits
   │
   ├──► tune_static_weights        best fixed weights by random search (baseline)
   ▼
train_ppo                          Stable-Baselines3 PPO, 3 seeds, validation-based selection
   │
compare_rl_vs_classic              held-out test + adaptivity ablation → reports/
   ▼
priority_service (FastAPI)         live weights + batch scoring with safety guards
```

### The priority score

For pharmacy *i* and medicine *m*:

```text
priority(i, m) = w₀·criticality(m) + w₁·stockout_risk(i, m) + w₂·irreplaceability(m)
               + w₃·cold_chain(m)  + w₄·population_impact(i, m) + w₅·made_in_tunisia(m)
```

| Factor | Meaning | Source |
|---|---|---|
| `criticality` | Clinical importance, 0–1 | 119 pharmacist-reviewed labels; ridge model for the rest |
| `stockout_risk` | How long this pharmacy has been out of this medicine | Upstream stock signals |
| `irreplaceability` | `1 / (1 + same-DCI, same-dose substitutes)` | AMM registry |
| `cold_chain` | Needs refrigeration | Rules on DCI, dosage form, product type |
| `population_impact` | Local demand importance | Upstream signals |
| `made_in_tunisia` | Share of the DCI's products made locally | AMM country field |

### Simulator and reward

Every week, pharmacies consume stock under Poisson demand and request
replenishment. The depot can fill only **55%** of requested volume, so it serves
requests greedily in priority order. Import disruptions and epidemics are
**persistent Markov processes**, and epidemics are more frequent in winter.

The reward penalises the share of requested volume left unmet. Each term maps to a
factor in the score, so no factor can be ignored for free:

| Reward term | Coefficient | Linked factor |
|---|---:|---|
| High-criticality unmet share (criticality ≥ 0.55) | 1.0 | criticality |
| Cold-chain unmet share | 1.5 | cold_chain |
| Criticality-weighted unmet share | 0.5 | criticality |
| Population-weighted unmet share | 0.5 | population_impact |
| Share of pairs in a stockout for 2+ weeks | 1.0 | stockout_risk |

### Design decisions

- **Pharmacist labels are ground truth.** The model only fills gaps, annotated DCIs
  keep their exact score, and the pipeline fails if that is ever violated.
- **The simplest model that works.** With 119 labels, repeated 5-fold CV showed
  LightGBM and random forests doing no better than predicting the mean (MAE 0.168
  vs 0.169). A standardised ridge regression reached 0.142, so the project uses
  ridge.
- **The agent adapts around the audited heuristic.** Each episode starts at the
  classic weights, and actions are bounded deltas on the logits:
  `logits += 0.3 · clip(action, −1, 1)`. Doing nothing is therefore exactly the
  classic policy.
- **Safety constraints are learned, not bolted on.** A step that would put more
  than 85% weight on one factor is rejected, both in training and in serving. The
  agent therefore learns a policy that is actually deployable.
- **Train/serve parity.** The API's `WeightController` calls the same
  `propose_step` function as the environment and builds the same observation
  (context plus current weights).
- **An honest evaluation.** Train, validation and test simulator seeds are
  disjoint. Medicine assortments are resampled every episode. PPO is reported
  across 3 seeds, the deployed checkpoint is chosen on validation only, and PPO is
  compared against a *tuned* static baseline, not just a hand-picked one.

## Quick start

Requires Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                               # 46 tests, ~5 s
uvicorn stockcare.api.priority_service:app --reload  # trained model is included
```

Open the interactive API docs at <http://127.0.0.1:8000/docs>.

### API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness and catalogue size |
| `POST` | `/context` | Submit depot state; advances the policy one step; returns new weights |
| `GET` | `/weights` | Current weights (read-only) |
| `POST` | `/weights/reset` | Reset to the classic starting weights |
| `POST` | `/priority-scores` | Score a batch of `(pharmacy, DCI)` requests |

```bash
curl -X POST localhost:8000/context -H "Content-Type: application/json" -d '{
  "stockout_rate_high": 0.20, "stockout_rate_medium": 0.10, "stockout_rate_low": 0.05,
  "season_sin": 0.50, "season_cos": 0.866, "import_disruption_active": 1, "epidemic_active": 0
}'

curl -X POST localhost:8000/priority-scores -H "Content-Type: application/json" -d '[
  {"pharmacy_id": "PHARMACY_001", "dci": "INSULINE HUMAINE", "stockout_risk": 0.8, "population_impact": 0.7}
]'
```

Every weights response reports `fallback_used`, which is true if the policy failed
and the audited classic weights are being served. It also reports
`last_step_rejected`, which is true if the last step would have breached the 85%
cap. Inputs are range-validated. An unknown DCI returns `"priority": null` with
`"note": "dci_not_found"`, without failing the rest of the batch.

| Environment variable | Effect |
|---|---|
| `LAYER3_WEBHOOK_URL` | If set, current weights are POSTed there periodically |
| `REFRESH_INTERVAL_SECONDS` | Push interval (default `60`) |
| `STOCKCARE_MODEL_PATH`, `STOCKCARE_CATALOGUE_PATH` | Override artefact locations |

### Reproduce everything

`make pipeline` runs every stage in order, in about 10 minutes on a laptop CPU.
Each stage can also be run on its own:

```bash
python -m stockcare.data_pipeline.load_amm                     # → amm_clean.parquet
python -m stockcare.data_pipeline.feature_engineering          # → enriched_catalogue.parquet
python -m stockcare.static_scoring.train_criticality_regressor # → catalogue_scored.parquet
python -m stockcare.static_scoring.export_priorities           # → priority CSV exports
python -m stockcare.evaluation.tune_static_weights             # → static_tuned_weights.json
python -m stockcare.rl_agent.train_ppo                         # → models/rl_agent/
python -m stockcare.evaluation.compare_rl_vs_classic           # → reports/
```

## Project structure

```text
├── src/stockcare/
│   ├── scoring.py          # priority formula, weight vectors, softmax (shared)
│   ├── paths.py            # all artefact locations
│   ├── data_pipeline/      # registry loading and feature engineering
│   ├── static_scoring/     # criticality model and CSV exports
│   ├── digital_twin/       # pharmacy-depot simulator
│   ├── rl_env/             # Gymnasium environment and observation builder
│   ├── rl_agent/           # multi-seed PPO training
│   ├── evaluation/         # rollouts, static-weight tuning, comparison and ablation
│   └── api/                # FastAPI service and safety-guarded weight controller
├── tests/                  # 46 unit and API tests on synthetic fixtures
├── data/raw/               # DPM Tunisia AMM registry (public)
├── data/processed/         # pharmacist annotations and generated artefacts
├── models/rl_agent/        # PPO checkpoints per seed, deployed model, tuned weights
├── reports/                # evaluation tables and chart
└── pyproject.toml
```

## Data

- **Registry:** `data/raw/Medicaments_Tunisie_AMM.xlsx` is the public AMM registry
  of the Direction de la Pharmacie et du Médicament (DPM), Tunisia.
- **Annotations:** `data/processed/criticality_annotations.csv` holds 119
  pharmacist-reviewed DCI criticality scores with ATC class and usage type. This
  file is hand-curated input, not generated. Never regenerate it.

## Limitations

- Demand, pharmacies and shocks are synthetic. No real transaction data is used.
- There is no geography, lead time or vehicle routing in the simulator. Those
  belong to the downstream routing layer.
- The criticality model explains only part of the variance (CV MAE 0.142 on a 0–1
  scale). Treat its predictions as a prior for pharmacist review.
- The reward coefficients encode a policy trade-off, for example criticality versus
  population coverage. They should be set with domain experts, not tuned for a
  better score.

## Authors

Built by **Amine Sridi** and **Mohamed Aziz Ncir**
([@mohamedazizncir](https://github.com/mohamedazizncir)) during a hackathon. Aziz's
original repository is at
[mohamedazizncir/stockcare_priority_engine](https://github.com/mohamedazizncir/stockcare_priority_engine).
