PYTHON ?= python

.PHONY: install lint format test data export train evaluate pipeline serve

install:  ## Install the package with development tools
	$(PYTHON) -m pip install -e ".[dev]"

lint:  ## Static checks
	ruff check .
	ruff format --check .

format:  ## Auto-format and fix lint issues
	ruff format .
	ruff check --fix .

test:  ## Run the test suite
	pytest

data:  ## Clean registry -> features -> criticality scores
	$(PYTHON) -m stockcare.data_pipeline.load_amm
	$(PYTHON) -m stockcare.data_pipeline.feature_engineering
	$(PYTHON) -m stockcare.static_scoring.train_criticality_regressor

export:  ## Write static priority CSV exports
	$(PYTHON) -m stockcare.static_scoring.export_priorities

train:  ## Sanity checks, tuned static baseline, PPO training on 3 seeds
	$(PYTHON) -m stockcare.digital_twin.pharmacy_simulator
	$(PYTHON) -m stockcare.rl_env.priority_weighting_env
	$(PYTHON) -m stockcare.evaluation.tune_static_weights
	$(PYTHON) -m stockcare.rl_agent.train_ppo

evaluate:  ## Compare PPO with static baselines on test episodes; writes reports/
	$(PYTHON) -m stockcare.evaluation.compare_rl_vs_classic

pipeline: data export train evaluate  ## Reproduce everything end to end

serve:  ## Start the priority API on http://127.0.0.1:8000
	uvicorn stockcare.api.priority_service:app --host 127.0.0.1 --port 8000
