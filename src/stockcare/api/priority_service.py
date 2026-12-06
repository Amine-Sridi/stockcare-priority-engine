"""FastAPI service exposing adaptive priority weights and batch priority scoring.

Run with::

    uvicorn stockcare.api.priority_service:app --host 127.0.0.1 --port 8000

Environment variables:

* ``STOCKCARE_MODEL_PATH`` / ``STOCKCARE_CATALOGUE_PATH`` - override artefact paths.
* ``LAYER3_WEBHOOK_URL`` - if set, current weights are POSTed there periodically.
* ``REFRESH_INTERVAL_SECONDS`` - push interval (default 60).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from stockcare import __version__, paths
from stockcare.api.weight_controller import Policy, WeightController
from stockcare.rl_env.state_builder import CONTEXT_FIELDS
from stockcare.scoring import priority_score, weights_to_dict
from stockcare.static_scoring.train_criticality_regressor import (
    aggregate_dci_properties,
)

LOGGER = logging.getLogger(__name__)

DciLookup = dict[str, dict[str, float]]


# --------------------------------------------------------------------------- schemas


class DepotContext(BaseModel):
    """Aggregate depot state; one POST corresponds to one policy decision step."""

    stockout_rate_high: float = Field(
        ge=0, le=1, description="Stockout share, criticality >= 0.55"
    )
    stockout_rate_medium: float = Field(
        ge=0, le=1, description="Stockout share, 0.30 <= criticality < 0.55"
    )
    stockout_rate_low: float = Field(
        ge=0, le=1, description="Stockout share, criticality < 0.30"
    )
    season_sin: float = Field(ge=-1, le=1)
    season_cos: float = Field(ge=-1, le=1)
    import_disruption_active: float = Field(ge=0, le=1)
    epidemic_active: float = Field(ge=0, le=1)


class PriorityRequest(BaseModel):
    pharmacy_id: str = Field(min_length=1)
    dci: str = Field(min_length=1, description="International non-proprietary name")
    stockout_risk: float = Field(ge=0, le=1)
    population_impact: float = Field(ge=0, le=1)


class WeightsResponse(BaseModel):
    weights: dict[str, float]
    fallback_used: bool = Field(
        description="True if the policy failed and audited fallback weights are served"
    )
    last_step_rejected: bool = Field(
        default=False,
        description="True if the last policy step breached the safety cap (ignored)",
    )


class ContextResponse(WeightsResponse):
    context: DepotContext


class PriorityResult(BaseModel):
    pharmacy_id: str
    dci: str
    priority: float | None
    note: str | None = None
    weights_used: dict[str, float]
    fallback_used: bool


# --------------------------------------------------------------------------- loading


def load_dci_lookup(catalogue_path: Path) -> DciLookup:
    """Build a normalised-DCI -> static factor lookup from the scored catalogue."""
    catalogue = pd.read_parquet(catalogue_path)
    dci_rows = aggregate_dci_properties(catalogue, include_criticality=True)
    columns = [
        "criticality",
        "irreplaceability",
        "cold_chain_sensitive",
        "made_in_tunisia",
    ]
    return dci_rows.set_index("_dci_key")[columns].astype(float).to_dict("index")


def _load_policy(model_path: Path) -> Policy:
    from stable_baselines3 import PPO  # heavy import, deferred to startup

    return PPO.load(model_path)


async def _push_weights_loop(
    controller: WeightController, webhook_url: str, interval: float
) -> None:
    async with httpx.AsyncClient(timeout=10) as client:
        while True:
            await asyncio.sleep(interval)
            payload = {
                "weights": weights_to_dict(controller.weights),
                "fallback_used": controller.fallback_used,
                "timestamp": datetime.now(UTC).isoformat(),
            }
            try:
                response = await client.post(webhook_url, json=payload)
                response.raise_for_status()
            except httpx.HTTPError as error:
                LOGGER.warning("Layer 3 weight push failed: %s", error)


# --------------------------------------------------------------------------- app


def create_app(
    model: Policy | None = None, dci_lookup: DciLookup | None = None
) -> FastAPI:
    """Application factory. Pass ``model``/``dci_lookup`` to inject test doubles."""

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        policy = model
        if policy is None:
            policy = _load_policy(
                Path(os.getenv("STOCKCARE_MODEL_PATH", paths.PPO_MODEL))
            )
        lookup = dci_lookup
        if lookup is None:
            lookup = load_dci_lookup(
                Path(os.getenv("STOCKCARE_CATALOGUE_PATH", paths.SCORED_CATALOGUE))
            )
        app.state.controller = WeightController(policy)
        app.state.dci_lookup = lookup
        app.state.context = dict.fromkeys(CONTEXT_FIELDS, 0.0)

        push_task = None
        webhook_url = os.getenv("LAYER3_WEBHOOK_URL")
        if webhook_url:
            interval = float(os.getenv("REFRESH_INTERVAL_SECONDS", "60"))
            push_task = asyncio.create_task(
                _push_weights_loop(app.state.controller, webhook_url, interval)
            )
        try:
            yield
        finally:
            if push_task is not None:
                push_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await push_task

    app = FastAPI(
        title="StockCare Priority Service",
        version=__version__,
        description="Adaptive medicine-allocation priority weights and scores.",
        lifespan=lifespan,
    )

    def _controller(request: Request) -> WeightController:
        return request.app.state.controller

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        return {"status": "ok", "n_dci": len(request.app.state.dci_lookup)}

    @app.post("/context", response_model=ContextResponse)
    def update_context(context: DepotContext, request: Request) -> ContextResponse:
        """Record a new depot context and advance the policy one decision step."""
        controller = _controller(request)
        request.app.state.context = context.model_dump()
        weights = controller.step(request.app.state.context)
        return ContextResponse(
            context=context,
            weights=weights_to_dict(weights),
            fallback_used=controller.fallback_used,
            last_step_rejected=controller.last_step_rejected,
        )

    @app.get("/weights", response_model=WeightsResponse)
    def get_weights(request: Request) -> WeightsResponse:
        """Current weights. Read-only: does not advance the policy."""
        controller = _controller(request)
        return WeightsResponse(
            weights=weights_to_dict(controller.weights),
            fallback_used=controller.fallback_used,
            last_step_rejected=controller.last_step_rejected,
        )

    @app.post("/weights/reset", response_model=WeightsResponse)
    def reset_weights(request: Request) -> WeightsResponse:
        """Reset the policy state to the classic starting weights."""
        controller = _controller(request)
        controller.reset()
        return WeightsResponse(
            weights=weights_to_dict(controller.weights),
            fallback_used=controller.fallback_used,
            last_step_rejected=controller.last_step_rejected,
        )

    @app.post("/priority-scores", response_model=list[PriorityResult])
    def priority_scores(
        items: list[PriorityRequest], request: Request
    ) -> list[PriorityResult]:
        """Score a batch of pharmacy/DCI requests with the current weights.

        Unknown DCI values yield ``priority: null`` and ``note: "dci_not_found"``
        without failing the rest of the batch.
        """
        controller = _controller(request)
        weights = controller.weights
        weights_used = weights_to_dict(weights)
        lookup: DciLookup = request.app.state.dci_lookup

        results = []
        for item in items:
            properties = lookup.get(item.dci.strip().upper())
            priority = note = None
            if properties is None:
                note = "dci_not_found"
            else:
                score = priority_score(
                    weights,
                    stockout_risk=item.stockout_risk,
                    population_impact=item.population_impact,
                    **properties,
                )
                priority = float(min(max(score, 0.0), 1.0))
            results.append(
                PriorityResult(
                    pharmacy_id=item.pharmacy_id,
                    dci=item.dci,
                    priority=priority,
                    note=note,
                    weights_used=weights_used,
                    fallback_used=controller.fallback_used,
                )
            )
        return results

    return app


app = create_app()
