"""Minimal pharmacy-depot digital twin with deliberate supply scarcity.

Each step is one week: pharmacies consume stock under stochastic (Poisson) demand,
raise replenishment requests, and a capacity-constrained depot allocates stock
greedily in descending priority order. This is a learning sandbox, not a routing
simulator.

Shocks are persistent (Markov) rather than redrawn every week, because real import
disruptions and epidemics last for weeks: once a shock is observed, it is likely to
still be active next week, which is what makes an *adaptive* policy useful.
Epidemic onsets are seasonal (peaking in winter), and each episode starts at a
random week of the year.

Every episode (``reset``) draws a fresh depot assortment, stratified by
criticality tier, so policies are evaluated on medicine sets they never saw in
training rather than on a single fixed sample.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from stockcare import paths
from stockcare.scoring import (
    CRITICALITY_HEAVY_WEIGHTS,
    EQUAL_WEIGHTS,
    N_WEIGHTS,
    priority_score,
)

# Criticality tiers. 0.55 is the median pharmacist score for chronic vital
# medicines ("vital_chronique"), so the high tier is inclusive at that bound.
HIGH_CRITICALITY = 0.55
MEDIUM_CRITICALITY = 0.30
TIERS = ("high", "medium", "low")

DEFAULT_CONFIG: dict[str, Any] = {
    "n_pharmacies": 20,
    # Depot assortment drawn each episode, per criticality tier.
    "medicines_per_tier": {"high": 15, "medium": 25, "low": 20},
    "horizon_weeks": 2,
    "depot_capacity_ratio": 0.55,
    # Markov shocks. Long-run active share = onset / (onset + 1 - persistence),
    # i.e. ~20% of weeks for disruptions and ~15% for epidemics.
    "disruption_onset_prob": 0.05,
    "disruption_persistence": 0.80,
    "epidemic_onset_prob": 0.0265,
    "epidemic_persistence": 0.85,
    # Epidemic onset multiplier: 1 + seasonality * cos(angle); week 0 = January.
    "epidemic_seasonality": 0.8,
    "seed": 42,
}

# Penalty weights on *unmet-demand fractions* (each in [0, 1]), so the terms are on
# comparable scales and the coefficients express genuine priorities.
# Each term ties back to a factor of the priority score, so no factor is
# "free" to ignore:
#   criticality       -> high-criticality and criticality-weighted unmet demand
#   cold_chain        -> cold-chain unmet demand
#   population_impact -> population-weighted unmet demand
#   stockout_risk     -> share of pharmacy/medicine pairs in a prolonged stockout
REWARD_COEFFICIENTS = {
    "high_criticality_unmet_share": 1.0,
    "cold_chain_unmet_share": 1.5,
    "criticality_weighted_unmet_share": 0.5,
    "population_weighted_unmet_share": 0.5,
    "prolonged_stockout_share": 1.0,
}
PROLONGED_STOCKOUT_WEEKS = 2

EPIDEMIC_SHARE = 0.30
EPIDEMIC_DEMAND_MULTIPLIER = 1.8
DISRUPTED_SUPPLY_FACTOR = 0.3
SAFETY_STOCK_RATIO = 0.2
REQUEST_THRESHOLD_RATIO = 0.3
STOCKOUT_WEEKS_TO_MAX_RISK = 4.0


def criticality_tier(criticality: np.ndarray) -> np.ndarray:
    """Map criticality scores to tier labels ``high`` / ``medium`` / ``low``."""
    return np.where(
        criticality >= HIGH_CRITICALITY,
        "high",
        np.where(criticality >= MEDIUM_CRITICALITY, "medium", "low"),
    )


def greedy_allocate(
    gap: np.ndarray, has_request: np.ndarray, priority: np.ndarray, capacity: float
) -> np.ndarray:
    """Serve requests in descending priority until ``capacity`` runs out.

    Vectorised equivalent of a greedy loop in which each request receives
    ``min(gap, capacity remaining before it)``. Ties keep a stable order.
    """
    request_positions = np.flatnonzero(has_request.ravel())
    ranked = request_positions[
        np.argsort(-priority.ravel()[request_positions], kind="stable")
    ]
    ranked_gap = gap.ravel()[ranked]
    capacity_before = capacity - (np.cumsum(ranked_gap) - ranked_gap)
    allocated = np.zeros(gap.size)
    allocated[ranked] = np.clip(capacity_before, 0.0, ranked_gap)
    return allocated.reshape(gap.shape)


def _share(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


class PharmacyDepotSimulator:
    """Weekly depot-allocation simulator over a sampled medicine assortment."""

    REQUIRED_COLUMNS = frozenset(
        {
            "dci",
            "criticality",
            "irreplaceability",
            "cold_chain_sensitive",
            "made_in_tunisia",
        }
    )

    def __init__(
        self, catalogue_scored_path: Path | str, config: dict[str, Any] | None = None
    ) -> None:
        self.config = DEFAULT_CONFIG | (config or {})
        self.n_pharmacies = int(self.config["n_pharmacies"])
        self.medicines_per_tier = {
            tier: int(self.config["medicines_per_tier"].get(tier, 0)) for tier in TIERS
        }
        self.n_medicines = sum(self.medicines_per_tier.values())
        self.horizon_weeks = int(self.config["horizon_weeks"])
        self.depot_capacity_ratio = float(self.config["depot_capacity_ratio"])
        self.disruption_onset_prob = float(self.config["disruption_onset_prob"])
        self.disruption_persistence = float(self.config["disruption_persistence"])
        self.epidemic_onset_prob = float(self.config["epidemic_onset_prob"])
        self.epidemic_persistence = float(self.config["epidemic_persistence"])
        self.epidemic_seasonality = float(self.config["epidemic_seasonality"])
        self.rng = np.random.default_rng(self.config["seed"])

        if self.n_pharmacies <= 0 or self.n_medicines <= 0:
            raise ValueError("n_pharmacies and the medicine count must be positive")
        if any(count < 0 for count in self.medicines_per_tier.values()):
            raise ValueError("medicines_per_tier counts must be non-negative")
        if self.horizon_weeks <= 0:
            raise ValueError("horizon_weeks must be positive")
        if not 0 <= self.depot_capacity_ratio <= 1:
            raise ValueError("depot_capacity_ratio must be between 0 and 1")

        self.catalogue = self._load_medicines(catalogue_scored_path)
        tiers = criticality_tier(self.catalogue["criticality"].to_numpy(dtype=float))
        self._tier_positions = {tier: np.flatnonzero(tiers == tier) for tier in TIERS}
        for tier, count in self.medicines_per_tier.items():
            available = len(self._tier_positions[tier])
            if count > available:
                raise ValueError(
                    f"Requested {count} {tier}-criticality medicines, but only "
                    f"{available} scored DCI values are available"
                )

        self.reset()

    @classmethod
    def _load_medicines(cls, catalogue_scored_path: Path | str) -> pd.DataFrame:
        """Aggregate the scored AMM catalogue to one row per DCI."""
        catalogue = pd.read_parquet(catalogue_scored_path)
        missing = cls.REQUIRED_COLUMNS.difference(catalogue.columns)
        if missing:
            raise ValueError(f"Scored catalogue is missing columns: {sorted(missing)}")

        work = catalogue.loc[catalogue["criticality"].notna()].copy()
        work["_dci_key"] = work["dci"].astype("string").str.strip().str.upper()
        work = work.loc[work["_dci_key"].notna() & work["_dci_key"].ne("")]

        return (
            work.groupby("_dci_key", as_index=False)
            .agg(
                criticality=("criticality", "first"),
                irreplaceability=("irreplaceability", "mean"),
                cold_chain_sensitive=("cold_chain_sensitive", "max"),
                made_in_tunisia=("made_in_tunisia", "mean"),
                n_amm=("_dci_key", "size"),
            )
            .rename(columns={"_dci_key": "dci"})
        )

    def _sample_assortment(self) -> None:
        positions = np.concatenate(
            [
                self.rng.choice(self._tier_positions[tier], size=count, replace=False)
                for tier, count in self.medicines_per_tier.items()
                if count > 0
            ]
        )
        self.medicines = self.catalogue.iloc[positions].reset_index(drop=True)
        self.criticality = self.medicines["criticality"].to_numpy(dtype=float)
        self.irreplaceability = self.medicines["irreplaceability"].to_numpy(dtype=float)
        self.cold_chain_sensitive = self.medicines["cold_chain_sensitive"].to_numpy(
            dtype=bool
        )
        self.made_in_tunisia = self.medicines["made_in_tunisia"].to_numpy(dtype=float)
        self.tier = criticality_tier(self.criticality)
        # More marketed specialties for a DCI is a proxy for higher demand.
        self.base_demand_rate = 1.0 + np.log1p(
            self.medicines["n_amm"].to_numpy(dtype=float)
        )

    def reset(self) -> dict[str, float]:
        """Start a new episode: new assortment, pharmacies and stock levels."""
        self._sample_assortment()
        self.pharmacy_size = self.rng.uniform(0.5, 1.5, self.n_pharmacies)
        self.population_impact = self.rng.uniform(
            0.2, 1.0, (self.n_pharmacies, self.n_medicines)
        )
        self.target_stock = (
            self.base_demand_rate[None, :]
            * self.pharmacy_size[:, None]
            * self.horizon_weeks
        )
        self.stock = self.target_stock * self.rng.uniform(
            0.8, 1.2, (self.n_pharmacies, self.n_medicines)
        )
        self.consecutive_stockout_weeks = np.zeros(
            (self.n_pharmacies, self.n_medicines), dtype=int
        )
        self.week = int(self.rng.integers(52))
        self.import_disruption_active = False
        self.disrupted_medicine: int | None = None
        self.epidemic_active = False
        self.epidemic_medicines = np.empty(0, dtype=int)
        return self._state()

    def _tier_stockout_rate(self, tier: str) -> float:
        mask = self.tier == tier
        if not np.any(mask):
            return 0.0
        return float(np.mean(self.stock[:, mask] < 0))

    def _state(self) -> dict[str, float]:
        season_angle = 2.0 * np.pi * (self.week % 52) / 52.0
        return {
            "stockout_rate_high": self._tier_stockout_rate("high"),
            "stockout_rate_medium": self._tier_stockout_rate("medium"),
            "stockout_rate_low": self._tier_stockout_rate("low"),
            "season_sin": float(np.sin(season_angle)),
            "season_cos": float(np.cos(season_angle)),
            "import_disruption_active": float(self.import_disruption_active),
            "epidemic_active": float(self.epidemic_active),
        }

    def _advance_shocks(self) -> None:
        """Markov update of the disruption and epidemic states for this week."""
        if self.import_disruption_active:
            self.import_disruption_active = (
                self.rng.random() < self.disruption_persistence
            )
        elif self.rng.random() < self.disruption_onset_prob:
            self.import_disruption_active = True
            self.disrupted_medicine = int(self.rng.integers(self.n_medicines))
        if not self.import_disruption_active:
            self.disrupted_medicine = None

        if self.epidemic_active:
            self.epidemic_active = self.rng.random() < self.epidemic_persistence
        else:
            season = np.cos(2.0 * np.pi * (self.week % 52) / 52.0)
            onset = self.epidemic_onset_prob * (1 + self.epidemic_seasonality * season)
            if self.rng.random() < onset:
                self.epidemic_active = True
                count = max(1, int(round(EPIDEMIC_SHARE * self.n_medicines)))
                self.epidemic_medicines = self.rng.choice(
                    self.n_medicines, size=count, replace=False
                )
        if not self.epidemic_active:
            self.epidemic_medicines = np.empty(0, dtype=int)

    def step(
        self, weights: ArrayLike
    ) -> tuple[dict[str, float], float, bool, dict[str, float]]:
        """Advance one week using ``weights`` to rank depot allocations.

        Returns ``(state, reward, done, kpis)``; ``done`` is always ``False`` because
        episode length is controlled by the Gymnasium wrapper.
        """
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (N_WEIGHTS,):
            raise ValueError(f"weights must have shape ({N_WEIGHTS},)")
        if not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("weights must be finite and non-negative")
        weight_sum = weights.sum()
        weights = weights / weight_sum if weight_sum > 0 else EQUAL_WEIGHTS.copy()

        # --- Exogenous shocks (persistent) -----------------------------------
        self._advance_shocks()
        epidemic_multiplier = np.ones(self.n_medicines, dtype=float)
        epidemic_multiplier[self.epidemic_medicines] = EPIDEMIC_DEMAND_MULTIPLIER

        # --- Demand and replenishment requests --------------------------------
        demand_rate = (
            self.base_demand_rate[None, :]
            * self.pharmacy_size[:, None]
            * epidemic_multiplier[None, :]
        )
        self.stock -= self.rng.poisson(demand_rate)

        safety_stock = SAFETY_STOCK_RATIO * self.target_stock
        gap = np.maximum(0.0, self.target_stock + safety_stock - self.stock)
        has_request = gap > REQUEST_THRESHOLD_RATIO * self.target_stock
        requested = gap * has_request

        self.consecutive_stockout_weeks = np.where(
            self.stock < 0, self.consecutive_stockout_weeks + 1, 0
        )
        stockout_risk = np.clip(
            self.consecutive_stockout_weeks / STOCKOUT_WEEKS_TO_MAX_RISK, 0.0, 1.0
        )

        # --- Greedy allocation under scarce depot capacity --------------------
        priority = priority_score(
            weights,
            criticality=self.criticality[None, :],
            stockout_risk=stockout_risk,
            irreplaceability=self.irreplaceability[None, :],
            cold_chain_sensitive=self.cold_chain_sensitive[None, :],
            population_impact=self.population_impact,
            made_in_tunisia=self.made_in_tunisia[None, :],
        )

        allocated = greedy_allocate(
            gap, has_request, priority, self.depot_capacity_ratio * requested.sum()
        )

        if self.disrupted_medicine is not None:
            allocated[:, self.disrupted_medicine] *= DISRUPTED_SUPPLY_FACTOR

        self.stock += allocated
        unmet = requested - allocated

        # --- KPIs and reward --------------------------------------------------
        high = (self.tier == "high")[None, :]
        cold = self.cold_chain_sensitive[None, :]
        criticality = self.criticality[None, :]
        # (unmet, requested) volume pairs; shares are unmet / requested.
        prolonged = self.consecutive_stockout_weeks >= PROLONGED_STOCKOUT_WEEKS
        volumes = {
            "high_criticality": (unmet * high, requested * high),
            "cold_chain": (unmet * cold, requested * cold),
            "criticality_weighted": (unmet * criticality, requested * criticality),
            "population_weighted": (
                unmet * self.population_impact,
                requested * self.population_impact,
            ),
        }
        kpis: dict[str, float] = {}
        for name, (unmet_volume, requested_volume) in volumes.items():
            kpis[f"{name}_unmet"] = float(unmet_volume.sum())
            kpis[f"{name}_requested"] = float(requested_volume.sum())
            kpis[f"{name}_unmet_share"] = _share(
                kpis[f"{name}_unmet"], kpis[f"{name}_requested"]
            )
        kpis["prolonged_stockout_pairs"] = float(prolonged.sum())
        kpis["n_pairs"] = float(prolonged.size)
        kpis["prolonged_stockout_share"] = _share(prolonged.sum(), prolonged.size)
        kpis["local_manufacturing_fulfilled"] = float(
            np.sum(allocated * self.made_in_tunisia[None, :])
        )
        reward = -sum(
            coefficient * kpis[name]
            for name, coefficient in REWARD_COEFFICIENTS.items()
        )

        self.week += 1
        return self._state(), float(reward), False, kpis


def _run_policy(
    catalogue_path: Path, weights: ArrayLike, seed: int = 42, n_weeks: int = 26
) -> dict[str, float]:
    simulator = PharmacyDepotSimulator(catalogue_path, {"seed": seed})
    totals: dict[str, float] = {}
    for _ in range(n_weeks):
        _, _, _, kpis = simulator.step(weights)
        for name, value in kpis.items():
            totals[name] = totals.get(name, 0.0) + value
    return totals


def main() -> None:
    """Sanity-check that the simulator responds to weights in the expected direction."""
    catalogue_path = paths.SCORED_CATALOGUE
    equal = _run_policy(catalogue_path, EQUAL_WEIGHTS)
    criticality_heavy = _run_policy(catalogue_path, CRITICALITY_HEAVY_WEIGHTS)
    local_heavy = _run_policy(catalogue_path, [0.1, 0.1, 0.1, 0.1, 0.1, 0.5])

    for label, value in [
        ("High-criticality unmet, equal weights", equal["high_criticality_unmet"]),
        (
            "High-criticality unmet, criticality-heavy",
            criticality_heavy["high_criticality_unmet"],
        ),
        ("Local fulfilled, equal weights", equal["local_manufacturing_fulfilled"]),
        ("Local fulfilled, local-heavy", local_heavy["local_manufacturing_fulfilled"]),
    ]:
        print(f"{label:<44} {value:>10.1f}")

    if criticality_heavy["high_criticality_unmet"] >= equal["high_criticality_unmet"]:
        raise RuntimeError(
            "Criticality-heavy weights should cut high-tier unmet demand"
        )
    local, baseline = (
        local_heavy["local_manufacturing_fulfilled"],
        equal["local_manufacturing_fulfilled"],
    )
    if local <= baseline:
        raise RuntimeError("Local-heavy weights should fulfil more locally made stock")
    print("Simulator sanity checks passed.")


if __name__ == "__main__":
    main()
