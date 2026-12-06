"""Export static, catalogue-wide priority rankings to CSV.

These exports have no live pharmacy context, so ``stockout_risk`` and
``population_impact`` are set to zero and the fixed criticality-heavy weights are
used. Pharmacy-specific, context-adaptive scoring is served by the API instead.

Outputs (in ``data/processed/``):

* ``medicaments_tunisie_priorities.csv`` - full audit export with every factor.
* ``pharmacy_delivery_priorities.csv`` - compact pharmacy-facing export.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stockcare import paths
from stockcare.scoring import CRITICALITY_HEAVY_WEIGHTS, priority_score
from stockcare.static_scoring.train_criticality_regressor import (
    aggregate_dci_properties,
)

STATIC_FACTORS = [
    "criticality",
    "irreplaceability",
    "cold_chain_sensitive",
    "made_in_tunisia",
]
CATALOGUE_COLUMNS = [
    "nom_specialite",
    "dosage",
    "forme",
    "presentation",
    "dci",
    "laboratoire",
    "pays",
    "num_amm",
    "date_amm",
    "type",
]
DELIVERY_COLUMNS = ["num_amm", "nom_specialite", "dosage", "forme", "dci", "priority"]


def build_priority_table(
    catalogue: pd.DataFrame, weights: np.ndarray = CRITICALITY_HEAVY_WEIGHTS
) -> pd.DataFrame:
    """Attach DCI-level factors and a static priority to every AMM row."""
    dci_factors = aggregate_dci_properties(catalogue, include_criticality=True)[
        ["_dci_key", *STATIC_FACTORS]
    ]
    table = catalogue[CATALOGUE_COLUMNS].copy()
    table["_dci_key"] = table["dci"].astype("string").str.strip().str.upper()
    table = table.merge(dci_factors, on="_dci_key", how="left", validate="many_to_one")
    table = table.drop(columns="_dci_key")
    table["stockout_risk"] = 0.0
    table["population_impact"] = 0.0

    table["priority"] = np.clip(
        priority_score(
            weights,
            criticality=table["criticality"].to_numpy(dtype=float),
            stockout_risk=table["stockout_risk"].to_numpy(),
            irreplaceability=table["irreplaceability"].to_numpy(dtype=float),
            cold_chain_sensitive=table["cold_chain_sensitive"].to_numpy(dtype=float),
            population_impact=table["population_impact"].to_numpy(),
            made_in_tunisia=table["made_in_tunisia"].to_numpy(dtype=float),
        ),
        0.0,
        1.0,
    )
    table["cold_chain_sensitive"] = table["cold_chain_sensitive"].astype(bool)
    table["priority_rank"] = (
        table["priority"].rank(method="dense", ascending=False).astype(int)
    )

    table = table.sort_values(
        ["priority_rank", "dci", "nom_specialite"], kind="stable"
    ).reset_index(drop=True)
    ordered = [
        "priority_rank",
        "priority",
        *CATALOGUE_COLUMNS,
        *STATIC_FACTORS,
        "stockout_risk",
        "population_impact",
    ]
    return table[ordered]


def main() -> None:
    catalogue = pd.read_parquet(paths.SCORED_CATALOGUE)
    table = build_priority_table(catalogue)

    # utf-8-sig so the French accents render correctly when opened in Excel.
    table.to_csv(paths.PRIORITIES_AUDIT_CSV, index=False, encoding="utf-8-sig")
    table[DELIVERY_COLUMNS].to_csv(
        paths.PRIORITIES_DELIVERY_CSV, index=False, encoding="utf-8-sig"
    )
    print(
        f"Wrote {len(table):,} rows to {paths.PRIORITIES_AUDIT_CSV.name} "
        f"and {paths.PRIORITIES_DELIVERY_CSV.name}"
    )


if __name__ == "__main__":
    main()
