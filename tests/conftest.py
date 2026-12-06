"""Shared synthetic fixtures so tests are fast and independent of real artefacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockcare.data_pipeline.feature_engineering import enrich_catalogue
from stockcare.data_pipeline.load_amm import EXPECTED_COLUMNS

FORMS = ["Comprimé", "Gélule", "Solution injectable", "Sirop", "Vaccin injectable"]
TYPES = ["Generique", "Princeps", "Biosimilaire"]
COUNTRIES = ["Tunisie", "France", "Allemagne"]


def make_amm_catalogue(n_dci: int = 80, seed: int = 0) -> pd.DataFrame:
    """A small AMM-like registry with 1-3 specialties per DCI."""
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(n_dci):
        dci = "INSULINE HUMAINE" if index == 0 else f"DCI_{index:03d}"
        for copy in range(int(rng.integers(1, 4))):
            rows.append(
                {
                    "nom_specialite": f"SPEC_{index}_{copy}",
                    "dosage": f"{int(rng.choice([5, 10, 500]))} mg",
                    "forme": str(rng.choice(FORMS)),
                    "presentation": "B/30",
                    "dci": dci,
                    "laboratoire": "LAB",
                    "pays": str(rng.choice(COUNTRIES)),
                    "num_amm": f"{index:04d}{copy}",
                    "date_amm": pd.Timestamp("2020-01-01"),
                    "type": str(rng.choice(TYPES)),
                }
            )
    return pd.DataFrame(rows, columns=EXPECTED_COLUMNS)


@pytest.fixture
def amm_catalogue() -> pd.DataFrame:
    return make_amm_catalogue()


@pytest.fixture
def scored_catalogue(amm_catalogue: pd.DataFrame) -> pd.DataFrame:
    enriched = enrich_catalogue(amm_catalogue)
    keys = enriched["dci"].str.upper()
    unique_keys = sorted(keys.unique())
    scores = np.random.default_rng(1).uniform(0.05, 0.95, len(unique_keys))
    enriched["criticality"] = keys.map(dict(zip(unique_keys, scores, strict=True)))
    enriched["criticality_is_predicted"] = True
    enriched = enriched.drop(columns="usage_type")
    return enriched


@pytest.fixture
def scored_catalogue_path(tmp_path: Path, scored_catalogue: pd.DataFrame) -> Path:
    path = tmp_path / "catalogue_scored.parquet"
    scored_catalogue.to_parquet(path, index=False)
    return path


@pytest.fixture
def small_sim_config() -> dict:
    return {
        "n_pharmacies": 5,
        "medicines_per_tier": {"high": 5, "medium": 8, "low": 5},
        "seed": 7,
    }
