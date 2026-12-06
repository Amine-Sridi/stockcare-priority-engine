"""Canonical filesystem locations for data and model artefacts."""

import os
from pathlib import Path

PROJECT_ROOT = Path(
    os.getenv("STOCKCARE_ROOT", Path(__file__).resolve().parents[2])
).resolve()

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models" / "rl_agent"
REPORTS_DIR = PROJECT_ROOT / "reports"

RAW_AMM_XLSX = RAW_DIR / "Medicaments_Tunisie_AMM.xlsx"
CRITICALITY_ANNOTATIONS = PROCESSED_DIR / "criticality_annotations.csv"
AMM_CLEAN = PROCESSED_DIR / "amm_clean.parquet"
ENRICHED_CATALOGUE = PROCESSED_DIR / "enriched_catalogue.parquet"
SCORED_CATALOGUE = PROCESSED_DIR / "catalogue_scored.parquet"
PRIORITIES_AUDIT_CSV = PROCESSED_DIR / "medicaments_tunisie_priorities.csv"
PRIORITIES_DELIVERY_CSV = PROCESSED_DIR / "pharmacy_delivery_priorities.csv"

PPO_MODEL = MODELS_DIR / "ppo_priority_weighting.zip"
