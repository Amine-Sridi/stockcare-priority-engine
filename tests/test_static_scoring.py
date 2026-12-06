from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockcare.data_pipeline.feature_engineering import enrich_catalogue
from stockcare.static_scoring.export_priorities import build_priority_table
from stockcare.static_scoring.train_criticality_regressor import (
    load_annotations,
    train_and_score,
)


def _write_annotations(path: Path, rows: list[tuple[str, float]]) -> Path:
    pd.DataFrame(
        {
            "dci": [dci for dci, _ in rows],
            "atc_class": "X",
            "usage_type": "essentiel_aigu",
            "criticality_score": [score for _, score in rows],
        }
    ).to_csv(path, index=False)
    return path


class TestLoadAnnotations:
    def test_rejects_duplicate_dci_after_normalisation(self, tmp_path: Path):
        path = _write_annotations(
            tmp_path / "a.csv", [("Paracetamol", 0.1), ("PARACETAMOL ", 0.2)]
        )
        with pytest.raises(ValueError, match="duplicate"):
            load_annotations(path)

    def test_rejects_out_of_range_scores(self, tmp_path: Path):
        path = _write_annotations(tmp_path / "a.csv", [("A", 1.2)])
        with pytest.raises(ValueError, match="between 0 and 1"):
            load_annotations(path)

    def test_rejects_missing_columns(self, tmp_path: Path):
        path = tmp_path / "a.csv"
        pd.DataFrame({"dci": ["A"]}).to_csv(path, index=False)
        with pytest.raises(ValueError, match="missing columns"):
            load_annotations(path)


def test_train_and_score_preserves_ground_truth(
    tmp_path: Path, amm_catalogue: pd.DataFrame
):
    enriched = enrich_catalogue(amm_catalogue)
    dcis = sorted(enriched["dci"].unique())
    annotated = dcis[:40]
    rng = np.random.default_rng(0)
    truth = dict(
        zip(annotated, rng.uniform(0, 1, len(annotated)).round(2), strict=True)
    )
    annotations = load_annotations(
        _write_annotations(tmp_path / "a.csv", list(truth.items()))
    )

    scored, _ = train_and_score(enriched, annotations)

    assert len(scored) == len(enriched)
    assert scored["criticality"].notna().all()
    for dci, score in truth.items():
        rows = scored.loc[scored["dci"] == dci]
        assert (rows["criticality"] == score).all()
        assert not rows["criticality_is_predicted"].any()
    assert scored.loc[~scored["dci"].isin(annotated), "criticality_is_predicted"].all()


def test_build_priority_table(scored_catalogue: pd.DataFrame):
    table = build_priority_table(scored_catalogue)

    assert len(table) == len(scored_catalogue)
    assert table["priority"].between(0, 1).all()
    assert table["priority"].is_monotonic_decreasing
    assert table["priority_rank"].iloc[0] == 1
    # Every specialty of a DCI shares DCI-level factors, hence the same priority.
    assert (table.groupby("dci")["priority"].nunique() == 1).all()
