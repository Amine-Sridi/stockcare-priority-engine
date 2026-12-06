from pathlib import Path

import pandas as pd
import pytest

from stockcare.data_pipeline.feature_engineering import (
    enrich_catalogue,
    normalize_dosage,
)
from stockcare.data_pipeline.load_amm import EXPECTED_COLUMNS, load_amm_registry


def _row(**overrides) -> dict:
    base = {
        "nom_specialite": "SPEC",
        "dosage": "500 mg",
        "forme": "Comprimé",
        "presentation": "B/20",
        "dci": "PARACETAMOL",
        "laboratoire": "LAB",
        "pays": "Tunisie",
        "num_amm": "123",
        "date_amm": "28/11/2001",
        "type": "G",
    }
    return base | overrides


class TestLoadAmmRegistry:
    def test_cleans_whitespace_types_dates_and_empty_rows(self, tmp_path: Path):
        raw = pd.DataFrame(
            [
                _row(nom_specialite="  DOLIPRANE  ", type="G/P"),
                dict.fromkeys(EXPECTED_COLUMNS, "  "),  # blank after stripping
                _row(type="P"),
            ]
        )
        # The published workbook uses French display headers; only order matters.
        raw.columns = [f"Colonne {i}" for i in range(len(EXPECTED_COLUMNS))]
        path = tmp_path / "amm.xlsx"
        raw.to_excel(path, index=False)

        catalogue = load_amm_registry(path)

        assert list(catalogue.columns) == EXPECTED_COLUMNS
        assert len(catalogue) == 2
        assert catalogue.loc[0, "nom_specialite"] == "DOLIPRANE"
        assert catalogue["type"].tolist() == ["Generique", "Princeps"]
        assert catalogue.loc[0, "date_amm"] == pd.Timestamp("2001-11-28")

    def test_rejects_unexpected_column_count(self, tmp_path: Path):
        path = tmp_path / "bad.xlsx"
        pd.DataFrame({"a": [1], "b": [2]}).to_excel(path, index=False)
        with pytest.raises(ValueError, match="Expected 10 AMM columns"):
            load_amm_registry(path)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("500 mg", "500mg"),
        ("2,5 MG", "2.5mg"),
        ("100 UI/ML", "100ui"),
        ("0.5%", "0.5%"),
        ("sans dosage", None),
    ],
)
def test_normalize_dosage(raw, expected):
    result = normalize_dosage(pd.Series([raw])).iloc[0]
    assert (result if pd.notna(result) else None) == expected


class TestEnrichCatalogue:
    def test_substitutes_and_irreplaceability(self):
        catalogue = pd.DataFrame(
            [
                _row(dci="Amoxicilline", dosage="500 mg"),
                _row(dci="AMOXICILLINE ", dosage="500mg"),
                _row(dci="AMOXICILLINE", dosage="1 g"),
            ]
        )
        enriched = enrich_catalogue(catalogue)
        assert enriched["n_substitutes"].tolist() == [1, 1, 0]
        assert enriched["irreplaceability"].tolist() == [0.5, 0.5, 1.0]

    def test_cold_chain_rules(self):
        catalogue = pd.DataFrame(
            [
                _row(dci="INSULINE GLARGINE", forme="Solution injectable"),
                _row(dci="ADALIMUMAB", forme="Solution injectable"),
                _row(dci="X", forme="Vaccin injectable"),
                _row(dci="Y", type="Biosimilaire"),
                _row(dci="CEFTRIAXONE", forme="Pdre p.prep.injectable"),
                _row(dci="PARACETAMOL", forme="Comprimé"),
            ]
        )
        enriched = enrich_catalogue(catalogue)
        assert enriched["cold_chain_sensitive"].tolist() == [
            True,
            True,
            True,
            True,
            False,
            False,
        ]
        assert enriched["cold_chain_needs_review"].tolist() == [
            False,
            False,
            False,
            False,
            True,
            False,
        ]

    def test_made_in_tunisia(self):
        catalogue = pd.DataFrame(
            [_row(pays=" TUNISIE "), _row(pays="France"), _row(pays=None)]
        )
        assert enrich_catalogue(catalogue)["made_in_tunisia"].tolist() == [
            True,
            False,
            False,
        ]
