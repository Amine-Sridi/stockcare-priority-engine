"""Load and clean the DPM Tunisia AMM (marketing authorisation) registry."""

from pathlib import Path

import pandas as pd

from stockcare import paths

# Data contract for the published registry snapshot in data/raw/.
EXPECTED_ROWS = 6058
EXPECTED_UNIQUE_DCI = 1088

EXPECTED_COLUMNS = [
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

TYPE_NORMALIZATION = {
    "G/P": "Generique",
    "G": "Generique",
    "P": "Princeps",
}


def load_amm_registry(xlsx_path: Path, sheet_name: int | str = 0) -> pd.DataFrame:
    """Load and clean a sheet from the DPM Tunisia AMM registry."""
    catalogue = pd.read_excel(xlsx_path, sheet_name=sheet_name)

    if len(catalogue.columns) != len(EXPECTED_COLUMNS):
        raise ValueError(
            f"Expected {len(EXPECTED_COLUMNS)} AMM columns in the documented order, "
            f"got {len(catalogue.columns)}: {list(catalogue.columns)}"
        )
    # The published workbook uses French display labels; its documented column
    # order is the stable schema contract used by the pipeline.
    catalogue.columns = EXPECTED_COLUMNS

    string_columns = catalogue.select_dtypes(include=["object", "string"]).columns
    for column in string_columns:
        catalogue[column] = catalogue[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )

    # Drop rows whose cells are all missing or blank after whitespace stripping.
    fully_empty = (catalogue.isna() | catalogue.eq("")).all(axis=1)
    catalogue = catalogue.loc[~fully_empty].reset_index(drop=True)

    catalogue["type"] = catalogue["type"].replace(TYPE_NORMALIZATION)
    catalogue["date_amm"] = pd.to_datetime(
        catalogue["date_amm"], errors="coerce", format="mixed", dayfirst=True
    )

    return catalogue


def validate_registry(catalogue: pd.DataFrame) -> None:
    """Fail loudly if the registry snapshot does not match the expected contract."""
    if len(catalogue) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows, got {len(catalogue)}")
    n_dci = catalogue["dci"].nunique()
    if n_dci != EXPECTED_UNIQUE_DCI:
        raise ValueError(
            f"Expected {EXPECTED_UNIQUE_DCI} unique DCI values, got {n_dci}"
        )


def main() -> None:
    catalogue = load_amm_registry(paths.RAW_AMM_XLSX, sheet_name=0)
    validate_registry(catalogue)

    paths.AMM_CLEAN.parent.mkdir(parents=True, exist_ok=True)
    catalogue.to_parquet(paths.AMM_CLEAN, index=False)
    print(f"Wrote {len(catalogue):,} rows to {paths.AMM_CLEAN}")


if __name__ == "__main__":
    main()
