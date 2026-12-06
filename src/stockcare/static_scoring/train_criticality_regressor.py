"""Predict DCI-level clinical criticality from pharmacist annotations.

Pharmacist-reviewed scores are authoritative: they are copied through unchanged.
A regularised linear model fills in scores only for DCI values without one.

Model choice: with ~120 labels, repeated 5-fold CV showed tree ensembles
(LightGBM, random forest) performing no better than predicting the mean, while a
standardised ridge regression reduced MAE by about 17%. The simpler model wins.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from stockcare import paths

ANNOTATION_COLUMNS = {"dci", "atc_class", "usage_type", "criticality_score"}
RANDOM_STATE = 42


def _normalize_dci(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().str.upper()


def aggregate_dci_properties(
    catalogue: pd.DataFrame, include_criticality: bool = False
) -> pd.DataFrame:
    """Aggregate shared catalogue properties to one row per normalized DCI."""
    work = catalogue.copy()
    work["_dci_key"] = _normalize_dci(work["dci"])
    type_key = work["type"].astype("string").str.strip().str.casefold()
    work["_is_princeps"] = type_key.eq("princeps").fillna(False).astype(float)
    work["_is_biosimilaire"] = type_key.eq("biosimilaire").fillna(False).astype(float)
    aggregations = {
        "irreplaceability": ("irreplaceability", "mean"),
        "n_substitutes": ("n_substitutes", "min"),
        "cold_chain_sensitive": ("cold_chain_sensitive", "max"),
        "share_princeps": ("_is_princeps", "mean"),
        "share_biosimilaire": ("_is_biosimilaire", "mean"),
        "made_in_tunisia": ("made_in_tunisia", "mean"),
        "n_amm": ("_dci_key", "size"),
    }
    if include_criticality:
        aggregations["criticality"] = ("criticality", "first")
    return work.groupby("_dci_key", as_index=False, dropna=False).agg(**aggregations)


def build_dci_features(catalogue: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the AMM catalogue into one numeric feature row per DCI."""
    work = catalogue.copy()
    work["_dci_key"] = _normalize_dci(work["dci"])

    forme_key = work["forme"].astype("string").str.strip().str.upper()
    work["_forme_key"] = forme_key.fillna("AUTRE").replace("", "AUTRE")
    top_formes = set(work["_forme_key"].value_counts().head(15).index)

    # pandas mode is sorted, which gives deterministic tie-breaking.
    modal_forme = work.groupby("_dci_key", dropna=False)["_forme_key"].agg(
        lambda values: values.mode().iloc[0]
    )
    modal_forme = modal_forme.where(modal_forme.isin(top_formes), "AUTRE")

    features = aggregate_dci_properties(catalogue).set_index("_dci_key")
    features["most_common_forme"] = modal_forme
    features = features.reset_index()

    forme_dummies = pd.get_dummies(
        features.pop("most_common_forme"), prefix="forme", dtype=float
    )
    features = pd.concat([features, forme_dummies], axis=1)
    features["cold_chain_sensitive"] = features["cold_chain_sensitive"].astype(float)
    features["made_in_tunisia"] = features["made_in_tunisia"].astype(float)
    return features


def load_annotations(path: Path) -> pd.DataFrame:
    """Load and validate the pharmacist annotation file."""
    annotations = pd.read_csv(path)
    missing = ANNOTATION_COLUMNS.difference(annotations.columns)
    if missing:
        raise ValueError(f"Annotation file is missing columns: {sorted(missing)}")

    annotations = annotations.copy()
    annotations["_dci_key"] = _normalize_dci(annotations["dci"])
    if annotations["_dci_key"].duplicated().any():
        duplicates = annotations.loc[
            annotations["_dci_key"].duplicated(keep=False), "dci"
        ].tolist()
        raise ValueError(f"Annotations contain duplicate DCI values: {duplicates}")

    annotations["criticality_score"] = pd.to_numeric(
        annotations["criticality_score"], errors="raise"
    )
    if not annotations["criticality_score"].between(0, 1).all():
        raise ValueError("criticality_score values must all be between 0 and 1")
    return annotations


RIDGE_ALPHA = 3.0


def _make_regressor() -> Pipeline:
    return make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))


def cross_validated_mae(model, features: pd.DataFrame, target: pd.Series) -> np.ndarray:
    """Repeated 5-fold CV MAE (small datasets make a single split too noisy)."""
    n_splits = min(5, len(features))
    cv = RepeatedKFold(n_splits=n_splits, n_repeats=5, random_state=RANDOM_STATE)
    return -cross_val_score(
        model, features, target, cv=cv, scoring="neg_mean_absolute_error"
    )


def train_and_score(
    catalogue: pd.DataFrame, annotations: pd.DataFrame
) -> tuple[pd.DataFrame, Pipeline]:
    """Fit the regressor and return the catalogue with a criticality per row."""
    features = build_dci_features(catalogue)
    feature_columns = [column for column in features if column != "_dci_key"]

    ground_truth = annotations[["_dci_key", "criticality_score"]]
    training = features.merge(ground_truth, on="_dci_key", how="inner")
    if training.empty:
        raise ValueError("No annotation DCI values overlap the AMM catalogue")

    annotated_not_found = set(ground_truth["_dci_key"]) - set(features["_dci_key"])
    if annotated_not_found:
        print(f"Warning: annotations absent from catalogue: {len(annotated_not_found)}")

    x, y = training[feature_columns], training["criticality_score"]
    if len(training) >= 4:
        model_mae = cross_validated_mae(_make_regressor(), x, y)
        baseline_mae = cross_validated_mae(DummyRegressor(), x, y)
        print(f"Labels: {len(training)}")
        for name, mae in [
            ("ridge model", model_mae),
            ("predict-the-mean", baseline_mae),
        ]:
            print(f"CV MAE, {name:<17} {mae.mean():.4f} +/- {mae.std():.4f}")

    # Evaluation done: refit on every annotation so no label is wasted.
    model = _make_regressor().fit(x, y)

    coefficients = pd.Series(model[-1].coef_, index=feature_columns)
    print("Largest standardised coefficients:")
    for feature in coefficients.abs().sort_values(ascending=False).head(8).index:
        print(f"  {feature:<40} {coefficients[feature]:+.4f}")

    dci_scores = features[["_dci_key", "made_in_tunisia"]].copy()
    dci_scores["_prediction"] = np.clip(model.predict(features[feature_columns]), 0, 1)
    dci_scores = dci_scores.merge(ground_truth, on="_dci_key", how="left")
    dci_scores["criticality_is_predicted"] = dci_scores["criticality_score"].isna()
    dci_scores["criticality"] = dci_scores["criticality_score"].fillna(
        dci_scores["_prediction"]
    )

    base = catalogue.drop(
        columns=["criticality", "usage_type", "made_in_tunisia"], errors="ignore"
    ).copy()
    base["_dci_key"] = _normalize_dci(base["dci"])
    scored = base.merge(
        dci_scores[
            [
                "_dci_key",
                "criticality",
                "criticality_is_predicted",
                "made_in_tunisia",
            ]
        ],
        on="_dci_key",
        how="left",
        validate="many_to_one",
        sort=False,
    ).drop(columns="_dci_key")

    ground_truth_keys = set(ground_truth["_dci_key"])
    scored_keys = _normalize_dci(scored["dci"])
    if scored.loc[
        scored_keys.isin(ground_truth_keys), "criticality_is_predicted"
    ].any():
        raise RuntimeError("A ground-truth DCI was incorrectly marked as predicted")
    if scored["criticality"].isna().any():
        raise RuntimeError("Some catalogue rows were not scored")

    return scored, model


def main() -> None:
    catalogue = pd.read_parquet(paths.ENRICHED_CATALOGUE)
    annotations = load_annotations(paths.CRITICALITY_ANNOTATIONS)
    scored, _ = train_and_score(catalogue, annotations)
    scored.to_parquet(paths.SCORED_CATALOGUE, index=False)


if __name__ == "__main__":
    main()
