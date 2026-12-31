"""Leakage-aware price model training, validation and inference."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 42
COLLECTION_YEAR = 2023
COVERAGE = 0.90
TARGET = "asking_price_aud"
NUMERIC = ["year", "kilometres"]
CATEGORICAL = ["brand", "model_key", "transmission", "fuel_type", "state"]
FEATURES = NUMERIC + CATEGORICAL
PRICE_MIN, PRICE_MAX = 1000, 200000
YEAR_MIN, KM_MAX = 1990, 400000
MODEL_NAMES = ("Median baseline", "Ridge regression", "Histogram gradient boosting")


def select_scope(data, collection_year=COLLECTION_YEAR):
    """Restrict to mainstream used-car listings rather than luxury/collector cars."""
    valid = (
        data[TARGET].between(PRICE_MIN, PRICE_MAX)
        & data["year"].between(YEAR_MIN, collection_year)
        & data["kilometres"].between(0, KM_MAX)
    )
    return data.loc[valid].copy().reset_index(drop=True)


def prepare_features(data):
    """Produce identical features for training and inference."""
    frame = data.copy()
    for col in ["brand", "model", "transmission", "fuel_type", "state"]:
        frame[col] = frame[col].astype("string").str.strip().fillna("Unknown")
        frame[col] = frame[col].replace("", "Unknown")
    frame["model_key"] = frame["brand"] + " / " + frame["model"]
    return frame[FEATURES].astype({col: float for col in NUMERIC}).astype(
        {col: str for col in CATEGORICAL}
    )


def listing_groups(data):
    """Approximate repeat listings without VINs or listing IDs."""
    brand = data["brand"].astype(str).str.lower().str.strip()
    model = data["model"].astype(str).str.lower().str.strip()
    return (
        brand + "|" + model + "|" + data["year"].astype(int).astype(str)
        + "|" + (data["kilometres"] / 1000).round().astype(int).astype(str)
    )


def split_indices(data):
    """Return disjoint train, calibration and held-out test indices."""
    groups = listing_groups(data)
    if groups.nunique() < 15:
        raise ValueError("At least 15 distinct listing groups are required.")
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    development, test = next(outer.split(data, groups=groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED + 1)
    train_local, calibration_local = next(
        inner.split(data.iloc[development], groups=groups.iloc[development])
    )
    train, calibration = development[train_local], development[calibration_local]
    parts = [set(groups.iloc[indices]) for indices in (train, calibration, test)]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    return train, calibration, test


def make_candidates():
    """Fold-safe pipelines; log target for the two learned models."""
    one_hot = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("category", OneHotEncoder(handle_unknown="ignore", min_frequency=3), CATEGORICAL),
    ])
    ordinal = ColumnTransformer([
        ("numeric", "passthrough", NUMERIC),
        ("category", OrdinalEncoder(handle_unknown="use_encoded_value",
                                   unknown_value=-1, max_categories=200), CATEGORICAL),
    ], sparse_threshold=0)
    ridge = Pipeline([("features", one_hot),
                      ("regressor", Ridge(alpha=10, solver="lsqr"))])
    boosting = Pipeline([
        ("features", ordinal),
        ("regressor", HistGradientBoostingRegressor(
            categorical_features=[False] * len(NUMERIC) + [True] * len(CATEGORICAL),
            max_iter=200, learning_rate=0.075, max_leaf_nodes=31,
            l2_regularization=1.5, random_state=SEED, early_stopping=False,
        )),
    ])
    return {
        MODEL_NAMES[0]: DummyRegressor(strategy="median"),
        MODEL_NAMES[1]: TransformedTargetRegressor(ridge, func=np.log1p, inverse_func=np.expm1),
        MODEL_NAMES[2]: TransformedTargetRegressor(boosting, func=np.log1p, inverse_func=np.expm1),
    }


def positive_prediction(estimator, features):
    return np.clip(np.asarray(estimator.predict(features), dtype=float), 0, None)


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    return {
        "n": len(actual),
        "mae_aud": float(mean_absolute_error(actual, predicted)),
        "rmse_aud": float(math.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 and np.std(actual) else None,
        "median_absolute_error_aud": float(np.median(np.abs(actual - predicted))),
        "mean_signed_error_aud": float(np.mean(predicted - actual)),
    }


def conformal_radius(actual, predicted, coverage=COVERAGE):
    """Finite-sample split-conformal quantile of absolute log-price errors."""
    residuals = np.sort(np.abs(np.log1p(actual) - np.log1p(predicted)))
    rank = math.ceil((len(residuals) + 1) * coverage)
    if rank > len(residuals) or not len(residuals):
        raise ValueError("Not enough calibration records for requested coverage.")
    return float(residuals[rank - 1])


def intervals(predicted, radius):
    log_price = np.log1p(np.maximum(predicted, 0))
    return np.maximum(np.expm1(log_price - radius), 0), np.expm1(log_price + radius)


def evaluate_slices(data, actual, predicted, lower, upper):
    frame = data.reset_index(drop=True)
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    covered = (actual >= lower) & (actual <= upper)
    output = {}
    for region in ("VIC", "NSW", "QLD", "SA", "WA", "TAS", "ACT", "NT"):
        mask = frame["state"].eq(region).fillna(False).to_numpy(dtype=bool)
        if mask.sum() >= 20:
            output[region] = {**metrics(actual[mask], predicted[mask]),
                              "interval_coverage": float(covered[mask].mean())}
    for label, low, hi in [("1k-10k", 1000, 10000), ("10k-25k", 10000, 25000),
                           ("25k-50k", 25000, 50000), ("50k-200k", 50000, 200001)]:
        mask = (actual >= low) & (actual < hi)
        if mask.sum() >= 20:
            output[label] = {**metrics(actual[mask], predicted[mask]),
                             "interval_coverage": float(covered[mask].mean())}
    return output


def train_models(data, collection_year=COLLECTION_YEAR):
    """Select by training-only group CV, then evaluate a locked test split."""
    scoped = select_scope(data, collection_year)
    if len(scoped) < 60:
        raise ValueError("At least 60 valid in-scope records are required for training.")
    x = prepare_features(scoped)
    y = scoped[TARGET].to_numpy(dtype=float)
    groups = listing_groups(scoped)
    train, calibration, test = split_indices(scoped)
    candidates = make_candidates()
    cv = {}
    for name, estimator in candidates.items():
        scores = -cross_val_score(
            estimator, x.iloc[train], y[train], groups=groups.iloc[train],
            cv=GroupKFold(n_splits=3), scoring="neg_mean_absolute_error",
            error_score="raise", n_jobs=1,
        )
        cv[name] = {"mean_mae_aud": float(scores.mean()), "fold_mae_aud": scores.tolist()}
        print("{}: CV MAE AUD {:,.0f}".format(name, scores.mean()), flush=True)
    winner = min(cv, key=lambda name: cv[name]["mean_mae_aud"])
    test_results, fitted = {}, {}
    for name, estimator in candidates.items():
        estimator.fit(x.iloc[train], y[train])
        fitted[name] = estimator
        test_results[name] = metrics(y[test], positive_prediction(estimator, x.iloc[test]))
    model = fitted[winner]
    radius = conformal_radius(y[calibration], positive_prediction(model, x.iloc[calibration]))
    prediction = positive_prediction(model, x.iloc[test])
    low, high = intervals(prediction, radius)
    results = {
        "collection_year": collection_year,
        "seed": SEED,
        "clean_rows": len(data),
        "model_scope_rows": len(scoped),
        "excluded_from_scope": len(data) - len(scoped),
        "split_rows": {"train": len(train), "calibration": len(calibration), "test": len(test)},
        "split_groups": {name: int(groups.iloc[idx].nunique()) for name, idx in
                         [("train", train), ("calibration", calibration), ("test", test)]},
        "selection": "lowest mean MAE in 3-fold group CV on train only",
        "cv": cv, "winner": winner, "held_out_test": test_results,
        "nominal_interval_coverage": COVERAGE,
        "observed_test_interval_coverage": float(((y[test] >= low) & (y[test] <= high)).mean()),
        "median_test_interval_width_aud": float(np.median(high - low)),
        "slices": evaluate_slices(scoped.iloc[test], y[test], prediction, low, high),
        "sklearn_version": sklearn.__version__,
    }
    artifact = {"model": model, "radius": radius, "winner": winner,
                "collection_year": collection_year, "features": FEATURES,
                "sklearn_version": sklearn.__version__}
    return artifact, results


def benchmark(artifact, vehicle):
    """Historical point estimate and calibrated prediction interval."""
    prediction = positive_prediction(artifact["model"], prepare_features(pd.DataFrame([vehicle])))
    lower, upper = intervals(prediction, artifact["radius"])
    return float(prediction[0]), float(lower[0]), float(upper[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/vehicles.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--report", type=Path, default=Path("artifacts/model_report.json"))
    parser.add_argument("--collection-year", type=int, default=COLLECTION_YEAR)
    args = parser.parse_args()
    data = pd.read_csv(args.input)
    artifact, report = train_models(data, args.collection_year)
    report["processed_csv_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.output, compress=3)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"winner": report["winner"], "test": report["held_out_test"][report["winner"]],
                      "coverage": report["observed_test_interval_coverage"]}, indent=2))


if __name__ == "__main__":
    main()
