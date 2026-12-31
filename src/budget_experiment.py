"""Retrospective budget-car experiment, isolated from the released V1 model.

Select the low-price training weight on V1's development partition only.
Compare on the previously reported V1 test partition; this is not independent
confirmation of V2 performance. Never publish the fitted weights or raw rows.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.model import (MODEL_NAMES, TARGET, conformal_radius, evaluate_slices,
                       intervals, listing_groups, make_candidates, metrics,
                       positive_prediction, prepare_features, select_scope,
                       split_indices)

BUDGET = 10000
WEIGHTS = (1, 2, 4)
MAX_GLOBAL_MAE_INCREASE = 0.02
PREDICTED_BANDS = (15000, 30000)
MIN_CALIBRATION_GROUP = 50


def training_weights(actual, weight):
    return np.where(np.asarray(actual) < BUDGET, weight, 1.0)


def fit_candidate(x, y, weight):
    model = make_candidates()[MODEL_NAMES[2]]
    model.fit(x, y, regressor__sample_weight=training_weights(y, weight))
    return model


def cv_candidates(x, y, groups):
    results = []
    for weight in WEIGHTS:
        predicted = np.zeros(len(y))
        for train, val in GroupKFold(n_splits=3).split(x, y, groups):
            model = fit_candidate(x.iloc[train], y[train], weight)
            predicted[val] = positive_prediction(model, x.iloc[val])
        budget = y < BUDGET
        if not budget.any():
            raise ValueError("No budget listings in experiment training data.")
        result = {"weight": weight, "overall": metrics(y, predicted),
                  "budget": metrics(y[budget], predicted[budget])}
        results.append(result)
        print("weight {}: CV overall MAE {:,.0f}, budget MAE {:,.0f}".format(
            weight, result["overall"]["mae_aud"], result["budget"]["mae_aud"]), flush=True)
    return results


def choose_weight(results):
    """Minimise budget CV MAE subject to a 2% overall CV MAE tolerance."""
    baseline = next(r for r in results if r["weight"] == 1)
    limit = baseline["overall"]["mae_aud"] * (1 + MAX_GLOBAL_MAE_INCREASE)
    feasible = [r for r in results if r["overall"]["mae_aud"] <= limit]
    return min(feasible, key=lambda r: (r["budget"]["mae_aud"], r["weight"]))["weight"]


def predicted_band(predicted):
    """Group by model output, never by the unknown actual asking price."""
    return np.digitize(np.asarray(predicted), PREDICTED_BANDS)


def calibrate_bands(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    groups = predicted_band(predicted)
    global_radius = conformal_radius(actual, predicted)
    return {"global": global_radius, "bands": [
        {"band": i, "n": int((groups == i).sum()), "radius": (
            conformal_radius(actual[groups == i], predicted[groups == i])
            if (groups == i).sum() >= MIN_CALIBRATION_GROUP else global_radius),
         "fallback": bool((groups == i).sum() < MIN_CALIBRATION_GROUP)}
        for i in range(len(PREDICTED_BANDS) + 1)]}


def band_intervals(predicted, calibration):
    radii = np.array([b["radius"] for b in calibration["bands"]])
    return intervals(predicted, radii[predicted_band(predicted)])


def assess(data):
    data = select_scope(data)
    x = prepare_features(data)
    y = data[TARGET].to_numpy(dtype=float)
    groups = listing_groups(data)
    train, calibration, test = split_indices(data)
    cv = cv_candidates(x.iloc[train], y[train], groups.iloc[train])
    weight = choose_weight(cv)
    models = {"original": fit_candidate(x.iloc[train], y[train], 1),
              "budget_aware": fit_candidate(x.iloc[train], y[train], weight)}
    output = {}
    for name, model in models.items():
        pred_cal = positive_prediction(model, x.iloc[calibration])
        pred = positive_prediction(model, x.iloc[test])
        if name == "original":
            lo, hi = intervals(pred, conformal_radius(y[calibration], pred_cal))
        else:
            band_calibration = calibrate_bands(y[calibration], pred_cal)
            lo, hi = band_intervals(pred, band_calibration)
        output[name] = {"overall": metrics(y[test], pred),
                        "overall_coverage": float(((lo <= y[test]) & (y[test] <= hi)).mean()),
                        "median_interval_width_aud": float(np.median(hi - lo)),
                        "slices": evaluate_slices(data.iloc[test], y[test], pred, lo, hi)}
    return {"collection_year": 2023, "status": "retrospective experiment; not deployed",
            "test_notice": "The V1 test set was previously reported. Reuse makes this an exploratory benchmark, not independent V2 validation.",
            "selection": "Minimise budget (< AUD 10,000) grouped development CV MAE with <= 2% global CV MAE increase versus weight 1.",
            "selected_weight": weight, "cv_candidates": cv,
            "predicted_price_band_edges_aud": list(PREDICTED_BANDS),
            "band_calibration": band_calibration,
            "test_comparison": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/vehicles.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/budget_experiment.json"))
    args = parser.parse_args()
    report = assess(pd.read_csv(args.input))
    report["processed_csv_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Selected budget weight:", report["selected_weight"])
    for name, result in report["test_comparison"].items():
        budget = result["slices"]["1k-10k"]
        print(name, "overall MAE", round(result["overall"]["mae_aud"]),
              "budget MAE", round(budget["mae_aud"]), "budget coverage", budget["interval_coverage"])


if __name__ == "__main__":
    main()
