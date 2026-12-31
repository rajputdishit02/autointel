"""Generate a limited public scenario grid from the already-trained model.

All scenario inputs are fictional, not copied listings. The published grid
contains predictions and broad support flags only; it contains no raw data,
serialized estimator, location addresses or individual listing prices.
"""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from src.model import prepare_features, positive_prediction, intervals, select_scope

VEHICLES = [
    ("Ford", "Focus", [2008, 2012, 2016], "Manual", "Unleaded"),
    ("Toyota", "Corolla", [2010, 2015, 2020], "Automatic", "Unleaded"),
    ("Mazda", "3", [2010, 2015, 2020], "Automatic", "Unleaded"),
    ("Hyundai", "I30", [2012, 2016, 2020], "Automatic", "Unleaded"),
    ("Toyota", "Hilux", [2013, 2017, 2021], "Automatic", "Diesel"),
    ("Kia", "Sportage", [2013, 2017, 2021], "Automatic", "Unleaded"),
    ("Subaru", "Forester", [2011, 2015, 2019], "Automatic", "Unleaded"),
    ("Holden", "Commodore", [2008, 2013, 2017], "Automatic", "Unleaded"),
    ("Nissan", "X-Trail", [2012, 2016, 2020], "Automatic", "Unleaded"),
    ("Mitsubishi", "Outlander", [2010, 2015, 2020], "Automatic", "Unleaded"),
]
MILEAGES = [50000, 100000, 150000, 200000]
STATES = ["VIC", "NSW", "QLD"]


def scenario_key(vehicle_id, year, kilometres, state):
    return "{}|{}|{}|{}".format(vehicle_id, int(year), int(kilometres), state)


def generate_grid(artifact, data, report):
    """Batch predict a fixed, transparent grid of hypothetical cars."""
    rows, descriptors = [], []
    scoped = select_scope(data, artifact["collection_year"])
    for brand, model, years, trans, fuel in VEHICLES:
        key = "{} {}".format(brand, model)
        subset = scoped[scoped["brand"].eq(brand) & scoped["model"].eq(model)]
        if subset.empty:
            continue
        descriptors.append({"id": key, "brand": brand, "model": model, "years": years,
                            "transmission": trans, "fuel_type": fuel})
        for year, km, state in product(years, MILEAGES, STATES):
            nearby = subset[(subset["year"] - year).abs().le(3)
                            & (subset["kilometres"] - km).abs().le(50000)]
            rows.append({"brand": brand, "model": model, "year": year, "kilometres": km,
                         "state": state, "transmission": trans, "fuel_type": fuel,
                         "scenario_id": scenario_key(key, year, km, state),
                         "sparse_support": len(nearby) < 10})
    if not rows:
        raise ValueError("No supported demo vehicles in the dataset.")
    prediction = positive_prediction(artifact["model"], prepare_features(pd.DataFrame(rows)))
    lower, upper = intervals(prediction, artifact["radius"])
    grid = {}
    for i, row in enumerate(rows):
        grid[row["scenario_id"]] = [round(float(prediction[i])), round(float(lower[i])),
                                    round(float(upper[i])), row["sparse_support"]]
    return {"collection_year": artifact["collection_year"], "model": artifact["winner"],
            "processed_csv_sha256": report["processed_csv_sha256"],
            "notice": "Precomputed predictions for hypothetical vehicles, not individual historical listings.",
            "scenario_fields": ["point_estimate_aud", "lower_aud", "upper_aud", "sparse_support"],
            "nominal_coverage": report["nominal_interval_coverage"],
            "low_price_coverage": report["slices"].get("1k-10k",{}).get("interval_coverage"),
            "vehicles": descriptors, "mileages": MILEAGES, "states": STATES, "grid": grid}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/vehicles.csv"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--report", type=Path, default=Path("artifacts/model_report.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/demo_scenarios.json"))
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if report["processed_csv_sha256"] != hashlib.sha256(args.data.read_bytes()).hexdigest():
        raise ValueError("The model report and input CSV do not match.")
    if report["sklearn_version"] != sklearn.__version__:
        raise ValueError("Use the exact scikit-learn version specified in the report.")
    result = generate_grid(joblib.load(args.model), pd.read_csv(args.data), report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, separators=(",", ":"))+"\n",encoding="utf-8")
    print("Generated {} fictional scenario predictions.".format(len(result["grid"])))


if __name__ == "__main__":
    main()
