"""Prepare historical Australian used-car listings for analysis."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "Brand", "Model", "Year", "Kilometres", "Price",
    "UsedOrNew", "Transmission", "FuelType", "Location",
}

COLUMN_NAMES = {
    "Brand": "brand",
    "Model": "model",
    "Year": "year",
    "Kilometres": "kilometres",
    "Price": "asking_price_aud",
    "UsedOrNew": "condition",
    "Transmission": "transmission",
    "FuelType": "fuel_type",
    "Location": "location",
}

MISSING = {"": pd.NA, "-": pd.NA, "nan": pd.NA, "none": pd.NA, "n/a": pd.NA}
STATES = ("ACT", "NSW", "NT", "QLD", "SA", "TAS", "VIC", "WA")


def clean_text(series):
    """Strip whitespace and replace common missing-value placeholders."""
    values = series.astype("string").str.strip()
    return values.mask(values.str.lower().isin(MISSING))


def parse_number(series, suffix=None):
    """Parse numeric listings without guessing non-numeric values."""
    values = clean_text(series).str.replace(",", "", regex=False)
    values = values.str.replace(r"^(?:AUD\s*|\$)", "", regex=True, case=False)
    if suffix:
        values = values.str.replace(suffix, "", regex=True, case=False)
    return pd.to_numeric(values.str.strip(), errors="coerce").astype("Float64")


def clean_vehicles(raw, state=None, max_year=2023):
    """Return cleaned data and an auditable report of filtering decisions.

    max_year refers to the dataset's collection year, not today's year.
    Missing optional categories are retained for subsequent model pipelines.
    """
    missing = REQUIRED_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    if state is not None and state not in STATES:
        raise ValueError("Unknown Australian state or territory: " + state)

    report = {"input_rows": int(len(raw)), "removed_by_reason": {}}
    data = raw[list(COLUMN_NAMES)].rename(columns=COLUMN_NAMES).copy()

    for name in ["brand", "model", "condition", "transmission", "fuel_type", "location"]:
        data[name] = clean_text(data[name])

    data["condition"] = data["condition"].str.lower()
    data["year"] = parse_number(data["year"])
    data["kilometres"] = parse_number(data["kilometres"], suffix=r"\s*km$")
    data["asking_price_aud"] = parse_number(data["asking_price_aud"])
    data["state"] = data["location"].str.upper().str.extract(
        r"\b(ACT|NSW|NT|QLD|SA|TAS|VIC|WA)\s*$", expand=False
    )

    def keep(mask, reason):
        nonlocal data
        mask = mask.fillna(False).astype(bool)
        report["removed_by_reason"][reason] = int((~mask).sum())
        data = data.loc[mask].copy()

    keep(data["condition"].eq("used"), "not_confirmed_used")
    keep(
        data["asking_price_aud"].notna()
        & np.isfinite(data["asking_price_aud"])
        & data["asking_price_aud"].gt(0),
        "invalid_asking_price",
    )
    keep(
        data["year"].between(1900, max_year) & data["year"].mod(1).eq(0),
        "invalid_vehicle_year",
    )
    keep(
        data["kilometres"].notna()
        & np.isfinite(data["kilometres"])
        & data["kilometres"].ge(0),
        "invalid_kilometres",
    )
    keep(data["brand"].notna() & data["model"].notna(), "missing_vehicle_identity")
    keep(~data.duplicated(), "duplicate_rows")

    if state is not None:
        keep(data["state"].eq(state), "outside_requested_state")

    data["year"] = data["year"].astype("int64")
    data["vehicle_age_years"] = max_year - data["year"]
    data = data.reset_index(drop=True)
    report["output_rows"] = int(len(data))
    report["collection_year"] = max_year
    report["state_filter"] = state
    report["missing_by_column"] = {k: int(v) for k, v in data.isna().sum().items()}
    report["state_counts"] = {
        str(k): int(v) for k, v in data["state"].fillna("Unknown").value_counts().items()
    }
    report["median_asking_price_aud"] = (
        float(data["asking_price_aud"].median()) if len(data) else None
    )
    return data, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--state", choices=STATES)
    parser.add_argument("--collection-year", type=int, default=2023)
    args = parser.parse_args()

    source = pd.read_csv(args.input, low_memory=False)
    cleaned, report = clean_vehicles(source, args.state, args.collection_year)
    if cleaned.empty:
        raise SystemExit("No listings passed validation. Inspect the source and filter.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(args.output, index=False)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Cleaned {}/{} listings.".format(len(cleaned), len(source)))
    print("Quality report: {}".format(args.report))


if __name__ == "__main__":
    main()
