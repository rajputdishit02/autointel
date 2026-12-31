"""Create aggregate, reproducible market analysis from cleaned data."""
import argparse
import json
import sqlite3
from pathlib import Path
import hashlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from src.model import select_scope, TARGET

NAVY = "#172B45"
TEAL = "#007F87"
ORANGE = "#E58E46"


def grouped_summary(data, column, minimum=1):
    group = data.groupby(column, dropna=False)[TARGET].agg(
        count="size", median="median", q1=lambda x: x.quantile(.25),
        q3=lambda x: x.quantile(.75))
    group = group[group["count"] >= minimum].sort_values("count", ascending=False)
    return group.round(2)


def build_analysis(data, collection_year=2023):
    """Aggregate observed listings with no row-level redistribution."""
    scope = select_scope(data, collection_year)
    if scope.empty:
        raise ValueError("No listings in mainstream price scope.")
    state = grouped_summary(scope, "state")
    year = grouped_summary(scope, "year", minimum=30).sort_index()
    brand = grouped_summary(scope, "brand", minimum=20).head(10)
    vic = scope[scope["state"].eq("VIC")]
    return {
        "collection_year": collection_year,
        "cleaned_listings": len(data),
        "scoped_listings": len(scope),
        "vic_scoped_listings": len(vic),
        "median_asking_price_aud": float(scope[TARGET].median()),
        "median_odometer_km": float(scope["kilometres"].median()),
        "vic_median_asking_price_aud": float(vic[TARGET].median()) if len(vic) else None,
        "price_percentiles_aud": {str(q): float(scope[TARGET].quantile(q)) for q in [.1, .25, .5, .75, .9]},
        "state_summary": state.reset_index().to_dict("records"),
        "model_year_summary_min_30": year.reset_index().to_dict("records"),
        "top_10_brands_min_20": brand.reset_index().to_dict("records"),
        "fuel_type_counts": {str(k): int(v) for k,v in scope["fuel_type"].fillna("Unknown").value_counts().items()},
    }


def plot_overview(data, destination, collection_year=2023):
    scope = select_scope(data, collection_year)
    brand = grouped_summary(scope, "brand", minimum=20).head(8).sort_values("count")
    state = grouped_summary(scope, "state").sort_values("count")
    year = grouped_summary(scope, "year", minimum=30).sort_index()
    vic = scope[scope["state"].eq("VIC")]
    money = FuncFormatter(lambda x, _: "AUD {:,.0f}k".format(x / 1000))

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12,
                        "axes.titleweight": "bold", "axes.labelcolor": NAVY,
                        "text.color": NAVY, "xtick.color": NAVY, "ytick.color": NAVY})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.3))
    fig.patch.set_facecolor("#F4F7FA")
    for ax in axes.flat:
        ax.set_facecolor("white")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#C8D4DF")
        ax.grid(axis="y", color="#DCE5EB", linewidth=.6, alpha=.65)
        ax.set_axisbelow(True)
    ax = axes[0, 0]
    ax.barh(brand.index, brand["count"], color=TEAL)
    ax.set_title("Most represented makes", loc="left")
    ax.set_xlabel("Listings")
    ax = axes[0, 1]
    ax.barh(state.index.astype(str), state["count"],
            color=[ORANGE if s == "VIC" else TEAL for s in state.index])
    ax.set_title("Geographic coverage", loc="left")
    ax.set_xlabel("Listings")
    ax = axes[1, 0]
    ax.fill_between(year.index, year["q1"], year["q3"], color=TEAL, alpha=.15, label="Middle 50%")
    ax.plot(year.index, year["median"], color=TEAL, linewidth=2.5, label="Median")
    ax.set_title("Asking price by vehicle model year", loc="left")
    ax.set_xlabel("Model year (not listing date)")
    ax.yaxis.set_major_formatter(money)
    ax.legend(frameon=False, loc="upper left")
    ax = axes[1, 1]
    bins = np.arange(0, 210000, 10000)
    ax.hist(scope[TARGET], bins=bins, weights=np.full(len(scope), 100 / len(scope)), alpha=.65, label="Australia", color=TEAL)
    if len(vic):
        ax.hist(vic[TARGET], bins=bins, weights=np.full(len(vic), 100 / len(vic)), histtype="step", linewidth=2.2,
                label="Victoria", color=ORANGE)
    ax.set_title("Asking-price distribution", loc="left")
    ax.set_xlabel("Historical price")
    ax.xaxis.set_major_formatter(money)
    ax.tick_params(axis="x", rotation=18)
    ax.set_ylabel("Share of listings (%)")
    ax.legend(frameon=False)
    fig.suptitle("AutoIntel  |  Australian used-car snapshot", x=.06, ha="left", fontsize=23, fontweight="bold")
    fig.text(.06, .925, "2023 historical listings • Mainstream model scope • {:,} vehicles".format(len(scope)), fontsize=11)
    fig.text(.06, .025, "Source: Nidula ElgiriyeWithana, Australian Vehicle Prices (Kaggle, 2023). Listings, not sales. Scope: AUD 1k–200k; 1990–2023; ≤400,000 km.", fontsize=8)
    fig.subplots_adjust(left=.11, right=.97, top=.86, bottom=.11, wspace=.3, hspace=.48)
    fig.savefig(destination, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("data/processed/vehicles.csv"))
    p.add_argument("--output", type=Path, default=Path("reports"))
    p.add_argument("--db", type=Path, default=Path("artifacts/vehicles.sqlite"))
    p.add_argument("--collection-year", type=int, default=2023)
    args = p.parse_args()
    data = pd.read_csv(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    args.db.parent.mkdir(parents=True, exist_ok=True)
    report = build_analysis(data, args.collection_year)
    report["processed_csv_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    (args.output / "market_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_overview(data, args.output / "market_overview.png", args.collection_year)
    with sqlite3.connect(args.db) as conn:
        select_scope(data, args.collection_year).to_sql("vehicles", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_vehicles_state_brand ON vehicles(state, brand)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_vehicles_year ON vehicles(year)")
        conn.commit()
    print("Analysis complete: {:,} scoped listings; {:,} in VIC.".format(report["scoped_listings"], report["vic_scoped_listings"]))


if __name__ == "__main__":
    main()
