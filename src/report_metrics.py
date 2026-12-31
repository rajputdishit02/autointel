"""Visualize aggregate held-out model evaluation."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from src.analyze import NAVY, TEAL, ORANGE


def save_model_chart(report, destination):
    results = report["held_out_test"]
    order = list(results)
    winner = report["winner"]
    labels = ["Median baseline", "Ridge", "Gradient boosting"]
    price_labels = ["1k-10k", "10k-25k", "25k-50k", "50k-200k"]
    slices = report["slices"]
    labels = [labels[order.index(name)] for name in order]
    money = FuncFormatter(lambda x, _: "AUD {:,.0f}k".format(x / 1000))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.7))
    fig.patch.set_facecolor("#F4F7FA")
    for chart in (ax, bx):
        chart.set_facecolor("white")
        chart.spines[["top", "right", "left"]].set_visible(False)
        chart.spines["bottom"].set_color("#B5C5D4")
        chart.grid(axis="y", color="#DCE5EB", linewidth=.7)
        chart.set_axisbelow(True)
    vals = [results[name]["mae_aud"] for name in order]
    bars = ax.bar(labels, vals, color=[TEAL if name == winner else "#9BB0C3" for name in order])
    ax.bar_label(bars, labels=["AUD {:,.0f}".format(v) for v in vals], padding=4, fontsize=10)
    ax.set_ylim(0, max(vals) * 1.2)
    ax.yaxis.set_major_formatter(money)
    ax.set_title("Held-out MAE • lower is better", loc="left", color=NAVY, fontweight="bold")
    q = [label for label in price_labels if label in slices]
    coverage = [100 * slices[label]["interval_coverage"] for label in q]
    bars = bx.bar(q, coverage, color=[TEAL if v >= 90 else ORANGE for v in coverage])
    for bar, value in zip(bars, coverage):
        bx.text(bar.get_x() + bar.get_width()/2, value - 5, "{:.1f}%".format(value),
                ha="center", va="top", color="white" if value >= 90 else NAVY,
                fontsize=10, fontweight="bold")
    bx.axhline(90, color=NAVY, linestyle="--", linewidth=1.2, label="90% nominal")
    bx.set_ylim(0, 110)
    bx.yaxis.set_major_formatter(FuncFormatter(lambda x, _: "{:.0f}%".format(x)))
    bx.set_title("Interval coverage by actual price band", loc="left", color=NAVY, fontweight="bold")
    bx.set_xlabel("Historical asking-price band (AUD)")
    bx.legend(frameon=False, loc="lower right")
    fig.suptitle("AutoIntel  |  Model evaluation", x=.06, ha="left", fontsize=22, fontweight="bold", color=NAVY)
    fig.text(.06, .865, "Held-out test: {:,} listings • Overall {:.1%} interval coverage • R² {:.3f}".format(
        report["split_rows"]["test"], report["observed_test_interval_coverage"], results[winner]["r2"]), color=NAVY)
    fig.text(.06, .035, "Historical 2023 listing data; the lowest-price segment has notably weaker coverage. Model selected by training-only group cross-validation.", fontsize=8, color=NAVY)
    fig.subplots_adjust(left=.09, right=.97, top=.75, bottom=.20, wspace=.3)
    fig.savefig(destination, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("artifacts/model_report.json"))
    p.add_argument("--output", type=Path, default=Path("reports/model_evaluation.png"))
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_model_chart(json.loads(args.input.read_text(encoding="utf-8")), args.output)
