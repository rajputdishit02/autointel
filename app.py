"""AutoIntel — interactive historical Australian used-car intelligence."""
import hashlib
import io
import json
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
import streamlit as st

from src.benchmark import closest_listings, listing_comparison
from src.clean_data import clean_vehicles, REQUIRED_COLUMNS
from src.sensitivity import mileage_sensitivity
from src.public_demo import scenario_key
from src.model import (benchmark, train_models, select_scope, TARGET,
                       KM_MAX, YEAR_MIN, PRICE_MIN, PRICE_MAX)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/processed/vehicles.csv"
MODEL = ROOT / "artifacts/model.joblib"
REPORT = ROOT / "artifacts/model_report.json"
TEAL, NAVY, ORANGE = "#007F87", "#172B45", "#E58E46"
st.set_page_config(page_title="AutoIntel · Used-car intelligence", page_icon="🚗",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
.block-container{padding-top:2.2rem;max-width:1450px}
[data-testid="stMetric"]{border:1px solid #d9e4ed;border-radius:14px;padding:14px 16px;background:#fff}
[data-testid="stMetricValue"]{font-weight:650}
div[data-testid="stSidebarContent"]{padding-top:1rem}
</style>""", unsafe_allow_html=True)


def money(value):
    return "AUD ${:,.0f}".format(value)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def read_local_data(path, mtime):
    return pd.read_csv(path)


@st.cache_resource
def load_local_model(path, mtime):
    # Only load the artifact produced locally by src.model, never user-uploaded pickle files.
    return joblib.load(path)


def read_uploaded_csv(payload, collection_year):
    # Explicitly user-declared snapshot date; do not globally cache uploaded data.
    return clean_vehicles(pd.read_csv(io.BytesIO(payload)), max_year=collection_year)


def plot(fig, key):
    fig.update_layout(margin=dict(l=8, r=8, t=30, b=8), height=340,
                      font=dict(color=NAVY), showlegend=False)
    st.plotly_chart(fig, width="stretch", key=key)


def model_performance(report):
    if report is None:
        st.info("Train a model to unlock independent test-set evaluation.")
        return
    winner = report["winner"]
    result = report["held_out_test"][winner]
    base = report["held_out_test"]["Median baseline"]["mae_aud"]
    columns = st.columns(4)
    columns[0].metric("Test MAE", money(result["mae_aud"]))
    columns[1].metric("Test R²", "{:.3f}".format(result["r2"]) if result["r2"] is not None else "N/A")
    columns[2].metric("Interval coverage", "{:.1%}".format(report["observed_test_interval_coverage"]))
    columns[3].metric("MAE vs baseline", "{:.1%} lower".format(1 - result["mae_aud"] / base) if base else "N/A")
    st.caption("Selected by grouped cross-validation on training records only. Held-out test n = {:,}.".format(result["n"]))
    left, right = st.columns(2)
    eval_table = pd.DataFrame(report["held_out_test"]).T.reset_index(names="model")
    with left:
        st.subheader("Test MAE by model")
        fig = px.bar(eval_table, x="mae_aud", y="model", orientation="h",
                     color="model", color_discrete_map={name: TEAL if name == winner else "#A6B6C6" for name in eval_table["model"]},
                     text_auto=".0f", labels={"mae_aud": "MAE (AUD)", "model": ""})
        plot(fig, "model_mae")
    with right:
        st.subheader("Coverage by price band")
        bands = ["1k-10k", "10k-25k", "25k-50k", "50k-200k"]
        rows = [{"band": x, "coverage": report["slices"][x]["interval_coverage"] * 100,
                 "n": report["slices"][x]["n"]} for x in bands if x in report["slices"]]
        if rows:
            fig = px.bar(pd.DataFrame(rows), x="band", y="coverage", text_auto=".1f",
                         hover_data=["n"], color_discrete_sequence=[TEAL],
                         labels={"coverage": "Coverage (%)", "band": "Actual asking price (AUD)"})
            fig.add_hline(y=90, line_dash="dash", line_color=ORANGE, annotation_text="90% target")
            fig.update_yaxes(range=[0, 110])
            plot(fig, "model_coverage")
        else:
            st.info("Not enough held-out records in the price bands.")
    st.dataframe(eval_table[["model", "n", "mae_aud", "rmse_aud", "r2", "median_absolute_error_aud"]]
                 .rename(columns={"model":"Model","n":"Test rows","mae_aud":"MAE (AUD)",
                                  "rmse_aud":"RMSE (AUD)","r2":"R²","median_absolute_error_aud":"Median absolute error (AUD)"}),
                 hide_index=True, width="stretch",
                 column_config={"MAE (AUD)":st.column_config.NumberColumn(format="%.0f"),
                                "RMSE (AUD)":st.column_config.NumberColumn(format="%.0f"),
                                "R²":st.column_config.NumberColumn(format="%.3f"),
                                "Median absolute error (AUD)":st.column_config.NumberColumn(format="%.0f")})
    if "VIC" in report["slices"]:
        v = report["slices"]["VIC"]
        st.write("**Victoria test slice:** {:,} listings · MAE {} · R² {:.3f} · interval coverage {:.1%}.".format(
            v["n"], money(v["mae_aud"]), v["r2"], v["interval_coverage"]))
    st.warning("The model estimates asking prices in the {} snapshot, not verified current or transaction prices. Overall interval coverage does not guarantee coverage for every price segment or vehicle.".format(report["collection_year"]))


def market_explorer(data):
    st.subheader("Market explorer")
    c1, c2, c3 = st.columns([1,1.3,1.7])
    states = ["All Australia"] + sorted(data["state"].dropna().unique().tolist())
    with c1:
        state = st.selectbox("Region", states)
    with c2:
        brand = st.selectbox("Make", ["All makes"] + sorted(data["brand"].unique().tolist()))
    with c3:
        price = st.slider("Historical asking price (AUD)", PRICE_MIN, PRICE_MAX, (PRICE_MIN, PRICE_MAX), step=1000)
    subset = data[data[TARGET].between(*price)]
    if state != "All Australia":
        subset = subset[subset["state"].eq(state)]
    if brand != "All makes":
        subset = subset[subset["brand"].eq(brand)]
    if subset.empty:
        st.warning("No records match these filters. Try a wider price range or another region.")
        return
    cols = st.columns(4)
    cols[0].metric("Listings", "{:,}".format(len(subset)))
    cols[1].metric("Median asking price", money(subset[TARGET].median()))
    cols[2].metric("Median odometer", "{:,.0f} km".format(subset["kilometres"].median()))
    cols[3].metric("Most common make", subset["brand"].value_counts().index[0])
    left, right = st.columns(2)
    with left:
        st.subheader("Asking-price distribution")
        fig = px.histogram(subset, x=TARGET, nbins=35, color_discrete_sequence=[TEAL],
                           labels={TARGET:"Asking price (AUD)"})
        fig.update_yaxes(title="Listings")
        plot(fig, "price_dist")
    with right:
        st.subheader("Most represented makes")
        counts = subset["brand"].value_counts().head(10).sort_values().rename_axis("make").reset_index(name="listings")
        fig = px.bar(counts, x="listings", y="make", orientation="h", color_discrete_sequence=[TEAL],
                     labels={"make":"", "listings":"Listings"}, text_auto=True)
        plot(fig, "make_counts")
    st.subheader("Price by model year")
    groups = subset.groupby("year")[TARGET].agg(n="size", median="median",
                                              q1=lambda x:x.quantile(.25), q3=lambda x:x.quantile(.75))
    groups = groups[groups["n"] >= 5].reset_index()
    if not groups.empty:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=groups["year"], y=groups["q3"], line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=groups["year"], y=groups["q1"], line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(0,127,135,0.15)", name="Middle 50%"))
        fig.add_trace(go.Scatter(x=groups["year"], y=groups["median"], mode="lines+markers",
                                 line=dict(color=TEAL,width=3), name="Median"))
        fig.update_layout(xaxis_title="Vehicle model year (not market date)", yaxis_title="Asking price (AUD)",
                          height=340, margin=dict(l=8,r=8,t=15,b=5), font=dict(color=NAVY))
        st.plotly_chart(fig, width="stretch", key="year_cohort")
    else:
        st.info("At least five listings in a model-year cohort are needed for this chart.")
    st.caption("Counts represent this sample; they are not Australian market share or verified sales.")


def price_benchmark(data, artifact, report):
    st.subheader("Vehicle price benchmark")
    st.caption("Compare an example with the asking-price benchmark for your selected snapshot. Not a current valuation.")
    if artifact is None:
        st.info("Train or load the model to enable this tool.")
        return
    left, right = st.columns([1,1])
    with left:
        makes = sorted(data["brand"].unique())
        brand = st.selectbox("Vehicle make", makes, index=makes.index("Ford") if "Ford" in makes else 0)
        same_brand = data[data["brand"].eq(brand)]
        models = sorted(same_brand["model"].unique())
        preferred_model = "Focus" if brand == "Ford" and "Focus" in models else same_brand["model"].value_counts().index[0]
        model = st.selectbox("Vehicle model", models, index=models.index(preferred_model))
        same_model = same_brand[same_brand["model"].eq(model)]
        default_year = int(same_model["year"].median())
        year = st.number_input("Model year", YEAR_MIN, artifact["collection_year"], default_year, step=1)
        km = st.number_input("Odometer (km)", 0, KM_MAX, int(same_model["kilometres"].median()), step=1000)
    with right:
        state_opts = sorted(data["state"].dropna().unique().tolist()) + ["Unknown"]
        state = st.selectbox("Vehicle state", state_opts, index=state_opts.index("VIC") if "VIC" in state_opts else 0)
        trans_opts = sorted(data["transmission"].dropna().unique().tolist()) + ["Unknown"]
        popular_trans = same_model["transmission"].mode()
        trans = st.selectbox("Transmission", trans_opts, index=trans_opts.index(popular_trans.iloc[0]) if len(popular_trans) else trans_opts.index("Unknown"))
        fuel_opts = sorted(data["fuel_type"].dropna().unique().tolist()) + ["Unknown"]
        popular_fuel = same_model["fuel_type"].mode()
        fuel = st.selectbox("Fuel type", fuel_opts, index=fuel_opts.index(popular_fuel.iloc[0]) if len(popular_fuel) else fuel_opts.index("Unknown"))
        ask = st.number_input("Example asking price (AUD)", PRICE_MIN, PRICE_MAX, int(same_model[TARGET].median()), step=500)
    vehicle = {"brand": brand, "model": model, "year": year, "kilometres": km,
               "transmission": trans, "fuel_type": fuel, "state": state}
    prediction, low, high = benchmark(artifact, vehicle)
    if prediction <= 0:
        st.error("No valid point estimate for this example.")
        return
    comparison = listing_comparison(ask, prediction, low, high)
    cols = st.columns(3)
    cols[0].metric("Historical estimate", money(prediction))
    cols[1].metric("90% nominal interval", "${:,.0f} – ${:,.0f}".format(low, high))
    cols[2].metric("Asking price vs estimate", "{:+.1f}%".format(comparison["difference_percent"]),
                   delta_color="off")
    st.info(comparison["position"] + ". Being below the historical interval is not proof of a good deal.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[low,high], y=[0,0], mode="lines", line=dict(color=TEAL,width=13), name="Prediction interval"))
    fig.add_trace(go.Scatter(x=[prediction], y=[0], mode="markers+text",
                             marker=dict(size=14,color=NAVY), text=["Estimate"], textposition="top center", name="Estimate"))
    fig.add_trace(go.Scatter(x=[ask], y=[0], mode="markers+text",
                             marker=dict(size=14,color=ORANGE,symbol="diamond"), text=["Asking"], textposition="bottom center", name="Asking"))
    fig.update_layout(height=175, yaxis=dict(visible=False,range=[-.35,.35]), xaxis=dict(title="Historical price (AUD)",rangemode="tozero"),
                      margin=dict(l=10,r=10,t=5,b=5),showlegend=False)
    st.plotly_chart(fig,width="stretch",key="price_interval")
    comparable = closest_listings(data, vehicle)
    nearby = same_model[(same_model["year"] - year).abs().le(3) & (same_model["kilometres"] - km).abs().le(50000)]
    if len(nearby) < 10:
        st.warning("Sparse support: only {} same-model examples within 3 years and 50,000 km. Treat this estimate cautiously.".format(len(nearby)))
    if min(ask, prediction) < 10000 and report and "1k-10k" in report["slices"]:
        st.warning("Budget segment caution: only {:.1%} interval coverage on historical test listings priced below AUD 10,000.".format(report["slices"]["1k-10k"]["interval_coverage"]))
    st.subheader("Compare two examples")
    pin_col, clear_col = st.columns([1, 1])
    current = {"vehicle": vehicle.copy(), "asking": ask, "estimate": prediction,
               "lower": low, "upper": high,
               "gap": comparison["difference_percent"], "model_id": id(artifact)}
    if pin_col.button("Pin current vehicle", key="pin_vehicle"):
        st.session_state["pinned_vehicle"] = current
    if clear_col.button("Clear comparison", key="clear_vehicle"):
        st.session_state.pop("pinned_vehicle", None)
    pinned = st.session_state.get("pinned_vehicle")
    if pinned and pinned["model_id"] == id(artifact):
        def comparison_row(item, label):
            v = item["vehicle"]
            return {"Example": label, "Vehicle": "{} {} {}".format(v["year"], v["brand"], v["model"]),
                    "Odometer (km)": v["kilometres"], "State": v["state"],
                    "Asking (AUD)": round(item["asking"]), "Benchmark (AUD)": round(item["estimate"]),
                    "Interval (AUD)": money(item["lower"]) + " – " + money(item["upper"]),
                    "Gap (%)": round(item["gap"], 1)}
        rows = [comparison_row(pinned, "Pinned"), comparison_row(current, "Current")]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.caption("Pin the current example, then change the vehicle fields to compare another car.")
    st.subheader("Closest historical listings")
    st.caption("Same make and model ranked by similarity in model year, mileage and state; not live listings.")
    if len(comparable):
        st.dataframe(comparable[["year","kilometres","state","transmission","fuel_type",TARGET]]
                     .rename(columns={TARGET:"Asking price (AUD)","year":"Model year","kilometres":"Kilometres",
                                      "state":"State","transmission":"Transmission","fuel_type":"Fuel"}),
                     hide_index=True, width="stretch",
                     column_config={"Asking price (AUD)":st.column_config.NumberColumn(format="%.0f")})



def public_market_explorer(summary):
    """Interactive overview using only the published aggregate snapshot."""
    st.subheader("Market explorer")
    st.caption("Interactive aggregates from the historical 2023 snapshot. Upload the source CSV for detailed filters.")
    state_rows = pd.DataFrame(summary["state_summary"])
    state = st.selectbox("Region", ["All Australia"] + state_rows["state"].tolist(), key="demo_region")
    cols = st.columns(3)
    if state == "All Australia":
        cols[0].metric("Historical listings", "{:,}".format(summary["scoped_listings"]))
        cols[1].metric("Median asking price", money(summary["median_asking_price_aud"]))
        cols[2].metric("Median odometer", "{:,.0f} km".format(summary["median_odometer_km"]))
    else:
        selection = state_rows[state_rows["state"].eq(state)].iloc[0]
        cols[0].metric("Historical listings", "{:,}".format(int(selection["count"])))
        cols[1].metric("Median asking price", money(selection["median"]))
        cols[2].metric("Middle 50% of prices", "${:,.0f} – ${:,.0f}".format(selection["q1"], selection["q3"]))
    left, right = st.columns(2)
    state_rows["selection"] = state_rows["state"].map(lambda x: "Selected" if x == state else "Sample")
    with left:
        st.subheader("Listings by state")
        fig = px.bar(state_rows.sort_values("count"), x="count", y="state", orientation="h", color="selection",
                     color_discrete_map={"Selected":ORANGE,"Sample":TEAL}, text_auto=True,
                     labels={"count":"Listings","state":""})
        plot(fig, "public_states")
    with right:
        st.subheader("Median asking price by state")
        fig = px.bar(state_rows.sort_values("median"), x="median", y="state", orientation="h", color="selection",
                     color_discrete_map={"Selected":ORANGE,"Sample":TEAL}, labels={"median":"Median asking price (AUD)","state":""})
        plot(fig, "public_state_prices")
    st.subheader("National price by vehicle model year")
    year = pd.DataFrame(summary["model_year_summary_min_30"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=year["year"],y=year["q3"],line=dict(width=0),showlegend=False))
    fig.add_trace(go.Scatter(x=year["year"],y=year["q1"],line=dict(width=0),fill="tonexty",
                             fillcolor="rgba(0,127,135,0.15)",name="Middle 50%"))
    fig.add_trace(go.Scatter(x=year["year"],y=year["median"],mode="lines+markers",
                             line=dict(color=TEAL,width=3),name="Median"))
    fig.update_layout(xaxis_title="Vehicle model year (not listing date)",yaxis_title="Asking price (AUD)",
                      height=340,margin=dict(l=8,r=8,t=15,b=5),font=dict(color=NAVY))
    st.plotly_chart(fig,width="stretch",key="public_years")
    st.caption("All-state/model-year comparisons are descriptive; count and price differences reflect the observed sample, not verified sales or market share.")


def public_price_benchmark(demo):
    """Explore precomputed model predictions without distributing the estimator."""
    st.subheader("Historical vehicle benchmark")
    st.caption("{} fictional scenarios · {} · 2023 prices. This public demo uses predictions generated by the trained model, not live inference or actual individual listings.".format(len(demo["grid"]), demo["model"]))
    descriptors = {v["id"]:v for v in demo["vehicles"]}
    c1,c2 = st.columns(2)
    with c1:
        options = list(descriptors)
        vehicle_id = st.selectbox("Example vehicle", options, index=options.index("Ford Focus") if "Ford Focus" in options else 0, key="demo_vehicle")
        vehicle = descriptors[vehicle_id]
        year = st.selectbox("Model year", vehicle["years"], key="demo_year")
        kilometres = st.selectbox("Odometer", demo["mileages"], index=2,
                                  format_func=lambda x:"{:,} km".format(x),key="demo_km")
    with c2:
        state = st.selectbox("State", demo["states"], key="demo_state")
        st.write("**Transmission:** " + vehicle["transmission"])
        st.write("**Fuel type:** " + vehicle["fuel_type"])
        prediction, lower, upper, sparse = demo["grid"][scenario_key(vehicle_id,year,kilometres,state)]
        default_ask = min(PRICE_MAX, max(PRICE_MIN, int(round(prediction/500)*500)))
        ask = st.number_input("Example asking price (AUD)", PRICE_MIN, PRICE_MAX, default_ask,
                              step=500,key="demo_asking")
    comparison = listing_comparison(ask,prediction,lower,upper)
    cols = st.columns(3)
    cols[0].metric("Historical estimate",money(prediction))
    cols[1].metric("90% nominal interval","${:,.0f} – ${:,.0f}".format(lower,upper))
    cols[2].metric("Asking price vs estimate","{:+.1f}%".format(comparison["difference_percent"]))
    st.info(comparison["position"] + ". A lower asking price is not proof of a good deal.")
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=[lower,upper],y=[0,0],mode="lines",line=dict(color=TEAL,width=13),name="Historical interval"))
    fig.add_trace(go.Scatter(x=[prediction],y=[0],mode="markers+text",marker=dict(size=14,color=NAVY),
                             text=["Estimate"],textposition="top center",name="Estimate"))
    fig.add_trace(go.Scatter(x=[ask],y=[0],mode="markers+text",marker=dict(size=14,color=ORANGE,symbol="diamond"),
                             text=["Asking"],textposition="bottom center",name="Asking"))
    fig.update_layout(height=180,yaxis=dict(visible=False,range=[-.35,.35]),xaxis=dict(title="Historical price (AUD)",rangemode="tozero"),
                      margin=dict(l=10,r=10,t=5,b=5),showlegend=False)
    st.plotly_chart(fig,width="stretch",key="demo_interval")
    if sparse:
        st.warning("Sparse historical support for this fictional scenario. Interpret the estimate cautiously.")
    if min(ask, prediction) < 10000 and demo.get("low_price_coverage") is not None:
        st.warning("Budget segment caution: historical interval coverage below AUD 10,000 was only {:.1%}.".format(demo["low_price_coverage"]))
    st.subheader("What changes with mileage?")
    points = pd.DataFrame(mileage_sensitivity(demo, vehicle_id, year, kilometres, state))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=points["odometer_km"], y=points["upper_aud"], line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=points["odometer_km"], y=points["lower_aud"], line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(0,127,135,0.15)", name="Nominal interval"))
    fig.add_trace(go.Scatter(x=points["odometer_km"], y=points["estimate_aud"], mode="lines+markers",
                             line=dict(color=TEAL,width=3), name="Model estimate",
                             customdata=points[["difference_aud", "sparse"]],
                             hovertemplate="%{x:,.0f} km<br>AUD $%{y:,.0f}<br>Change vs selected: $%{customdata[0]:,.0f}<br>Sparse support: %{customdata[1]}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[kilometres], y=[prediction], mode="markers", marker=dict(color=ORANGE,size=13), name="Selected mileage"))
    fig.update_layout(xaxis_title="Odometer (km)", yaxis_title="Historical estimate (AUD)", height=300,
                      margin=dict(l=8,r=8,t=15,b=5))
    st.plotly_chart(fig,width="stretch",key="mileage_sensitivity")
    st.caption("Only odometer changes; make, model year, transmission, fuel and state stay fixed. This is model sensitivity, not a causal depreciation curve or a live valuation. Points with sparse historical support may be unreliable.")
    st.subheader("Compare two scenarios")
    current={"Vehicle":"{} {}".format(year,vehicle_id),"Odometer (km)":kilometres,"State":state,
             "Asking (AUD)":ask,"Estimate (AUD)":prediction,"Interval (AUD)":"${:,.0f} – ${:,.0f}".format(lower,upper),
             "Gap (%)":round(comparison["difference_percent"],1)}
    left,right=st.columns(2)
    if left.button("Pin current scenario",key="demo_pin"):
        st.session_state["public_pinned"]=current
    if right.button("Clear comparison",key="demo_clear"):
        st.session_state.pop("public_pinned",None)
    pinned=st.session_state.get("public_pinned")
    if pinned:
        st.dataframe(pd.DataFrame([{"Example":"Pinned",**pinned},{"Example":"Current",**current}]),hide_index=True,width="stretch")
    else:
        st.caption("Pin a scenario, then change the vehicle, year, odometer or state to compare historical benchmarks.")
    st.caption("For an arbitrary vehicle input, source-level filters and closest historical listings, upload the original CSV and train the full model in this app.")

def budget_research(exp):
    st.subheader("V2 research · More affordable cars")
    st.caption("Retrospective research on the original 2023 snapshot. Not the deployed estimator.")
    original, candidate = (exp["test_comparison"][key] for key in ("original", "budget_aware"))
    a, b = original["slices"]["1k-10k"], candidate["slices"]["1k-10k"]
    cols = st.columns(3)
    cols[0].metric("Budget MAE (experimental)", money(b["mae_aud"]),
                   "{:.1%} lower".format(1-b["mae_aud"]/a["mae_aud"]), delta_color="off")
    cols[1].metric("Budget interval coverage", "{:.1%}".format(b["interval_coverage"]),
                   "+{:.1f} percentage points".format(100*(b["interval_coverage"]-a["interval_coverage"])), delta_color="off")
    cols[2].metric("Overall MAE (experimental)", money(candidate["overall"]["mae_aud"]),
                    "+{:.1%}".format(candidate["overall"]["mae_aud"]/original["overall"]["mae_aud"]-1), delta_color="off")
    st.write("The experiment weights listings below AUD 10,000 during training and calibrates uncertainty by **predicted** price bands. The weight was selected using grouped training-only CV under a 2% overall CV MAE increase limit.")
    comparison = pd.DataFrame([{"Model":"Released V1", "Budget MAE (AUD)":a["mae_aud"],
                               "Budget coverage (%)":100*a["interval_coverage"], "Overall MAE (AUD)":original["overall"]["mae_aud"],
                               "Overall coverage (%)":100*original["overall_coverage"]},
                              {"Model":"V2 experiment", "Budget MAE (AUD)":b["mae_aud"],
                               "Budget coverage (%)":100*b["interval_coverage"], "Overall MAE (AUD)":candidate["overall"]["mae_aud"],
                               "Overall coverage (%)":100*candidate["overall_coverage"]}])
    st.dataframe(comparison.round(1), hide_index=True, width="stretch")
    st.warning(exp["test_notice"] + " Budget coverage remains below 90%; the public prediction engine remains V1 pending a fresh validation dataset.")


def recent_market_context(snapshot):
    st.subheader("Recent Australian market context")
    st.caption("National used-vehicle sales · Latest included month: {} · checked {}".format(snapshot["latest"]["month"],snapshot["as_of"]))
    latest = snapshot["latest"]
    row = st.columns(4)
    row[0].metric("Vehicles sold", "{:,}".format(snapshot["months"][-1]["sales"]), "{:.1%} MoM".format(latest["month_over_month_sales_change"]))
    row[1].metric("Vehicles listed", "{:,}".format(latest["listed_vehicles"]))
    row[2].metric("Average days to sell", "{:.1f}".format(latest["days_to_sell"]))
    row[3].metric("Dealer share", "{:.1%}".format(latest["dealer_sales_share"]))
    frame = pd.DataFrame(snapshot["months"])
    fig = px.bar(frame, x="month", y="sales", text_auto=",.0f", color_discrete_sequence=[TEAL],
                 labels={"month":"Sales month", "sales":"Reported national sales"})
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=frame["month"].tolist(), tickmode="array", tickvals=frame["month"].tolist(), ticktext=pd.to_datetime(frame["month"]).dt.strftime("%b %Y").tolist())
    plot(fig,"recent_market_sales")
    st.caption(snapshot["notice"])
    st.markdown("**Sources: AADA and AutoGrab**")
    for item in snapshot["months"]:
        st.markdown("- [{} report]({}) · released {}".format(item["month"], item["url"], item["published"]))
    st.info("These are published aggregates of market activity, not training records. They cannot establish an individual car's current price.")


st.title("AutoIntel")
with st.sidebar:
    st.header("Data source")
    st.markdown("[Australian Vehicle Prices · Kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/australian-vehicle-prices)")
    uploaded = st.file_uploader("Upload authorised vehicle CSV", type=["csv"])
    st.caption("Use the included public 2023 demo without an upload. For full inference, upload your own authorised Australian used-car asking-price snapshot in the compatible schema. Uploaded data is held in the session, not published to GitHub.")
    with st.expander("CSV requirements"):
        st.write("Required columns (case-sensitive): " + ", ".join(sorted(REQUIRED_COLUMNS)))
        st.write("Use AUD asking prices, numeric model years, kilometres, condition USED, and Australian state abbreviations at the end of Location. Include one observation snapshot; the declared year is not independently verified.")
        st.download_button("Download CSV header template", ",".join(sorted(REQUIRED_COLUMNS))+"\n", "autointel_upload_template.csv", "text/csv")
    collection_year = 2023
    if uploaded is not None:
        collection_year = int(st.number_input("Dataset collection year", min_value=1990, max_value=date.today().year, value=2023, step=1,
                                               help="Select when these listings were collected, not the newest model year or today's year by default."))
    st.divider()
    st.markdown("**Model scope**\n\n- Used listings only\n- AUD 1,000–200,000\n- Model years 1990–{}\n- Up to 400,000 km".format(collection_year))

data, artifact, report = None, None, None
if uploaded is not None:
    payload = uploaded.getvalue()
    data_id = (hashlib.sha256(payload).hexdigest(), collection_year)
    old = st.session_state.get("uploaded_data")
    if old is None or old[0] != data_id:
        st.session_state.pop("uploaded_model", None)
        st.session_state.pop("uploaded_data", None)
        st.session_state.pop("pinned_vehicle", None)
        try:
            cleaned, quality = read_uploaded_csv(payload, collection_year)
            st.session_state["uploaded_data"] = (data_id, cleaned, quality)
        except (ValueError, KeyError, pd.errors.ParserError) as error:
            st.error("Unable to read CSV: " + str(error))
    if "uploaded_data" in st.session_state:
        _, cleaned, quality = st.session_state["uploaded_data"]
        data = select_scope(cleaned, collection_year)
        st.sidebar.success("{:,} in-scope listings".format(len(data)))
        removed = [{"Reason": k.replace("_", " "), "Rows": v} for k,v in quality["removed_by_reason"].items()]
        with st.sidebar.expander("Upload quality report"):
            st.write("{:,} raw rows → {:,} cleaned → {:,} in scope".format(quality["input_rows"], len(cleaned), len(data)))
            st.dataframe(pd.DataFrame(removed), hide_index=True, width="stretch")
        if len(data) < 60:
            st.sidebar.warning("At least 60 in-scope listings and 15 distinct listing groups are required for model training.")
        elif st.sidebar.button("Train & evaluate uploaded dataset", type="primary"):
            try:
                with st.spinner("Training models and evaluating held-out data…"):
                    item, result = train_models(cleaned, collection_year)
                st.session_state["uploaded_model"] = (data_id, item, result)
            except ValueError as error:
                st.error(str(error))
        saved = st.session_state.get("uploaded_model")
        if saved and saved[0] == data_id:
            artifact, report = saved[1:]
else:
    st.session_state.pop("uploaded_data",None)
    st.session_state.pop("uploaded_model",None)
    if DATA.exists():
        cleaned = read_local_data(str(DATA), DATA.stat().st_mtime)
        local_year = int((cleaned["year"]+cleaned["vehicle_age_years"]).iloc[0]) if len(cleaned) and "vehicle_age_years" in cleaned else 2023
        collection_year = local_year
        data = select_scope(cleaned, collection_year)
        st.sidebar.success("{:,} in-scope local listings".format(len(data)))
        if MODEL.exists() and REPORT.exists():
            result = read_json(REPORT)
            if (result.get("processed_csv_sha256") == hashlib.sha256(DATA.read_bytes()).hexdigest()
                and result.get("sklearn_version") == sklearn.__version__ and result.get("collection_year") == collection_year):
                artifact, report = load_local_model(str(MODEL), MODEL.stat().st_mtime), result
            else:
                st.warning("The saved model does not match the current data, collection year or scikit-learn version. Train again.")
        else:
            st.sidebar.info("Run python -m src.model to train the local benchmark.")

st.caption("AUSTRALIAN USED-CAR INTELLIGENCE  •  {}".format(
    "{} USER-DECLARED SNAPSHOT".format(collection_year) if uploaded is not None and data is not None and not data.empty
    else "{} LOCAL SNAPSHOT".format(collection_year) if data is not None and not data.empty
    else "HISTORICAL 2023 PUBLIC DEMO"))
overview, estimate, performance, recent = st.tabs(["Market explorer", "Price benchmark", "Model evaluation", "Recent market"])
if data is None or data.empty:
    with overview:
        path = ROOT / "reports/market_summary.json"
        if path.exists():
            if uploaded is not None:
                st.warning("No usable upload; showing the published 2023 demo instead.")
            public_market_explorer(read_json(path))
        else:
            st.info("Upload the dataset on the left to use interactive filters.")
    with estimate:
        path = ROOT / "reports/demo_scenarios.json"
        if path.exists():
            public_price_benchmark(read_json(path))
        else:
            st.info("Upload the CSV and train the model, or follow the repository setup instructions to use a local model.")
    with performance:
        st.caption("Published evaluation of the original 2023 snapshot; not an uploaded dataset.")
        path = ROOT / "reports/model_report.json"
        model_performance(read_json(path) if path.exists() else None)
else:
    with overview:
        market_explorer(data)
    with estimate:
        price_benchmark(data, artifact, report)
    with performance:
        model_performance(report)
with performance:
    path = ROOT / "reports/budget_experiment.json"
    if path.exists():
        st.divider()
        budget_research(read_json(path))
with recent:
    path = ROOT / "reports/recent_market.json"
    if path.exists():
        recent_market_context(read_json(path))
