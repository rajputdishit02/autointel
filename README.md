# AutoIntel

**An Australian used-car pricing intelligence project**

[**Launch the live interactive dashboard**](https://autointel-rajput.streamlit.app/) · Public demo, no CSV upload required.

AutoIntel explores how vehicle attributes and location relate to used-car asking prices, and aims to help buyers and analysts benchmark an advertised vehicle against comparable historical listings.

## V2 upgrades

- Recent Australian market context (September–November 2026) using separately cited AADA/AutoGrab aggregate reports.
- Mileage sensitivity charts that compare model predictions with the other scenario inputs fixed.
- Authorised CSV upload with user-declared collection year, schema template, and per-upload cleaning report.
- Budget research: retrospective MAE below AUD 10,000 improved from **$2,504 to $2,061**; interval coverage improved from **72.6% to 82.2%**. Overall MAE rose slightly, so the released prediction model remains unchanged.

See [V2 methodology and data acquisition plan](docs/V2.md). The existing test set was previously observed; a fresh validation dataset is required before promoting the experimental model.

## Business problem

Buyers often compare cars by price alone. A fair comparison should account for brand, model, age, odometer reading, fuel, transmission, and location. AutoIntel turns these factors into a benchmark with calibrated uncertainty and a Victoria-specific analysis. Melbourne-only validation is not possible without a reliable metropolitan boundary mapping.

## Results at a glance

| Metric | Result |
|---|---:|
| Raw listings | 16,734 |
| Cleaned used listings | 14,974 |
| Model scope | 14,848 |
| Victoria model-scope listings | 3,592 |
| Held-out test MAE | **AUD $5,269** |
| Held-out test R² | **0.789** |
| MAE improvement over median baseline | **63.4%** |
| Overall 90% nominal interval coverage | **90.4%** |

Gradient boosting was selected through training-only grouped cross-validation. This is a historical asking-price benchmark, not a current valuation. Errors and interval coverage are worse for the cheapest and highest-price vehicles; see the [model card](docs/MODEL_CARD.md).

![Australian used-car market snapshot](reports/market_overview.png)

![Independent model evaluation](reports/model_evaluation.png)

## Scope and milestones

- [x] Project design and data source selection
- [x] Validated ingestion, cleaning, and data quality reporting
- [x] Exploratory analysis of the actual dataset and Victorian coverage
- [x] Implement and test price model selection, grouped evaluation and calibration
- [x] Train and evaluate on actual historical listings
- [x] Build and locally test an interactive Streamlit dashboard with uncertainty and comparable listings
- [x] Publish a reproducible portfolio repository
- [x] Build public no-upload demo using 360 fictional scenarios from the trained model
- [x] Deploy and verify a publicly hosted demonstration
- [x] Add a separately dated recent market-context view, mileage sensitivity and reusable snapshot ingestion
- [x] Run budget-car research with training-only model selection
- [ ] Obtain a recent authorised listing dataset and independently validate V2

## Dataset

The development dataset is [Australian Vehicle Prices](https://www.kaggle.com/datasets/nelgiriyewithana/australian-vehicle-prices), published by Nidula ElgiriyeWithana in 2023. It contains historical Australian vehicle listings, including asking price, year, kilometres, brand, model, condition, and location. The dataset is not a live feed, and prices are not confirmed transaction prices. Version 1 contains 16,734 rows and 19 columns. The dataset page lists its license as “Other (specified in description)” and explicitly mentions price-prediction and analysis use cases. Download it from the original source and keep raw data and model artifacts outside Git; the project does not redistribute the dataset.

The estimator is explicitly labeled as a historical asking-price benchmark. It is not a professional vehicle valuation.

## Setup

Python 3.12 is recommended (the version used by the deployed dashboard).

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the CSV from the dataset page and place it in `data/raw/Australian Vehicle Prices.csv`.

```bash
python -m src.clean_data --input "data/raw/Australian Vehicle Prices.csv" --output data/processed/vehicles.csv --report data/processed/quality_report.json
python -m unittest discover -s tests -v
```

To reproduce the published national results, use the full CSV as shown above. The optional `--state VIC` flag can produce a separate regional extract; this is a Victoria filter, not a precise Melbourne filter.

## Repository structure

```
autointel/
├── app.py             # Streamlit dashboard
├── data/
│   └── raw/           # Download CSV here; not committed
├── src/
│   ├── clean_data.py  # Reproducible preprocessing
│   ├── model.py       # Train, calibrate and evaluate
│   ├── analyze.py     # Visualizations, aggregates and SQLite database
│   ├── report_metrics.py
│   ├── benchmark.py   # Comparable listing search and comparison
│   ├── public_demo.py # Generate public scenario predictions
│   ├── sensitivity.py # Compare scenario mileage effects
│   └── budget_experiment.py # Retrospective budget-weighting experiment
├── sql/               # Reusable SQLite queries
├── reports/           # Aggregate charts and evaluation JSON
├── docs/              # Model card
├── tests/
│   └── test_*.py      # Unit tests and app smoke test
├── requirements.txt
└── README.md
```

## Modeling and evaluation

Run after the data-cleaning step:

```bash
python -m src.model
python -m src.analyze
python -m src.report_metrics
python -m src.public_demo
```

The model has a prespecified mainstream-car scope: 1990–2023 vehicles with up to 400,000 km and historical asking prices of AUD 1,000–200,000. We compare a median baseline, ridge regression and histogram gradient boosting. A group-aware split uses approximately 60% training, 20% calibration and 20% test data. Model selection uses three-fold grouped cross-validation on the training partition only; the test set remains out of selection. Approximate listing groups use make, model, model year and rounded mileage. VINs are unavailable, so remaining duplicates cannot be ruled out.

We report MAE in AUD, RMSE, R², performance slices by price range and state, and observed coverage of 90% nominal split-conformal prediction intervals. The interval is calibrated on log-price residuals, so its width scales with the estimate. It is not a guarantee for an individual vehicle, a legal appraisal or a current market valuation. The local model artifact and processed dataset are intentionally ignored by Git.

## Run the dashboard

After cleaning and training, run:

```bash
python -m streamlit run app.py
```

The dashboard provides:

- Market explorer with region, brand, and historical price filters.
- Historical benchmark with calibrated prediction intervals and an asking-price comparison.
- Same-make/model comparable listings, ranked by year, odometer, and state.
- Two-vehicle comparison: pin one vehicle and change the input fields to compare against another.
- Model evaluation, including comparison with a median baseline and segment-level coverage limitations.

**Public demo mode (no upload required):** The dashboard uses real aggregate market statistics, grouped model reports, and a precomputed grid of **360 fictional vehicle scenarios** scored by the trained historical gradient boosting model. Choose from ten example makes/models, three model years per vehicle, four odometer values and three states (VIC, NSW, QLD). Change the hypothetical asking price and pin examples to compare. These are model-generated predictions, not individual vehicle listings or live inference. No raw dataset or serialized model is published.

**Full mode:** Upload the original Kaggle CSV or your own authorised compatible asking-price CSV, select its actual collection year, and click **Train & evaluate uploaded dataset** for arbitrary supported vehicle inputs, detailed dataset filters and same-model comparisons. The sidebar offers the required-column template and cleaning report. Use `--collection-year YEAR` for the cleaning and training CLI steps if processing a later snapshot. No dataset freshness is independently verified; a current date alone does not make an upload current. You can also create local artifacts with the CLI. No joblib upload is accepted. The local app validates the data hash and scikit-learn version before loading the trusted local model.

To reproduce the public grid after training, run `python -m src.public_demo`. The dashboard is deployed on [Streamlit Community Cloud](https://autointel-rajput.streamlit.app/), using the `main` branch and Python 3.12. The app's region filter, example vehicle selection and model evaluation were verified after deployment.

## SQL analysis

Running `python -m src.analyze` creates a local SQLite database at `artifacts/vehicles.sqlite`. Sample SQL queries are provided in [sql/market_queries.sql](sql/market_queries.sql) to analyze coverage by state, make frequencies, and Victorian model-year cohorts.

## Development status

The original CSV was downloaded from Kaggle and processed locally. All reported market observations and model metrics above come from actual listings. The unit tests use fictional input to verify expected behavior, not to estimate market performance. The dashboard smoke test also verifies startup, and the real-data workflow was tested locally using Victoria filtering, benchmark inputs and two-vehicle comparison. V1 passed its 16 automated tests and GitHub Actions before deployment. V2 adds tests for collection-year handling, weighting selection, calibration fallbacks, scenario sensitivity and source metadata.

Built as a data science portfolio project with AI-assisted development.
