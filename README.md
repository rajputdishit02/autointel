# AutoIntel

**An Australian used-car pricing intelligence project**

AutoIntel explores how vehicle attributes and location relate to used-car asking prices, and aims to help buyers and analysts benchmark an advertised vehicle against comparable historical listings.

## Business problem

Buyers often compare cars by price alone. A fair comparison should account for brand, model, age, odometer reading, fuel, transmission, and location. AutoIntel will turn these factors into an interpretable benchmark, with a Melbourne-focused analysis when sample coverage supports it.

## Scope and milestones

- [x] Project design and data source selection
- [x] Validated ingestion, cleaning, and data quality reporting
- [ ] Exploratory analysis of the actual dataset and Victorian coverage
- [x] Implement and test price model selection, grouped evaluation and calibration
- [ ] Train and evaluate on actual historical listings
- [ ] Build an interactive Streamlit dashboard with uncertainty and comparable listings
- [ ] Publish a reproducible portfolio demonstration

## Dataset

The proposed development dataset is [Australian Vehicle Prices](https://www.kaggle.com/datasets/nelgiriyewithana/australian-vehicle-prices), published by Nidula ElgiriyeWithana in 2023. It contains historical Australian vehicle listings, including asking price, year, kilometres, brand, model, condition, and location. The dataset is not a live feed, and prices are not confirmed transaction prices. The dataset page lists its license as “Other (specified in description)” and explicitly mentions price-prediction and analysis use cases. Download it from the original source and keep raw data and model artifacts outside Git; the project does not redistribute the dataset.

The eventual estimator will be explicitly labeled as a historical asking-price benchmark unless validated on more recent data. It is not a professional vehicle valuation.

## Setup

Python 3.11+ is recommended.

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

Pass `--state VIC` to restrict the cleaning output to listings whose location ends in VIC. This is a Victoria filter, not a precise Melbourne filter.

## Repository structure

```
autointel/
├── data/
│   └── raw/           # Download CSV here; not committed
├── src/
│   ├── clean_data.py  # Reproducible preprocessing
│   └── model.py       # Train, calibrate and evaluate
├── tests/
│   ├── test_clean_data.py
│   └── test_model.py
├── requirements.txt
└── README.md
```

## Modeling and evaluation

Run after the data-cleaning step:

```bash
python -m src.model
```

The model has a prespecified mainstream-car scope: 1990–2023 vehicles with up to 400,000 km and historical asking prices of AUD 1,000–200,000. We compare a median baseline, ridge regression and histogram gradient boosting. A group-aware split uses approximately 60% training, 20% calibration and 20% test data. Model selection uses three-fold grouped cross-validation on the training partition only; the test set remains out of selection. Approximate listing groups use make, model, model year and rounded mileage. VINs are unavailable, so remaining duplicates cannot be ruled out.

We report MAE in AUD, RMSE, R², performance slices by price range and state, and observed coverage of 90% nominal split-conformal prediction intervals. The interval is calibrated on log-price residuals, so its width scales with the estimate. It is not a guarantee for an individual vehicle, a legal appraisal or a current market valuation. The local model artifact and processed dataset are intentionally ignored by Git.

## Development status

The cleaning and modeling pipelines pass automated regression tests using fictional rows. The original CSV requires Kaggle access; real analysis and model metrics will follow when the file is available. No fictional results are represented as market performance.

Built as a data science portfolio project with AI-assisted development.
