# AutoIntel

**An Australian used-car pricing intelligence project**

AutoIntel explores how vehicle attributes and location relate to used-car asking prices, and aims to help buyers and analysts benchmark an advertised vehicle against comparable historical listings.

## Business problem

Buyers often compare cars by price alone. A fair comparison should account for brand, model, age, odometer reading, fuel, transmission, and location. AutoIntel will turn these factors into an interpretable benchmark, with a Melbourne-focused analysis when sample coverage supports it.

## Scope and milestones

- [x] Project design and data source selection
- [x] Validated ingestion, cleaning, and data quality reporting
- [ ] Exploratory analysis of the actual dataset and Victorian coverage
- [ ] Train and evaluate price models against a median baseline
- [ ] Build an interactive Streamlit dashboard with uncertainty and comparable listings
- [ ] Publish a reproducible portfolio demonstration

## Dataset

The proposed development dataset is [Australian Vehicle Prices](https://www.kaggle.com/datasets/nelgiriyewithana/australian-vehicle-prices), published by Nidula ElgiriyeWithana in 2023. It contains historical Australian vehicle listings, including asking price, year, kilometres, brand, model, condition, and location. The dataset is not a live feed, and prices are not confirmed transaction prices. Download it from the original source, review its license and provenance, and keep raw data outside Git.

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
│   └── clean_data.py  # Reproducible preprocessing
├── tests/
│   └── test_clean_data.py
├── requirements.txt
└── README.md
```

## Planned evaluation

Compare a median-price baseline with a regularized linear model and tree-based regression. Use held-out examples, group potential duplicate listings before splitting, and report MAE in AUD, RMSE, R² and performance slices by price range and region. Use the observed sample coverage to determine whether a Melbourne-specific model is defensible.

## Development status

This is the initial engineering milestone. The real CSV has not yet been processed; automated tests use small fictional rows solely to verify behavior. No market insights or model performance claims are made at this stage.

Built as a data science portfolio project with AI-assisted development.
