# Model card — AutoIntel historical asking-price benchmark

## Intended use

Educational and portfolio demonstration for comparing mainstream Australian used-car **asking prices in 2023**. Suitable for historical price benchmarking and exploratory analysis. Not a current valuation, sale-price prediction, purchasing recommendation, or substitute for an independent vehicle inspection.

## Data

- Source: [Australian Vehicle Prices](https://www.kaggle.com/datasets/nelgiriyewithana/australian-vehicle-prices), Nidula ElgiriyeWithana, version 1, updated November 27, 2023.
- Input: 16,734 rows, 19 columns; original CSV SHA-256 `2248dc77c85081d37f120c0275d1fb27ece29bd5ccb866f903f71969f7abed09`.
- Cleaned: 14,974 used listings (3,621 VIC).
- Modeling scope: 14,848 rows (3,592 VIC), after excluding 126 records outside the predefined year, price and mileage limits.
- Scope: AUD 1,000–200,000 asking price, 1990–2023 model year, no more than 400,000 kilometres.
- The source describes possible prediction and analysis use. Its license field is “Other (specified in description)”; raw/processed listings, SQLite database and serialized model are not redistributed in this public repository.
- No VINs, unique listing IDs, exact listing transaction dates, actual sale outcomes, detailed condition assessment, verified accident history, or service history are available. Source brand/model strings can contain listing parsing artifacts.

## Model and evaluation design

- Features: model year, kilometres, make, make/model combination, transmission, fuel type and Australian state.
- Target: historical listed asking price (AUD).
- Group key: normalized make, model, year and rounded 1,000 km mileage. This reduces near-duplicate overlap but cannot identify all duplicate listings.
- Split (seed 42): 8,898 training, 2,976 calibration, 2,974 held-out test observations. 8,258, 2,753 and 2,753 disjoint approximate groups, respectively.
- Candidate models: median baseline, ridge regression (one-hot encoding), histogram gradient boosting (ordinal category encoding with rare-category grouping and native categorical split support). Learned models fit log-transformed prices.
- Selection: lowest mean MAE across three grouped CV folds on training records only. The calibration set determines a split-conformal radius using absolute log-price residuals; the test set reports final independent performance.

## Held-out metrics

| Model | Training CV MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Median baseline | $14,927 | $14,379 | $21,801 | -0.063 |
| Ridge regression | $6,361 | $5,800 | $10,667 | 0.746 |
| Histogram gradient boosting | $5,727 | $5,269 | $9,714 | 0.789 |

The selected histogram gradient boosting model reduced held-out MAE by 63.4% relative to the baseline. Median absolute error: $2,787. Mean signed error (prediction minus actual): -$514. R² is a measure of explained variation, not prediction accuracy.

### Calibration and error slices

90% nominal prediction intervals covered 90.4% of held-out listings overall. Median width was AUD $20,644, highlighting substantial uncertainty. Coverage is marginal, not a guarantee for individuals.

| Slice | Test n | MAE (AUD) | Interval coverage |
|---|---:|---:|---:|
| VIC | 729 | 5,284 | 90.1% |
| NSW | 1,130 | 5,607 | 88.8% |
| $1k–$10k | 219 | 2,504 | 72.6% |
| $10k–$25k | 1,072 | 2,856 | 92.4% |
| $25k–$50k | 1,294 | 4,874 | 93.7% |
| $50k–$200k | 389 | 14,789 | 83.5% |

The inexpensive segment is materially overpredicted on average (signed error +AUD $2,137), and interval coverage is too low. High-priced vehicles also have weaker coverage and large error. The app shows a budget warning and sparse-local-comparable warning. No test results were used to retune the model.

## Public scenario demo

The public repository includes a 360-configuration grid of precomputed predictions for fictional inputs (ten make/model examples, three years each, four odometer values, and VIC/NSW/QLD). It contains no raw or processed vehicle listings and no estimator weights. This makes the no-upload dashboard interactive, while arbitrary supported vehicle inference remains available with an authorized CSV or local artifacts. The grid is generated from the evaluated model and its calibrated radius by `src.public_demo`; the report's processed data checksum is validated before generation.

## Limits and next steps

The dataset is historical and not representative of every market segment. There is no time series of listing transactions, so changes in market prices since 2023 cannot be estimated. State-level evaluation is not a Melbourne-specific validation. A production system would need a legitimately licensed up-to-date feed, verified outcomes, finer geographic identifiers, condition and vehicle history, and a future-period test set. Calibrate on new independent records and validate each price tier before any production use.

The complete numeric report is at [reports/model_report.json](../reports/model_report.json).

## V2 experimental research (not deployed)

See [V2 methodology](V2.md) for the affordable-vehicle experiment. The public scenarios continue to use the originally evaluated estimator. The experimental model reduces budget-slice MAE on the reused test partition, but worsens overall MAE slightly, has lower than target budget coverage, and has not been independently confirmed. Recent AADA/AutoGrab market aggregates are separately displayed and not used as price-labelled training observations.
