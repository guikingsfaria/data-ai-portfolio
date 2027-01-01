# Late Delivery Risk Model

Predicting, **at the moment a delivery date is promised**, which orders are
likely to arrive late — early enough for a team to intervene (expedite,
re-route, or contact the customer proactively) instead of discovering the
problem after the promise is broken.

This project is motivated by delivery-promise work in supply-chain
operations: most late deliveries are not random, and the signals (supplier
delay, warehouse load, manually set lead times, carrier, distance) are
usually visible before the order ships.

## Data

**Synthetic data, generated in this repository** (`src/data.py`, seed 42).
No employer, customer, or personal data is used. 6,000 orders from
January–June 2025, with a 19.0% late rate in the training period and 23.8%
in the later test period.

Two deliberate design choices mirror real delivery-promise data:

- **No target leakage.** Every feature is known at promise time. Columns
  only known after delivery (`actual_delivery_date`,
  `realised_delay_days`) exist in the raw extract but are excluded from
  the feature set, and a test enforces this.
- **Concept drift.** One carrier deteriorates in the final two months, so
  the future genuinely differs from the past. The model is therefore
  evaluated on a **temporal split** (train: Jan–early May, test: May–June),
  never on a random shuffle that would leak the future into training.

## Method

Three models are compared in scikit-learn pipelines (one-hot encoding for
categoricals, scaling for the linear model):

1. **Dummy baseline** — predicts the training late rate for everyone.
2. **Logistic regression** — interpretable; coefficients read as odds ratios.
3. **Histogram gradient boosting** — a stronger non-linear learner.

The decision threshold is not 0.5 by default. Intervening costs 1 unit and
an unacted late delivery costs 5, so the threshold is chosen on a
validation slice of the training period (its last 20%) to minimise expected
cost per order, then frozen before the test set is touched. Models are
refit on the full training period before final evaluation.

## Results (future test split, 1,800 orders)

| Model | ROC-AUC | PR-AUC | Brier | Threshold | Precision | Recall | Flagged | Cost/order |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dummy baseline | 0.500 | 0.238 | 0.184 | 0.05 | 0.238 | 1.000 | 100% | 1.000 |
| Logistic regression | **0.747** | **0.533** | **0.156** | 0.17 | 0.390 | 0.697 | 42.6% | **0.787** |
| Hist. gradient boosting | 0.698 | 0.453 | 0.166 | 0.18 | 0.391 | 0.555 | 33.8% | 0.868 |

Reference policies: never intervening costs 1.192/order; intervening on
every order costs 1.000/order. The logistic-regression policy cuts expected
cost by about **34% versus never intervening** and 21% versus intervening
on everything, while flagging 42.6% of orders and catching 69.7% of the
orders that would be late.

Three findings worth discussing:

- **The simple model wins.** Logistic regression beats gradient boosting on
  every metric here. With 4,200 training orders and mostly additive
  effects, the extra flexibility of boosting mostly fits noise — and the
  linear model is the one an operations team can interrogate.
- **Supplier delay dominates.** Permutation importance
  (`results/permutation_importance.svg`) ranks `supplier_delay_days` far
  ahead of promised lead time, carrier, weight, warehouse load, and
  distance. Manually set lead times also carry measurable risk, which
  matches the operational intuition that hand-configured lead times drift
  out of date.
- **Ranking survives drift; calibration does not.** The calibration curve
  (`results/calibration.svg`) sits above the diagonal: because the test
  period is genuinely worse (carrier drift), the model systematically
  under-predicts late rates even though it still ranks orders well.
  In production this is the argument for scheduled recalibration and
  drift monitoring, not just a one-off accuracy number.

## How to run

```bash
pip install -r requirements.txt
python -m src.train            # writes results/metrics.json, CSVs and charts
python -m unittest discover -s tests
```

## Limitations

- The data are synthetic with a known, mostly additive generating process,
  which favours logistic regression; real order data would have messier
  interactions and missing values to handle.
- Costs (1 vs 5) are illustrative. A real deployment would estimate them
  from expedite fees, support contacts, and churn, and would likely add a
  capacity constraint — flagging 42.6% of orders may exceed what a team
  can act on, in which case the threshold should be set by capacity and
  orders ranked by expected saving.
- The model predicts risk, not cause. Acting on a flag (expediting) changes
  the outcome, so measuring the policy's true effect needs an experiment
  or careful uplift analysis, not just offline metrics.
- No fairness or regional-impact analysis is included; if interventions
  differ by region, that should be audited before deployment.
