# Delivery Promise Anomaly Detection

Why do customers receive orders much earlier or later than promised — and can
we detect the configuration faults behind it before they hurt the customer
experience?

This project simulates a supply-chain **delivery promise** system (the lead
time shown to customers at checkout), injects three realistic fault types,
and then finds them again with SQL data-quality checks and robust anomaly
detection. It is inspired by my production-support and data work on delivery
promise systems; **all data is synthetic**, generated with a fixed seed, and
no real customer or company data is used.

## Key findings

- Of 6,000 simulated orders, **7.2% were delivered early or late**
  (234 early, 201 late; on time = within ±2 days of the promise).
- Almost all of them trace back to configuration faults, not transit noise:
  **49%** wrong planner-configured lead times, **28%** misconfigured
  shipping methods, **22%** upstream data discrepancies, and only **1%**
  unexplained.
- A robust z-score (median/MAD) on promise error, computed within each
  lane/shipping-method group, flags the faulty orders with
  **precision 0.986, recall 0.816, F1 0.893** against the injected labels.
- Fixing just the two configuration faults (planner lead times and shipping
  method setup) cuts early/late deliveries from 435 to 101 — a
  **76.8% reduction** in the simulation.

![Promise error distribution](outputs/promise_error_distribution.svg)

![Root-cause breakdown](outputs/root_cause_breakdown.svg)

## How it works

1. **Simulate** (`generate_orders`): 6,000 orders across four lanes
   (UK, EU, US, APAC) and two shipping methods, each with a true transit
   lead time. Actual delivery varies slightly around the truth.
2. **Inject faults** at realistic rates: 4% wrong planner lead time
   (±5–9 days), 3% shipping method promised as one speed but shipped as
   another, 2% stale upstream promised dates (±4–6 days). Labels are kept
   only for evaluation — detection never sees them.
3. **Data-quality checks** (`data_quality_checks`): SQL checks in SQLite
   for duplicates, missing values, non-positive lead times, promises before
   the order date, and extreme promise errors (287 orders at ≥5 days).
4. **Anomaly detection** (`flag_anomalies`): robust z-score of promise
   error within each lane/method group. Median/MAD is used instead of
   mean/standard deviation so the faults themselves do not inflate the
   baseline. Threshold |z| > 2.
5. **Root cause & impact** (`root_cause_breakdown`, `corrected_scenario`):
   attribute early/late deliveries to fault types and simulate the effect
   of fixing the configuration.

## Results in detail

| Metric | Value |
| --- | --- |
| Orders analysed | 6,000 |
| Early / on time / late | 234 / 5,565 / 201 |
| Injected faults | 526 (8.8%) |
| Anomalies flagged | 435 |
| Precision / recall / F1 | 0.986 / 0.816 / 0.893 |
| Early+late after config fix | 101 (from 435, −76.8%) |

The detector misses faults whose shift is small relative to normal transit
variation (97 false negatives) — in production those are exactly the cases
where joining the promise calculation inputs (configured lead time, shipping
method setup, upstream timestamps) beats purely statistical detection.

## Running it

```bash
pip install -r requirements.txt
python analysis.py
python -m unittest discover -s tests -v
```

Outputs (charts, CSV tables, `summary.json`) are written to `outputs/`.
Everything is deterministic: the same seed reproduces the same numbers.

## Tech stack

Python · pandas · NumPy · SQL (SQLite) · Matplotlib · unittest

## Limitations

- Synthetic data with simplified transit behaviour; real networks have
  seasonality, carrier effects, weekends and correlated delays.
- Fault rates and magnitudes are assumptions chosen to be realistic, not
  measured from a production system.
- Detection is univariate per lane/method group; a production version would
  add the configuration inputs as features and alert on drift over time.

## Author

**Guilherme Faria** — Data Scientist / AI Engineer, London, UK
[GitHub](https://github.com/guikingsfaria) ·
[LinkedIn](https://www.linkedin.com/in/guilherme-faria-2603)
