"""Delivery Promise anomaly detection on synthetic supply-chain data.

Simulates customer delivery promises, injects three realistic fault types
(wrong planner-configured lead times, misconfigured shipping methods and
upstream data discrepancies), then detects the resulting early/late
deliveries with data-quality checks (SQL) and robust anomaly detection.

The data is synthetic and generated with a fixed seed, so every run
reproduces the same results. No real customer or company data is used.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 42
N_ORDERS = 6_000
OUT_DIR = Path(__file__).parent / "outputs"

# True transit time (days) by lane and shipping method.
TRUE_LEAD_TIME = {
    ("UK", "standard"): 4,
    ("UK", "express"): 2,
    ("EU", "standard"): 7,
    ("EU", "express"): 3,
    ("US", "standard"): 10,
    ("US", "express"): 5,
    ("APAC", "standard"): 14,
    ("APAC", "express"): 7,
}

FAULT_RATES = {
    "wrong_planner_lead_time": 0.04,
    "misconfigured_shipping_method": 0.03,
    "upstream_discrepancy": 0.02,
}


def generate_orders(n: int = N_ORDERS, seed: int = SEED) -> pd.DataFrame:
    """Generate synthetic orders with injected, labelled faults."""
    rng = np.random.default_rng(seed)
    lanes = rng.choice(["UK", "EU", "US", "APAC"], size=n, p=[0.35, 0.30, 0.20, 0.15])
    methods = rng.choice(["standard", "express"], size=n, p=[0.70, 0.30])
    categories = rng.choice(
        ["laptop", "desktop", "monitor", "accessory"], size=n, p=[0.40, 0.20, 0.20, 0.20]
    )
    order_dates = pd.Timestamp("2026-01-01") + pd.to_timedelta(
        rng.integers(0, 180, size=n), unit="D"
    )

    true_lead = np.array([TRUE_LEAD_TIME[(lane, m)] for lane, m in zip(lanes, methods)])
    # Actual transit varies a little around the true lead time.
    actual_lead = np.maximum(1, np.round(true_lead + rng.normal(0, 0.8, size=n))).astype(int)

    promised_lead = true_lead.copy()
    fault = np.full(n, "none", dtype=object)

    draw = rng.random(n)
    wrong_planner = draw < FAULT_RATES["wrong_planner_lead_time"]
    misconfigured = (draw >= FAULT_RATES["wrong_planner_lead_time"]) & (
        draw
        < FAULT_RATES["wrong_planner_lead_time"]
        + FAULT_RATES["misconfigured_shipping_method"]
    )
    upstream = (draw >= sum(list(FAULT_RATES.values())[:2])) & (
        draw < sum(FAULT_RATES.values())
    )

    # Planner manually configured a lead time that is far too long or short.
    planner_error = rng.choice([-7, -5, 5, 7, 9], size=n)
    promised_lead = np.where(
        wrong_planner, np.maximum(1, promised_lead + planner_error), promised_lead
    )
    fault[wrong_planner] = "wrong_planner_lead_time"

    # Customer was promised the express time but the order shipped standard
    # (or the reverse), so promise and reality use different methods.
    swapped_lead = np.array(
        [
            TRUE_LEAD_TIME[(lane, "express" if m == "standard" else "standard")]
            for lane, m in zip(lanes, methods)
        ]
    )
    promised_lead = np.where(misconfigured, swapped_lead, promised_lead)
    fault[misconfigured] = "misconfigured_shipping_method"

    # Upstream system sent a stale promised date, shifted by several days.
    upstream_shift = rng.choice([-6, -4, 4, 6], size=n)
    promised_lead = np.where(
        upstream, np.maximum(1, promised_lead + upstream_shift), promised_lead
    )
    fault[upstream] = "upstream_discrepancy"

    df = pd.DataFrame(
        {
            "order_id": [f"ORD-{i:05d}" for i in range(n)],
            "order_date": order_dates,
            "lane": lanes,
            "shipping_method": methods,
            "category": categories,
            "promised_lead_days": promised_lead.astype(int),
            "actual_lead_days": actual_lead,
            "injected_fault": fault,
        }
    )
    df["promised_date"] = df["order_date"] + pd.to_timedelta(
        df["promised_lead_days"], unit="D"
    )
    df["actual_date"] = df["order_date"] + pd.to_timedelta(df["actual_lead_days"], unit="D")
    df["promise_error_days"] = df["actual_lead_days"] - df["promised_lead_days"]
    df["outcome"] = np.select(
        [df["promise_error_days"] <= -3, df["promise_error_days"] >= 3],
        ["early", "late"],
        default="on_time",
    )
    return df


def data_quality_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Run SQL data-quality checks against the orders table."""
    conn = sqlite3.connect(":memory:")
    sql_df = df.copy()
    for col in ["order_date", "promised_date", "actual_date"]:
        sql_df[col] = sql_df[col].dt.strftime("%Y-%m-%d")
    sql_df.to_sql("orders", conn, index=False)

    checks = {
        "duplicate_order_ids": """
            SELECT COUNT(*) FROM (
                SELECT order_id FROM orders GROUP BY order_id HAVING COUNT(*) > 1
            )""",
        "missing_values": """
            SELECT COUNT(*) FROM orders
            WHERE lane IS NULL OR shipping_method IS NULL
               OR promised_lead_days IS NULL OR actual_lead_days IS NULL""",
        "non_positive_lead_time": """
            SELECT COUNT(*) FROM orders
            WHERE promised_lead_days <= 0 OR actual_lead_days <= 0""",
        "promised_before_order": """
            SELECT COUNT(*) FROM orders WHERE promised_date < order_date""",
        "extreme_promise_error": """
            SELECT COUNT(*) FROM orders WHERE ABS(promise_error_days) >= 5""",
        "early_deliveries": """
            SELECT COUNT(*) FROM orders WHERE outcome = 'early'""",
        "late_deliveries": """
            SELECT COUNT(*) FROM orders WHERE outcome = 'late'""",
    }
    rows = [
        {"check": name, "failing_rows": int(conn.execute(query).fetchone()[0])}
        for name, query in checks.items()
    ]
    conn.close()
    return pd.DataFrame(rows)


def flag_anomalies(df: pd.DataFrame, threshold: float = 2.0) -> pd.DataFrame:
    """Flag promise errors that are extreme within their lane/method group.

    Uses a robust z-score (median and MAD) so the injected faults do not
    inflate the baseline the way a mean/standard-deviation score would.
    """
    out = df.copy()
    grouped = out.groupby(["lane", "shipping_method"])["promise_error_days"]
    median = grouped.transform("median")
    mad = grouped.transform(lambda s: (s - s.median()).abs().median())
    out["robust_z"] = 0.6745 * (out["promise_error_days"] - median) / mad.replace(0, np.nan)
    out["is_anomaly"] = out["robust_z"].abs() > threshold
    return out


def evaluate_detection(df: pd.DataFrame) -> dict:
    """Score anomaly flags against the injected fault labels."""
    truth = df["injected_fault"] != "none"
    flagged = df["is_anomaly"]
    tp = int((truth & flagged).sum())
    fp = int((~truth & flagged).sum())
    fn = int((truth & ~flagged).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "injected_faults": int(truth.sum()),
        "flagged_anomalies": int(flagged.sum()),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
    }


def root_cause_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Share of early/late deliveries explained by each injected fault."""
    bad = df[df["outcome"] != "on_time"]
    table = (
        bad.groupby(["outcome", "injected_fault"]).size().unstack(fill_value=0)
    )
    return table


def corrected_scenario(df: pd.DataFrame) -> dict:
    """What if planner lead times and shipping configuration were fixed?

    Recomputes the promise with the true lead time for the two
    configuration faults, leaving upstream discrepancies untouched.
    """
    fixed = df.copy()
    true_lead = np.array(
        [
            TRUE_LEAD_TIME[(lane, m)]
            for lane, m in zip(fixed["lane"], fixed["shipping_method"])
        ]
    )
    fixable = fixed["injected_fault"].isin(
        ["wrong_planner_lead_time", "misconfigured_shipping_method"]
    )
    fixed.loc[fixable, "promised_lead_days"] = true_lead[fixable]
    error = fixed["actual_lead_days"] - fixed["promised_lead_days"]
    bad_after = int(((error <= -3) | (error >= 3)).sum())
    bad_before = int((df["outcome"] != "on_time").sum())
    return {
        "early_or_late_before": bad_before,
        "early_or_late_after_fix": bad_after,
        "reduction_pct": round(100 * (bad_before - bad_after) / bad_before, 1),
    }


def make_charts(df: pd.DataFrame, breakdown: pd.DataFrame) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    clean = df[df["injected_fault"] == "none"]["promise_error_days"]
    faulty = df[df["injected_fault"] != "none"]["promise_error_days"]
    bins = np.arange(-12.5, 13.5, 1)
    ax.hist(clean, bins=bins, alpha=0.75, label="No fault injected")
    ax.hist(faulty, bins=bins, alpha=0.85, label="Fault injected")
    ax.axvline(-2.5, color="grey", linestyle="--", linewidth=1)
    ax.axvline(2.5, color="grey", linestyle="--", linewidth=1)
    ax.set_xlabel("Promise error (actual − promised, days)")
    ax.set_ylabel("Orders")
    ax.set_title("Early and late deliveries are driven by configuration faults")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "promise_error_distribution.svg")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    breakdown.plot(kind="bar", stacked=True, ax=ax)
    ax.set_xlabel("Outcome")
    ax.set_ylabel("Orders")
    ax.set_title("Root causes behind early and late deliveries")
    ax.legend(title="Injected fault", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "root_cause_breakdown.svg")
    plt.close(fig)


def main() -> dict:
    df = flag_anomalies(generate_orders())
    checks = data_quality_checks(df)
    detection = evaluate_detection(df)
    breakdown = root_cause_breakdown(df)
    scenario = corrected_scenario(df)
    make_charts(df, breakdown)

    outcome_counts = df["outcome"].value_counts().to_dict()
    summary = {
        "orders": int(len(df)),
        "outcomes": {k: int(v) for k, v in outcome_counts.items()},
        "early_or_late_pct": round(
            100 * (len(df) - outcome_counts.get("on_time", 0)) / len(df), 1
        ),
        "detection": detection,
        "corrected_scenario": scenario,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks.to_csv(OUT_DIR / "data_quality_checks.csv", index=False)
    breakdown.to_csv(OUT_DIR / "root_cause_breakdown.csv")
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"Orders analysed: {summary['orders']}")
    print(f"Outcomes: {summary['outcomes']} "
          f"({summary['early_or_late_pct']}% early or late)")
    print("\nData-quality checks (SQL):")
    print(checks.to_string(index=False))
    print("\nAnomaly detection vs injected faults:")
    for key, value in detection.items():
        print(f"  {key}: {value}")
    print("\nRoot-cause breakdown of early/late deliveries:")
    print(breakdown.to_string())
    print("\nIf planner lead times and shipping configuration were fixed:")
    for key, value in scenario.items():
        print(f"  {key}: {value}")
    print(f"\nCharts and tables written to {OUT_DIR}")
    return summary


if __name__ == "__main__":
    main()
