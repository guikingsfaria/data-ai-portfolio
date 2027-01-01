"""Train and evaluate late-delivery risk models.

Usage:
    python -m src.train [--seed 42] [--output results]

Compares a dummy baseline, an interpretable logistic regression and a
histogram gradient-boosting model on a temporal (future-only) test split.
The intervention threshold is chosen on a validation slice of the training
period by expected cost, never on the test set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import CATEGORICAL, FEATURES, NUMERIC, TARGET, generate_orders, temporal_split

# Business costs, in arbitrary units: intervening on an order (expedite,
# proactive customer contact) costs 1; a late delivery that nobody acted on
# costs 5 (support contacts, refunds, churn risk). The ratio, not the
# absolute values, is what drives the threshold.
COST_INTERVENTION = 1.0
COST_LATE_UNACTED = 5.0


def make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", numeric, NUMERIC),
        ]
    )


def build_models() -> dict[str, Pipeline]:
    return {
        "dummy_baseline": Pipeline(
            [("prep", make_preprocessor(False)),
             ("model", DummyClassifier(strategy="prior"))]
        ),
        "logistic_regression": Pipeline(
            [("prep", make_preprocessor(True)),
             ("model", LogisticRegression(max_iter=1000))]
        ),
        "hist_gradient_boosting": Pipeline(
            [("prep", make_preprocessor(False)),
             ("model", HistGradientBoostingClassifier(
                 max_iter=300, learning_rate=0.06, max_leaf_nodes=15,
                 random_state=42))]
        ),
    }


def expected_cost(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean cost per order under the intervention policy."""
    acted = y_pred == 1
    missed_late = (y_true == 1) & ~acted
    return float(acted.mean() * COST_INTERVENTION
                 + missed_late.mean() * COST_LATE_UNACTED)


def choose_threshold(y_true: np.ndarray, p: np.ndarray) -> float:
    """Threshold minimising expected cost on validation data."""
    grid = np.round(np.arange(0.05, 0.85, 0.01), 2)
    costs = [expected_cost(y_true, (p >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmin(costs))])


def evaluate(y_true: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    y_pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, p)), 4),
        "pr_auc": round(float(average_precision_score(y_true, p)), 4),
        "brier": round(float(brier_score_loss(y_true, p)), 4),
        "log_loss": round(float(log_loss(y_true, p)), 4),
        "threshold": threshold,
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "flagged_share": round(float(y_pred.mean()), 4),
        "expected_cost_per_order": round(expected_cost(y_true, y_pred), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def calibration_table(y_true: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame({"y": y_true, "p": p})
    frame["bin"] = pd.cut(frame["p"], bins=np.linspace(0, 1, bins + 1),
                          include_lowest=True)
    table = frame.groupby("bin", observed=True).agg(
        orders=("y", "size"),
        mean_predicted=("p", "mean"),
        observed_late_rate=("y", "mean"),
    ).reset_index(drop=True)
    return table.round(4)


def logistic_odds_ratios(pipeline: Pipeline) -> pd.DataFrame:
    prep = pipeline.named_steps["prep"]
    names = prep.get_feature_names_out()
    coefs = pipeline.named_steps["model"].coef_[0]
    table = pd.DataFrame(
        {"feature": names, "coefficient": coefs,
         "odds_ratio_per_sd_or_level": np.exp(coefs)}
    )
    return table.reindex(
        table["coefficient"].abs().sort_values(ascending=False).index
    ).round(4)


def save_charts(cal: pd.DataFrame, importance: pd.DataFrame, out: Path,
                model_name: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
    ax.plot(cal["mean_predicted"], cal["observed_late_rate"], "o-",
            label=f"{model_name} (test)")
    ax.set_xlabel("Mean predicted probability of late delivery")
    ax.set_ylabel("Observed late rate")
    ax.set_title("Calibration on the future test split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "calibration.svg", dpi=150)
    plt.close(fig)

    top = importance.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["feature"], top["importance_mean"],
            xerr=top["importance_std"], color="#3366aa")
    ax.set_xlabel("Permutation importance (drop in ROC-AUC)")
    ax.set_title("What drives the risk score? (test split)")
    fig.tight_layout()
    fig.savefig(out / "permutation_importance.svg", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    df = generate_orders(seed=args.seed)
    train, test = temporal_split(df)
    # Validation = last 20% of the training period, used only to pick the
    # intervention threshold. Final models refit on all training data.
    val_cut = int(len(train) * 0.8)
    fit_part, val_part = train.iloc[:val_cut], train.iloc[val_cut:]

    results: dict = {
        "data": "synthetic (seed %d), no employer/customer data" % args.seed,
        "orders": int(len(df)),
        "train_period": [str(train["order_date"].min().date()),
                         str(train["order_date"].max().date())],
        "test_period": [str(test["order_date"].min().date()),
                        str(test["order_date"].max().date())],
        "late_rate_train": round(float(train[TARGET].mean()), 4),
        "late_rate_test": round(float(test[TARGET].mean()), 4),
        "costs": {"intervention": COST_INTERVENTION,
                  "late_unacted": COST_LATE_UNACTED},
        "models": {},
    }

    fitted = {}
    for name, model in build_models().items():
        model.fit(fit_part[FEATURES], fit_part[TARGET])
        val_p = model.predict_proba(val_part[FEATURES])[:, 1]
        threshold = choose_threshold(val_part[TARGET].to_numpy(), val_p)

        model.fit(train[FEATURES], train[TARGET])  # refit on full train
        test_p = model.predict_proba(test[FEATURES])[:, 1]
        results["models"][name] = evaluate(test[TARGET].to_numpy(), test_p, threshold)
        fitted[name] = (model, test_p)
        print(f"{name:26s} ROC-AUC={results['models'][name]['roc_auc']:.3f} "
              f"PR-AUC={results['models'][name]['pr_auc']:.3f} "
              f"threshold={threshold:.2f} "
              f"cost/order={results['models'][name]['expected_cost_per_order']:.3f}")

    # Reference policies for the cost comparison.
    y_test = test[TARGET].to_numpy()
    results["reference_policies"] = {
        "never_intervene": round(expected_cost(y_test, np.zeros_like(y_test)), 4),
        "always_intervene": round(expected_cost(y_test, np.ones_like(y_test)), 4),
    }

    best_name = max(
        (n for n in fitted if n != "dummy_baseline"),
        key=lambda n: results["models"][n]["pr_auc"],
    )
    results["best_model_by_pr_auc"] = best_name
    best_model, best_p = fitted[best_name]

    cal = calibration_table(y_test, best_p)
    cal.to_csv(args.output / "calibration.csv", index=False)

    perm = permutation_importance(
        best_model, test[FEATURES], y_test,
        n_repeats=10, random_state=42, scoring="roc_auc",
    )
    importance = pd.DataFrame(
        {"feature": FEATURES,
         "importance_mean": perm.importances_mean,
         "importance_std": perm.importances_std}
    ).sort_values("importance_mean", ascending=False).round(4)
    importance.to_csv(args.output / "permutation_importance.csv", index=False)

    odds = logistic_odds_ratios(fitted["logistic_regression"][0])
    odds.to_csv(args.output / "logistic_odds_ratios.csv", index=False)

    save_charts(cal, importance, args.output, best_name)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nBest model by PR-AUC: {best_name}")
    print(f"Results written to {args.output}/")


if __name__ == "__main__":
    main()
