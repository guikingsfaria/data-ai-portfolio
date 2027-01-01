"""Checks for the claims the README makes.

Run from the project root: python -m unittest discover -s tests
"""

import unittest

import numpy as np

from src.data import FEATURES, LEAKAGE_COLUMNS, TARGET, generate_orders, temporal_split
from src.train import build_models, choose_threshold, evaluate, expected_cost


class TestData(unittest.TestCase):
    def test_reproducible(self):
        a, b = generate_orders(500, seed=42), generate_orders(500, seed=42)
        self.assertTrue(a.equals(b))

    def test_no_leakage_features(self):
        for col in LEAKAGE_COLUMNS:
            self.assertNotIn(col, FEATURES)

    def test_late_rate_is_plausible(self):
        df = generate_orders(seed=42)
        self.assertTrue(0.10 < df[TARGET].mean() < 0.35)

    def test_temporal_split_never_sees_the_future(self):
        train, test = temporal_split(generate_orders(seed=42))
        self.assertLessEqual(train["order_date"].max(), test["order_date"].min())
        self.assertGreater(len(test), 0)


class TestModelling(unittest.TestCase):
    def test_models_beat_dummy_on_future_data(self):
        train, test = temporal_split(generate_orders(seed=42))
        scores = {}
        for name, model in build_models().items():
            model.fit(train[FEATURES], train[TARGET])
            p = model.predict_proba(test[FEATURES])[:, 1]
            scores[name] = evaluate(test[TARGET].to_numpy(), p, 0.5)
        self.assertGreater(scores["logistic_regression"]["roc_auc"], 0.70)
        self.assertGreater(
            scores["hist_gradient_boosting"]["pr_auc"],
            scores["dummy_baseline"]["pr_auc"] + 0.10,
        )

    def test_threshold_minimises_validation_cost(self):
        rng = np.random.default_rng(0)
        y = (rng.random(2000) < 0.2).astype(int)
        p = np.clip(y * 0.5 + rng.random(2000) * 0.5, 0, 1)
        t = choose_threshold(y, p)
        best = expected_cost(y, (p >= t).astype(int))
        for other in (0.1, 0.3, 0.5, 0.7):
            self.assertLessEqual(best, expected_cost(y, (p >= other).astype(int)))


if __name__ == "__main__":
    unittest.main()
