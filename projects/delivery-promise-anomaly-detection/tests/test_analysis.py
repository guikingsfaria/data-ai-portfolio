import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis import evaluate_detection, flag_anomalies, generate_orders


class TestDeliveryPromise(unittest.TestCase):
    def test_generation_is_reproducible(self):
        first = generate_orders(n=500, seed=7)
        second = generate_orders(n=500, seed=7)
        self.assertTrue(first.equals(second))

    def test_faults_are_injected(self):
        df = generate_orders()
        self.assertGreater((df["injected_fault"] != "none").sum(), 0)

    def test_detection_beats_chance(self):
        df = flag_anomalies(generate_orders())
        scores = evaluate_detection(df)
        self.assertGreater(scores["precision"], 0.9)
        self.assertGreater(scores["recall"], 0.7)


if __name__ == "__main__":
    unittest.main()
