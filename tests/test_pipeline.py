"""Unit and integration tests (Lab 9 style, unittest). Run: python -m unittest discover -s tests -v"""
import os, sys, unittest
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from train import load, build
from sklearn.metrics import f1_score, recall_score

TRAIN, TEST = "data/model_ready_train.csv", "data/model_ready_test.csv"
MIN_F1, MIN_RECALL = 0.45, 0.55     # quality floor any new model must clear

class TestData(unittest.TestCase):
    def test_schema_matches(self):
        tr, te = pd.read_csv(TRAIN), pd.read_csv(TEST)
        self.assertEqual(list(tr.columns), list(te.columns))
        self.assertEqual(tr.shape[1], 24)            # 22 features + sla_breach + number

    def test_no_nulls_and_binary_target(self):
        for p in (TRAIN, TEST):
            df = pd.read_csv(p)
            self.assertEqual(int(df.isna().sum().sum()), 0)
            self.assertTrue(set(df["sla_breach"].unique()) <= {0, 1})

    def test_no_incident_in_both_splits(self):       # leakage check from CW1
        tr, te = pd.read_csv(TRAIN), pd.read_csv(TEST)
        self.assertTrue(set(tr["number"]).isdisjoint(set(te["number"])))

class TestModel(unittest.TestCase):                  # integration: data -> model -> metrics
    def test_model_meets_quality_floor(self):
        Xtr, ytr = load(TRAIN); Xte, yte = load(TEST)
        pred = build("rf").fit(Xtr, ytr).predict(Xte)
        self.assertGreaterEqual(f1_score(yte, pred), MIN_F1)
        self.assertGreaterEqual(recall_score(yte, pred), MIN_RECALL)

if __name__ == "__main__":
    unittest.main()
