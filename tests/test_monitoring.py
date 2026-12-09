"""Tests for the drift monitor (Lab 9 style). Run: python -m unittest discover -s tests -v"""
import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from monitor_and_retrain import psi, PSI_SEVERE


class TestDriftMonitor(unittest.TestCase):
    def test_same_distribution_is_stable(self):
        rng = np.random.default_rng(0)
        self.assertLess(psi(rng.normal(size=5000), rng.normal(size=5000)), 0.05)

    def test_shifted_distribution_is_flagged(self):
        rng = np.random.default_rng(0)
        self.assertGreater(psi(rng.normal(size=5000), rng.normal(1.0, 1, 5000)), PSI_SEVERE)

    def test_binary_feature_shift_is_flagged(self):
        old = np.r_[np.ones(800), np.zeros(200)]     # 80% ones
        new = np.r_[np.ones(300), np.zeros(700)]     # 30% ones
        self.assertGreater(psi(old, new), PSI_SEVERE)


if __name__ == "__main__":
    unittest.main()
