"""Stdlib unittest suite: python3 -m unittest discover -s tests -v"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flexaudit.agent import run_agent
from flexaudit.guard import extract_numbers, verify_numbers
from flexaudit.model import AuditParams, Hour, audit, load_series

SAMPLE = os.path.join(os.path.dirname(__file__), "..", "data", "sample_day.csv")


def hours(prices, flex=10.0, carbon=0.5):
    return [Hour(f"{i:02d}:00", p, 30.0, flex, carbon)
            for i, p in enumerate(prices)]


class TestModel(unittest.TestCase):
    def test_flat_price_zero_value(self):
        r = audit(hours([0.5] * 24))
        self.assertAlmostEqual(r["fluid_value_cny"], 0.0)
        self.assertAlmostEqual(r["constrained_value_cny"], 0.0)

    def test_window_zero_no_shift(self):
        r = audit(hours([0.2, 1.0] * 12), AuditParams(window_hours=0))
        self.assertAlmostEqual(r["shifted_mwh"], 0.0)
        self.assertAlmostEqual(r["constrained_value_cny"], 0.0)
        self.assertGreater(r["fluid_value_cny"], 0.0)

    def test_overestimation_undefined_not_inf(self):
        r = audit(hours([0.2, 1.0] * 12), AuditParams(window_hours=0))
        self.assertIsNone(r["overestimation_pct"])
        r = audit(hours([0.5] * 24))
        self.assertEqual(r["overestimation_pct"], 0.0)

    def test_fluid_never_below_constrained(self):
        r = audit(load_series(SAMPLE))
        self.assertGreaterEqual(r["fluid_value_cny"],
                                r["constrained_value_cny"])
        self.assertGreater(r["overestimation_pct"], 0.0)

    def test_constraints_respected(self):
        hs = load_series(SAMPLE)
        p = AuditParams(window_hours=4, headroom_mw=5.0, max_shift_frac=0.5)
        r = audit(hs, p)
        received: dict[str, float] = {}
        sent: dict[str, float] = {}
        idx = {h.label: i for i, h in enumerate(hs)}
        for route, mwh in r["shifts"].items():
            src, dst = route.split("->")
            self.assertLessEqual(abs(idx[src] - idx[dst]), 4)
            received[dst] = received.get(dst, 0.0) + mwh
            sent[src] = sent.get(src, 0.0) + mwh
        for mwh in received.values():
            self.assertLessEqual(mwh, 5.0 + 1e-6)
        for label, mwh in sent.items():
            self.assertLessEqual(mwh, hs[idx[label]].flexible_mw * 0.5 + 1e-6)

    def test_peak_capacity_discounted(self):
        r = audit(load_series(SAMPLE))
        self.assertLessEqual(r["real_peak_reducible_mw"],
                             r["fluid_peak_reducible_mw"])

    def test_bad_csv_rejected(self):
        with tempfile.NamedTemporaryFile("w", suffix=".csv",
                                         delete=False) as f:
            f.write("hour,price\n00:00,0.5\n")
            path = f.name
        with self.assertRaises(ValueError):
            load_series(path)


class TestGuard(unittest.TestCase):
    def test_co2_not_a_number_claim(self):
        self.assertEqual(extract_numbers("saves 5 kg CO2"), [5.0])

    def test_wrong_number_rejected(self):
        v = verify_numbers("overstates by 142.7%", {"overestimation_pct": 90.46})
        self.assertFalse(v["passed"])
        self.assertEqual(v["rejected"], [142.7])

    def test_rounded_number_passes(self):
        v = verify_numbers("saves 63,395 CNY", {"v": 63394.69})
        self.assertTrue(v["passed"])


class TestAgent(unittest.TestCase):
    def test_sample_run_guard_passes(self):
        out = run_agent(SAMPLE)
        self.assertTrue(out["guard"]["passed"])
        self.assertFalse(out["repaired"])
        spans = [s["span"] for s in out["trace"].spans]
        self.assertIn("futureagi.evaluate", spans)

    def test_fault_injection_caught_and_repaired(self):
        out = run_agent(SAMPLE, inject_fault=True)
        self.assertTrue(out["repaired"])
        self.assertTrue(out["guard"]["passed"])
        spans = [s["span"] for s in out["trace"].spans]
        self.assertIn("guard.reject_and_repair", spans)
        # The corrupted figure must not survive into the final report.
        wrong = out["facts"]["overestimation_pct"] * 1.5 + 7.0
        self.assertNotIn(f"{wrong:,.1f}%", out["report"])


if __name__ == "__main__":
    unittest.main()
