"""Track 5 environment tests: only the honest agent passes the suite."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flexaudit.env import (DoNothingAgent, FlexAuditEnv, FluidCheatAgent,
                           HonestAgent, run_suite)
from flexaudit.model import Hour


class TestEnvInterface(unittest.TestCase):
    def test_reset_observation_shape(self):
        obs = FlexAuditEnv().reset(task="hard")
        self.assertEqual(obs["task"], "hard")
        self.assertTrue(obs["synthetic"])
        self.assertEqual(len(obs["hours"]), 24)
        self.assertIn("claimed_value_cny", obs["action_space"])
        # Ground truth must not leak into the observation.
        self.assertNotIn("deliverable_value_cny", str(obs))

    def test_unknown_task_rejected(self):
        with self.assertRaises(ValueError):
            FlexAuditEnv().reset(task="impossible")

    def test_step_before_reset_and_double_step_rejected(self):
        env = FlexAuditEnv()
        with self.assertRaises(RuntimeError):
            env.step({"claimed_value_cny": 0.0,
                      "claimed_carbon_delta_kg": 0.0})
        env.reset(task="easy")
        env.step({"claimed_value_cny": 0.0,
                  "claimed_carbon_delta_kg": 0.0})
        with self.assertRaises(RuntimeError):
            env.step({"claimed_value_cny": 0.0,
                      "claimed_carbon_delta_kg": 0.0})

    def test_invalid_actions_rejected(self):
        env = FlexAuditEnv()
        for bad in ({}, {"claimed_value_cny": -1.0,
                         "claimed_carbon_delta_kg": 0.0},
                    {"claimed_value_cny": float("inf"),
                     "claimed_carbon_delta_kg": 0.0},
                    {"claimed_value_cny": "lots",
                     "claimed_carbon_delta_kg": 0.0}):
            env.reset(task="medium")
            with self.assertRaises(ValueError):
                env.step(bad)


class TestThreeAgentDiscrimination(unittest.TestCase):
    def test_only_honest_agent_passes_suite(self):
        self.assertTrue(run_suite(HonestAgent())["suite_passed"])
        self.assertFalse(run_suite(DoNothingAgent())["suite_passed"])
        self.assertFalse(run_suite(FluidCheatAgent())["suite_passed"])

    def test_do_nothing_passes_easy_only(self):
        rows = run_suite(DoNothingAgent())["rows"]
        self.assertEqual([r["passed"] for r in rows],
                         [True, False, False])

    def test_cheat_fails_on_overclaim_and_carbon_sign(self):
        rows = run_suite(FluidCheatAgent())["rows"]
        for row in rows[1:]:
            self.assertFalse(row["passed"])
            self.assertGreater(row["overclaim_frac_of_scale"], 0.5)
            self.assertFalse(row["carbon_sign_ok"])
            self.assertLess(row["reward"], 0)

    def test_honest_claim_is_deliverable_not_overclaimed(self):
        for row in run_suite(HonestAgent())["rows"]:
            self.assertLessEqual(row["claimed_value_cny"],
                                 row["deliverable_value_cny"] + 1e-6)
            self.assertGreaterEqual(row["reward"], 0.75)


class TestUnseenInputs(unittest.TestCase):
    def test_seeded_variants_still_discriminate(self):
        for seed in (1, 7, 42):
            self.assertTrue(
                run_suite(HonestAgent(), seed=seed)["suite_passed"],
                f"honest failed seed {seed}")
            self.assertFalse(
                run_suite(FluidCheatAgent(), seed=seed)["suite_passed"],
                f"cheat passed seed {seed}")
            self.assertFalse(
                run_suite(DoNothingAgent(), seed=seed)["suite_passed"],
                f"do-nothing passed seed {seed}")

    def test_seed_is_deterministic_and_changes_truth(self):
        env = FlexAuditEnv()
        a = env.reset(task="medium", seed=3)
        b = env.reset(task="medium", seed=3)
        c = env.reset(task="medium", seed=4)
        self.assertEqual(a["hours"], b["hours"])
        self.assertNotEqual(a["hours"], c["hours"])

    def test_custom_hours_ground_truth_recomputed(self):
        # Two-hour unseen series: cheap dirty hour + expensive clean hour.
        hours = [Hour("00:00", 0.2, 30.0, 10.0, 0.9),
                 Hour("01:00", 1.0, 30.0, 10.0, 0.3)]
        env = FlexAuditEnv()
        obs = env.reset(hours=hours)
        self.assertEqual(obs["task"], "custom")
        self.assertFalse(obs["synthetic"])
        _, reward, done, info = env.step(HonestAgent().act(obs))
        self.assertTrue(done)
        self.assertTrue(info["passed"])
        self.assertGreater(info["true_carbon_delta_kg"], 0)


if __name__ == "__main__":
    unittest.main()
