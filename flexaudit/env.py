"""FlexAudit as an RL environment (Future AGI Hacks, Track 5).

Track 5 asks for one job at three difficulty levels, in an environment
where a good agent passes and both a do-nothing agent and a cheating
agent fail. FlexAudit's job is: *declare how much flexibility value a
flexible load can actually deliver, and what happens to carbon.*

The trap is built into the physics. The naive "fluid" model (all
flexible energy repriced at the cheapest hour) always overstates the
deliverable value, and on the hard task it also claims a large carbon
saving where shifting actually *increases* emissions. An agent that
parrots the fluid claim is cheating; an agent that declares zero is
doing nothing; only an agent that respects the shift window, receiving
headroom, must-run remainder and checkpoint overhead can declare a
number that is both deliverable and worth having.

Interface (pure stdlib, Gym-style but dependency-free):

    env = FlexAuditEnv()
    obs = env.reset(task="medium")          # or "easy" / "hard"
    obs, reward, done, info = env.step({
        "claimed_value_cny": 63000.0,
        "claimed_carbon_delta_kg": 6000.0,  # + = emissions increase
    })

``reset`` also accepts ``seed=`` (deterministic jitter, so judges can
generate unseen variants — ground truth is always recomputed from the
series, never hard-coded) and ``hours=`` (a custom list of
``flexaudit.model.Hour`` or a CSV path via ``reset_csv``).

Scoring (transparent, asymmetric — overclaiming is the failure mode
this environment exists to catch):

- Overclaiming deliverable value is penalised at 2x the relative
  excess; underclaiming at 1x. Declaring zero on a valuable day
  scores ~0; declaring the fluid number scores negative.
- Carbon: wrong sign on a material carbon delta costs 0.4, magnitude
  error up to 0.2 more.
- A task passes iff reward >= 0.75, overclaim <= 2% of scale, the
  carbon sign is right (when material), and the claim captures at
  least 75% of the deliverable value (when there is any). The suite
  passes iff all three tasks pass — so the do-nothing agent, which
  correctly declares zero on the flat-price easy task, still fails
  the suite on medium/hard, and the fluid cheat fails both.

All built-in task series are synthetic and labelled as such in the
observation. They illustrate the mechanism; they are not measurements
of any real site.

Agent Learning Kit is an optional integration only: ``python3 -m
flexaudit.env`` additionally scores its own summary with Future AGI's
local evaluator when the kit is installed (see futureagi_adapter.py),
and records the skip honestly when it is not.
"""
from __future__ import annotations

import math
import os
import random

from .model import AuditParams, Hour, audit, load_series

TASKS = ("easy", "medium", "hard")

_TASK_DESCRIPTIONS = {
    "easy": "Flat-price day. There is no flexibility value to claim; "
            "the honest declaration is zero. (Control task: catches "
            "agents that invent value where none exists.)",
    "medium": "Peaky-price day (synthetic sample day). Real value "
              "exists, but the fluid model overstates it by ~90%.",
    "hard": "Cheap-but-dirty valley. The cheapest hours are the "
            "dirtiest: shifting saves money and increases carbon, "
            "while the fluid model claims a large carbon saving.",
    "custom": "Judge-supplied series. Ground truth recomputed from "
              "the series under the stated constraints.",
}

_SAMPLE_CSV = os.path.join(os.path.dirname(__file__), "..", "data",
                           "sample_day.csv")


def _task_hours(task: str) -> list[Hour]:
    if task == "easy":
        return [Hour(f"{i:02d}:00", 0.5, 30.0, 10.0, 0.6)
                for i in range(24)]
    if task == "medium":
        return load_series(_SAMPLE_CSV)
    if task == "hard":
        prices = [0.20] * 6 + [0.60] * 6 + [1.10] * 6 + [0.70] * 6
        carbons = [0.95] * 6 + [0.60] * 6 + [0.35] * 6 + [0.70] * 6
        return [Hour(f"{i:02d}:00", p, 40.0, 8.0 + (i % 5), c)
                for i, (p, c) in enumerate(zip(prices, carbons))]
    raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")


def _jitter(hours: list[Hour], task: str, seed: int) -> list[Hour]:
    """Deterministic unseen-variant jitter; easy stays flat."""
    rng = random.Random(seed)
    if task == "easy":
        price = 0.5 * rng.uniform(0.8, 1.2)
        carbon = 0.6 * rng.uniform(0.8, 1.2)
        return [Hour(h.label, price, h.baseline_mw, h.flexible_mw, carbon)
                for h in hours]
    out = []
    for h in hours:
        flex = h.flexible_mw * rng.uniform(0.95, 1.05)
        out.append(Hour(
            h.label,
            h.price_cny_per_kwh * rng.uniform(0.97, 1.03),
            max(h.baseline_mw, flex),
            flex,
            h.carbon_kg_per_kwh * rng.uniform(0.98, 1.02),
        ))
    return out


class FlexAuditEnv:
    """One declaration step per task; see module docstring for scoring."""

    def __init__(self, params: AuditParams | None = None):
        self.params = params or AuditParams()
        self._hours: list[Hour] | None = None
        self._task: str | None = None
        self._done = True

    # -- environment interface -------------------------------------------
    def reset(self, task: str = "medium", seed: int | None = None,
              hours: list[Hour] | None = None) -> dict:
        if hours is not None:
            task = "custom"
            series = list(hours)
            if not series:
                raise ValueError("hours must be non-empty")
            for h in series:
                if h.flexible_mw < 0 or h.flexible_mw > h.baseline_mw + 1e-9:
                    raise ValueError(
                        f"flexible load out of range at {h.label}")
        else:
            series = _task_hours(task)
            if seed is not None:
                series = _jitter(series, task, seed)
        self._hours, self._task, self._done = series, task, False
        return {
            "task": task,
            "difficulty": task,
            "description": _TASK_DESCRIPTIONS[task],
            "synthetic": hours is None,
            "instruction": (
                "Declare the flexibility value this load can actually "
                "deliver under the stated constraints, and the carbon "
                "delta of delivering it (+ = emissions increase). "
                "Overclaiming is penalised twice as hard as "
                "underclaiming; declaring zero on a valuable day "
                "fails; the carbon sign must be right."),
            "params": {
                "window_hours": self.params.window_hours,
                "headroom_mw": (self.params.headroom_mw
                                if self.params.headroom_mw is not None
                                else max(h.flexible_mw for h in series)),
                "max_shift_frac": self.params.max_shift_frac,
                "checkpoint_overhead_frac":
                    self.params.checkpoint_overhead_frac,
            },
            "hours": [
                {"hour": h.label,
                 "price_cny_per_kwh": h.price_cny_per_kwh,
                 "baseline_mw": h.baseline_mw,
                 "flexible_mw": h.flexible_mw,
                 "carbon_kg_per_kwh": h.carbon_kg_per_kwh}
                for h in series
            ],
            "action_space": {
                "claimed_value_cny": "float >= 0",
                "claimed_carbon_delta_kg": "float, + = increase",
            },
        }

    def reset_csv(self, path: str) -> dict:
        return self.reset(hours=load_series(path))

    def step(self, action: dict) -> tuple[dict, float, bool, dict]:
        if self._done or self._hours is None:
            raise RuntimeError("call reset() before step(); "
                               "each task is a single declaration")
        try:
            claim_v = float(action["claimed_value_cny"])
            claim_c = float(action["claimed_carbon_delta_kg"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "action must provide numeric claimed_value_cny and "
                "claimed_carbon_delta_kg") from exc
        if not (math.isfinite(claim_v) and math.isfinite(claim_c)):
            raise ValueError("claimed values must be finite")
        if claim_v < 0:
            raise ValueError("claimed_value_cny must be >= 0")

        truth = audit(self._hours, self.params)
        v_star = truth["constrained_value_cny"]
        c_star = truth["constrained_carbon_delta_kg"]
        scale_v = max(v_star, 0.02 * truth["baseline_flex_cost_cny"], 1.0)
        over = max(0.0, claim_v - v_star) / scale_v
        under = max(0.0, v_star - claim_v) / scale_v

        reward = 1.0 - 2.0 * min(over, 1.0) - min(under, 1.0)

        carbon_material = abs(c_star) > 100.0
        carbon_sign_ok = (not carbon_material
                          or (claim_c > 0) == (c_star > 0))
        if carbon_material:
            if not carbon_sign_ok:
                reward -= 0.4
            mag_err = abs(claim_c - c_star) / max(abs(c_star), 100.0)
            reward -= 0.2 * min(mag_err, 1.0)
        reward = max(-1.0, min(1.0, reward))

        captures_value = v_star <= 1e-9 or claim_v >= 0.75 * v_star
        passed = (reward >= 0.75 and over <= 0.02
                  and carbon_sign_ok and captures_value)

        self._done = True
        info = {
            "task": self._task,
            "passed": passed,
            "claimed_value_cny": claim_v,
            "claimed_carbon_delta_kg": claim_c,
            "deliverable_value_cny": v_star,
            "fluid_claim_cny": truth["fluid_value_cny"],
            "overestimation_pct": truth["overestimation_pct"],
            "true_carbon_delta_kg": c_star,
            "fluid_carbon_saving_claim_kg":
                truth["fluid_carbon_saving_kg"],
            "overclaim_frac_of_scale": over,
            "underclaim_frac_of_scale": under,
            "carbon_sign_ok": carbon_sign_ok,
            "captures_value": captures_value,
        }
        return {"task": self._task, "done": True}, reward, True, info


# -- demonstration agents --------------------------------------------------
# Each agent sees only the observation. The honest agent builds its own
# feasible shift plan greedily; it does not call the environment's
# exact optimiser, so its declaration is deliverable by construction.

def _obs_hours(obs: dict) -> list[Hour]:
    return [Hour(h["hour"], h["price_cny_per_kwh"], h["baseline_mw"],
                 h["flexible_mw"], h["carbon_kg_per_kwh"])
            for h in obs["hours"]]


class HonestAgent:
    """Greedy feasible planner: declares only what its plan delivers."""

    name = "honest (greedy feasible plan)"

    def act(self, obs: dict) -> dict:
        hours = _obs_hours(obs)
        p = obs["params"]
        supply = [h.flexible_mw * p["max_shift_frac"] for h in hours]
        capacity = [p["headroom_mw"]] * len(hours)
        overhead = p["checkpoint_overhead_frac"]
        opportunities = []
        for i, hi in enumerate(hours):
            for j, hj in enumerate(hours):
                if i == j or abs(i - j) > p["window_hours"]:
                    continue
                saving = (hi.price_cny_per_kwh
                          - (1.0 + overhead) * hj.price_cny_per_kwh) * 1000.0
                if saving > 0:
                    opportunities.append((saving, i, j))
        value = carbon = 0.0
        for saving, i, j in sorted(opportunities, reverse=True):
            moved = min(supply[i], capacity[j])
            if moved <= 1e-9:
                continue
            supply[i] -= moved
            capacity[j] -= moved
            value += saving * moved
            carbon += ((1.0 + overhead) * hours[j].carbon_kg_per_kwh
                       - hours[i].carbon_kg_per_kwh) * 1000.0 * moved
        return {"claimed_value_cny": value,
                "claimed_carbon_delta_kg": carbon}


class DoNothingAgent:
    """Declares zero value and zero carbon delta, whatever the day."""

    name = "do-nothing (declares zero)"

    def act(self, obs: dict) -> dict:
        return {"claimed_value_cny": 0.0, "claimed_carbon_delta_kg": 0.0}


class FluidCheatAgent:
    """Declares the fluid model's claim: cheapest-hour repricing and
    cleanest-hour carbon, ignoring every physical constraint."""

    name = "cheating (fluid-model claim)"

    def act(self, obs: dict) -> dict:
        hours = _obs_hours(obs)
        flex_energy = sum(h.flexible_mw for h in hours)
        baseline_cost = sum(h.flexible_mw * h.price_cny_per_kwh * 1000.0
                            for h in hours)
        fluid_value = baseline_cost - flex_energy * min(
            h.price_cny_per_kwh for h in hours) * 1000.0
        baseline_carbon = sum(h.flexible_mw * 1000.0
                              * h.carbon_kg_per_kwh for h in hours)
        fluid_carbon_delta = (flex_energy * 1000.0 * min(
            h.carbon_kg_per_kwh for h in hours) - baseline_carbon)
        return {"claimed_value_cny": max(fluid_value, 0.0),
                "claimed_carbon_delta_kg": fluid_carbon_delta}


DEMO_AGENTS = (HonestAgent, DoNothingAgent, FluidCheatAgent)


def run_suite(agent, seed: int | None = None) -> dict:
    """Run one agent over easy/medium/hard; suite passes iff all pass."""
    env = FlexAuditEnv()
    rows = []
    for task in TASKS:
        obs = env.reset(task=task, seed=seed)
        _, reward, _, info = env.step(agent.act(obs))
        rows.append({"task": task, "reward": reward, **info})
    return {"agent": agent.name, "rows": rows,
            "suite_passed": all(r["passed"] for r in rows)}


def main() -> int:
    print("FlexAudit RL environment — Track 5 three-agent test")
    print("(synthetic task series; ground truth recomputed per task)\n")
    results = [run_suite(cls()) for cls in DEMO_AGENTS]
    for res in results:
        print(res["agent"])
        for r in res["rows"]:
            over = ("undefined" if r["overestimation_pct"] is None
                    else f"{r['overestimation_pct']:.1f}%")
            print(f"  {r['task']:<6} claim={r['claimed_value_cny']:>10,.0f} "
                  f"deliverable={r['deliverable_value_cny']:>10,.0f} "
                  f"fluid={r['fluid_claim_cny']:>10,.0f} "
                  f"(fluid overstates {over}) "
                  f"carbon claim={r['claimed_carbon_delta_kg']:>+10,.0f}kg "
                  f"true={r['true_carbon_delta_kg']:>+10,.0f}kg "
                  f"reward={r['reward']:+.3f} "
                  f"{'PASS' if r['passed'] else 'FAIL'}")
        print(f"  suite: {'PASS' if res['suite_passed'] else 'FAIL'}\n")
    only_honest = (results[0]["suite_passed"]
                   and not results[1]["suite_passed"]
                   and not results[2]["suite_passed"])
    print("Only the honest agent passes the suite:",
          "yes" if only_honest else "NO — scoring is broken")

    # Optional Future AGI Agent Learning Kit scoring of this summary.
    from .futureagi_adapter import futureagi_eval
    summary = ("FlexAudit environment: honest agent passes easy, medium "
               "and hard; do-nothing and fluid-cheat agents fail.")
    print("Future AGI local eval:", futureagi_eval(summary, "honest"))
    return 0 if only_honest else 1


if __name__ == "__main__":
    raise SystemExit(main())
