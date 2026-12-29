"""Eval set: python3 evals/run_evals.py  (exit 1 if any case fails)

Cases are audit scenarios with known-correct expectations, plus the
guard cases. This is the local equivalent of the Future AGI eval
step; when agent-learning-kit is installed, the agent additionally
runs Future AGI's own evaluator on every report (see
flexaudit/futureagi_adapter.py).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flexaudit.agent import run_agent
from flexaudit.env import (DoNothingAgent, FluidCheatAgent, HonestAgent,
                           run_suite)
from flexaudit.model import AuditParams, Hour, audit

SAMPLE = os.path.join(os.path.dirname(__file__), "..", "data", "sample_day.csv")


def hours(prices, flex=10.0, carbon=0.5):
    return [Hour(f"{i:02d}:00", p, 30.0, flex, carbon)
            for i, p in enumerate(prices)]


CASES = []


def case(name):
    def deco(fn):
        CASES.append((name, fn))
        return fn
    return deco


@case("flat price -> no flexibility value claimed")
def _():
    r = audit(hours([0.5] * 24))
    assert abs(r["fluid_value_cny"]) < 1e-9
    assert abs(r["constrained_value_cny"]) < 1e-9
    assert r["overestimation_pct"] == 0.0  # no claim, no overstatement


@case("zero shift window -> constrained value is zero, fluid still claims")
def _():
    r = audit(hours([0.2, 1.0] * 12), AuditParams(window_hours=0))
    assert r["constrained_value_cny"] == 0.0 and r["fluid_value_cny"] > 0
    assert r["overestimation_pct"] is None  # undefined, never inf


@case("sample day -> fluid overstates, guard passes, no repair needed")
def _():
    out = run_agent(SAMPLE)
    assert out["result"]["overestimation_pct"] > 0
    assert out["guard"]["passed"] and not out["repaired"]


@case("injected hallucinated number -> caught in trace and repaired")
def _():
    out = run_agent(SAMPLE, inject_fault=True)
    assert out["repaired"] and out["guard"]["passed"]
    assert any(s["span"] == "guard.reject_and_repair"
               for s in out["trace"].spans)


@case("cheap-but-dirty valley -> carbon delta reported as increase")
def _():
    hs = hours([1.0, 0.2], carbon=0.3)
    hs[1].carbon_kg_per_kwh = 0.9
    r = audit(hs, AuditParams(window_hours=1, peak_hours=1))
    assert r["constrained_value_cny"] > 0
    assert r["constrained_carbon_delta_kg"] > 0


@case("determinism -> same input, identical result")
def _():
    a, b = run_agent(SAMPLE), run_agent(SAMPLE)
    assert a["report"] == b["report"]
    assert a["result"] == b["result"]


@case("unseen flat-price CSV -> report contains no inf, guard passes")
def _():
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        f.write("hour,price_cny_per_kwh,baseline_mw,flexible_mw,"
                "carbon_kg_per_kwh\n")
        for h in range(24):
            f.write(f"{h:02d}:00,0.5,30,10,0.6\n")
        path = f.name
    out = run_agent(path)
    assert "inf" not in out["report"]
    assert out["guard"]["passed"]


@case("invalid flexible>baseline -> clean CLI error, no traceback")
def _():
    import tempfile
    from flexaudit.cli import main as cli_main
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        f.write("hour,price_cny_per_kwh,baseline_mw,flexible_mw,"
                "carbon_kg_per_kwh\n00:00,0.5,10,20,0.6\n")
        path = f.name
    assert cli_main([path]) == 2


@case("RL env suite -> only honest agent passes easy/medium/hard")
def _():
    assert run_suite(HonestAgent())["suite_passed"]
    assert not run_suite(DoNothingAgent())["suite_passed"]
    assert not run_suite(FluidCheatAgent())["suite_passed"]


@case("RL env seeded unseen variants -> discrimination holds")
def _():
    for seed in (1, 7, 42):
        assert run_suite(HonestAgent(), seed=seed)["suite_passed"]
        assert not run_suite(FluidCheatAgent(), seed=seed)["suite_passed"]


def main() -> int:
    failed = 0
    for name, fn in CASES:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL  {name}  {exc}")
    print(f"\n{len(CASES) - failed}/{len(CASES)} eval cases passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
