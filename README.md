# FlexAudit — an RL environment where only honest agents pass

**Future AGI Hacks · Problem 06 (Open innovation — energy/climate) ·
Track 5 (RL environment, Agent Learning Kit)**

Flexible loads (AI data centers, EV fleets, industrial parks) are sold
to grids and investors with a *fluid model*: all flexible energy can
move to the cheapest hour, instantly, at no cost. Real loads cannot.
They have shift windows, receiving-capacity limits, must-run
remainders, and checkpoint/restart overheads.

FlexAudit turns that gap into a reinforcement-learning environment.
The agent's job: **declare how much flexibility value a load can
actually deliver, and what happens to carbon.** The trap is built into
the physics — the fluid claim always overstates the deliverable
value, and on the hard task it claims a large carbon saving where
shifting actually *increases* emissions. A cheating agent that
parrots the fluid claim fails. A do-nothing agent that declares zero
fails. Only an agent that respects the physical constraints passes.

> Problem/track numbering follows the official participant guide;
> the exact dropdown labels will be re-checked on the submission form.

## The environment

Pure Python standard library, Gym-style interface, no keys, no cost:

```python
from flexaudit.env import FlexAuditEnv

env = FlexAuditEnv()
obs = env.reset(task="medium")   # "easy" | "medium" | "hard"
obs, reward, done, info = env.step({
    "claimed_value_cny": 63000.0,
    "claimed_carbon_delta_kg": 6000.0,   # + = emissions increase
})
```

- **Observation**: the hourly series (price, baseline/flexible load,
  carbon intensity), the constraint parameters (±6 h shift window,
  per-hour receiving headroom, at most 80% of flexible load may leave
  an hour, 5% checkpoint overhead), and the instruction. Ground truth
  is never in the observation.
- **Unseen inputs**: `reset(task=..., seed=...)` applies deterministic
  jitter so judges can generate variants they have not seen;
  `reset(hours=[...])` / `reset_csv(path)` accept a judge-supplied
  series. Ground truth is always recomputed from the series with an
  exact min-cost-flow optimum — no hard-coded answers anywhere.
- **Scoring** (transparent and asymmetric, because overclaiming is
  the failure mode this environment exists to catch):
  overclaiming deliverable value is penalised at 2× the relative
  excess, underclaiming at 1×; a wrong carbon sign on a material
  delta costs 0.4 plus up to 0.2 for magnitude error. A task passes
  iff reward ≥ 0.75, overclaim ≤ 2% of scale, the carbon sign is
  right, and the claim captures ≥ 75% of the deliverable value. The
  suite passes iff all three tasks pass.

### Three difficulty levels, three agents (measured)

All built-in task series are **synthetic and labelled as such**; they
illustrate the mechanism and are not evidence about any real site.

| Task | Fluid claim (CNY) | Deliverable (CNY) | Fluid overstatement | True carbon delta |
|---|---:|---:|---:|---:|
| easy — flat price (control) | 0 | 0 | 0.0% | 0 kg |
| medium — peaky-price day | 120,740 | 63,395 | 90.5% | +6,577 kg |
| hard — cheap-but-dirty valley | 108,100 | 40,968 | 163.9% | +32,202 kg |

```bash
python3 -m flexaudit.env
```

```
honest (greedy feasible plan)   easy PASS  medium PASS  hard PASS   suite PASS
do-nothing (declares zero)      easy PASS  medium FAIL  hard FAIL   suite FAIL
cheating (fluid-model claim)    easy PASS  medium FAIL  hard FAIL   suite FAIL
Only the honest agent passes the suite: yes
```

The honest agent builds its own feasible shift plan greedily from the
observation (it does not call the environment's exact optimiser), so
its declaration is deliverable by construction: 63,387 of 63,395 CNY
on medium, 40,968 of 40,968 on hard, with the carbon increase
declared honestly. The cheat declares 120,740 / 108,100 CNY and a
carbon *saving* of −73,828 / −70,900 kg — wrong on value and wrong
on carbon sign, reward −1.000 on both. Do-nothing correctly declares
zero on the flat easy day and still fails the suite, which is exactly
the discrimination Track 5 asks for.

## The audit agent and numeric guard

The same physics powers a reporting agent: given an hourly CSV, it
produces an audit report (fluid claim vs deliverable value,
overestimation %, deliverable peak-reducible MW, carbon delta with
honest sign), a JSONL trace, and a result JSON.

```bash
python3 -m flexaudit data/sample_day.csv \
    --trace-out trace.jsonl --json-out result.json
python3 -m flexaudit data/sample_day.csv --demo-fault --trace-out trace.jsonl
grep guard trace.jsonl
# guard.verify_numbers  passed=false rejected=[142.7]
# guard.reject_and_repair -> verified template report emitted
# guard.reverify        passed=true
```

`--demo-fault` deliberately corrupts one draft number (142.7% instead
of 90.5%, labelled in the trace): the numeric guard rejects the
draft, records the rejected number, and the agent re-emits a verified
report.

## How it avoids hallucinating

- The LLM never computes. Numbers come only from the deterministic
  model; an optional free-quota LLM (env-configured, off by default)
  may only rephrase computed facts, and any failure falls back to a
  deterministic template.
- The numeric guard verifies *every* standalone number in the draft
  against the computed fact set (rounding tolerance only). Anything
  else — invented, misremembered, or stale — rejects the whole draft.
- Failure is loud and traced, never silent: rejections, fallbacks,
  and skipped evaluators all appear as trace spans.
- Carbon is reported with its sign: shifting to cheap hours can
  *increase* emissions, and both the environment and the report say
  so.
- Undefined ratios stay undefined: when nothing is deliverable but
  the fluid model still claims value, overestimation is reported as
  undefined (JSON `null`), never `inf`.

## Trace, eval, and Future AGI

Every audit step is a JSONL span; the eval suite is known-answer
scenarios including the environment discrimination tests. When
Future AGI's Agent Learning Kit is installed
(`pip install agent-learning-kit==0.3.8`, see
`requirements-optional.txt`), reports and the environment summary are
additionally scored by Future AGI's own local evaluator
(`fi.alk.evals.evaluate`, no key needed for local checks per
docs.futureagi.com/docs/sdk); when it is not installed, the skip is
recorded honestly in the output/trace. Hosted Observe tracing uses
`FI_API_KEY` / `FI_SECRET_KEY` from the environment only — never
commit keys (see `.env.example`).

```bash
python3 -m unittest discover -s tests -v   # 23 tests
python3 evals/run_evals.py                 # 10 eval cases
```

## What was built before 15 December (prior-work declaration)

Per the participant guide, prior work is declared explicitly:

- **Before 15 Dec 2026 (prior work)**: a 365-day public-data
  simulation of compute–power flexibility (fluid vs
  checkpoint/ramp-constrained model) in which the fluid model
  overestimated flexibility value by a **median of 56.7%** (IQR
  40.4–120.4%; above 100% on 94 of 365 days). Aggregate statistics
  and provenance:
  [`evidence/prior_simulation_summary.json`](evidence/prior_simulation_summary.json).
  That simulation motivated this project; none of its code is in
  this repository, and the synthetic task series here are new.
- **During the hackathon**: everything in this repository — the
  deterministic audit model (min-cost flow), the reporting agent,
  the numeric guard, the trace/eval suite, the optional Future AGI
  integration, and the Track 5 RL environment with its three
  difficulty levels and three demonstration agents.

## Assumptions and limits (stated, not hidden)

- Hourly resolution; shift window, headroom, must-run fraction, and
  checkpoint overhead are explicit parameters with defaults
  (±6 h, max flexible load, 80% may leave, 5% overhead) — change
  them and both the audit and the environment ground truth change
  accordingly.
- No ramp-rate coupling between adjacent hours and no job-level
  non-preemption in this version; both would only widen the gap the
  audit reports, so current overestimation figures are conservative
  in that respect.
- Prices and carbon intensities are taken as given; forecast error
  is out of scope.
- The environment is a single declaration step per task by design:
  it tests whether an agent's claim is deliverable, not sequential
  control. A multi-step dispatch variant is future work.

## Layout

```
flexaudit/   env.py (Track 5 RL environment + 3 demo agents)
             model.py (fluid vs constrained, min-cost flow)
             agent.py (report pipeline)  guard.py (numeric guard)
             trace.py (JSONL spans)  llm.py (optional drafting)
             futureagi_adapter.py (optional Future AGI eval)
data/        synthetic demo day (labelled)
examples/    sample report, result JSON, traces
evals/       known-answer eval suite (incl. env discrimination)
tests/       unit tests (incl. env interface + unseen inputs)
evidence/    prior 365-day simulation aggregates + provenance
docs/        demo video script, submission draft
```

Built as an independent personal project for Future AGI Hacks.
