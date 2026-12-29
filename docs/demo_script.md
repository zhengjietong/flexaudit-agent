# Demo video script (2–3 minutes, English) — Track 5 version

Format: screen recording, terminal + report. No face needed.
Target length ~2:40 (guide limit: up to 3:00; no restriction on
voiceover method). Speak slowly; numbers on screen do the work.

## 0:00–0:30 — The job and the trap
"Problem 06, Track 5. Flexible loads — AI data centers, EV fleets —
are sold with a fluid model: all their energy moves to the cheapest
hour, instantly, for free. Real loads can't. FlexAudit is an RL
environment where an agent must declare what a flexible load can
actually deliver. Overclaim and you fail. Declare zero and you fail.
Only a physically feasible declaration passes."

On screen: README title + prior-work line (365-day simulation,
median 56.7% overestimation, declared as pre-15-December work).

## 0:30–1:25 — Three agents, three difficulties
Run: `python3 -m flexaudit.env`
"Three synthetic tasks, labelled as such. Easy is a flat-price
control day — nothing to claim. Medium is a peaky day: the fluid
model claims 120,740 CNY, deliverable is 63,395 — a 90.5 percent
overstatement. Hard is a cheap-but-dirty valley: fluid claims
108,100 and a carbon saving, but deliverable is 40,968 and carbon
actually rises by 32,202 kilograms. Watch the verdicts: the honest
agent, which builds its own feasible plan, passes all three. The
do-nothing agent passes only easy. The cheating agent, which
parrots the fluid claim, fails medium and hard at reward minus one.
Only the honest agent passes the suite."

On screen: the full three-agent table; pause 3 seconds on
"Only the honest agent passes the suite: yes".

## 1:25–2:05 — Unseen inputs + the guard
"Ground truth is recomputed from the series every time, so judges
can feed unseen inputs — a seed, or their own CSV. Nothing is
hard-coded. And the reporting agent audits itself: I corrupt one
draft number, 142.7 instead of 90.5, and the numeric guard rejects
the draft, traces the rejected number, and re-emits a verified
report."

Run: `python3 -m flexaudit data/sample_day.csv --demo-fault
--trace-out trace.jsonl`, then `grep guard trace.jsonl`.

## 2:05–2:40 — Eval + Future AGI + close
Run `python3 evals/run_evals.py` (10/10) and
`python3 -m unittest discover -s tests` (23 tests).
"Ten known-answer eval cases and twenty-three unit tests, all
offline, standard library only. With Future AGI's Agent Learning
Kit installed, the summary is also scored by Future AGI's own
evaluator; the JSONL trace mirrors Observe spans. FlexAudit: an
environment where honesty is the only passing strategy."

## Recording checklist
- [ ] Terminal font large; clear scrollback before each command
- [ ] Show synthetic-data labelling (README table / CSV header) briefly
- [ ] Keep total under 3:00; export MP4, upload unlisted/public link
- [ ] Captions on (auto-captions checked against script numbers)

## Difference from the recorded draft (2026-12-28, 2:04, AI voiceover)

The existing draft is usable as-is under the guide (≤3 min, voiceover
method unrestricted) but predates the Track 5 decision. Differences
if re-recorded to this script:

- Opens with Problem 06 / Track 5 and the environment framing
  instead of the audit-report framing.
- Centrepiece is `python3 -m flexaudit.env` (three agents × three
  difficulties) instead of the single sample-day audit run; the
  sample-day numbers (120,740 / 63,395 / 90.5%) still appear as the
  medium task.
- Adds the hard task (108,100 vs 40,968 CNY, carbon +32,202 kg) and
  the unseen-input (`seed=` / own CSV) point.
- Counts updated: draft said "six eval cases, eleven unit tests"
  (recorded before the inf% fix and environment); current truth is
  10 eval cases, 23 unit tests. The draft's numbers were true when
  recorded, but judges running the repo will see 10/10 and 23.
- Prior-work declaration (pre-15-December 365-day simulation) is
  stated on screen, matching the README/submission declaration.
