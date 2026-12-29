"""Command-line entry: python -m flexaudit <series.csv> [options]"""
from __future__ import annotations

import argparse
import json
import sys

from .agent import run_agent
from .model import AuditParams


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="flexaudit",
        description="Audit how much a fluid flexibility model overstates "
                    "the value a real flexible load can deliver.")
    ap.add_argument("csv", help="hourly CSV: hour,price_cny_per_kwh,"
                                "baseline_mw,flexible_mw,carbon_kg_per_kwh")
    ap.add_argument("--window-hours", type=int, default=6)
    ap.add_argument("--headroom-mw", type=float, default=None)
    ap.add_argument("--max-shift-frac", type=float, default=0.8)
    ap.add_argument("--checkpoint-overhead-frac", type=float, default=0.05)
    ap.add_argument("--trace-out", default=None,
                    help="write the JSONL trace to this path")
    ap.add_argument("--json-out", default=None,
                    help="write the full audit result JSON to this path")
    ap.add_argument("--demo-fault", action="store_true",
                    help="demo: corrupt one draft number and watch the "
                         "guard catch and repair it (see trace)")
    args = ap.parse_args(argv)

    params = AuditParams(window_hours=args.window_hours,
                         headroom_mw=args.headroom_mw,
                         max_shift_frac=args.max_shift_frac,
                         checkpoint_overhead_frac=args.checkpoint_overhead_frac)
    try:
        out = run_agent(args.csv, params, inject_fault=args.demo_fault)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(out["report"])
    print(f"[guard] passed={out['guard']['passed']} "
          f"repaired={out['repaired']} draft_source={out['draft_source']}",
          file=sys.stderr)
    if args.trace_out:
        with open(args.trace_out, "w", encoding="utf-8") as f:
            f.write(out["trace"].to_jsonl())
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out["result"], f, indent=2, ensure_ascii=False, allow_nan=False)
    return 0 if out["guard"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
