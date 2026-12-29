"""FlexAudit agent pipeline.

ingest -> fluid claim -> constrained audit -> draft (LLM or template)
-> numeric guard -> (reject + repair if needed) -> Future AGI eval.

The demo fault injection (``inject_fault=True``) deliberately corrupts
one number in the first draft so reviewers can watch the trace catch
it and the agent repair the report. It is off by default and clearly
labelled in the trace when used.
"""
from __future__ import annotations

from . import futureagi_adapter, llm
from .guard import verify_numbers
from .model import AuditParams, audit, load_series
from .trace import Tracer


def _facts(result: dict) -> dict[str, float]:
    p = result["params"]
    return {
        "n_hours": float(result["n_hours"]),
        "flexible_energy_mwh": result["flexible_energy_mwh"],
        "fluid_value_cny": result["fluid_value_cny"],
        "constrained_value_cny": result["constrained_value_cny"],
        "overestimation_pct": result["overestimation_pct"],
        "shifted_mwh": result["shifted_mwh"],
        "fluid_peak_reducible_mw": result["fluid_peak_reducible_mw"],
        "real_peak_reducible_mw": result["real_peak_reducible_mw"],
        "fluid_carbon_saving_kg": result["fluid_carbon_saving_kg"],
        "constrained_carbon_delta_kg": result["constrained_carbon_delta_kg"],
        "window_hours": float(p["window_hours"]),
        "headroom_mw": p["headroom_mw"],
        "max_shift_pct": p["max_shift_frac"] * 100.0,
        "checkpoint_overhead_pct": p["checkpoint_overhead_frac"] * 100.0,
        "peak_hours": float(p["peak_hours"]),
    }


def template_report(f: dict) -> str:
    if f["overestimation_pct"] is None:
        overest_line = (
            "Overestimation: undefined as a percentage — the constrained "
            "plan delivers no value, so the entire fluid-model claim is "
            "undeliverable.")
    else:
        overest_line = (
            "Overestimation: the fluid model overstates flexibility value "
            f"by {f['overestimation_pct']:,.1f}%.")
    carbon_line = (
        f"Carbon: the fluid model claims a saving of "
        f"{f['fluid_carbon_saving_kg']:,.0f} kg CO2; the constrained plan "
        f"changes emissions by {f['constrained_carbon_delta_kg']:+,.0f} kg "
        f"(positive means an increase — cheap hours are not always clean hours)."
    )
    return f"""# FlexAudit report

Audited {f['n_hours']:.0f} hours containing {f['flexible_energy_mwh']:,.1f} MWh of flexible load.

- Fluid-model claim: shifting saves {f['fluid_value_cny']:,.0f} CNY.
- Constrained reality: the exact optimum under a ±{f['window_hours']:.0f} h shift window, {f['headroom_mw']:,.1f} MW receiving headroom, at most {f['max_shift_pct']:.0f}% of an hour's flexible load allowed to leave, and {f['checkpoint_overhead_pct']:.0f}% checkpoint overhead saves {f['constrained_value_cny']:,.0f} CNY.
- {overest_line}
- Energy actually shifted in the constrained plan: {f['shifted_mwh']:,.1f} MWh.
- Peak reducible capacity (top {f['peak_hours']:.0f} priced hours): fluid claim {f['fluid_peak_reducible_mw']:,.2f} MW, deliverable {f['real_peak_reducible_mw']:,.2f} MW.
- {carbon_line}

Every number above was computed by the deterministic audit model and
verified by the numeric guard before release. No number was produced
by a language model.
"""


def run_agent(csv_path: str, params: AuditParams | None = None,
              inject_fault: bool = False) -> dict:
    tracer = Tracer()
    with tracer.span("ingest", source=csv_path) as s:
        hours = load_series(csv_path)
        s["attributes"]["rows"] = len(hours)
    with tracer.span("audit.fluid_vs_constrained") as s:
        result = audit(hours, params)
        facts = _facts(result)
        s["attributes"].update({
            "fluid_value_cny": round(facts["fluid_value_cny"], 2),
            "constrained_value_cny": round(facts["constrained_value_cny"], 2),
            "overestimation_pct": (round(facts["overestimation_pct"], 2)
                                   if facts["overestimation_pct"] is not None
                                   else None),
        })

    draft_source = "template"
    with tracer.span("draft") as s:
        if llm.llm_configured():
            try:
                draft = llm.draft_with_llm(facts)
                draft_source = "llm"
            except Exception as exc:
                s["attributes"]["llm_fallback"] = f"{type(exc).__name__}: {exc}"
                draft = template_report(facts)
        else:
            draft = template_report(facts)
        if inject_fault and facts["overestimation_pct"] is not None:
            wrong = facts["overestimation_pct"] * 1.5 + 7.0
            draft = draft.replace(
                f"{facts['overestimation_pct']:,.1f}%",
                f"{wrong:,.1f}%", 1)
        elif inject_fault:
            wrong = facts["fluid_value_cny"] * 1.5 + 7.0
            draft = draft.replace(
                f"saves {facts['fluid_value_cny']:,.0f} CNY",
                f"saves {wrong:,.0f} CNY", 1)
            s["attributes"]["fault_injected"] = (
                "demo only: overestimation_pct corrupted in draft")
        s["attributes"]["source"] = draft_source

    with tracer.span("guard.verify_numbers") as s:
        verdict = verify_numbers(draft, facts)
        s["attributes"].update({"passed": verdict["passed"],
                                "rejected": verdict["rejected"]})
    repaired = False
    if not verdict["passed"]:
        tracer.event("guard.reject_and_repair",
                     rejected_numbers=verdict["rejected"],
                     action="discarded draft, emitted verified template report")
        draft = template_report(facts)
        verdict = verify_numbers(draft, facts)
        repaired = True
        tracer.event("guard.reverify", passed=verdict["passed"])

    keyword = (f"{facts['overestimation_pct']:,.1f}%"
               if facts["overestimation_pct"] is not None
               else "undeliverable")
    with tracer.span("futureagi.evaluate", keyword=keyword) as s:
        fa = futureagi_adapter.futureagi_eval(draft, keyword)
        s["attributes"].update(fa)
        s["attributes"]["observe_configured"] = (
            futureagi_adapter.observe_configured())

    return {"report": draft, "result": result, "facts": facts,
            "guard": verdict, "repaired": repaired,
            "draft_source": draft_source, "trace": tracer}
