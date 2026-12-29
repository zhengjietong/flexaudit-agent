"""Deterministic flexibility-audit model.

FlexAudit answers one question: how much of the money a naive "fluid"
flexibility model promises can a real flexible load actually deliver?

Fluid model (the claim being audited)
    All flexible energy can be moved to the single cheapest hour in the
    series, at no cost, with no distance limit, no receiving-capacity
    limit, and no must-run remainder. This is how flexibility is often
    valued in pitch decks.

Constrained model (the audit)
    Flexible energy may only shift within +/- ``window_hours``, each
    receiving hour can absorb at most ``headroom_mw`` of extra load, at
    most ``max_shift_frac`` of an hour's flexible load may leave that
    hour (the rest is must-run), and shifted work pays a checkpoint /
    restart overhead of ``checkpoint_overhead_frac`` extra energy.
    The optimum is found exactly with a min-cost flow (pure stdlib).

Every number in the report comes from these two computations on the
input series. Nothing is estimated by a language model.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass


@dataclass
class Hour:
    label: str
    price_cny_per_kwh: float
    baseline_mw: float
    flexible_mw: float
    carbon_kg_per_kwh: float


@dataclass
class AuditParams:
    window_hours: int = 6
    headroom_mw: float | None = None  # default: max flexible load in series
    max_shift_frac: float = 0.8
    checkpoint_overhead_frac: float = 0.05
    peak_hours: int = 3


def load_series(path: str) -> list[Hour]:
    rows: list[Hour] = []
    with open(path, newline="", encoding="utf-8") as f:
        lines = [ln for ln in f if not ln.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    required = {"hour", "price_cny_per_kwh", "baseline_mw", "flexible_mw",
                "carbon_kg_per_kwh"}
    missing = required - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")
    for r in reader:
        rows.append(Hour(
            label=r["hour"],
            price_cny_per_kwh=float(r["price_cny_per_kwh"]),
            baseline_mw=float(r["baseline_mw"]),
            flexible_mw=float(r["flexible_mw"]),
            carbon_kg_per_kwh=float(r["carbon_kg_per_kwh"]),
        ))
    if not rows:
        raise ValueError("CSV has no data rows")
    for h in rows:
        if h.flexible_mw < 0 or h.flexible_mw > h.baseline_mw + 1e-9:
            raise ValueError(f"flexible load out of range at {h.label}")
    return rows


def _min_cost_shifts(hours: list[Hour], p: AuditParams) -> dict[tuple[int, int], float]:
    """Exact optimum via successive shortest paths (Bellman-Ford).

    Nodes: source -> each origin hour (supply = shiftable MWh),
    origin i -> destination j edges with net cost per MWh,
    destination j -> sink (capacity = headroom), plus origin -> sink
    "stay" edges at zero cost so shifting is optional.
    Returns {(i, j): MWh shifted from i to j} for i != j.
    """
    n = len(hours)
    headroom = p.headroom_mw if p.headroom_mw is not None else max(
        h.flexible_mw for h in hours)
    SRC = 0
    origin = [1 + i for i in range(n)]
    dest = [1 + n + j for j in range(n)]
    SNK = 1 + 2 * n
    graph: dict[int, list[list]] = {}

    def add_edge(u: int, v: int, cap: float, cost: float) -> list:
        fwd = [v, cap, cost, None]          # to, capacity, cost, rev ref
        rev = [u, 0.0, -cost, fwd]
        fwd[3] = rev
        graph.setdefault(u, []).append(fwd)
        graph.setdefault(v, []).append(rev)
        return fwd

    total_supply = 0.0
    shift_edges: dict[tuple[int, int], list] = {}
    for i, h in enumerate(hours):
        supply = h.flexible_mw * p.max_shift_frac  # MWh in this hour
        total_supply += supply
        add_edge(SRC, origin[i], supply, 0.0)
        add_edge(origin[i], SNK, supply, 0.0)      # stay put, zero cost
        for j in range(n):
            if i == j or abs(i - j) > p.window_hours:
                continue
            # Net cost of moving 1 MWh from i to j, in CNY.
            # Shifted work consumes (1 + overhead) MWh at the destination.
            net = (hours[j].price_cny_per_kwh * 1000.0
                   * (1.0 + p.checkpoint_overhead_frac)
                   - h.price_cny_per_kwh * 1000.0)
            shift_edges[(i, j)] = add_edge(origin[i], dest[j], supply, net)
    for j in range(n):
        add_edge(dest[j], SNK, headroom, 0.0)

    flow = 0.0
    eps = 1e-9
    while flow < total_supply - eps:
        dist = {SRC: 0.0}
        prev: dict[int, tuple[int, list]] = {}
        # Bellman-Ford (graph is tiny; negative edges but no neg. cycles
        # reachable in the residual graph of an optimal partial flow).
        for _ in range(len(graph) + 1):
            updated = False
            for u, edges in graph.items():
                if u not in dist:
                    continue
                for e in edges:
                    if e[1] > eps and dist.get(e[0], float("inf")) > dist[u] + e[2] + 1e-12:
                        dist[e[0]] = dist[u] + e[2]
                        prev[e[0]] = (u, e)
                        updated = True
            if not updated:
                break
        if SNK not in dist:
            break
        # Bottleneck along the path.
        aug = total_supply - flow
        v = SNK
        while v != SRC:
            u, e = prev[v]
            aug = min(aug, e[1])
            v = u
        v = SNK
        while v != SRC:
            u, e = prev[v]
            e[1] -= aug
            e[3][1] += aug
            v = u
        flow += aug

    shifts: dict[tuple[int, int], float] = {}
    for (i, j), e in shift_edges.items():
        moved = e[3][1]  # reverse-edge capacity = flow sent
        if moved > 1e-9:
            shifts[(i, j)] = moved
    return shifts


def audit(hours: list[Hour], p: AuditParams | None = None) -> dict:
    """Run fluid vs constrained audit. All money in CNY, energy in MWh."""
    p = p or AuditParams()
    flex_energy = sum(h.flexible_mw for h in hours)
    baseline_cost = sum(h.flexible_mw * h.price_cny_per_kwh * 1000.0
                        for h in hours)
    baseline_carbon_kg = sum(h.flexible_mw * 1000.0 * h.carbon_kg_per_kwh
                             for h in hours)

    # --- Fluid claim: everything repriced at the cheapest hour. ---
    min_price = min(h.price_cny_per_kwh for h in hours)
    fluid_cost = flex_energy * min_price * 1000.0
    fluid_value = baseline_cost - fluid_cost
    min_carbon = min(h.carbon_kg_per_kwh for h in hours)
    fluid_carbon_saving_kg = baseline_carbon_kg - flex_energy * 1000.0 * min_carbon

    # --- Constrained reality: exact min-cost shift plan. ---
    shifts = _min_cost_shifts(hours, p)
    constrained_value = 0.0
    carbon_delta_kg = 0.0  # positive = emissions increase
    shifted_mwh = 0.0
    for (i, j), mwh in shifts.items():
        dest_energy = mwh * (1.0 + p.checkpoint_overhead_frac)
        constrained_value += (mwh * hours[i].price_cny_per_kwh
                              - dest_energy * hours[j].price_cny_per_kwh) * 1000.0
        carbon_delta_kg += (dest_energy * hours[j].carbon_kg_per_kwh
                            - mwh * hours[i].carbon_kg_per_kwh) * 1000.0
        shifted_mwh += mwh

    # Overestimation is a ratio to the deliverable value. When nothing is
    # deliverable it is undefined (None), not infinity; when neither model
    # claims any value there is no overstatement (0%).
    if constrained_value > 1e-9:
        overest_pct = (fluid_value - constrained_value) / constrained_value * 100.0
    elif fluid_value > 1e-9:
        overest_pct = None
    else:
        overest_pct = 0.0

    # --- Peak reducible capacity: top-priced hours. ---
    peak_idx = sorted(range(len(hours)),
                      key=lambda i: -hours[i].price_cny_per_kwh)[:p.peak_hours]
    fluid_peak_mw = sum(hours[i].flexible_mw for i in peak_idx) / len(peak_idx)
    real_peak_mw = sum(mwh for (i, _), mwh in shifts.items()
                       if i in peak_idx) / len(peak_idx)

    return {
        "n_hours": len(hours),
        "flexible_energy_mwh": flex_energy,
        "baseline_flex_cost_cny": baseline_cost,
        "fluid_value_cny": fluid_value,
        "constrained_value_cny": constrained_value,
        "overestimation_pct": overest_pct,
        "shifted_mwh": shifted_mwh,
        "fluid_peak_reducible_mw": fluid_peak_mw,
        "real_peak_reducible_mw": real_peak_mw,
        "fluid_carbon_saving_kg": fluid_carbon_saving_kg,
        "constrained_carbon_delta_kg": carbon_delta_kg,
        "params": {
            "window_hours": p.window_hours,
            "headroom_mw": (p.headroom_mw if p.headroom_mw is not None
                            else max(h.flexible_mw for h in hours)),
            "max_shift_frac": p.max_shift_frac,
            "checkpoint_overhead_frac": p.checkpoint_overhead_frac,
            "peak_hours": p.peak_hours,
        },
        "shifts": {f"{hours[i].label}->{hours[j].label}": round(mwh, 4)
                   for (i, j), mwh in sorted(shifts.items())},
    }
