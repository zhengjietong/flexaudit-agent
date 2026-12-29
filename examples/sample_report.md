# FlexAudit report

Audited 24 hours containing 363.2 MWh of flexible load.

- Fluid-model claim: shifting saves 120,740 CNY.
- Constrained reality: the exact optimum under a ±6 h shift window, 18.2 MW receiving headroom, at most 80% of an hour's flexible load allowed to leave, and 5% checkpoint overhead saves 63,395 CNY.
- Overestimation: the fluid model overstates flexibility value by 90.5%.
- Energy actually shifted in the constrained plan: 179.9 MWh.
- Peak reducible capacity (top 3 priced hours): fluid claim 15.75 MW, deliverable 12.60 MW.
- Carbon: the fluid model claims a saving of 73,828 kg CO2; the constrained plan changes emissions by +6,577 kg (positive means an increase — cheap hours are not always clean hours).

Every number above was computed by the deterministic audit model and
verified by the numeric guard before release. No number was produced
by a language model.

