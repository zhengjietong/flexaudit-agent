"""FlexAudit: an agent that audits flexibility claims — and itself."""

from .agent import run_agent
from .model import AuditParams, audit, load_series

# The Track 5 environment lives in flexaudit.env (imported directly,
# so `python3 -m flexaudit.env` runs without import warnings).
__all__ = ["run_agent", "AuditParams", "audit", "load_series"]
