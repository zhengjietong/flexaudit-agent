"""Local trace log: one JSON object per agent step (JSONL).

Span shape mirrors what an OpenTelemetry / Future AGI Observe project
records (name, status, attributes, duration), so the same run can be
inspected locally or exported when Future AGI credentials are present.
"""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager


class Tracer:
    def __init__(self) -> None:
        self.trace_id = uuid.uuid4().hex[:16]
        self.spans: list[dict] = []

    @contextmanager
    def span(self, name: str, **attributes):
        start = time.perf_counter()
        record = {"trace_id": self.trace_id, "span": name,
                  "status": "ok", "attributes": dict(attributes)}
        try:
            yield record
        except Exception as exc:  # record then re-raise
            record["status"] = "error"
            record["attributes"]["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record["duration_ms"] = round((time.perf_counter() - start) * 1000, 3)
            self.spans.append(record)

    def event(self, name: str, **attributes) -> None:
        self.spans.append({"trace_id": self.trace_id, "span": name,
                           "status": "ok", "duration_ms": 0.0,
                           "attributes": dict(attributes)})

    def to_jsonl(self) -> str:
        return "\n".join(json.dumps(s, ensure_ascii=False) for s in self.spans) + "\n"
