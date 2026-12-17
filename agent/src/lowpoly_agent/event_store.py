from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from .contracts import new_id, require_id, utc_now, validate_event


class EventStore:
    def __init__(self, state_root: Path):
        self.root = (state_root / "events").resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conditions: dict[str, threading.Condition] = {}

    def append(self, run_id: str, event: dict[str, Any]) -> dict[str, Any]:
        require_id(run_id, "run_id")
        validated = validate_event(event)
        with self._condition(run_id):
            sequence = self._last_sequence(run_id) + 1
            record = {
                "schema_version": "1.0",
                "event_id": new_id("event"),
                "run_id": run_id,
                "sequence": sequence,
                "created_at": utc_now(),
                **validated,
            }
            with self._path(run_id).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            self._condition(run_id).notify_all()
            return record

    def list(self, run_id: str, *, after: int = 0) -> list[dict[str, Any]]:
        require_id(run_id, "run_id")
        path = self._path(run_id)
        if not path.exists():
            return []
        records = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                if int(record.get("sequence", 0)) > after:
                    records.append(record)
        return records

    def wait(self, run_id: str, *, after: int, timeout: float) -> list[dict[str, Any]]:
        with self._condition(run_id):
            records = self.list(run_id, after=after)
            if records:
                return records
            self._condition(run_id).wait(timeout=timeout)
            return self.list(run_id, after=after)

    def _last_sequence(self, run_id: str) -> int:
        records = self.list(run_id)
        return int(records[-1]["sequence"]) if records else 0

    def _path(self, run_id: str) -> Path:
        return self.root / f"{run_id}.jsonl"

    def _condition(self, run_id: str) -> threading.Condition:
        with self._lock:
            return self._conditions.setdefault(run_id, threading.Condition(self._lock))

