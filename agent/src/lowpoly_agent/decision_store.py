from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

from .contracts import ContractError, new_id, require_id, utc_now


class DecisionStore:
    """Append-only, hash-chained HumanReviewDecision evidence."""

    def __init__(self, state_root: Path):
        self.root = state_root.resolve() / "decisions"
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def append(
        self,
        run_id: str,
        *,
        decision: dict[str, Any],
        resulting_status: str,
        resulting_stage: str,
    ) -> dict[str, Any]:
        require_id(run_id, "run_id")
        with self._lock:
            previous = self.list(run_id)
            record = {
                "schema_version": "1.0",
                "decision_id": new_id("decision"),
                "run_id": run_id,
                "sequence": len(previous) + 1,
                "action": str(decision.get("action") or ""),
                "stage": str(decision.get("stage") or resulting_stage),
                "review_id": decision.get("review_id"),
                "constraints": decision.get("constraints") or {},
                "selected_candidate": decision.get("selected_candidate"),
                "note": str(decision.get("note") or ""),
                "resulting_status": resulting_status,
                "resulting_stage": resulting_stage,
                "actor": "user",
                "created_at": utc_now(),
                "previous_decision_sha256": previous[-1]["sha256"] if previous else None,
            }
            digest = hashlib.sha256(
                json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            record["sha256"] = digest
            path = self._run_root(run_id) / f"{record['sequence']:06d}_{record['decision_id']}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with path.open("x", encoding="utf-8") as handle:
                    json.dump(record, handle, ensure_ascii=False, indent=2)
                    handle.flush()
                    os.fsync(handle.fileno())
            except FileExistsError as exc:
                raise ContractError("human decision id collision") from exc
            return record

    def list(self, run_id: str) -> list[dict[str, Any]]:
        require_id(run_id, "run_id")
        records = []
        previous_sha256 = None
        for path in sorted(self._run_root(run_id).glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            digest = str(record.pop("sha256", ""))
            actual = hashlib.sha256(
                json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            record["sha256"] = digest
            if digest != actual or record.get("previous_decision_sha256") != previous_sha256:
                raise ContractError(f"human decision ledger integrity check failed: {path.name}")
            previous_sha256 = digest
            records.append(record)
        return records

    def _run_root(self, run_id: str) -> Path:
        target = (self.root / run_id).resolve()
        if self.root not in target.parents:
            raise ContractError("invalid decision ledger path")
        return target
