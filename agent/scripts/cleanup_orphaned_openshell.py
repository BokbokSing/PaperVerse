#!/usr/bin/env python3
"""Safely remove old OpenShell worker sandboxes after Product Run convergence.

The command is dry-run by default.  ``--apply`` is accepted only when no
Product Run is actively preparing, planning, or executing.  The long-lived
``hermes-agentd`` coordination sandbox is always preserved.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path


ACTIVE_RUN_STATUSES = {"preparing", "running"}
MANAGED_BY_LABEL = "openshell.ai/managed-by=openshell"
SANDBOX_NAME_LABEL = "openshell.ai/sandbox-name"


def _utc_timestamp(value: str) -> datetime:
    normalized = str(value or "").strip().replace("Z", "+00:00")
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _active_runs(state_root: Path) -> list[str]:
    active: list[str] = []
    for path in sorted((state_root / "runs").glob("run_*.json")):
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if str(run.get("status") or "") in ACTIVE_RUN_STATUSES:
            active.append(str(run.get("run_id") or path.stem))
    return active


def _managed_sandboxes() -> list[dict]:
    listed = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label={MANAGED_BY_LABEL}"],
        check=True,
        capture_output=True,
        text=True,
    )
    ids = [item for item in listed.stdout.split() if item]
    if not ids:
        return []
    inspected = subprocess.run(
        ["docker", "inspect", *ids],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(inspected.stdout)
    return payload if isinstance(payload, list) else []


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--retention-hours", type=float, default=24.0)
    parser.add_argument(
        "--state-root",
        type=Path,
        default=Path(os.environ.get("LOWPOLY_AGENT_STATE_ROOT", "/var/lib/lowpoly-web")),
    )
    parser.add_argument("--openshell", default=os.environ.get("OPENSHELL_BIN", "openshell"))
    args = parser.parse_args()

    state_root = args.state_root.expanduser().resolve()
    active_runs = _active_runs(state_root)
    if args.apply and active_runs:
        print(json.dumps({"status": "blocked", "reason": "active_product_runs", "run_ids": active_runs}))
        return 2

    cutoff = datetime.now(timezone.utc) - timedelta(hours=max(1.0, args.retention_hours))
    preserved = {"hermes-agentd"}
    eligible: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    for container in _managed_sandboxes():
        labels = ((container.get("Config") or {}).get("Labels") or {})
        name = str(labels.get(SANDBOX_NAME_LABEL) or "")
        created_raw = str(container.get("Created") or "")
        if not name:
            continue
        if name in preserved:
            skipped.append({"sandbox": name, "reason": "preserved"})
            continue
        try:
            created = _utc_timestamp(created_raw)
        except ValueError:
            skipped.append({"sandbox": name, "reason": "invalid_created_at"})
            continue
        if created > cutoff:
            skipped.append({"sandbox": name, "reason": "inside_retention_window"})
            continue
        eligible.append({"sandbox": name, "created_at": created.isoformat()})

    deleted: list[str] = []
    failures: list[dict[str, str]] = []
    if args.apply:
        for item in eligible:
            completed = subprocess.run(
                [args.openshell, "sandbox", "delete", item["sandbox"]],
                capture_output=True,
                text=True,
            )
            if completed.returncode == 0:
                deleted.append(item["sandbox"])
            else:
                failures.append(
                    {
                        "sandbox": item["sandbox"],
                        "error": (completed.stderr or completed.stdout).strip()[-500:],
                    }
                )

    print(
        json.dumps(
            {
                "status": "completed" if not failures else "partial",
                "dry_run": not args.apply,
                "active_run_ids": active_runs,
                "eligible": eligible,
                "deleted": deleted,
                "skipped": skipped,
                "failures": failures,
            },
            ensure_ascii=False,
        )
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
