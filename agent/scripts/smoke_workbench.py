from __future__ import annotations

import argparse
import json
import time
from urllib.request import Request, urlopen


def request(base_url: str, method: str, path: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    with urlopen(Request(base_url.rstrip("/") + path, data=data, headers=headers, method=method), timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a focused smoke against the independent Agent workbench.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8810")
    parser.add_argument("--gateway-url", default="http://127.0.0.1:8790")
    args = parser.parse_args()

    health = request(args.base_url, "GET", "/healthz")
    if not health.get("ok") or health.get("gateway", {}).get("status") != "available":
        raise RuntimeError(f"workbench or Gateway is unavailable: {health}")
    capabilities = request(args.base_url, "GET", "/api/v2/capabilities")
    if not capabilities.get("tools"):
        raise RuntimeError("workbench did not proxy Tool Gateway capabilities")
    project = request(
        args.base_url,
        "POST",
        "/api/v2/projects",
        {"mode": "text", "prompt": "Focused smoke: a simple low-poly paper object"},
    )
    run = request(
        args.base_url,
        "POST",
        f"/api/v2/projects/{project['project_id']}/runs",
        {"execution_profile": "mac_local"},
    )
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        run = request(args.base_url, "GET", f"/api/v2/runs/{run['run_id']}")
        if run["status"] not in {"preparing", "running"}:
            break
        time.sleep(0.25)
    events = request(args.base_url, "GET", f"/api/v2/runs/{run['run_id']}/events")
    manifest = request(args.base_url, "GET", f"/api/v2/runs/{run['run_id']}/viewer-manifest")
    if not any(event["event_type"] == "gate_result" for event in events.get("events", [])):
        raise RuntimeError("real preflight gate event is missing")
    if manifest.get("run_id") != run["run_id"]:
        raise RuntimeError("viewer manifest run mismatch")
    print(json.dumps({"ok": True, "project_id": project["project_id"], "run_id": run["run_id"], "status": run["status"], "events": len(events["events"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

