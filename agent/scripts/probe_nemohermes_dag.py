#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lowpoly_agent.agent_adapter import NemoHermesDagAdapter  # noqa: E402
from lowpoly_agent.hermes_native import DEFAULT_REQUIRED_MCP_TOOLS  # noqa: E402
from lowpoly_agent.nemohermes_dag import REQUIRED_AGENTD_DAG_TOOLS  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify local NemoHermes, agentd DAG, papercraft MCP, and Qwen-only routing.")
    parser.add_argument("--nemohermes", type=Path, default=Path(os.environ.get("LOWPOLY_NEMOHERMES_BIN", "~/.nemoclaw/source/bin/nemohermes.js")).expanduser())
    parser.add_argument("--node", default=os.environ.get("LOWPOLY_NEMOHERMES_NODE", "node"))
    parser.add_argument("--sandbox", default=os.environ.get("LOWPOLY_NEMOHERMES_SANDBOX", "hermes-agentd"))
    parser.add_argument("--agentd-mcp", default=os.environ.get("LOWPOLY_AGENTD_MCP_SERVER", "agentd"))
    parser.add_argument("--domain-mcp", default=os.environ.get("LOWPOLY_DOMAIN_MCP_SERVER", "lowpoly_papercraft"))
    parser.add_argument("--model", default=os.environ.get("LOWPOLY_AGENTD_MODEL", "qwen-local"))
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="lowpoly-nemohermes-probe-") as state_root:
        try:
            adapter = NemoHermesDagAdapter(
                args.nemohermes,
                sandbox=args.sandbox,
                state_root=Path(state_root),
                model=args.model,
                agentd_mcp_server=args.agentd_mcp,
                lowpoly_mcp_server=args.domain_mcp,
                node_binary=args.node,
            )
            health = adapter.health()
            capabilities = adapter.capabilities()
            agentd = adapter.probe_mcp_runtime(args.agentd_mcp, REQUIRED_AGENTD_DAG_TOOLS)
            domain = adapter.probe_mcp_runtime(args.domain_mcp, DEFAULT_REQUIRED_MCP_TOOLS)
            diagnostics = list(health.get("diagnostics") or [])
            if capabilities.get("model") != "qwen-local":
                diagnostics.append("worker model is not qwen-local")
            report = {
                "ok": not diagnostics,
                "health": health,
                "capabilities": capabilities,
                "mcp": {args.agentd_mcp: agentd, args.domain_mcp: domain},
                "diagnostics": diagnostics,
            }
        except Exception as exc:
            report = {"ok": False, "diagnostics": [str(exc)]}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
