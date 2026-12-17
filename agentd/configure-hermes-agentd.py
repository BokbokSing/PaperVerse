#!/usr/bin/env python3
"""Idempotently keep one local AgentD MCP transport in Hermes config."""

from __future__ import annotations

import os
from pathlib import Path

import yaml


CONFIG = Path("/sandbox/.hermes/config.yaml")
DESIRED = {
    "agentd": {
        "url": "http://host.docker.internal:9119/sse",
        "enabled": True,
    }
}


def main() -> int:
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8")) or {}
    if data.get("mcp_servers") == DESIRED:
        print("unchanged")
        return 0

    data["mcp_servers"] = DESIRED
    replacement = CONFIG.with_name(".config.yaml.agentd.tmp")
    replacement.write_text(
        yaml.safe_dump(data, sort_keys=False),
        encoding="utf-8",
    )
    os.chown(replacement, 998, 999)
    os.chmod(replacement, 0o640)
    os.replace(replacement, CONFIG)
    print("changed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
