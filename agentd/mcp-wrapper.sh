#!/usr/bin/env bash
# agentd MCP wrapper — minimal launcher
# Auth tokens managed by agentd (agentd_auth_set), injected at runtime.
export HOME="${HOME}"
export PATH="${HOME}/.local/bin:/snap/bin:${PATH}"
exec python3 /opt/agentd/mcp-server.py "$@"
