"""agentd Plugin Installer — accept mainstream formats, no manual yaml needed.

Supported formats:
  1. MCP server:   agentd plugin add <name> --mcp "<command>"
  2. Directory:     agentd plugin add <name> --dir ./my-plugin/
  3. pip package:   agentd plugin add <name> --pip agentd-plugin-xxx

MCP servers are the primary format. agentd launches the server, calls tools/list,
and registers every discovered tool in its own MCP interface. Any agent connecting
to agentd can then use the tools — the MCP server runs as a child process of agentd.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)

AGENTD_PLUGINS = Path.home() / ".agentd" / "plugins"


def install_mcp_server(db: Any, name: str, command: str, args: Optional[List[str]] = None,
                       env: Optional[Dict[str, str]] = None, timeout: int = 30) -> Dict[str, Any]:
    """Install an MCP server as an agentd plugin.

    1. Launch the MCP server via subprocess (stdio JSON-RPC)
    2. Send initialize + tools/list
    3. Register all discovered tools in agentd's tool_registry
    4. Store the launch command for future restarts

    Example:
        install_mcp_server(db, "github",
            "npx @modelcontextprotocol/server-github")
    """
    cmd_parts = command.split() + (args or [])
    logger.info("Installing MCP server '%s': %s", name, " ".join(cmd_parts))

    # Launch MCP server, discover its tools
    try:
        mcp_env = os.environ.copy()
        if env:
            mcp_env.update(env)

        proc = subprocess.Popen(
            cmd_parts,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, env=mcp_env,
        )

        # MCP handshake: initialize
        init_req = json.dumps({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2024-11-05",
                       "capabilities": {},
                       "clientInfo": {"name": "agentd", "version": "0.3.0"}}
        }) + "\n"
        proc.stdin.write(init_req)
        proc.stdin.flush()

        init_resp_raw = proc.stdout.readline()
        init_resp = json.loads(init_resp_raw) if init_resp_raw.strip() else {}
        if "error" in init_resp:
            proc.terminate()
            return {"status": "error", "error": init_resp["error"]}

        # Send initialized notification
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.flush()

        # Get tools/list
        tools_req = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}) + "\n"
        proc.stdin.write(tools_req)
        proc.stdin.flush()

        tools_resp_raw = proc.stdout.readline()
        tools_resp = json.loads(tools_resp_raw) if tools_resp_raw.strip() else {}
        tools = tools_resp.get("result", {}).get("tools", [])

        proc.terminate()
        proc.wait(timeout=5)

    except Exception as e:
        return {"status": "error", "error": f"Failed to launch MCP server: {e}"}

    if not tools:
        return {"status": "error", "error": "MCP server returned no tools"}

    # Register each tool in agentd
    from agentd_core import tool_register
    registered = 0
    for tool in tools:
        tool_name = tool.get("name", "")
        if not tool_name:
            continue
        # Prefix with server name to avoid collisions
        full_name = f"{name}__{tool_name}"
        desc = tool.get("description", "")
        schema = json.dumps(tool.get("inputSchema", {}))

        tool_register(db,
            tool_name=full_name,
            display_name=f"{name}:{tool_name}",
            description=desc,
            input_schema=schema,
            scope="shared",
            source_agent=f"mcp:{name}",
            handler_type="mcp_proxy",
            handler_value=json.dumps({"command": command, "args": args or [],
                                      "env": env or {}, "tool": tool_name}),
        )
        registered += 1

    # Save plugin manifest for persistence
    plugin_dir = AGENTD_PLUGINS / name
    plugin_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "name": name,
        "version": "mcp",
        "description": f"MCP server: {command}",
        "install_source": "mcp",
        "command": command,
        "args": args or [],
        "env": env or {},
        "tools_discovered": registered,
    }
    with open(plugin_dir / "plugin.yaml", "w") as f:
        yaml.dump(manifest, f)

    return {"status": "installed", "plugin": name, "tools": registered,
            "tool_names": [f"{name}__{t.get('name','')}" for t in tools[:5]]}


def install_from_dir(db: Any, plugin_path: str) -> Dict[str, Any]:
    """Install a plugin from a local directory. Looks for plugin.yaml."""
    path = Path(plugin_path).expanduser().resolve()
    if not path.is_dir():
        return {"status": "error", "error": f"Not a directory: {plugin_path}"}

    yaml_file = path / "plugin.yaml"
    if not yaml_file.exists():
        return {"status": "error", "error": f"No plugin.yaml found in {plugin_path}"}

    try:
        with open(yaml_file) as f:
            manifest = yaml.safe_load(f)
    except Exception as e:
        return {"status": "error", "error": f"Failed to parse plugin.yaml: {e}"}

    name = manifest.get("name", path.name)
    dest = AGENTD_PLUGINS / name
    # Don't copy if already in the right place
    if path != dest:
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(path, dest)

    from plugin_loader import register_plugin_tools
    count = register_plugin_tools(db, manifest)
    return {"status": "installed", "plugin": name, "tools": count}


def install_from_pip(db: Any, package_name: str) -> Dict[str, Any]:
    """Install a plugin via pip. Package must expose entry point 'agentd-plugin'."""
    import subprocess as sp
    result = sp.run(
        [sys.executable, "-m", "pip", "install", package_name],
        capture_output=True, text=True, timeout=120
    )
    if result.returncode != 0:
        return {"status": "error", "error": result.stderr[:500]}

    # Try to discover the plugin via entry point
    try:
        from importlib.metadata import entry_points
        eps = entry_points(group="agentd.plugins")
        for ep in eps:
            if ep.name == package_name or package_name in ep.value:
                plugin_class = ep.load()
                manifest = plugin_class().manifest()
                from plugin_loader import register_plugin_tools
                count = register_plugin_tools(db, manifest)
                return {"status": "installed", "plugin": package_name, "tools": count}
    except Exception:
        pass

    # Fallback: just pip installed, scan for plugin.yaml in site-packages
    import site
    for sp in site.getsitepackages():
        candidate = Path(sp) / package_name.replace("-", "_") / "plugin.yaml"
        if candidate.exists():
            return install_from_dir(db, str(candidate.parent))

    return {"status": "installed", "plugin": package_name,
            "message": "pip install succeeded but no agentd plugin entry point found"}
