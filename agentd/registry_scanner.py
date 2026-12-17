"""agentd Registry Scanner — scan ~/.agentd/ for all extension types.

install = copy to ~/.agentd/<type>/<name>.yaml
promote = create shared entry in context.db

agentd loads everything at startup. No manual registration needed.
"""

from __future__ import annotations

import json
import logging
import yaml
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

AGENTD_HOME = Path.home() / ".agentd"


def scan_all(db: Any) -> Dict[str, int]:
    """Scan all agentd directories and register everything. Called on startup."""
    return {
        "tools": _scan_tools(db),
        "subagents": _scan_subagents(db),
        "hooks": _scan_hooks(db),
        "plugins": _scan_plugins(db),
    }


def _scan_tools(db: Any) -> int:
    """Scan ~/.agentd/tools/*.yaml and register as shared tools."""
    from agentd_core import tool_register
    tools_dir = AGENTD_HOME / "tools"
    if not tools_dir.is_dir():
        return 0
    count = 0
    for yaml_file in tools_dir.glob("*.yaml"):
        try:
            with open(yaml_file) as f:
                data = yaml.safe_load(f) or {}
            name = data.get("name", yaml_file.stem)
            tool_register(db,
                tool_name=name, display_name=name,
                description=data.get("description", ""),
                input_schema=json.dumps(data.get("parameters", {})),
                scope="shared",
                source_agent=f"file:{yaml_file.name}",
                handler_type=data.get("handler", "command"),
                handler_value=data.get("command") or data.get("function") or "",
            )
            count += 1
        except Exception as e:
            logger.warning("Failed to load tool %s: %s", yaml_file.name, e)
    return count


def _scan_subagents(db: Any) -> int:
    """Scan ~/.agentd/subagents/*.yaml and register as shared subagents."""
    from agentd_core import subagent_define
    sub_dir = AGENTD_HOME / "subagents"
    if not sub_dir.is_dir():
        return 0
    count = 0
    for yaml_file in sub_dir.glob("*.yaml"):
        try:
            with open(yaml_file) as f:
                data = yaml.safe_load(f) or {}
            name = data.get("name", yaml_file.stem)
            # Register as shared
            db.execute(
                "INSERT OR REPLACE INTO subagent_registry (name, description, agent, model, persona, tools_allowed, max_turns, scope, enabled) VALUES (?, ?, ?, ?, ?, ?, ?, 'shared', 1)",
                (name, data.get("description", ""), data.get("agent", "claude-code"),
                 data.get("model", "sonnet"), data.get("persona", ""),
                 json.dumps(data.get("tools_allowed", [])),
                 data.get("max_turns", 50))
            )
            db.commit()
            count += 1
        except Exception as e:
            logger.warning("Failed to load subagent %s: %s", yaml_file.name, e)
    return count


def _scan_hooks(db: Any) -> int:
    """Scan ~/.agentd/hooks/*.yaml. Hooks are stored in agentd format
    and translated to each agent's native hook format on injection."""
    hooks_dir = AGENTD_HOME / "hooks"
    if not hooks_dir.is_dir():
        return 0
    count = 0
    for yaml_file in hooks_dir.glob("*.yaml"):
        try:
            with open(yaml_file) as f:
                data = yaml.safe_load(f) or {}
            name = data.get("name", yaml_file.stem)
            db.execute(
                "INSERT OR REPLACE INTO hook_registry (name, description, on_event, match_condition, action, scope, enabled) VALUES (?, ?, ?, ?, ?, 'shared', 1)",
                (name, data.get("description", ""), data.get("on", ""),
                 json.dumps(data.get("match", {})), json.dumps(data.get("action", {})),
                 "shared")
            )
            db.commit()
            count += 1
        except Exception as e:
            logger.warning("Failed to load hook %s: %s", yaml_file.name, e)
    return count


def _scan_plugins(db: Any) -> int:
    """Scan ~/.agentd/plugins/ for plugin.yaml and register their tools."""
    from plugin_loader import scan_plugins, register_plugin_tools
    plugins = scan_plugins()
    total = 0
    for manifest in plugins:
        count = register_plugin_tools(db, manifest)
        total += count
    return total
