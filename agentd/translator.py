#!/usr/bin/env python3
"""agentd Tool Name Translator — maps standard tool names to agent-native names.

Skill files and task descriptions use standard SEP-986 names (io/read, shell/exec).
This module translates them to each agent's native tool names before execution.

Usage:
    from translator import Translator
    t = Translator()
    translated = t.translate_task("Use io/read to check the file", "claude-code")
    # → "Use Read to check the file"
"""

from __future__ import annotations

import re
import yaml
from pathlib import Path
from typing import Dict, List, Optional, Set

AGENTD_HOME = Path.home() / ".agentd"
MAPPINGS_FILE = AGENTD_HOME / "adapters" / "agent-mappings.yaml"


class Translator:
    """Bidirectional translation between standard and agent-native tool names."""

    def __init__(self, mappings_path: Optional[Path] = None):
        self._path = mappings_path or MAPPINGS_FILE
        self._mappings: Dict[str, Dict[str, str]] = {}     # agent → {native: standard}
        self._reverse: Dict[str, Dict[str, str]] = {}       # agent → {standard: native}
        self.load()

    def load(self) -> None:
        """Load agent mappings from YAML file."""
        if not self._path.exists():
            return
        with open(self._path) as f:
            raw = yaml.safe_load(f) or {}
        self._mappings = {}
        self._reverse = {}
        for agent_name, mapping in raw.items():
            if not isinstance(mapping, dict):
                continue
            self._mappings[agent_name] = dict(mapping)
            # Reverse: standard → native
            self._reverse[agent_name] = {v: k for k, v in mapping.items()}

    def reload(self) -> None:
        """Reload mappings from disk."""
        self.load()

    def agents(self) -> List[str]:
        """List agents with known mappings."""
        return list(self._mappings.keys())

    def native_to_standard(self, agent: str, native_name: str) -> Optional[str]:
        """Convert agent-native tool name to standard name."""
        return self._mappings.get(agent, {}).get(native_name)

    def standard_to_native(self, agent: str, standard_name: str) -> Optional[str]:
        """Convert standard tool name to agent-native name."""
        return self._reverse.get(agent, {}).get(standard_name)

    def translate_list(self, standard_names: List[str], agent: str) -> List[str]:
        """Translate a list of standard tool names to agent-native names.
        Names without a mapping are silently dropped.
        """
        rev = self._reverse.get(agent, {})
        return [rev[name] for name in standard_names if name in rev]

    def translate_task(self, text: str, agent: str) -> str:
        """Replace standard tool names in text with agent-native names.

        Example:
            "Use io/read to check the file" → "Use Read to check the file" (claude-code)
            "Use io/read to check the file" → "Use file_read to check the file" (hermes)
        """
        rev = self._reverse.get(agent, {})
        if not rev:
            return text

        result = text
        # Sort by length (longest first) to avoid partial replacements
        for standard_name in sorted(rev.keys(), key=len, reverse=True):
            native_name = rev[standard_name]
            # Word-boundary replacement to avoid matching substrings
            result = re.sub(
                r'\b' + re.escape(standard_name) + r'\b',
                native_name,
                result
            )
        return result

    def supported_tools(self, agent: str) -> Set[str]:
        """Return the set of standard tool names this agent supports."""
        return set(self._reverse.get(agent, {}).keys())

    def inject_tool_hint(self, agent: str) -> str:
        """Generate a system prompt hint listing the agent's available tools in both
        standard and native names.
        """
        mappings = self._mappings.get(agent, {})
        if not mappings:
            return ""

        lines = ["## Available Tools (agentd standard → native mapping)", ""]
        for native, standard in sorted(mappings.items(), key=lambda x: x[1]):
            lines.append(f"- `{standard}` → `{native}`")
        lines.append("")
        lines.append("You can use either name. Use these tools to complete your task.")
        return "\n".join(lines)

    def agent_prompt_context(self, agent: str) -> str:
        """Build context for injecting into an agent's system prompt.
        Includes: identity, shared skills (full content), preferences.
        Tool mapping is NOT injected — it's applied inline via translate_task().
        """
        from agentd_core import identity_read, preferences_read, skill_list, AgentdDB

        parts = []

        # Identity
        ident = identity_read()
        if ident.strip() and "Add your" not in ident:
            parts.append(ident)

        # Shared skills — full content loaded inline
        try:
            db = AgentdDB()
            db.open()
            shared = skill_list(db, scope="shared")
            for s in shared:
                content = __import__('agentd_core', fromlist=['skill_load']).skill_load(s["name"])
                if content:
                    parts.append(content)
            db.close()
        except Exception:
            pass

        # Preferences
        prefs = preferences_read()
        meaningful = {k: v for k, v in prefs.items() if v and v != []}
        if meaningful:
            parts.append(f"## Preferences\n```yaml\n{yaml.dump(meaningful)}```")

        return "\n\n".join(parts)


# Singleton
_translator: Optional[Translator] = None


def get_translator() -> Translator:
    global _translator
    if _translator is None:
        _translator = Translator()
    return _translator
