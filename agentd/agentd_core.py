"""agentd Core — backend logic shared by MCP server and Hermes plugin.

All database operations, tool handlers, and business logic live here.
Frontends (Hermes MemoryProvider, MCP Server) are thin wrappers.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

logger = logging.getLogger(__name__)

# ── paths ───────────────────────────────────────────────────────────

AGENTD_HOME = Path.home() / ".agentd"
HERMES_HOME = Path.home() / ".hermes"

# agentd reads from Hermes as the source of truth where possible
HERMES_SOUL = HERMES_HOME / "SOUL.md"
HERMES_MEMORY = HERMES_HOME / "memories" / "MEMORY.md"
HERMES_USER = HERMES_HOME / "memories" / "USER.md"

# agentd-specific (not covered by Hermes)
IDENTITY_FILE = AGENTD_HOME / "identity.md"
PREFERENCES_FILE = AGENTD_HOME / "preferences.yaml"
CONTEXT_DB = AGENTD_HOME / "context.db"
TOOL_VOCAB = AGENTD_HOME / "tool-vocabulary.yaml"
ADAPTER_DIR = AGENTD_HOME / "adapters"
SKILLS_DIR = AGENTD_HOME / "skills"
PROJECTS_DIR = AGENTD_HOME / "projects"


def ensure_home() -> None:
    """Create agentd directory structure if missing."""
    AGENTD_HOME.mkdir(parents=True, exist_ok=True)
    for d in [PROJECTS_DIR, ADAPTER_DIR, SKILLS_DIR]:
        d.mkdir(exist_ok=True)


# ── database ────────────────────────────────────────────────────────

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'general',
    target TEXT NOT NULL DEFAULT 'memory',
    project TEXT DEFAULT NULL,
    tags TEXT DEFAULT '[]',
    importance INTEGER DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    source_agent TEXT DEFAULT NULL,
    source_session TEXT DEFAULT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    agent TEXT NOT NULL,
    model TEXT DEFAULT NULL,
    title TEXT DEFAULT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    parent_id TEXT DEFAULT NULL,
    group_id TEXT DEFAULT NULL,
    workdir TEXT DEFAULT NULL,
    tokens_used INTEGER DEFAULT 0,
    files_changed TEXT DEFAULT '[]',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at TEXT DEFAULT NULL,
    FOREIGN KEY (parent_id) REFERENCES sessions(id)
);

CREATE TABLE IF NOT EXISTS project_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project TEXT NOT NULL,
    rule_type TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    source_agent TEXT DEFAULT NULL,
    UNIQUE(project, rule_type, content)
);

CREATE TABLE IF NOT EXISTS skill_registry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    file_path TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'user',       -- 'user' (one agent) or 'shared' (all agents)
    enabled INTEGER NOT NULL DEFAULT 1,
    agent_compatibility TEXT DEFAULT '[]',
    installed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(name, scope)
);

CREATE TABLE IF NOT EXISTS plugin_registry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    plugin_type TEXT NOT NULL DEFAULT 'service',
    scope TEXT NOT NULL DEFAULT 'user',
    config TEXT DEFAULT '{}',
    agent_compatibility TEXT DEFAULT '[]',
    enabled INTEGER NOT NULL DEFAULT 1,
    installed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(name, scope)
);

CREATE TABLE IF NOT EXISTS subagent_registry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    description TEXT NOT NULL,
    agent TEXT NOT NULL DEFAULT 'claude-code',
    model TEXT NOT NULL DEFAULT 'sonnet',
    persona TEXT DEFAULT NULL,
    tools_allowed TEXT DEFAULT '[]',
    max_turns INTEGER DEFAULT 50,
    scope TEXT NOT NULL DEFAULT 'user',       -- 'user' or 'shared'
    enabled INTEGER NOT NULL DEFAULT 1,
    created_by TEXT DEFAULT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(name, scope)
);

CREATE TABLE IF NOT EXISTS hook_registry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    description TEXT DEFAULT '',
    on_event TEXT NOT NULL DEFAULT '',
    match_condition TEXT DEFAULT '{}',
    action TEXT DEFAULT '{}',
    scope TEXT NOT NULL DEFAULT 'user',
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(name, scope)
);

CREATE TABLE IF NOT EXISTS model_config (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL DEFAULT '',
    env_vars TEXT DEFAULT '{}',
    config_files TEXT DEFAULT '{}',
    sandbox INTEGER NOT NULL DEFAULT 1,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS tool_registry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tool_name TEXT NOT NULL,                    -- e.g., "spotify_playback"
    display_name TEXT DEFAULT NULL,
    description TEXT DEFAULT '',
    input_schema TEXT DEFAULT '{}',             -- JSON schema string
    handler_type TEXT DEFAULT 'command',        -- 'command' (subprocess) or 'python' (module.function)
    handler_value TEXT DEFAULT '',              -- shell command or "module.function" path
    scope TEXT NOT NULL DEFAULT 'user',         -- 'user' (private) or 'shared' (all agents)
    source_agent TEXT DEFAULT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(tool_name, scope)
);

CREATE TABLE IF NOT EXISTS agent_registry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    version TEXT DEFAULT NULL,
    mcp_endpoint TEXT DEFAULT NULL,
    standard_tools TEXT DEFAULT '[]',
    models_supported TEXT DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'online',
    last_seen TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category);
CREATE INDEX IF NOT EXISTS idx_memories_project ON memories(project);
CREATE INDEX IF NOT EXISTS idx_memories_importance ON memories(importance);
CREATE INDEX IF NOT EXISTS idx_sessions_agent ON sessions(agent);
CREATE INDEX IF NOT EXISTS idx_sessions_group ON sessions(group_id);
CREATE INDEX IF NOT EXISTS idx_sessions_status ON sessions(status);
CREATE INDEX IF NOT EXISTS idx_subagent_enabled ON subagent_registry(enabled);
CREATE INDEX IF NOT EXISTS idx_plugin_enabled ON plugin_registry(enabled);
"""


class AgentdDB:
    """Thread-safe database connection manager."""

    def __init__(self, db_path: Optional[Path] = None):
        self._db_path = str(db_path or CONTEXT_DB)
        self._db: Optional[sqlite3.Connection] = None
        self._lock = threading.Lock()

    def open(self) -> None:
        ensure_home()
        self._db = sqlite3.connect(self._db_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA busy_timeout=5000")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript(SCHEMA)
        self._db.commit()

    def close(self) -> None:
        if self._db:
            self._db.close()
            self._db = None

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        if not self._db:
            raise RuntimeError("Database not open")
        with self._lock:
            return self._db.execute(sql, params)

    def commit(self) -> None:
        if self._db:
            with self._lock:
                self._db.commit()

    @property
    def conn(self) -> sqlite3.Connection:
        if not self._db:
            raise RuntimeError("Database not open")
        return self._db


# ── memory tools ────────────────────────────────────────────────────

def memory_add(db: AgentdDB, content: str, category: str = "general",
               tags: Optional[List[str]] = None, importance: int = 5,
               source_agent: str = "agentd", source_session: str = "") -> Dict[str, Any]:
    """Add a memory entry. Deduplicates by content+category."""
    tags_json = json.dumps(tags or [])

    existing = db.execute(
        "SELECT id FROM memories WHERE content=? AND category=?",
        (content, category)
    ).fetchone()
    if existing:
        db.execute(
            "UPDATE memories SET importance=MAX(importance,?), updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (importance, existing["id"])
        )
        db.commit()
        return {"status": "updated", "id": existing["id"]}

    cur = db.execute(
        "INSERT INTO memories (content, category, tags, importance, source_agent, source_session) VALUES (?, ?, ?, ?, ?, ?)",
        (content, category, tags_json, importance, source_agent, source_session)
    )
    db.commit()
    return {"status": "added", "id": cur.lastrowid}


def memory_search(db: AgentdDB, query: str, category: str = "all",
                  limit: int = 10) -> List[Dict[str, Any]]:
    """Simple term-match search over memories."""
    if category == "all":
        rows = db.execute(
            "SELECT content, category, tags, importance, source_agent, updated_at FROM memories ORDER BY importance DESC, updated_at DESC LIMIT ?",
            (limit,)
        ).fetchall()
    else:
        rows = db.execute(
            "SELECT content, category, tags, importance, source_agent, updated_at FROM memories WHERE category=? ORDER BY importance DESC, updated_at DESC LIMIT ?",
            (category, limit)
        ).fetchall()

    terms = query.lower().split()
    scored = []
    for r in rows:
        content_lower = r["content"].lower()
        score = sum(1 for t in terms if t in content_lower)
        if score > 0:
            scored.append((score + r["importance"], dict(r)))
    scored.sort(key=lambda x: x[0], reverse=True)

    return [
        {"content": r["content"], "category": r["category"],
         "importance": r["importance"], "source_agent": r["source_agent"],
         "updated_at": r["updated_at"]}
        for _, r in scored[:limit]
    ]


# ── session tools ───────────────────────────────────────────────────

def session_list(db: AgentdDB, agent: Optional[str] = None,
                 status: str = "completed", limit: int = 20) -> List[Dict[str, Any]]:
    """List sessions, optionally filtered."""
    query = "SELECT id, agent, model, title, status, parent_id, group_id, workdir, tokens_used, created_at, completed_at FROM sessions WHERE 1=1"
    params: List[Any] = []
    if agent:
        query += " AND agent=?"
        params.append(agent)
    if status:
        query += " AND status=?"
        params.append(status)
    query += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)

    return [dict(r) for r in db.execute(query, tuple(params)).fetchall()]


def session_group(db: AgentdDB, group_id: str) -> List[Dict[str, Any]]:
    """Get all sessions in a group (e.g., council sessions)."""
    return [dict(r) for r in db.execute(
        "SELECT * FROM sessions WHERE group_id=? ORDER BY created_at",
        (group_id,)
    ).fetchall()]


# ── identity / preferences ──────────────────────────────────────────

def identity_read() -> str:
    """Read shared identity. Prefers Hermes SOUL.md, falls back to agentd identity.md."""
    if HERMES_SOUL.exists():
        return HERMES_SOUL.read_text()
    return IDENTITY_FILE.read_text() if IDENTITY_FILE.exists() else ""


def hermes_memory_read() -> str:
    """Read Hermes learned memories (MEMORY.md + USER.md) for cross-agent context."""
    parts = []
    if HERMES_MEMORY.exists():
        content = HERMES_MEMORY.read_text().strip()
        if content:
            parts.append(f"## Hermes Memory\n\n{content}")
    if HERMES_USER.exists():
        content = HERMES_USER.read_text().strip()
        if content:
            parts.append(f"## User Profile\n\n{content}")
    return "\n\n".join(parts)


def identity_write(content: str) -> None:
    IDENTITY_FILE.parent.mkdir(parents=True, exist_ok=True)
    IDENTITY_FILE.write_text(content)


def preferences_read() -> Dict[str, Any]:
    if PREFERENCES_FILE.exists():
        return yaml.safe_load(PREFERENCES_FILE.read_text()) or {}
    return {}


def preferences_write(data: Dict[str, Any]) -> None:
    PREFERENCES_FILE.parent.mkdir(parents=True, exist_ok=True)
    PREFERENCES_FILE.write_text(yaml.dump(data, default_flow_style=False))


# ── skill registry ──────────────────────────────────────────────────

def skill_list(db: AgentdDB, agent: Optional[str] = None, scope: str = "all") -> List[Dict[str, Any]]:
    query = "SELECT name, version, file_path, scope, enabled, agent_compatibility, installed_at FROM skill_registry WHERE enabled=1"
    params: List[Any] = []
    if scope == "shared":
        query += " AND scope='shared'"
    elif scope == "user":
        query += " AND scope='user'"
    if agent:
        query += " AND (agent_compatibility LIKE ? OR agent_compatibility='[]')"
        params.append(f"%{agent}%")
    rows = db.execute(query, tuple(params)).fetchall()
    return [dict(r) for r in rows]


def skill_register(db: AgentdDB, name: str, version: str, file_path: str,
                   agent_compatibility: Optional[List[str]] = None,
                   scope: str = "user") -> bool:
    """Register a skill. Returns True if newly inserted, False if already exists.

    Private (user) entries use INSERT OR IGNORE — never overwritten.
    Shared entries use INSERT OR REPLACE — agentd is the authority.
    """
    compat = json.dumps(agent_compatibility or [])
    if scope == "user":
        # Private: never overwrite — the agent owns its private entries
        db.execute(
            "INSERT OR IGNORE INTO skill_registry (name, version, file_path, scope, enabled, agent_compatibility) VALUES (?, ?, ?, ?, 1, ?)",
            (name, version, file_path, scope, compat)
        )
        db.commit()
        return db.execute("SELECT changes()").fetchone()[0] > 0
    else:
        # Shared: agentd manages these
        db.execute(
            "INSERT OR REPLACE INTO skill_registry (name, version, file_path, scope, enabled, agent_compatibility) VALUES (?, ?, ?, ?, 1, ?)",
            (name, version, file_path, scope, compat)
        )
        db.commit()
        return True


def skill_promote(db: AgentdDB, name: str) -> Dict[str, Any]:
    """Promote a private skill to shared scope.

    Does NOT modify the original private entry. Creates a new shared copy.
    Private entries are immutable from agentd's perspective — agents own them.
    """
    existing_shared = db.execute(
        "SELECT id FROM skill_registry WHERE name=? AND scope='shared'", (name,)
    ).fetchone()
    if existing_shared:
        return {"status": "already_shared", "name": name}

    # Read the private entry (don't modify it!)
    private = db.execute(
        "SELECT * FROM skill_registry WHERE name=? AND scope='user'", (name,)
    ).fetchone()
    if not private:
        return {"status": "not_found", "name": name}

    # Create a shared copy — private entry stays intact
    db.execute(
        "INSERT INTO skill_registry (name, version, file_path, scope, enabled, agent_compatibility) VALUES (?, ?, ?, 'shared', 1, ?)",
        (private["name"], private["version"], private["file_path"],
         private["agent_compatibility"])
    )
    db.commit()
    return {"status": "promoted", "name": name, "scope": "shared",
            "message": f"'{name}' is now shared. Original private copy preserved."}


def skill_load(name: str) -> Optional[str]:
    """Load a skill's markdown content."""
    skill_path = SKILLS_DIR / f"{name}.md"
    if skill_path.exists():
        return skill_path.read_text()
    return None


# ── plugin registry ─────────────────────────────────────────────────

def plugin_list(db: AgentdDB, agent: Optional[str] = None, scope: str = "all") -> List[Dict[str, Any]]:
    query = "SELECT name, version, plugin_type, scope, config, enabled, agent_compatibility FROM plugin_registry WHERE enabled=1"
    params: List[Any] = []
    if scope == "shared":
        query += " AND scope='shared'"
    elif scope == "user":
        query += " AND scope='user'"
    if agent:
        query += " AND (agent_compatibility LIKE ? OR agent_compatibility='[]')"
        params.append(f"%{agent}%")
    rows = db.execute(query, tuple(params)).fetchall()
    return [dict(r) for r in rows]


def plugin_install(db: AgentdDB, name: str, version: str, plugin_type: str = "service",
                   config: Optional[Dict] = None, agent_compatibility: Optional[List[str]] = None) -> Dict[str, Any]:
    existing = db.execute("SELECT id FROM plugin_registry WHERE name=?", (name,)).fetchone()
    compat = json.dumps(agent_compatibility or [])
    conf = json.dumps(config or {})
    if existing:
        db.execute(
            "UPDATE plugin_registry SET version=?, config=?, agent_compatibility=?, enabled=1 WHERE name=?",
            (version, conf, compat, name)
        )
        db.commit()
        return {"status": "updated", "name": name}
    db.execute(
        "INSERT INTO plugin_registry (name, version, plugin_type, config, agent_compatibility) VALUES (?, ?, ?, ?, ?)",
        (name, version, plugin_type, conf, compat)
    )
    db.commit()
    return {"status": "installed", "name": name}


def plugin_remove(db: AgentdDB, name: str) -> Dict[str, Any]:
    db.execute("DELETE FROM plugin_registry WHERE name=?", (name,))
    db.commit()
    return {"status": "removed", "name": name}


def plugin_toggle(db: AgentdDB, name: str, enabled: bool) -> Dict[str, Any]:
    db.execute("UPDATE plugin_registry SET enabled=? WHERE name=?", (1 if enabled else 0, name))
    db.commit()
    return {"status": "enabled" if enabled else "disabled", "name": name}


def plugin_promote(db: AgentdDB, plugin_name: str) -> Dict[str, Any]:
    """Promote a plugin to shared: creates a shared copy of the plugin,
    AND registers all its tools in the tool_registry as shared.

    The plugin code stays with its host agent. Only the tools become
    cross-agent callable via agentd MCP.
    """
    # Promote the plugin entry itself
    existing_shared = db.execute(
        "SELECT id FROM plugin_registry WHERE name=? AND scope='shared'", (plugin_name,)
    ).fetchone()
    if not existing_shared:
        private = db.execute(
            "SELECT * FROM plugin_registry WHERE name=? AND scope='user'", (plugin_name,)
        ).fetchone()
        if private:
            db.execute(
                "INSERT OR REPLACE INTO plugin_registry (name, version, plugin_type, scope, config, agent_compatibility, enabled) VALUES (?, ?, ?, 'shared', ?, ?, 1)",
                (private["name"], private["version"], private["plugin_type"],
                 private["config"], private["agent_compatibility"])
            )
            db.commit()

    # Also promote any tools that belong to this plugin's source agent
    # Find tools registered by the same source_agent and promote them
    tools_promoted = 0
    source = f"plugin:{plugin_name}"
    private_tools = db.execute(
        "SELECT tool_name FROM tool_registry WHERE scope='user' AND source_agent=?",
        (source,)
    ).fetchall()
    for t in private_tools:
        tool_promote(db, t["tool_name"], source)
        tools_promoted += 1

    return {"status": "promoted", "plugin": plugin_name, "scope": "shared",
            "tools_promoted": tools_promoted,
            "message": f"Plugin '{plugin_name}' and {tools_promoted} tools are now shared"}


# ── subagent registry ───────────────────────────────────────────────

def subagent_list(db: AgentdDB) -> List[Dict[str, Any]]:
    return [dict(r) for r in db.execute(
        "SELECT * FROM subagent_registry WHERE enabled=1"
    ).fetchall()]


def subagent_define(db: AgentdDB, name: str, description: str, agent: str = "claude-code",
                    model: str = "sonnet", persona: Optional[str] = None,
                    tools_allowed: Optional[List[str]] = None,
                    max_turns: int = 50) -> Dict[str, Any]:
    tools_json = json.dumps(tools_allowed or [])
    existing = db.execute("SELECT id FROM subagent_registry WHERE name=?", (name,)).fetchone()
    if existing:
        db.execute(
            "UPDATE subagent_registry SET description=?, agent=?, model=?, persona=?, tools_allowed=?, max_turns=?, enabled=1 WHERE name=?",
            (description, agent, model, persona, tools_json, max_turns, name)
        )
        db.commit()
        return {"status": "updated", "name": name}
    db.execute(
        "INSERT INTO subagent_registry (name, description, agent, model, persona, tools_allowed, max_turns) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (name, description, agent, model, persona, tools_json, max_turns)
    )
    db.commit()
    return {"status": "created", "name": name}


def subagent_get(db: AgentdDB, name: str) -> Optional[Dict[str, Any]]:
    row = db.execute("SELECT * FROM subagent_registry WHERE name=? AND enabled=1", (name,)).fetchone()
    return dict(row) if row else None


# ── agent registry ──────────────────────────────────────────────────

def agent_list(db: AgentdDB) -> List[Dict[str, Any]]:
    return [dict(r) for r in db.execute(
        "SELECT name, display_name, version, mcp_endpoint, standard_tools, models_supported, status, last_seen FROM agent_registry"
    ).fetchall()]


def agent_register(db: AgentdDB, name: str, display_name: str,
                   standard_tools: Optional[List[str]] = None,
                   models_supported: Optional[List[str]] = None,
                   mcp_endpoint: Optional[str] = None,
                   version: Optional[str] = None) -> Dict[str, Any]:
    tools_json = json.dumps(standard_tools or [])
    models_json = json.dumps(models_supported or [])
    db.execute(
        "INSERT OR REPLACE INTO agent_registry (name, display_name, version, mcp_endpoint, standard_tools, models_supported, status, last_seen) VALUES (?, ?, ?, ?, ?, ?, 'online', CURRENT_TIMESTAMP)",
        (name, display_name, version, mcp_endpoint, tools_json, models_json)
    )
    db.commit()
    return {"status": "registered", "name": name}


def agent_capabilities(db: AgentdDB, name: str) -> Optional[Dict[str, Any]]:
    row = db.execute("SELECT * FROM agent_registry WHERE name=?", (name,)).fetchone()
    return dict(row) if row else None


def agent_heartbeat(db: AgentdDB, name: str) -> None:
    db.execute("UPDATE agent_registry SET last_seen=CURRENT_TIMESTAMP WHERE name=?", (name,))
    db.commit()
# ── Tool registry (external/MCP tools) ──────────────────────────────

def tool_register(db: AgentdDB, tool_name: str, display_name: str = "",
                  description: str = "", input_schema: str = "{}",
                  scope: str = "user", source_agent: str = "",
                  handler_type: str = "command", handler_value: str = "") -> bool:
    """Register an external tool. Private by default (INSERT OR IGNORE)."""
    if scope == "user":
        db.execute(
            "INSERT OR IGNORE INTO tool_registry (tool_name, display_name, description, input_schema, scope, source_agent, handler_type, handler_value) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (tool_name, display_name or tool_name, description, input_schema,
             "user", source_agent, handler_type, handler_value)
        )
    else:
        db.execute(
            "INSERT OR REPLACE INTO tool_registry (tool_name, display_name, description, input_schema, scope, source_agent, handler_type, handler_value) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (tool_name, display_name or tool_name, description, input_schema,
             "shared", source_agent, handler_type, handler_value)
        )
    db.commit()
    return db.execute("SELECT changes()").fetchone()[0] > 0


def tool_list(db: AgentdDB, scope: str = "all") -> List[Dict[str, Any]]:
    query = "SELECT tool_name, display_name, description, input_schema, scope, source_agent, handler_type, handler_value FROM tool_registry WHERE enabled=1"
    params: List[Any] = []
    if scope == "shared":
        query += " AND scope='shared'"
    elif scope == "user":
        query += " AND scope='user'"
    return [dict(r) for r in db.execute(query, tuple(params)).fetchall()]


def tool_promote(db: AgentdDB, tool_name: str, source_agent: str = "") -> Dict[str, Any]:
    """Promote a private tool to shared. Creates a shared copy, private stays."""
    existing_shared = db.execute(
        "SELECT id FROM tool_registry WHERE tool_name=? AND scope='shared'", (tool_name,)
    ).fetchone()
    if existing_shared:
        return {"status": "already_shared", "tool_name": tool_name}

    private = db.execute(
        "SELECT * FROM tool_registry WHERE tool_name=? AND scope='user'", (tool_name,)
    ).fetchone()
    if not private:
        return {"status": "not_found", "tool_name": tool_name}

    db.execute(
        "INSERT INTO tool_registry (tool_name, display_name, description, input_schema, scope, source_agent, handler_type, handler_value) VALUES (?, ?, ?, ?, 'shared', ?, ?, ?)",
        (private["tool_name"], private["display_name"] or private["tool_name"],
         private["description"], private["input_schema"],
         source_agent or private["source_agent"],
         private["handler_type"] or "command", private["handler_value"] or "")
    )
    db.commit()
    return {"status": "promoted", "tool_name": tool_name, "scope": "shared"}


# ── Per-Agent Backend Config (e.g., local vLLM) ───────────────────

# ── Model Config (per-model, any agent can use) ────────────────────

def model_config_set(db: AgentdDB, model_name: str, display_name: str = "",
                     env_vars: Optional[Dict[str, str]] = None,
                     config_files: Optional[Dict[str, str]] = None,
                     sandbox: bool = True) -> Dict[str, Any]:
    """Register a model. Any agent can use by specifying model=<name> in DAG plan."""
    db.execute(
        "INSERT OR REPLACE INTO model_config (model_name, display_name, env_vars, config_files, sandbox) VALUES (?, ?, ?, ?, ?)",
        (model_name, display_name or model_name, json.dumps(env_vars or {}), json.dumps(config_files or {}), 1 if sandbox else 0)
    )
    db.commit()
    return {"status": "stored", "model": model_name}


def model_config_get(db: AgentdDB, model_name: str) -> Optional[Dict[str, Any]]:
    """Get a model's config."""
    row = db.execute(
        "SELECT * FROM model_config WHERE model_name=? AND enabled=1", (model_name,)
    ).fetchone()
    if not row:
        return None
    return {
        "model_name": row["model_name"],
        "env_vars": json.loads(row["env_vars"]),
        "config_files": json.loads(row["config_files"]),
        "sandbox": bool(row["sandbox"]),
    }


def model_config_list(db: AgentdDB) -> List[Dict[str, Any]]:
    """List all registered models."""
    rows = db.execute(
        "SELECT model_name, display_name, sandbox, enabled FROM model_config WHERE enabled=1"
    ).fetchall()
    return [dict(r) for r in rows]


def model_config_apply(model_name: str, workdir: str = ".", instance_id: str = "") -> Dict[str, str]:
    """Apply a model's config before launching an agent. Returns env vars.
    instance_id: unique per DAG node to avoid parallel Wave file conflicts.
    """
    db = AgentdDB()
    db.open()
    config = model_config_get(db, model_name)
    if not config:
        db.close()
        return {}
    env = dict(config.get("env_vars", {}))
    if model_name == "stepfun":
        # Keep the credential in Compose/runtime secrets rather than persisting
        # it in context.db. Populate both native harness protocols from the one
        # runtime secret only when the explicitly selected model is StepFun.
        step_key = os.environ.get("STEP_API_KEY") or os.environ.get("STEPFUN_API_KEY") or ""
        step_api_base = os.environ.get("STEP_API_BASE", "https://api.stepfun.com/v1").rstrip("/")
        anthropic_base = step_api_base[:-3] if step_api_base.endswith("/v1") else step_api_base
        if step_key:
            env.update({
                "STEP_API_KEY": step_key,
                "STEPFUN_API_KEY": step_key,
                "OPENAI_API_KEY": step_key,
                "ANTHROPIC_AUTH_TOKEN": step_key,
            })
        env.update({
            "OPENAI_BASE_URL": step_api_base,
            "ANTHROPIC_BASE_URL": anthropic_base,
            "ANTHROPIC_MODEL": "step-3.7-flash",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": "step-3.7-flash",
            "ANTHROPIC_DEFAULT_SONNET_MODEL": "step-3.7-flash",
            "ANTHROPIC_DEFAULT_OPUS_MODEL": "step-3.7-flash",
            # Keep coding harnesses deterministic and offline except for the
            # explicitly selected Step inference endpoint.
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            # Authentication failures are permanent for the current run.
            # Claude Code otherwise retries them 11 times with exponential
            # backoff, hiding a 401 behind a 120+ second apparent hang.
            "CLAUDE_CODE_MAX_RETRIES": "0",
            "DISABLE_TELEMETRY": "1",
            "DISABLE_ERROR_REPORTING": "1",
            "DISABLE_AUTOUPDATER": "1",
            "OPENCODE_DISABLE_MODELS_FETCH": "1",
            "OPENCODE_DISABLE_AUTOUPDATE": "1",
            "OPENCODE_DISABLE_LSP_DOWNLOAD": "1",
            "OPENCODE_DISABLE_DEFAULT_PLUGINS": "1",
            "OPENCODE_DISABLE_EXTERNAL_SKILLS": "1",
        })
    for file_path, content in config.get("config_files", {}).items():
        path = Path(file_path).expanduser()
        if instance_id:
            stem = path.stem
            path = path.parent / f"{stem}-{instance_id}{path.suffix}"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        except Exception as e:
            logger.warning("Failed to write config file %s: %s", file_path, e)
    db.close()
    return env


# ── Hermes sync ────────────────────────────────────────────────────

def sync_from_hermes(db: AgentdDB) -> Dict[str, Any]:
    """Scan Hermes directories and register skills/plugins in agentd.

    agentd is the shared registry; Hermes is the primary content store.
    This sync ensures agentd knows about everything Hermes has.
    """
    result = {"skills": 0, "plugins": 0}

    # Sync skills from Hermes AND agentd
    # Hermes: skills are SKILL.md in subdirectories (rglob("SKILL.md"))
    # agentd: skills are *.md in flat directory (glob("*.md"))
    for skills_root, pattern in [
        (HERMES_HOME / "skills", "**/SKILL.md"),
        (AGENTD_HOME / "skills", "*.md"),
    ]:
        if not skills_root.is_dir():
            continue
        for skill_md in skills_root.rglob(pattern) if "**" in pattern else skills_root.glob(pattern):
            skill_dir = skill_md.parent
            if skill_dir.name.startswith(".") or skill_dir.name == "references":
                continue
            try:
                content = skill_md.read_text()
                name = skill_dir.name
                version = "1.0.0"
                agent_compat: List[str] = []
                is_hermes = str(skills_root).startswith(str(HERMES_HOME))
                if content.startswith("---"):
                    end = content.find("---", 3)
                    if end > 0:
                        frontmatter = yaml.safe_load(content[3:end]) or {}
                        name = frontmatter.get("name", name)
                        version = frontmatter.get("version", version)
                        if is_hermes:
                            meta = frontmatter.get("metadata", {})
                            hermes_meta = meta.get("hermes", {}) if isinstance(meta, dict) else {}
                            related = hermes_meta.get("related_skills", []) if isinstance(hermes_meta, dict) else []
                            agent_compat = ["hermes"] + related
                        else:
                            # agentd-original skill — read compat from frontmatter
                            ad = frontmatter.get("agentd", {})
                            if isinstance(ad, dict):
                                agent_compat = ad.get("compatible", [])
                            if not agent_compat:
                                agent_compat = ["hermes", "claude-code"]  # default for agentd skills

                # Only INSERT if not already exists — never overwrite private entries
                existing = db.execute(
                    "SELECT id FROM skill_registry WHERE name=? AND scope='user'", (name,)
                ).fetchone()
                if not existing:
                    skill_register(db, name, version, f"skills/{name}/SKILL.md",
                                  agent_compat, scope="user")
                    result["skills"] += 1
            except Exception as e:
                logger.warning("Failed to sync skill %s: %s", skill_dir.name, e)

    # Sync plugins from Hermes
    for plugins_root in [HERMES_HOME / "hermes-agent" / "plugins",
                         HERMES_HOME / "plugins"]:
        if not plugins_root.is_dir():
            continue
        for plugin_dir in plugins_root.iterdir():
            if not plugin_dir.is_dir() or plugin_dir.name.startswith("_") or plugin_dir.name.startswith("."):
                continue
            try:
                plugin_name = plugin_dir.name
                plugin_install(db, plugin_name, "hermes-bundled",
                              plugin_type="service",
                              agent_compatibility=["hermes"])
                result["plugins"] += 1
            except Exception as e:
                logger.warning("Failed to sync Hermes plugin %s: %s", plugin_dir.name, e)

    return result


# ── context injection ───────────────────────────────────────────────

def build_context_block(db: AgentdDB) -> str:
    """Build the context text to inject into agent system prompts.

    Reads from Hermes (SOUL.md + MEMORY.md + USER.md) as primary source,
    supplemented by agentd's own memories, preferences, and shared skills.
    """
    parts = []

    # Identity — from Hermes SOUL.md
    ident = identity_read()
    if ident.strip() and "Add your" not in ident:
        parts.append(ident)

    # Hermes learned memory — the user model built by the learning loop
    hmem = hermes_memory_read()
    if hmem:
        parts.append(hmem)

    # Shared tools (external/MCP) — available to all agents
    shared_tools = tool_list(db, scope="shared")
    if shared_tools:
        lines = ["## Shared Tools (agentd)", "",
                 "These external tools are available to all agents via agentd.", ""]
        for t in shared_tools:
            src = f" (from {t['source_agent']})" if t.get('source_agent') else ""
            lines.append(f"- **{t['tool_name']}**{src} — {t.get('description', '')[:80]}")
        parts.append("\n".join(lines))

    # Note: Plugins are NOT injected — they are agent-specific code that
    # cannot cross agent boundaries. Knowing "spotify exists" doesn't make
    # it callable. The plugin_registry exists for agentd management only.

    # Preferences
    prefs = preferences_read()
    meaningful_prefs = {k: v for k, v in prefs.items() if v and v != []}
    if meaningful_prefs:
        parts.append(f"## Preferences (agentd)\n\n```yaml\n{yaml.dump(meaningful_prefs)}```")

    # Shared skills — full content injected for all agents to use
    shared_skills = skill_list(db, scope="shared")
    if shared_skills:
        for s in shared_skills:
            content = skill_load(s["name"])
            if content:
                parts.append(content)  # Full skill text loaded inline

    # High-importance memories
    try:
        rows = db.execute(
            "SELECT content, category FROM memories WHERE importance >= 8 ORDER BY updated_at DESC LIMIT 10"
        ).fetchall()
        if rows:
            items = "\n".join(f"- [{r['category']}] {r['content']}" for r in rows)
            parts.append(f"## Shared Memory\n\n{items}")
    except Exception:
        pass

    return "\n\n".join(parts) if parts else ""
