---
name: dag-orchestrator
description: "Declarative task graph execution. Turn a plan into a DAG, execute with topological ordering and parallel waves, track progress, retry on failure."
version: 1.0.0
author: agentd
license: MIT
agentd:
  tools_required:
    - agentd_dag_create
    - agentd_dag_execute
    - agentd_dag_status
    - agentd_dag_from_plan
    - agent/run
    - agent/poll
  compatible:
    - hermes
    - claude-code
---

# DAG Orchestrator

Turn a creative plan into deterministic execution. After Debby or Council produces a plan, DAG Orchestrator executes it with parallelism, dependency management, and failure handling.

## When to Use

- After a brainstorm or council session — execute the resulting plan
- Any multi-step implementation that has dependencies between tasks
- Batch work: "implement these 10 features, tests depend on implementation"

## Concepts

### DAG (Directed Acyclic Graph)
```
t1 (Design schema) ──→ t2 (Backend) ──→ t4 (Integration tests)
                   ──→ t3 (Frontend)
                             t2 ──→ t5 (README)
```

### Waves
```
Wave 1: [t1]                    ← no dependencies
Wave 2: [t2, t3]                ← both depend on t1 (parallel)
Wave 3: [t4, t5]                ← t4 needs t2+t3, t5 needs t2 (parallel)
```

### Failure Behavior
- Node fails → retries up to `max_retries` times
- All retries exhausted → node marked `failed`
- All downstream nodes of a failed node → marked `skipped`
- Other parallel nodes continue unaffected

## Procedure

### Step 1: Create the DAG

```
Use agentd_dag_create with the task graph:

{
  "dag_id": "blog-implementation-20260714",
  "tasks": [
    {
      "id": "t1",
      "description": "Design REST API schema for blog: posts, tags, comments. Output OpenAPI spec.",
      "agent": "claude-code",
      "model": "opus"
    },
    {
      "id": "t2",
      "description": "Implement Fastify backend with SQLite. Routes: CRUD posts, tags, comments. Auth middleware.",
      "agent": "codex",
      "model": "sonnet",
      "depends_on": ["t1"]
    },
    {
      "id": "t3",
      "description": "Build Handlebars templates: post list, post detail, tag page. Responsive CSS.",
      "agent": "codex",
      "model": "sonnet",
      "depends_on": ["t1"]
    },
    {
      "id": "t4",
      "description": "Write integration tests: API endpoints, auth flow, error cases. Use supertest + jest.",
      "agent": "opencode",
      "model": "sonnet",
      "depends_on": ["t2", "t3"]
    },
    {
      "id": "t5",
      "description": "Write README.md with setup instructions, API docs link, deployment guide.",
      "agent": "claude-code",
      "model": "haiku",
      "depends_on": ["t2"]
    }
  ],
  "workdir": "/workspace/project"
}
```

### Step 2: Execute

```
agentd_dag_execute({ "dag_id": "blog-implementation-20260714" })
```

The engine:
1. Topologically sorts tasks
2. Runs Wave 1 (t1) → waits for completion
3. Runs Wave 2 (t2, t3 in parallel) → waits for all
4. Runs Wave 3 (t4, t5 in parallel) → waits for all
5. Returns complete results

### Step 3: Monitor (optionally)

```
agentd_dag_status({ "dag_id": "blog-implementation-20260714" })

Returns:
{
  "dag_id": "blog-implementation-20260714",
  "summary": {
    "wave": 2,
    "total": 5,
    "completed": 3,
    "failed": 0,
    "pending": 1,
    "running": 1,
    "nodes": {
      "t1": {"status": "completed", "agent": "claude-code", "attempts": 1},
      "t2": {"status": "completed", "agent": "codex", "attempts": 1},
      "t3": {"status": "running", "agent": "codex", "attempts": 1},
      "t4": {"status": "pending"},
      "t5": {"status": "pending"}
    }
  }
}
```

### Step 4: Handle Results

```
On success: all nodes completed or skipped
  → agentd_memory_add each node's output as relevant context
  → Proceed to next phase (or report completion)

On partial failure: some nodes failed
  → Review failed node errors
  → Fix the issue (update task description, fix environment)
  → Re-run only the failed subgraph:
      agentd_dag_create + agentd_dag_execute with retry subset

On total failure: all entry nodes failed
  → Something fundamental is wrong (misconfigured agent, wrong workdir)
  → Debug and restart from scratch
```

## Quick Start via Plan Parsing

For simple plans, skip the JSON and use structured text:

```
agentd_dag_from_plan({
  "dag_id": "blog-v1",
  "plan": "
    t1: \"Design API schema\" agent: claude-code model: opus
    t2: \"Implement backend\" depends_on: [t1] agent: codex
    t3: \"Build frontend\" depends_on: [t1] agent: codex
    t4: \"Write tests\" depends_on: [t2, t3]
    t5: \"Write docs\" depends_on: [t2]
  ",
  "default_agent": "claude-code",
  "default_model": "sonnet",
  "workdir": "."
})

→ agentd_dag_execute({ "dag_id": "blog-v1" })
```

## Integration with Debby/Council

```
1. Debby brainstorm produces a recommended approach
2. LLM turns the approach into a task plan
3. Plan is fed to agentd_dag_from_plan (or agentd_dag_create)
4. agentd_dag_execute executes
5. Results aggregated → memory persisted

This is the complete creative→execution pipeline.
```

## Tips

- **Task granularity**: one task = one agent session. Too small = overhead. Too large = monolithic.
- **Dependency granularity**: only real dependencies. Don't over-constrain (t5 depends on t2, not t1).
- **Agent selection**: frontend → codex (better at React/HTML), backend → claude-code (better at systems), tests → opencode (fine for standard patterns)
- **Model selection**: design/architecture → opus (max reasoning), implementation → sonnet (good enough), docs → haiku (cheap)
- **max_retries=1 is a good default** — most failures are environmental (wrong path, missing dep), not code bugs
- **Trace with group_id**: all nodes get tagged with the dag_id, so sessions can be traced later
