---
name: debby-brainstorm
description: "Dual-agent brainstorming with mutual critique. Two agents tackle the same question independently, then cross-review each other's work, and finally synthesize the best ideas into one coherent proposal."
version: 1.0.0
author: agentd
license: MIT
agentd:
  tools_required:
    - agent/run
    - agent/poll
    - agent/result
    - memory/search
    - memory/add
  min_agents: 2
  compatible:
    - hermes
    - claude-code
---

# Debby Brainstorm

Dual-brain creative brainstorming pattern. Inspired by Omnigent's Debby, adapted for agentd's cross-agent standard.

Two agents approach the same question from different angles, then critique each other. This breaks single-model confirmation bias and surfaces ideas neither would have found alone.

## When to Use

- Creative design problems (architecture, UX, naming)
- Strategic decisions with no clear right answer
- Any situation where you'd want a second opinion
- Evaluating trade-offs between multiple valid approaches

## Procedure

### Step 1: Setup

```
1. Search shared memory for relevant context:
   → agentd_memory_search(query=<topic>, category="all", limit=10)

2. Load project rules if applicable:
   → read ~/.agentd/projects/<name>/rules.md
```

### Step 2: Parallel Brainstorm (Round 1)

```
Launch TWO agents simultaneously with the SAME question but DIFFERENT personas:

Agent A (creative/optimist persona):
  agent/run({
    task: "Generate creative solutions for: <question>.
           Be bold. Think outside the box. Don't filter yourself.
           Output: numbered list of ideas with brief rationale for each.",
    agent: "claude-code",
    model: "opus",
    persona: "creative"
  })

Agent B (critical/pragmatist persona):
  agent/run({
    task: "Generate practical solutions for: <question>.
           Be realistic. Focus on what's achievable and maintainable.
           Output: numbered list of ideas with implementation considerations.",
    agent: "claude-code",
    model: "sonnet",
    persona: "pragmatist"
  })

Wait for BOTH to complete: agent/poll each until status="completed".
```

### Step 3: Cross-Review (Round 2)

```
Show each agent the OTHER's output and ask for critique:

Agent A reviews B's work:
  agent/run({
    task: "Review this solution and provide critique.
           Your own ideas were: <Agent A's output>
           The other agent proposed: <Agent B's output>

           1. What's valuable in their approach?
           2. What did they miss?
           3. How could their best ideas improve your own?
           4. Is there a way to combine both approaches?",
    agent: "claude-code",
    model: "opus",
    persona: "critic"
  })

Agent B reviews A's work:
  agent/run({
    task: "Review this solution and provide critique.
           Your own ideas were: <Agent B's output>
           The other agent proposed: <Agent A's output>

           1. What's valuable in their approach?
           2. What did they miss?
           3. What weaknesses exist in your own proposal?
           4. What would a hybrid approach look like?",
    agent: "claude-code",
    model: "sonnet",
    persona: "critic"
  })

Wait for BOTH to complete.
```

### Step 4: Synthesize (Round 3)

```
One final agent reads everything and produces the unified proposal:

  agent/run({
    task: "Synthesize the best ideas from a two-agent brainstorm.

           AGENT A (creative) proposed:
           <Agent A's original ideas>

           AGENT B (pragmatist) proposed:
           <Agent B's original ideas>

           A REVIEWING B:
           <Agent A's critique>

           B REVIEWING A:
           <Agent B's critique>

           Produce:
           1. **Recommended Approach** — the single best path forward
           2. **Key Insights** — what the dual-brain process revealed
           3. **Alternative** — a viable second option
           4. **Risks & Mitigations** — what could go wrong and how to handle it",
    agent: "claude-code",
    model: "opus",
    persona: "synthesizer"
  })

Wait for completion. This is the final output.
```

### Step 5: Persist

```
Save key insights to shared memory:
  → agentd_memory_add(
      content="Brainstorm result for '<question>': <key insight>",
      category="lesson",
      importance=7
    )

Save full result to project context if applicable.
```

## Output Format

The final synthesis should be presented as:

```
# Debby Brainstorm: <Question>

## Recommended Approach
<Clear, actionable recommendation>

## Key Insights from Dual-Brain Process
- <Insight from the creative/pragmatist tension>
- <Insight from the mutual critique>

## Alternative Approach
<Second option>

## Risks & Mitigations
| Risk | Mitigation |
|------|------------|
| ...  | ...        |
```

## Tips

- **Different models** produce better results than same-model-different-persona
- **Give the creative agent the stronger model** — it's easier for a pragmatist to rein in than to generate
- **Keep the question focused** — one decision at a time, not "design my whole app"
- **Don't skip Round 2** — the cross-review is where the magic happens
- **Persist insights** — next brainstorm benefits from what this one learned
