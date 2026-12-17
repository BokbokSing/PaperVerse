---
name: council
description: "Multi-agent council deliberation. N agents independently analyze, cross-review, debate, and converge on consensus. Supports voting, weighting, and unstructured deliberation."
version: 1.0.0
author: agentd
license: MIT
agentd:
  tools_required:
    - agent/run
    - agent/poll
    - agent/result
  min_agents: 3
  compatible:
    - hermes
    - claude-code
    - codex
---

# Council

Multi-agent deliberation protocol. A council of agents analyzes a question independently, cross-reviews each other's work, debates differences, and converges on a consensus recommendation.

Unlike Debby (dual-brain, creative focus), Council is for decisions where thoroughness and consensus matter more than creativity: security reviews, architecture decisions, risk assessments.

## When to Use

Decisions with significant consequences where multiple perspectives are valuable:
- Security architecture reviews
- Database schema or API contract decisions
- Risk/benefit analysis of competing approaches
- Any "measure twice, cut once" situation

## Council Composition

Select 3-5 agents with complementary expertise:

| Role | Persona | Typical Agent | Model | Purpose |
|------|---------|---------------|-------|---------|
| Architect | systems thinker | claude-code | opus | Broad design perspective |
| Security | adversarial mindset | claude-code | opus | Attack surface analysis |
| Pragmatist | implementation focus | codex | sonnet | Feasibility, timelines |
| Domain Expert | field-specific knowledge | claude-code | sonnet | Context-aware review |
| Synthesizer | consensus builder | claude-code | opus | Final recommendation |

Minimum 3 members; 4-5 for high-stakes decisions.

## Procedure

### Step 1: Briefing

```
1. Search shared memory for context:
   → memory/search(query=<topic>, limit=15)

2. Prepare the briefing document with:
   - The decision to make
   - Constraints and requirements
   - Relevant history
   - Success criteria
```

### Step 2: Independent Analysis (Round 1)

```
Launch ALL council members simultaneously:

For each council member:
  agent/run({
    task: "COUNCIL BRIEFING:
           Decision: <question>
           Constraints: <constraints>
           Your role: <role description>

           Deliver:
           1. Your analysis (what's important, what's at stake)
           2. Your recommendation (specific, actionable)
           3. Your rationale (why this over alternatives)
           4. Risks you see (what could go wrong)",
    agent: <member's agent>,
    model: <member's model>,
    persona: <member's persona>
  })

Wait for ALL to complete (agent/poll loop).
```

### Step 3: Cross-Review (Round 2)

```
For each council member, show them ALL other members' analyses
and ask them to critique:

  agent/run({
    task: "COUNCIL REVIEW — You are <role>.
           Re-read your analysis: <your Round 1 output>

           Now review each colleague's analysis:

           <Member B's analysis>
           <Member C's analysis>
           <Member D's analysis>

           For each:
           1. What did they see that you missed?
           2. What risks did they underestimate?
           3. Where do you agree strongly?
           4. Where do you disagree?

           Then:
           5. Revised recommendation (after reading all perspectives)
           6. Remaining points of disagreement",
    agent: <member's agent>,
    model: <member's model>,
    persona: <member's persona>
  })

Wait for ALL to complete.
```

### Step 4: Convergence (Round 3)

```
One synthesizer agent reads ALL Round 1 analyses + ALL Round 2 critiques
and produces the final council recommendation:

  agent/run({
    task: "COUNCIL SYNTHESIS — You are the council chair.

           All Round 1 analyses:
           <All members' Round 1 output>

           All Round 2 critiques:
           <All members' Round 2 output>

           Produce the final council report:

           1. **Consensus Recommendation** — what the council agrees on
           2. **Dissenting Views** — where members disagreed and why
           3. **Risk Register** — all identified risks, ordered by severity
           4. **Decision Matrix** — options vs criteria, scored
           5. **Implementation Path** — concrete next steps
           6. **Open Questions** — what needs further investigation",
    agent: "claude-code",
    model: "opus",
    persona: "synthesizer"
  })

Wait for completion.
```

### Step 5: Archive

```
1. Save council report to project context:
   → io/write(path="projects/<name>/council-<date>-<slug>.md", content=<report>)

2. Persist key learnings:
   → memory/add(content="Council decision on <topic>: <key takeaway>", category="lesson", importance=8)

3. Mark all council sessions as a group:
   → Record group_id in session registry for later traceability
```

## Output Format

```
# Council Report: <Decision>

**Date:** <date>  **Members:** <list>  **Verdict:** Consensus / Majority / Split

## Consensus Recommendation
<Clear, actionable recommendation with rationale>

## Dissenting Views
### <Member Name> (Role)
<Their concern and alternative proposal>

## Risk Register
| # | Risk | Severity | Likelihood | Mitigation | Raised By |
|---|------|----------|------------|------------|-----------|
| 1 | ...  | Critical | Medium     | ...        | Security  |

## Decision Matrix
| Option | Security | Performance | Maintainability | Feasibility | Score |
|--------|----------|-------------|-----------------|-------------|-------|
| A      | 8/10     | 7/10        | 6/10            | 9/10        | 30/40 |
| B      | 6/10     | 9/10        | 8/10            | 5/10        | 28/40 |

## Implementation Path
1. <Step 1>
2. <Step 2>
...

## Open Questions
- <Question> → <Who should investigate>
```

## Council Patterns

### Voting (binary decision)
When the decision is yes/no: each member votes, majority wins, dissenting opinions recorded.

### Weighted (domain authority)
When one member has more expertise: their vote counts 2× for their domain.
Example: Security engineer's risk rating counts double.

### Unstructured Deliberation
When no clear structure needed: agents discuss freely until convergence.
Like a meeting — no formal rounds, just back-and-forth.

## Tips

- **Odd number of members** prevents tie votes
- **Cross-vendor agents** (Claude Code + Codex) provide genuinely different perspectives
- **Don't skip Round 2** — the cross-review is where hidden assumptions surface
- **Record everything** — council reports are invaluable context for future decisions
- **Keep the question specific** — "design our auth system" not "design our app"
- **Short council for simple decisions** (1 round) — not everything needs 3 rounds
