#!/usr/bin/env python3
"""agentd CLI — rich terminal UI for DAG progress + one-command execution.

Usage:
  agentd run my-plan.md                    # One-command: parse plan → DAG → execute
  agentd run my-plan.md --watch            # With live progress panel
  agentd watch <dag_id>                    # Watch a running DAG
  agentd create my-plan.md                 # Parse plan, show DAG, don't execute
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

AGENTD_HOME = Path.home() / ".agentd"
sys.path.insert(0, str(AGENTD_HOME))

from agentd_core import AgentdDB, ensure_home
import dag_engine

# Optional Rich support
try:
    from rich.console import Console
    from rich.table import Table
    from rich.live import Live
    from rich.panel import Panel
    from rich.layout import Layout
    from rich.text import Text
    from rich import box
    HAS_RICH = True
except ImportError:
    HAS_RICH = False


STATUS_ICONS = {
    "pending":   "○",
    "running":   "◐",
    "completed": "●",
    "failed":    "✗",
    "skipped":   "—",
}

STATUS_COLORS = {
    "pending":   "dim",
    "running":   "yellow",
    "completed": "green",
    "failed":    "red",
    "skipped":   "dim",
}


def build_dag_table(state: dag_engine.DAGState) -> Table:
    """Build a Rich table showing DAG status."""
    table = Table(title=f"DAG: {state.group_id or 'unnamed'}", box=box.ROUNDED)
    table.add_column("ID", style="bold", width=6)
    table.add_column("Status", width=8)
    table.add_column("Agent", width=14)
    table.add_column("Model", width=10)
    table.add_column("Description", width=40)
    table.add_column("Attempts", width=8)

    for nid, node in state.nodes.items():
        icon = STATUS_ICONS.get(node.status, "?")
        color = STATUS_COLORS.get(node.status, "white")
        table.add_row(
            nid,
            f"[{color}]{icon} {node.status}[/{color}]",
            node.agent,
            node.model,
            node.description[:38],
            str(node.attempts),
        )
    return table


def build_summary(state: dag_engine.DAGState) -> str:
    """Build a summary line."""
    summary = state.summary()
    total = summary["total"]
    completed = summary["completed"]
    failed = summary["failed"]
    pending = summary["pending"]
    running = summary["running"]
    wave = summary["wave"]

    parts = [f"[Wave {wave}]"]
    if completed:
        parts.append(f"[green]{completed} done[/green]")
    if failed:
        parts.append(f"[red]{failed} failed[/red]")
    if running:
        parts.append(f"[yellow]{running} running[/yellow]")
    if pending:
        parts.append(f"[dim]{pending} pending[/dim]")

    # Progress bar
    pct = (completed / total * 100) if total else 0
    bar_len = 20
    filled = int(bar_len * completed / total) if total else 0
    bar = f"[{'=' * filled}{' ' * (bar_len - filled)}]"
    return f"{' '.join(parts)}  {bar} {pct:.0f}%"


async def run_dag_plan(
    plan_path: Optional[str] = None,
    plan_text: Optional[str] = None,
    dag_id: Optional[str] = None,
    workdir: str = ".",
    watch: bool = True,
) -> Dict[str, Any]:
    """Parse a plan, build a DAG, and execute it."""
    ensure_home()

    # Load plan
    if plan_path:
        plan_path = Path(plan_path)
        if not plan_path.exists():
            print(f"Error: plan file not found: {plan_path}")
            sys.exit(1)
        plan_text = plan_path.read_text()
        if not dag_id:
            dag_id = plan_path.stem
    elif not plan_text:
        print("Error: no plan provided")
        sys.exit(1)
    if not dag_id:
        dag_id = f"dag-{int(time.time())}"

    # Parse plan
    print(f"Parsing plan → DAG '{dag_id}'...")
    nodes = dag_engine.dag_from_plan(plan_text)
    if not nodes:
        # Try JSON format
        try:
            data = json.loads(plan_text)
            tasks = data.get("tasks", data)
            nodes = []
            for t in tasks:
                nodes.append(dag_engine.DAGNode(
                    id=t["id"], description=t["description"],
                    agent=t.get("agent", "claude-code"), model=t.get("model", "sonnet"),
                    persona=t.get("persona"), depends_on=t.get("depends_on", []),
                    workdir=workdir,
                    max_turns=t.get("max_turns", 50), max_retries=t.get("max_retries", 1),
                ))
        except json.JSONDecodeError:
            print(f"Error: could not parse plan. Use 'task_id: \"description\" agent: name model: name' format or JSON.")
            sys.exit(1)

    if not nodes:
        print("Error: no tasks parsed from plan")
        sys.exit(1)

    print(f"  {len(nodes)} tasks, topology validated")

    # Execute (with or without Rich UI)
    import concurrent.futures

    if HAS_RICH and watch:
        console = Console()
        console.print(Panel(f"[bold]agentd[/bold] — executing DAG '{dag_id}'", style="blue"))
        console.print()

        state_container = {"state": None}

        def on_progress(state: dag_engine.DAGState) -> None:
            state_container["state"] = state

        with Live(refresh_per_second=2, console=console) as live, \
             concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            async def _execute():
                loop = asyncio.get_event_loop()
                return await loop.run_in_executor(
                    executor,
                    lambda: dag_engine.execute_dag(nodes, on_progress=on_progress, group_id=dag_id)
                )

            task = asyncio.create_task(_execute())
            last_update = time.time()
            while not task.done():
                await asyncio.sleep(0.5)
                st = state_container["state"]
                if st and time.time() - last_update > 0.3:
                    live.update(Panel(
                        build_summary(st) + "\n\n" + str(build_dag_table(st)),
                        title=f"agentd • {dag_id}"
                    ))
                    last_update = time.time()

            final_state = await task

        console.print()
        console.print(build_dag_table(final_state))
        summary = final_state.summary()
        if summary["failed"] == 0:
            console.print(f"\n[bold green]✓ All {summary['completed']} tasks completed[/bold green]")
        else:
            console.print(f"\n[bold red]✗ {summary['failed']} failed, {summary['completed']} completed[/bold red]")
        return {"dag_id": dag_id, "summary": summary}

    else:
        # No Rich or --no-watch: execute and print periodic updates
        if not watch:
            print("Executing (no-watch mode)...")
        else:
            print("Executing... (Rich not installed, run 'pip install rich' for live UI)")
        print()

        last_wave = [0]
        def on_progress(state: dag_engine.DAGState) -> None:
            summary = state.summary()
            if summary["wave"] != last_wave[0]:
                print(f"\n{'='*50}")
                print(f"Wave {summary['wave']}: {summary['completed']}/{summary['total']} completed")
                for nid, n in state.nodes.items():
                    icon = STATUS_ICONS.get(n.status, "?")
                    if n.status in ("completed", "failed", "skipped"):
                        print(f"  {icon} {nid}: [{n.agent}] {n.status}")
                last_wave[0] = summary["wave"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            loop = asyncio.get_event_loop()
            final_state = await loop.run_in_executor(
                executor,
                lambda: dag_engine.execute_dag(nodes, on_progress=on_progress, group_id=dag_id)
            )

        print(f"\n{'='*50}")
        summary = final_state.summary()
        print(f"Complete: {summary['completed']} done, {summary['failed']} failed")
        return {"dag_id": dag_id, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description="agentd CLI — multi-agent orchestration")
    sub = parser.add_subparsers(dest="command", required=True)

    # run
    run_parser = sub.add_parser("run", help="Execute a plan: parse → DAG → execute")
    run_parser.add_argument("plan", help="Plan file (.md, .yaml, or JSON format)")
    run_parser.add_argument("--dag-id", help="DAG identifier")
    run_parser.add_argument("--workdir", default=".", help="Working directory")
    run_parser.add_argument("--no-watch", action="store_true", help="Don't show live progress")

    # watch
    watch_parser = sub.add_parser("watch", help="Watch DAG progress via agentd daemon WebSocket")
    watch_parser.add_argument("dag_id", help="DAG to watch")
    watch_parser.add_argument("--host", default="127.0.0.1:9118")

    # create
    create_parser = sub.add_parser("create", help="Parse plan and show DAG (no execute)")
    create_parser.add_argument("plan", help="Plan file")
    create_parser.add_argument("--workdir", default=".", help="Working directory")

    args = parser.parse_args()

    if args.command == "run":
        asyncio.run(run_dag_plan(
            plan_path=args.plan,
            dag_id=args.dag_id,
            workdir=args.workdir,
            watch=not args.no_watch,
        ))

    elif args.command == "watch":
        # Connect to daemon WebSocket and display live progress
        if not HAS_RICH:
            print("Rich required for watch. Run: pip install rich websockets")
            sys.exit(1)

        async def _watch():
            try:
                from websockets import connect
            except ImportError:
                print("websockets required. Run: pip install websockets")
                sys.exit(1)

            console = Console()
            console.print(f"Connecting to agentd daemon... (ws://{args.host}/ws)")

            try:
                async with connect(f"ws://{args.host}/ws") as ws:
                    console.print("[green]Connected[/green]")
                    console.print(f"Watching DAG: {args.dag_id}")
                    console.print()

                    while True:
                        event = json.loads(await ws.recv())
                        etype = event.get("type", "")

                        if etype == "dag_progress":
                            summary = event.get("summary", {})
                            console.print(f"[Wave {summary.get('wave', '?')}] "
                                         f"[green]{summary.get('completed', 0)} done[/green] "
                                         f"[red]{summary.get('failed', 0)} failed[/red] "
                                         f"[yellow]{summary.get('running', 0)} running[/yellow]")

                            nodes = summary.get("nodes", {})
                            for nid, info in nodes.items():
                                icon = STATUS_ICONS.get(info.get("status", ""), "?")
                                console.print(f"  {icon} {nid}: {info.get('status')}")

                        elif etype == "dag_complete":
                            console.print(f"\n[bold green]DAG complete![/bold green]")
                            summary = event.get("summary", {})
                            console.print(f"  {summary.get('completed')} done, {summary.get('failed')} failed")
                            break

                        elif etype == "dag_error":
                            console.print(f"[bold red]DAG error: {event.get('error')}[/bold red]")
                            break

            except Exception as e:
                console.print(f"[red]Connection error: {e}[/red]")
                sys.exit(1)

        asyncio.run(_watch())

    elif args.command == "create":
        plan_path = Path(args.plan)
        if not plan_path.exists():
            print(f"Error: plan file not found: {plan_path}")
            sys.exit(1)

        plan_text = plan_path.read_text()
        nodes = dag_engine.dag_from_plan(plan_text)
        if not nodes:
            print("Error: could not parse plan")
            sys.exit(1)

        dag_id = plan_path.stem
        print(f"DAG: {dag_id} ({len(nodes)} tasks)\n")
        for n in nodes:
            deps = f" depends on [{', '.join(n.depends_on)}]" if n.depends_on else ""
            print(f"  {n.id:8s} [{n.agent:12s}/{n.model:8s}] {n.description[:60]}{deps}")


if __name__ == "__main__":
    main()
