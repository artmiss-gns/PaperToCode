import asyncio
import logging
import json
import os
import shutil
import time
from pathlib import Path

from src.agents.main import coding_cycle
from src.agents.state_schemas import CodingCycleState
from src.core.logger import get_logger
from src.core.config import settings

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, IntPrompt
from rich.table import Table

logger = get_logger(__name__)
console = Console()


# ─────────────────────────── helpers ────────────────────────────

async def _list_checkpoints(checkpointer, thread_id: str) -> list[dict]:
    """Return checkpoint dicts for a thread, newest first."""
    config = {"configurable": {"thread_id": thread_id}}
    results = []
    async for ct in checkpointer.alist(config):
        node_name = "—"
        langsmith_run_id = "—"

        if ct.pending_writes:
            channels = {ch for _, ch, _ in ct.pending_writes}

            # First try to infer node_name from the channel containing the AIMessage (Run ID)
            for _, ch, value in ct.pending_writes:
                if ch.endswith("_messages") and isinstance(value, list):
                    for msg in value:
                        msg_id = getattr(msg, "id", None) or ""
                        if msg_id.startswith("lc_run--"):
                            langsmith_run_id = msg_id[len("lc_run--"):].rsplit("-", 1)[0]
                            node_name = ch.replace("_messages", "")
                            break
                if langsmith_run_id != "—":
                    break
            
            # Fallback node name inference if no AIMessage was found
            if node_name == "—":
                channels = {ch for _, ch, _ in ct.pending_writes}
                for ch in channels:
                    if ch.endswith("_messages"):
                        node_name = ch.replace("_messages", "")
                        break
                if node_name == "—":
                    for ch in channels:
                        if ch.startswith("branch:"):
                            node_name = ch
                            break
                if node_name == "—" and channels:
                    node_name = next(iter(channels))

        checkpoint_id = ct.config["configurable"]["checkpoint_id"]
        step = ct.metadata.get("step", "?")
        ts = ct.checkpoint.get("ts", "")
        
        # Extract task name
        task_name = "—"
        if "channel_values" in ct.checkpoint:
            task_name = ct.checkpoint["channel_values"].get("current_task_name") or "—"
            
        results.append({
            "checkpoint_id": checkpoint_id,
            "node": node_name,
            "step": step,
            "ts": ts,
            "run_id": langsmith_run_id,
            "task_name": task_name,
        })
    results.reverse()
    return results


async def _thread_summary(checkpointer, thread_id: str) -> dict:
    """Return the most recent checkpoint info for a thread (for display)."""
    config = {"configurable": {"thread_id": thread_id}}
    async for ct in checkpointer.alist(config, limit=1):
        node = "—"
        if ct.pending_writes:
            channels = {ch for _, ch, _ in ct.pending_writes}
            for ch in channels:
                if ch.endswith("_messages"):
                    node = ch.replace("_messages", "")
                    break
            if node == "—" and channels:
                node = next(iter(channels))
        ts = ct.checkpoint.get("ts", "")
        ts_display = ts[:19].replace("T", " ") if ts else "—"
        step = ct.metadata.get("step", "?")
        return {"node": node, "ts": ts_display, "step": step}
    return {"node": "—", "ts": "—", "step": "—"}


async def _pick_checkpoint(checkpointer, thread_ids: list[str], last_used: str) -> tuple[str, str]:
    """
    Interactive: pick a thread → pick a checkpoint.
    Returns (source_thread_id, checkpoint_id).
    """
    console.print("\n[bold cyan]Select source thread:[/]")
    table = Table(show_lines=False, box=None)
    table.add_column("#", style="dim", width=4, justify="right")
    table.add_column("Thread ID", style="cyan", min_width=26)
    table.add_column("Last node", min_width=18)
    table.add_column("Last checkpoint", style="dim", min_width=20)
    table.add_column("Step", style="dim", width=6, justify="right")

    summaries = await asyncio.gather(*[_thread_summary(checkpointer, tid) for tid in thread_ids])
    for i, (tid, s) in enumerate(zip(thread_ids, summaries)):
        marker = "  ← last used" if tid == last_used else ""
        table.add_row(str(i + 1), tid + marker, s["node"], s["ts"], str(s["step"]))
    console.print(table)

    idx = IntPrompt.ask("Thread number", default=len(thread_ids))
    try:
        source_thread = thread_ids[idx - 1]
    except IndexError:
        console.print("[yellow]Invalid — using last used.[/]")
        source_thread = last_used

    checkpoints = await _list_checkpoints(checkpointer, source_thread)
    if not checkpoints:
        console.print(f"[red]No checkpoints found for thread '{source_thread}'.[/]")
        raise SystemExit(1)

    table = Table(title=f"Checkpoints  ·  thread: {source_thread}", show_lines=False, box=None)
    table.add_column("#", style="dim", width=4, justify="right")
    table.add_column("Step", width=6, justify="right")
    table.add_column("Node", style="cyan", min_width=14)
    table.add_column("Task", style="magenta", min_width=20)
    table.add_column("Timestamp", style="dim", min_width=20)
    table.add_column("LangSmith Run ID (LLM)", style="yellow", min_width=36)
    table.add_column("Checkpoint ID", style="dim", min_width=36)
    for i, cp in enumerate(checkpoints):
        ts_display = cp["ts"][:19].replace("T", " ") if cp["ts"] else ""
        run_id = cp["run_id"]
        table.add_row(
            str(i + 1),
            str(cp["step"]),
            cp["node"],
            cp["task_name"][:20],
            ts_display,
            run_id,
            cp["checkpoint_id"],
        )
    console.print(table)

    cp_idx = IntPrompt.ask("\nFork from checkpoint #", default=len(checkpoints))
    try:
        chosen = checkpoints[cp_idx - 1]
    except IndexError:
        console.print("[yellow]Invalid — using most recent.[/]")
        chosen = checkpoints[-1]

    return source_thread, chosen["checkpoint_id"], chosen["node"]


# ─────────────────────────── main ────────────────────────────

async def main():
    console.print("🚀 Initializing Simulation Graph...")
    graph = await coding_cycle("sim-test-123")

    # ── Scenario selection ──────────────────────────────────────
    current_dir = Path(__file__).parent
    project_root = current_dir.parent.parent
    
    tasks_dir = current_dir / "simulation_tasks"
    scenarios = [d.name for d in sorted(tasks_dir.iterdir()) if d.is_dir()]
    if not scenarios:
        console.print("[red]No scenarios found in scripts/simulation/simulation_tasks/[/]")
        return

    console.print("\n[bold cyan]Available Scenarios:[/]")
    for idx, s in enumerate(scenarios):
        console.print(f"  {idx + 1}. {s}")
    choice = IntPrompt.ask("Select scenario", default=1)
    try:
        scenario_name = scenarios[choice - 1]
    except IndexError:
        scenario_name = scenarios[0]

    console.print(f"[bold green]Selected:[/] {scenario_name}\n")
    scenario_dir = tasks_dir / scenario_name
    dag_file = scenario_dir / "dag.json"
    if not dag_file.exists():
        console.print(f"[bold red]dag.json missing in {scenario_dir}[/]")
        return

    with open(dag_file) as f:
        dag = json.load(f)
    task_queue = list(dag.keys())

    # ── History ────────────────────────────────────────────────
    history_file = current_dir / ".sim_history.json"
    history: dict = {}
    if history_file.exists():
        try:
            with open(history_file) as f:
                history = json.load(f)
        except json.JSONDecodeError:
            pass

    thread_ids: list[str] = history.get("thread_ids", [])
    last_used: str = history.get("last_used", "")

    # ── Mode selection ──────────────────────────────────────────
    console.print("[bold cyan]Simulation Mode[/]")
    if last_used:
        console.print(f"  Previous: [bold yellow]{last_used}[/]")
    console.print("  1. Resume latest checkpoint")
    console.print("  2. Start a new simulation")
    if thread_ids:
        console.print("  3. Choose from thread history")
        console.print("  4. [bold]Fork from a specific checkpoint[/]  ← test prompt/tool changes mid-run")

    choices = ["1", "2", "3", "4"] if thread_ids else ["1", "2"]
    mode = Prompt.ask("\nSelect option", choices=choices, default="2")

    # ── Open checkpointer and resolve thread ────────────────────
    db_path = project_root / "checkpoints.sqlite"
    async with AsyncSqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        graph.checkpointer = checkpointer

        fork_source_thread: str | None = None
        fork_checkpoint_id: str | None = None
        is_new_thread = False
        fork_node: str | None = None

        if mode == "1" and last_used:
            thread_id = last_used
        elif mode == "3" and thread_ids:
            console.print("\n[bold cyan]Thread History:[/]")
            for i, tid in enumerate(thread_ids):
                console.print(f"  {i + 1}. {tid}")
            idx = IntPrompt.ask("Select number", default=1)
            try:
                thread_id = thread_ids[idx - 1]
            except IndexError:
                thread_id = f"sim_{time.strftime('%Y%m%d_%H%M%S')}"
                is_new_thread = True
        elif mode == "4" and thread_ids:
            fork_source_thread, fork_checkpoint_id, fork_node = await _pick_checkpoint(
                checkpointer, thread_ids, last_used
            )
            thread_id = f"fork_{time.strftime('%Y%m%d_%H%M%S')}"
            is_new_thread = True
        else:
            # mode == "2" or fallback
            thread_id = f"sim_{time.strftime('%Y%m%d_%H%M%S')}"
            is_new_thread = True

        # Persist history
        if thread_id not in thread_ids:
            thread_ids.append(thread_id)
        history["thread_ids"] = thread_ids
        history["last_used"] = thread_id
        with open(history_file, "w") as f:
            json.dump(history, f, indent=2)

        # ── Workspace setup ─────────────────────────────────────
        workspace_dir = Path(settings.coding_cycle_config.coding_workspace_dir)

        # Only wipe for a true new simulation (not fork — fork reuses existing workspace)
        if is_new_thread and mode == "2":
            if workspace_dir.exists():
                wipe = Prompt.ask(
                    f"\n[bold yellow]Workspace exists at {workspace_dir}. Wipe it?[/]",
                    choices=["y", "n"],
                    default="y",
                )
                if wipe == "y":
                    console.print(f"[bold yellow]Wiping {workspace_dir}...[/]")
                    shutil.rmtree(workspace_dir, ignore_errors=True)

        workspace_tasks_dir = workspace_dir / "tasks"
        os.makedirs(workspace_tasks_dir, exist_ok=True)

        for task_name in task_queue:
            src = scenario_dir / f"{task_name}.md"
            dst = workspace_tasks_dir / f"{task_name}.md"
            if src.exists():
                dst.write_text(src.read_text())
            else:
                console.print(f"[yellow]Warning: {src} not found![/]")

        for item in scenario_dir.iterdir():
            if item.is_file() and item.suffix == ".py":
                shutil.copy2(item, workspace_dir / item.name)

        # ── Determine initial input and run config ───────────────
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 250}

        if fork_checkpoint_id:
            # ── Fork path ─────────────────────────────────────────
            console.print(
                f"\n[bold cyan]Forking[/] thread [yellow]{fork_source_thread}[/]"
                f" @ checkpoint [yellow]{fork_checkpoint_id[:16]}…[/]"
                f" → new thread [bold green]{thread_id}[/]"
            )
            source_config = {
                "configurable": {
                    "thread_id": fork_source_thread,
                    "checkpoint_id": fork_checkpoint_id,
                }
            }
            snapshot = await graph.aget_state(source_config)
            if not snapshot:
                console.print("[red]Could not load snapshot — checkpoint may be corrupt.[/]")
                return

            # Seed the new thread with the snapshot's state.
            as_node_val = fork_node if fork_node and fork_node != "—" else None
            updated_config = await graph.aupdate_state(config, snapshot.values, as_node=as_node_val)
            config = {**updated_config, "recursion_limit": 250}

            console.print(f"[bold green]Fork ready.[/] Next node(s): [cyan]{list(snapshot.next)}[/]\n")
            current_input = None  # resume from the seeded checkpoint

        elif is_new_thread:
            state = CodingCycleState(
                paper_arxiv_id="sim-test-123",
                task_queue=task_queue,
                pop_new_task=True,
                dag=dag,
            )
            current_input = state
        else:
            current_input = None  # resume from latest checkpoint for existing thread

        console.print(f"[bold green]Thread:[/] {thread_id}")
        console.print("🚀 Running Simulation...\n")

        # ── Streaming loop ──────────────────────────────────────
        active_task = ""
        while True:
            try:
                async for step in graph.astream(current_input, config=config):
                    for node_name, node_state in step.items():
                        content = ""

                        if node_state.get("current_task_name"):
                            active_task = node_state["current_task_name"]
                        if active_task:
                            content += f"[bold magenta]Current Task:[/] {active_task}\n"
                        if node_state.get("manager_route_decision"):
                            content += f"[bold yellow]Manager Route:[/] {node_state['manager_route_decision']}\n"
                        if node_state.get("coder_route_decision"):
                            content += f"[bold yellow]Coder Route:[/] {node_state['coder_route_decision']}\n"
                        if node_state.get("tester_route_decision"):
                            content += f"[bold yellow]Tester Route:[/] {node_state['tester_route_decision']}\n"
                        if node_state.get("all_tasks_done"):
                            content += "\n[bold green]🏁 all_tasks_done flag set to True![/]"
                        if not content:
                            content = "[dim]No new routing decisions.[/dim]"

                        console.print(Panel(
                            content.strip(),
                            title=f"⚡ NODE: [bold cyan]{node_name}[/]",
                            border_style="blue",
                            expand=False,
                        ))

                break  # stream completed cleanly

            except GraphRecursionError:
                console.print(Panel(
                    f"[bold red]Recursion limit reached ({config['recursion_limit']} rounds)[/]\n"
                    "[yellow]Simulation paused — you can extend or abort.[/]",
                    title="🚨 [bold red]ERROR[/]",
                    border_style="red",
                    expand=False,
                ))
                ans = Prompt.ask(
                    "\n[bold cyan]Extra rounds to allow? (number or 'n' to abort)[/]",
                    default="5",
                ).strip()
                if ans.lower() in ("n", "no"):
                    console.print("[bold red]Aborting.[/]")
                    break
                try:
                    config["recursion_limit"] += int(ans)
                    console.print(f"[bold green]Resuming with limit {config['recursion_limit']}...[/]\n")
                    current_input = None
                except ValueError:
                    console.print("[bold red]Invalid input — aborting.[/]")
                    break

            except BaseException:
                console.print("[bold red]❌ Error during simulation:[/]")
                raise

        console.print("\n[bold green]✅ Simulation Complete![/]")


if __name__ == "__main__":
    asyncio.run(main())
