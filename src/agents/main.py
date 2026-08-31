import asyncio
import json
import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from src.agents.workflows.planner_a import create_plannerA_workflow
from src.agents.workflows.planner_b import create_plannerB_workflow
from src.agents.workflows.coding_cycle import create_coding_cycle_workflow
from src.agents.state_schemas import PlannerAState, PlannerBState, CodingCycleState
from src.agents.utils import ingest_paper
from src.core.clients import _close_qdrant_client
from src.core.logger import get_logger
from src.core.config import settings

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, IntPrompt, Confirm
from rich.table import Table

load_dotenv(override=True)
base_logger = get_logger(__name__)
console = Console()

# ─────────────────────────── Checkpoint Helpers ────────────────────────────

async def _list_checkpoints(checkpointer, thread_id: str) -> list[dict]:
    """Return a list of checkpoint summaries for a given thread."""
    config = {"configurable": {"thread_id": thread_id}}
    results = []
    async for ct in checkpointer.alist(config, limit=100):
        # ONLY list root-level checkpoints! Resuming parent graph from a subgraph checkpoint
        # will cause state schema validation errors (e.g. missing base_context).
        if ct.config.get("configurable", {}).get("checkpoint_ns", "") != "":
            continue
            
        node_name = "—"
        langsmith_run_id = "—"

        if ct.pending_writes:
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

async def _pick_checkpoint(checkpointer, thread_ids: list[str], last_used: str) -> tuple[str, str, str]:
    """Interactive: pick a thread → pick a checkpoint."""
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
    table.add_column("LangSmith Run ID", style="yellow", min_width=36)
    table.add_column("Checkpoint ID", style="dim", min_width=36)
    for i, cp in enumerate(checkpoints):
        ts_display = cp["ts"][:19].replace("T", " ") if cp["ts"] else ""
        table.add_row(
            str(i + 1),
            str(cp["step"]),
            cp["node"],
            cp["task_name"][:20],
            ts_display,
            cp["run_id"],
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


# ─────────────────────────── Main Orchestrator ────────────────────────────

async def run_pipeline():
    logger = logging.LoggerAdapter(base_logger, extra={"phase": "orchestrator"})
    console.print("\n🏁 [bold cyan]Starting Paper-to-Code Pipeline[/]")
    _close_qdrant_client() 
    
    # Ensure directories exist
    dirs_to_create = [
        ".graphs",
        ".saved_content",
        f"{settings.coding_cycle_config.coding_workspace_dir}/tasks"
    ]
    for d in dirs_to_create:
        Path(d).mkdir(parents=True, exist_ok=True)

    paper_arxiv_id = Prompt.ask("\n[bold cyan]Enter ArXiv ID[/]", default="1706.03762")

    # History
    current_dir = Path(__file__).parent
    project_root = current_dir.parent.parent.parent # main.py is in src/agents, so root is 3 levels up
    history_file = project_root / ".main_history.json"
    history = {}
    if history_file.exists():
        try:
            with open(history_file) as f:
                history = json.load(f)
        except json.JSONDecodeError:
            pass

    thread_ids = history.get("thread_ids", [])
    last_used = history.get("last_used", "")

    console.print("\n[bold cyan]Select Execution Mode:[/]")
    console.print("  1. Run Full Pipeline (Planner A -> Planner B -> Coding Cycle)")
    console.print("  2. Resume from Planner B (requires Planner A outputs)")
    console.print("  3. Resume from Coding Cycle (requires Planner B outputs)")
    if thread_ids:
        console.print("  4. Resume from Checkpoint History (Any Phase)")
    
    choices = ["1", "2", "3", "4"] if thread_ids else ["1", "2", "3"]
    mode = Prompt.ask("\nSelect option", choices=choices, default="1")

    use_disk_checkpointer = True
    if mode != "4":
        use_disk_checkpointer = Confirm.ask("\n[bold cyan]Enable Checkpointing to disk? (Allows resuming but uses space)[/]", default=True)

    db_path = str(project_root / "checkpoints.sqlite") if use_disk_checkpointer else ":memory:"
    async with AsyncSqliteSaver.from_conn_string(db_path) as checkpointer:
        
        run_plannerA = mode == "1"
        run_plannerB = mode in ["1", "2"]
        run_coding_cycle = True
        
        thread_id = None
        current_input = None
        config = None

        if mode == "4":
            run_plannerA = False
            run_plannerB = False
            run_coding_cycle = False
            fork_source_thread, fork_checkpoint_id, fork_node = await _pick_checkpoint(
                checkpointer, thread_ids, last_used
            )
            thread_id = fork_source_thread
            
            # Infer phase based on the node
            if fork_node == "plannerA_context_generation":
                run_plannerA = True
                run_plannerB = True
                run_coding_cycle = True
                active_workflow = create_plannerA_workflow(paper_arxiv_id, draw_and_save_graph=False)
            elif fork_node in ["manager", "coder", "tester"]:
                run_coding_cycle = True
                active_workflow = create_coding_cycle_workflow(paper_arxiv_id, draw_and_save_graph=False)
            else:
                run_plannerB = True
                run_coding_cycle = True
                active_workflow = create_plannerB_workflow(paper_arxiv_id, draw_and_save_graph=False)
            
            active_workflow.checkpointer = checkpointer
            
            config = {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_id": fork_checkpoint_id,
                },
                "recursion_limit": 250
            }
            
            snapshot = await active_workflow.aget_state(config)
            if not snapshot:
                console.print("[red]Could not load snapshot — checkpoint may be corrupt.[/]")
                return
            
            console.print(f"[bold green]Resume ready.[/] Next node(s): [cyan]{list(snapshot.next)}[/]\n")
            
            # Set initial inputs for the workflows to None, since state is loaded from checkpoint
            current_input_A = None
            current_input_B = None
            current_input_C = None
        else:
            thread_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
            config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 250}
            current_input_A = PlannerAState(paper_arxiv_id=paper_arxiv_id)
            current_input_B = None # populated dynamically if A runs, or created below
            current_input_C = None # populated dynamically if B runs, or created below

        if thread_id and thread_id not in thread_ids:
            thread_ids.append(thread_id)
            history["thread_ids"] = thread_ids
            history["last_used"] = thread_id
            with open(history_file, "w") as f:
                json.dump(history, f, indent=2)

        if run_plannerA:
            console.print("\n[bold magenta]--- 🚀 Phase 1: Planner A ---[/]")
            ingest_paper(paper_arxiv_id) 
            
            plannerA_workflow = create_plannerA_workflow(paper_arxiv_id, draw_and_save_graph=True)
            plannerA_workflow.checkpointer = checkpointer
            
            console.print("🚀 Running Planner A...\n")
            plannerA_result = None
            async for step in plannerA_workflow.astream(current_input_A, config=config):
                for node_name, node_state in step.items():
                    console.print(Panel("Finished", title=f"⚡ NODE: [bold cyan]{node_name}[/]", border_style="magenta", expand=False))
            
            # Fetch the complete final state from the checkpointer
            final_state_A = await plannerA_workflow.aget_state(config)
            plannerA_result = final_state_A.values

            final_context = plannerA_result.get('final_planning_context', '')
            if not final_context or not final_context.strip():
                console.print("[red]❌ Planner A failed to generate a valid base context. Aborting pipeline.[/]")
                return
            
            with open(".saved_content/plannerA_context.md", "w", encoding="utf-8") as f:
                f.write(final_context)
        else:
            if run_plannerB:
                # If we resumed Planner A, and it finished, we are now starting Planner B fresh.
                is_plannerB_resume = mode == "4" and fork_node not in ["plannerA_context_generation", "manager", "coder", "tester"]
                if not is_plannerB_resume:
                    try:
                        with open(".saved_content/plannerA_context.md", "r", encoding="utf-8") as f:
                            final_context = f.read()
                    except FileNotFoundError:
                        console.print("[red]❌ Missing Planner A context. Cannot resume Planner B.[/]")
                        return
                    
                    current_input_B = PlannerBState(paper_arxiv_id=paper_arxiv_id, base_context=final_context)
                    if config and "configurable" in config:
                        config["configurable"].pop("checkpoint_id", None)

        # --- Phase 2: Planner B ---
        if run_plannerB:
            console.print("\n[bold magenta]--- 🚀 Phase 2: Planner B ---[/]")
            plannerB_workflow = create_plannerB_workflow(paper_arxiv_id, draw_and_save_graph=True)
            plannerB_workflow.checkpointer = checkpointer
            
            console.print("🚀 Running Planner B...\n")
            plannerB_result = None
            async for step in plannerB_workflow.astream(current_input_B, config=config):
                for node_name, node_state in step.items():
                    console.print(Panel("Finished", title=f"⚡ NODE: [bold cyan]{node_name}[/]", border_style="green", expand=False))
            
            # Fetch the complete final state from the checkpointer
            final_state_B = await plannerB_workflow.aget_state(config)
            plannerB_result = final_state_B.values

            execution_waves = plannerB_result.get("execution_waves", [])
            if not execution_waves:
                console.print("[red]❌ Planner B failed to generate execution waves. Aborting pipeline.[/]")
                return
                
            design_dag = plannerB_result.get("design_dag_metadata")
            if not design_dag:
                console.print("[red]❌ Planner B failed to generate DAG metadata. Aborting pipeline.[/]")
                return
            
            # Save outputs
            with open('.saved_content/base_context.md', 'w', encoding='utf-8') as f:
                f.write(plannerB_result.get('base_context', ''))
            with open(".saved_content/base_design.md", "w") as f:
                f.write(plannerB_result.get("base_design", ""))
            with open(".saved_content/formatted_design.json", "w") as f:
                json.dump(plannerB_result.get("formatted_design", {}), f, indent=4)
            with open(".saved_content/design_dag_metadata.json", "w", encoding="utf-8") as f:
                json.dump(design_dag, f, indent=4, default=str)
            with open(".saved_content/execution_waves.json", "w", encoding="utf-8") as f:
                json.dump(execution_waves, f, indent=4, default=str)
            tasks_spec = plannerB_result.get("tasks_detailed_spec", {})
            with open(".saved_content/task_details.json", "w", encoding="utf-8") as file:
                json.dump(tasks_spec, file, indent=4)
                
            # Also save them as individual .md files in the workspace tasks folder
            tasks_dir = Path(settings.coding_cycle_config.coding_workspace_dir) / "tasks"
            tasks_dir.mkdir(parents=True, exist_ok=True)
            for task_name, task_content in tasks_spec.items():
                with open(tasks_dir / f"{task_name}.md", "w", encoding="utf-8") as f:
                    f.write(task_content)
        
        # --- Phase 3: Coding Cycle ---
        if run_coding_cycle:
            console.print("\n[bold magenta]--- 🚀 Phase 3: Coding Cycle ---[/]")
            
            # Are we directly resuming a Coding Cycle checkpoint?
            # Note: fork_node might not be defined if mode != 4, so use dict.get to be safe
            is_coding_cycle_resume = mode == "4" and locals().get("fork_node") in ["manager", "coder", "tester"]
            
            if not is_coding_cycle_resume:
                # Regular startup for coding cycle
                try:
                    with open(".saved_content/execution_waves.json", "r", encoding="utf-8") as f:
                        execution_waves = json.load(f)
                    with open(".saved_content/design_dag_metadata.json", "r", encoding="utf-8") as f:
                        design_dag = json.load(f)
                except FileNotFoundError:
                    console.print("[red]❌ Missing Planner B outputs. Cannot start Coding Cycle.[/]")
                    return
                
                task_queue = [task for wave in execution_waves for task in wave]
                
                coding_cycle_state = CodingCycleState(
                    paper_arxiv_id=paper_arxiv_id,
                    dag=design_dag,
                    task_queue=task_queue
                )
                current_input_C = coding_cycle_state
                if config and "configurable" in config:
                    config["configurable"].pop("checkpoint_id", None)

            coding_cycle_workflow = create_coding_cycle_workflow(paper_arxiv_id, draw_and_save_graph=True)
            coding_cycle_workflow.checkpointer = checkpointer

            console.print(f"[bold green]Thread:[/] {thread_id}")
            console.print("🚀 Running Coding Cycle...\n")

            active_task = ""
            while True:
                try:
                    async for step in coding_cycle_workflow.astream(current_input_C, config=config):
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

            console.print("\n[bold green]✅ Pipeline Complete![/]")

if __name__ == "__main__":
    asyncio.run(run_pipeline())