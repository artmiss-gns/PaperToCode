import re
import logging
from src.rag.preprocess import SAVE_DIR, fetch_paper, strip_latex_comments
from src.rag.chunker import chunk_markdown_document
from src.rag.vectore_store import PaperRetriever, PaperVectorStore
from src.core.config import settings
from src.core.logger import get_logger
import logging
import subprocess
from pathlib import Path
from typing import Optional
import os
import json

base_logger = get_logger(__name__)

# --- temp utils ----
def get_plannerA_context_text_from_file():
    '''Planner A context. Gaps not'''
    with open('.saved_content/plannerA_context.md', 'r') as file:
        context = file.read()
    return context

def get_base_context_text_from_file():
    '''gaps filled'''
    with open('.saved_content/base_context.md', 'r') as file:
        context = file.read()
    return context

def get_base_formatted_design_json_from_file():
    with open('.saved_content/formatted_design.json', 'r') as file:
        context = file.read()
    return context

def get_design_dag_metadata_json_from_file():
    with open('.saved_content/design_dag_metadata.json', 'r', encoding='utf-8') as file:
        return json.load(file)

def get_execution_waves_json_from_file():
    with open('.saved_content/execution_waves.json', 'r', encoding='utf-8') as file:
        return json.load(file)

def get_task_details_json_from_file():
    with open('.saved_content/task_details.json', 'r', encoding='utf-8') as file:
        return json.load(file)

def ingest_paper(paper_arxiv_id: str):
    """fetch and store a paper in the database"""

    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": paper_arxiv_id})
    logger.info("Starting to ingest paper %s", paper_arxiv_id)

    fetch_paper(paper_arxiv_id)
    strip_latex_comments(paper_arxiv_id)

    chunk_list = chunk_markdown_document(
        paper_file=str(SAVE_DIR / 'cleaned' / f'{paper_arxiv_id}_cleaned.md'),
        chunk_size_low=settings.rag_config.chunk_size_low,
        chunk_size_high=settings.rag_config.chunk_size_high,
        chunk_hard_cap_limit=settings.rag_config.chunk_hard_cap_limit,
    )

    # NOTE: Does it work for all papers to use the first section's title as the name of the paper?
    paper_name = chunk_list[0].sections[0].title

    # put it in the database
    vectore_store = PaperVectorStore()
    vectore_store.add_chunks(chunk_list, paper_arxiv_id=paper_arxiv_id, paper_name=paper_name)



def extract_design_dag(design_md: str) -> dict[str, list[str]]:
    """
    Deterministically extracts the Directed Acyclic Graph (DAG) from the design.md text.
    Assumes the DAG has already been validated for cycles by the Eval loop.

    Returns:
        dict: A mapping of { "task_name": ["dependency_1", "dependency_2"] }
    """

    match = re.search(r"##\s*Task List\s*\n(.*?)(?=\n##\s|\Z)", design_md, re.DOTALL | re.IGNORECASE)
    if not match:
        return {}

    task_section = match.group(1)
    blocks = re.split(r"(?=\n\s*(?:-\s+|\*\s+|###\s+)?(?:\*\*)*Name(?:\*\*)*\s*:)", task_section, flags=re.IGNORECASE)

    dag = {}
    for block in blocks:
        block = block.strip()
        if not block:
            continue

        name_match = re.search(r"(?:\*\*)*Name(?:\*\*)*\s*:\s*(.+)", block, re.IGNORECASE)
        deps_match = re.search(r"(?:\*\*)*Depends on(?:\*\*)*\s*:\s*(.+)", block, re.IGNORECASE)

        if not name_match:
            continue

        # Extract clean task name
        name = name_match.group(1).split("\n")[0].strip().strip("`").rstrip(".")

        # Extract and clean dependencies
        deps_line = deps_match.group(1).split("\n")[0].strip() if deps_match else "none"
        deps_clean = deps_line.lower()

        if deps_clean in ("none", "n/a", "-", "", "none.") or deps_clean.startswith("none"):
            dag[name] = []
            continue

        # Strip parentheticals (e.g. "task_a (for the shape)") and split by commas or "and"
        deps_raw = re.sub(r"\s*\(.*?\)", "", deps_line)
        raw_tokens = re.split(r",|\band\b", deps_raw, flags=re.IGNORECASE)

        dependencies = []
        for token in raw_tokens:
            token = token.strip().strip("`").strip("'").strip('"').rstrip(".")
            if not token or token.lower() in ("none", "n/a"):
                continue

            # Grab just the valid identifier name
            ident_match = re.search(r"\b[a-zA-Z_][a-zA-Z0-9_*]*\b", token)
            if ident_match:
                dependencies.append(ident_match.group(0))

        dag[name] = dependencies

    return dag


def get_execution_waves(dag: dict[str, list[str]]) -> list[list[str]]:
    """
    Performs a topological sort on the DAG to group tasks into parallel execution waves.
    """
    # Create a working copy of the dependencies
    pending = {task: set(deps) for task, deps in dag.items()}
    execution_waves = []

    while pending:
        # Find all tasks that have 0 remaining dependencies
        ready_tasks = [task for task, deps in pending.items() if not deps]

        if not ready_tasks:
            # The Eval agent should have caught this, but it's a safe fallback guardrail
            raise ValueError(f"Cycle detected or missing dependencies in remaining tasks: {pending}")

        # Add these tasks as the next execution wave
        execution_waves.append(ready_tasks)

        # Remove the ready tasks from the pending dictionary entirely
        for task in ready_tasks:
            del pending[task]

        # Remove the completed tasks from the dependency lists of all remaining tasks
        for task, deps in pending.items():
            deps.difference_update(ready_tasks)

    return execution_waves



def extract_section(task_detailed_spec: str, section_name: str, task_name: str = "") -> str:
    """
    Pulls a named '## <section_name>' section out of a Task Writer's markdown
    output. Relies on the prompt's output_format contract: every section is
    a '## ' heading, eventually followed by the next '## ' heading (or end
    of string).
    """
    logger = logging.getLogger(__name__)
    pattern = rf"##\s*{re.escape(section_name)}\s*\n(.*?)(?=\n##\s|\Z)"
    match = re.search(pattern, task_detailed_spec, re.DOTALL | re.IGNORECASE)
    if not match:
        logger.warning(
            "⚠️ Could not extract '## %s' section for dependency task=%r. "
            "Falling back to empty string — downstream task will not see this "
            "dependency's %s. First 200 chars: %r",
            section_name,
            task_name,
            section_name.lower(),
            task_detailed_spec[:200],
        )
        return ""
    return match.group(1).strip()
 


def validate_design_dag(base_design) -> dict:
    """Deterministically parses and validates the graph structure (DAG) of the current task list.
    Checks for dependency cycles, structural breaks, and unresolved references.

    Takes no direct arguments — automatically injects 'base_design' from state.

    NOTE: This tool uses heuristic pattern-matching to catch obvious bugs quickly.
    Because LLM output formatting can be non-deterministic, always cross-reference
    and manually verify the task list yourself if this tool flags an error you cannot easily find.
    """

    def _extract_task_section(design_md: str) -> str | None:
        # Captures everything under ## Task List until the next H2 section or end of string
        match = re.search(r"##\s*Task List\s*\n(.*?)(?=\n##\s|\Z)", design_md, re.DOTALL | re.IGNORECASE)
        return match.group(1) if match else None

    def _clean_dependency_string(deps_raw: str) -> list[str]:
        """Defensively extracts valid dependencies by stripping conversational notes,
        parentheticals, and common markdown syntax leaks."""
        deps_clean = deps_raw.strip().lower()
        if deps_clean in ("none", "n/a", "-", "", "none.") or deps_clean.startswith("none"):
            return []

        # Strip trailing parenthetical explanations (e.g., "(also implicitly on...")
        deps_raw = re.sub(r"\s*\(.*?\)", "", deps_raw)

        # Split by commas or explicit conjunctions ("and")
        raw_tokens = re.split(r",|\band\b", deps_raw, flags=re.IGNORECASE)

        dependencies = []
        for token in raw_tokens:
            token = token.strip().strip("`").strip("'").strip('"').rstrip(".")
            if not token or token.lower() in ("but the dependency is data-flow only", "none", "n/a"):
                continue

            # Extract only valid Python variable/identifier substrings
            ident_match = re.search(r"\b[a-zA-Z_][a-zA-Z0-9_*]*\b", token)
            if ident_match:
                dependencies.append(ident_match.group(0))

        return dependencies

    def _parse_tasks(task_section: str) -> list[dict]:
        # ─── STRATEGY 1: SPLIT BY "Name:" FIELDS ───
        blocks = re.split(r"(?=\n\s*(?:-\s+|\*\s+|###\s+)?(?:\*\*)*Name(?:\*\*)*\s*:)", task_section, flags=re.IGNORECASE)
        
        tasks = []
        for block in blocks:
            block = block.strip()
            if not block:
                continue

            name_match = re.search(r"(?:\*\*)*Name(?:\*\*)*\s*:\s*(.+)", block, re.IGNORECASE)
            deps_match = re.search(r"(?:\*\*)*Depends on(?:\*\*)*\s*:\s*(.+)", block, re.IGNORECASE)

            if name_match:
                name = name_match.group(1).split("\n")[0].strip().strip("`").rstrip(".")
                deps_line = deps_match.group(1).split("\n")[0].strip() if deps_match else "none"
                depends_on = _clean_dependency_string(deps_line)
                tasks.append({"name": name, "depends_on": depends_on})

        # ─── STRATEGY 2: FALLBACK TO "###" HEADERS ───
        # If Strategy 1 failed to find any valid tasks, look for the ### header pattern instead
        if not tasks:
            blocks = re.split(r"(?=\n\s*###\s+)", task_section, flags=re.IGNORECASE)
            for block in blocks:
                block = block.strip()
                if not block:
                    continue

                # Capture task name from the header line (e.g., "### Task 1: scaled_dot_product_attention" or "### embedding")
                name_match = re.search(r"^###\s*(?:Task\s+\d+\s*:\s*)?(.+)", block, re.IGNORECASE)
                deps_match = re.search(r"(?:-\s+|\*\s+)?(?:\*\*)*Depends on(?:\*\*)*\s*:\s*(.+)", block, re.IGNORECASE)

                if name_match:
                    name = name_match.group(1).split("\n")[0].strip().strip("`").rstrip(".")
                    deps_line = deps_match.group(1).split("\n")[0].strip() if deps_match else "none"
                    depends_on = _clean_dependency_string(deps_line)
                    tasks.append({"name": name, "depends_on": depends_on})

        return tasks
        
    def _validate_dag(design_md: str) -> dict:
        section = _extract_task_section(design_md)
        if section is None:
            return {"parse_ok": False, "error": "No '## Task List' section found.", "valid": False}

        tasks = _parse_tasks(section)
        if not tasks:
            return {
                "parse_ok": False,
                "error": "Task List found but no tasks parsed. Verify your markdown utilizes clear 'Name:' and 'Depends on:' fields.",
                "valid": False,
            }

        names = {t["name"] for t in tasks}
        graph = {t["name"]: t["depends_on"] for t in tasks}

        # Substring Fallback Optimization: Cross-reference dependencies against real task names
        final_graph = {}
        for task, deps in graph.items():
            cleaned_deps = []
            for dep in deps:
                if dep in names:
                    cleaned_deps.append(dep)
                else:
                    # If an LLM wrapped a valid task inside messy text, see if a valid task name substring exists
                    matched_fallback = False
                    for existing_name in names:
                        if existing_name in dep:
                            cleaned_deps.append(existing_name)
                            matched_fallback = True
                            break
                    if not matched_fallback:
                        cleaned_deps.append(dep)  # Keep as unresolved if it's entirely an alien token
            final_graph[task] = cleaned_deps

        unresolved = [
            {"task": n, "unresolved_dependency": d}
            for n, deps in final_graph.items() for d in deps if d not in names
        ]

        WHITE, GRAY, BLACK = 0, 1, 2
        color = {n: WHITE for n in names}
        cycle_path: list[str] = []

        def dfs(node, path):
            color[node] = GRAY
            path.append(node)
            for dep in final_graph.get(node, []):
                if dep not in final_graph:
                    continue
                if color[dep] == GRAY:
                    cycle_path.extend(path[path.index(dep):] + [dep])
                    return True
                if color[dep] == WHITE and dfs(dep, path):
                    return True
            path.pop()
            color[node] = BLACK
            return False

        has_cycle = any(color[n] == WHITE and dfs(n, []) for n in names)

        return {
            "parse_ok": True,
            "tasks_found": len(tasks),
            "task_names": sorted(names),
            "unresolved_dependencies": unresolved,
            "has_cycle": has_cycle,
            "cycle_path": cycle_path,
            "valid": not unresolved and not has_cycle,
        }

    return _validate_dag(base_design)


def get_task(task_name: str):
    """Gets a task based on it's name from file"""
    with open(f"{settings.coding_cycle_config.coding_workspace_dir}/tasks/{task_name}.md", "r") as f:
        return f.read()

def _get_git_env(repo_dir: Path) -> dict:
    abs_repo_dir = repo_dir.resolve()
    env = os.environ.copy()
    env["GIT_DIR"] = str(abs_repo_dir / ".git")
    env["GIT_WORK_TREE"] = str(abs_repo_dir)
    return env


def _run_git(args: list[str], cwd: Path, task_name: str, action: str) -> bool:
    try:
        subprocess.run(
            ["git", *args],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            env=_get_git_env(cwd),
        )
        return True
    except subprocess.CalledProcessError as exc:
        base_logger.error(f"git {action} failed for task '{task_name}': {exc.stderr}")
        return False


def _ensure_git_repo(repo_dir: Path):
    """Ensure the workspace has its own isolated git repository so we don't accidentally commit to the main project."""
    abs_repo_dir = repo_dir.resolve()
    git_dir = abs_repo_dir / ".git"

    if not git_dir.exists():
        abs_repo_dir.mkdir(parents=True, exist_ok=True)
        # 1. Run 'git init' standard without env vars to create .git safely
        subprocess.run(["git", "init"], cwd=abs_repo_dir, capture_output=True, check=True)

        # 2. Configure user details using explicit sandbox GIT_DIR env
        env = _get_git_env(abs_repo_dir)
        subprocess.run(["git", "config", "user.name", "Agent Sandbox"], cwd=abs_repo_dir, capture_output=True, env=env)
        subprocess.run(["git", "config", "user.email", "agent@sandbox.local"], cwd=abs_repo_dir, capture_output=True, env=env)


def git_commit_task(task_name: str) -> Optional[str]:
    """Checkpoint commit. Commits whatever is currently dirty — safe because
    each task is fully committed or fully dropped before the next one starts,
    so 'everything dirty right now' == 'this task's changes'."""
    repo_dir = settings.coding_cycle_config.coding_workspace_dir
    _ensure_git_repo(repo_dir)

    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        env=_get_git_env(repo_dir),
    )
    if not status.stdout.strip():
        base_logger.warning(f"Nothing to commit for task '{task_name}'.")
        return None

    if not _run_git(["add", "-A"], repo_dir, task_name, "add"):
        return None
    if not _run_git(["commit", "-m", f"checkpoint: {task_name} passed tests"], repo_dir, task_name, "commit"):
        return None

    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        env=_get_git_env(repo_dir),
    )
    sha = result.stdout.strip()
    base_logger.info(f"Committed '{task_name}' at {sha}")
    return sha


def git_drop_task_changes(task_name: str) -> bool:
    """Discard uncommitted changes for the current task. Since each commit is
    a per-task checkpoint, 'reset to HEAD' == 'drop only this task's work' —
    doesn't touch anything from prior committed tasks."""
    repo_dir = settings.coding_cycle_config.coding_workspace_dir
    _ensure_git_repo(repo_dir)

    # covers modified tracked files + removes untracked new files
    ok = _run_git(["checkout", "--", "."], repo_dir, task_name, "checkout (drop tracked changes)")
    ok = _run_git(["clean", "-fd"], repo_dir, task_name, "clean (drop untracked files)") and ok
    return ok