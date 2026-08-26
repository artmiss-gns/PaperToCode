from __future__ import annotations
import asyncio
import datetime
import logging
from typing import Annotated, List, Union, Optional, Tuple, Literal

from langchain.tools import InjectedState
from langchain_core.tools import tool, StructuredTool, InjectedToolCallId
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from pydantic import Field
from tavily import AsyncTavilyClient

from src.agents.tools.file_ops import FileToolError, FileToolkit
from src.agents.tools.tools_schemas import *
from src.agents.utils import get_execution_waves
from src.core.config import settings
from src.core.logger import get_logger
from src.rag.vectore_store import PaperRetriever

from langchain_core.tools import tool
import subprocess
import hashlib
from pathlib import Path


base_logger = get_logger(name=__name__)
_qdrant_lock = asyncio.Lock()
tavily_client = AsyncTavilyClient(api_key=settings.tavily_api_key)

# NOTE: When you add a new tool here, also decide whether it belongs in
# HybridToolNode._PARALLEL_SAFE in nodes.py. Read-only tools and independent
# subprocess launchers → add the name there too. Write tools, stateful tools,
# or tools that depend on a prior read → leave it out; sequential is safe.

@tool
async def rag_search_tool(
    query_text: Annotated[Union[str, List[str]], Field(description="Single query string OR list of query strings. Use a list when you need to search for multiple concepts simultaneously. Each query should be highly specific technical keywords, variable names, or exact phrases (e.g., 'scaled dot-product formula', 'layer normalization epsilon'). Do not use conversational questions.")],
    # num_results: Annotated[int, Field(default=1, ge=1, le=5, description="Number of text chunks to retrieve per query. Use 1 for precise lookups, up to 3 or 4 for broader context.")] = 1,
    num_results: Annotated[int, InjectedState('num_results')] = 1,
    dense_limit: Annotated[int, InjectedState('dense_limit')] = 5,
    sparse_limit: Annotated[int, InjectedState('sparse_limit')] = 5,
    paper_arxiv_id: Annotated[str, InjectedState('paper_arxiv_id')] = None,
) -> str:
    """Retrieve exact text, mathematical formulas, and methodological details directly from the source paper vector store.

    CRITICAL USAGE RULES FOR AGENTS:
    1. Grounding: Use this tool to anchor your design, code, or evaluations in the paper's actual text rather than hallucinating or relying on prior knowledge.
    2. Use Cases: Ideal for looking up specific tensor dimensions, initialization schemes, architectural constraints, and hyperparameter values.
    3. Scope: The search is automatically restricted to the current paper being processed. Do not include the paper's title or authors in your query_text.
    4. **MULTI-QUERY EFFICIENCY**: When you need to search for multiple concepts, DO NOT call this tool multiple times. Instead, pass all queries as a list in a single call (e.g., ["query1", "query2", "query3"]). This is significantly more efficient.

    Returns a formatted string containing the top relevant text chunks and their relevance scores.
    For multiple queries, results are grouped by query with clear separators.
    """

    logger = logging.LoggerAdapter(base_logger)
    logger.info("🛠️ RAG search tool called")
    async with _qdrant_lock:
        try:
            retriever = PaperRetriever()
            results = retriever.search(
                query_text, paper_arxiv_id, num_results, dense_limit, sparse_limit
            )

            # Handle single query case (backward compatibility)
            if isinstance(query_text, str):
                output = ""
                for point in results.points:
                    output += f"Score: {point.score}\n"
                    output += point.payload.get('text', '').strip() + "\n\n"
                return output

            # Handle multiple queries case
            else:
                output = ""
                for idx, (query, result) in enumerate(zip(query_text, results), start=1):
                    output += f"# QUERY {idx}: {query}\n"
                    if not result.points:
                        output += "No results found for this query.\n\n"
                        continue

                    for point in result.points:
                        output += f"Score: {point.score}\n"
                        output += point.payload.get('text', '').strip() + "\n\n"

                    output += "\n"

                return output

        except Exception as e:
            logger.error(f"Error in rag_search_tool: {str(e)}")
            return f"An error occurred while searching the knowledge base: {str(e)}"




@tool
async def web_search_tavily(
    query: str,
    tool_config: Annotated[dict, InjectedState('tool_config')] = {},
    max_results: Annotated[int, "The maximum number of results to return. Don't go higher than 4. Keep the defualt of 2 to start with."] = 2,
) -> str:
    """
    Search the web for concrete facts, architectural details, or mathematical definitions.
        Use this tool to resolve specific knowledge gaps in academic papers.

    CRITICAL OPERATIONAL CONSTRAINT:
    To optimize token budget, always keep max_results set to 2. Only increase to a
    maximum of 4 if the initial search query is highly complex or failed to return
    sufficiently granular data. Never set max_results higher than 4.
    """
    # NOTE: We hardcoded 4 above, later it should be in a config.py
    # NOTE: Don't use f string for the docstring, it won't be fed to the llm correctly !

    logger = logging.LoggerAdapter(base_logger)
    logger.info("🛠️ Web search tool started.")
    logger.debug(f"Searching the web for: {query}")
    logger.debug(f"tool_config: {tool_config}")
    
    try:
        response = await tavily_client.search(
            query=query,
            search_depth=tool_config.get('search_depth', 'basic'),       # ['basic', 'advanced', 'fast', 'ultra-fast'] # NOTE: we keep it to basic, but advanced is better for general web searches
            max_results=min(max_results, 4),    # Keep it tight. 3 is usually plenty for a specific gap . # NOTE: We hardcoded 4 above, later it should be in a config.py
            include_raw_content=False,  # Keep this False to prevent the 80K token explosion
            include_answer=False        # We just want the snippets, your worker LLM will synthesize it
        )
    except Exception as e:
        logger.error(f"⛔️ Error in web_search_tavily: {str(e)}")
        return f"An error occurred while searching the web: {str(e)}"

    formatted_results = []
    for res in response.get("results", []):
        formatted_results.append(
            f"Source: {res.get('title')}\n"
            f"URL: {res.get('url')}\n"
            f"Content: {res.get('content')}\n"
        )

    if not formatted_results:
        return "No results found for this query."

    return "\n---\n".join(formatted_results)


@tool
def submit_verdict() -> str:
    """Call this only when the design is fully okay and no structural,
    cross-task-breaking issues remain. Do not call this if any real
    problem remains — write that feedback as your response instead."""

    return "PASS"


# ---- builders ----

def _safe(fn):
    """Error handling wrapper.
    Wrap a toolkit method so exceptions come back as a tool-result string
    (what the LLM sees and can react to) instead of crashing the graph node."""

    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            return f"ERROR: {type(e).__name__}: {e}"

    return wrapped


# NOTE: Only the `description` defined here in `StructuredTool` is used for the tools, not the tools function docstring that is defined in file_ops.py
def build_file_tools(toolkit: FileToolkit, tool_list: list = None) -> List[StructuredTool]:
    """Build read/write/edit/multi_edit/list/delete tools bound to one
    FileToolkit instance (i.e. one role, one root_dir)."""

    tools = [
        StructuredTool.from_function(
            name="read_file",
            description=(
                "Read a file. Full read by default; pass offset/limit for a "
                "windowed read around a known line range. Returns line-numbered "
                "content. Required before edit_file on the same file. "
                "For targeted lookups (specific function/symbol), consider grep first — it's cheaper and shows file size before you commit to a full read."
            ),
            func=_safe(toolkit.read_file),
            args_schema=ReadFileArgs,
        ),
        StructuredTool.from_function(
            name="write_file",
            description="Create a new file or fully overwrite an existing one.",
            func=_safe(toolkit.write_file),
            args_schema=WriteFileArgs,
        ),
        StructuredTool.from_function(
            name="edit_file",
            description=(
                "Replace an exact snippet of text in a file. old_string must "
                "match the file's current content exactly (including "
                "indentation) and must be unique — if it matches more than "
                "once, this fails and you should retry with more surrounding "
                "context. The file must have been read_file'd first."
            ),
            func=_safe(toolkit.edit_file),
            args_schema=EditFileArgs,
        ),
        StructuredTool.from_function(
            name="multi_edit",
            description=(
                "Apply a batch of old_string -> new_string edits to a single file. "
                "Use this tool when you need to make changes in multiple different locations/lines "
                "within the same file in one go. The batch is atomic: every edit is validated "
                "in sequence (each old_string must be found exactly once). Nothing is written to "
                "disk unless the entire batch succeeds."
            ),
            func=_safe(toolkit.multi_edit),
            args_schema=MultiEditArgs,
        ),
        StructuredTool.from_function(
            name="list_directory",
            description="List files and subdirectories at a path, including hidden files and folders.",
            func=_safe(toolkit.list_directory),
            args_schema=ListDirectoryArgs,
        ),
        StructuredTool.from_function(
            name="tree",
            description="Show the tree architecture of the given path. Useful for understanding the layout of directories.",
            func=_safe(toolkit.tree),
            args_schema=TreeArgs,
        ),
        StructuredTool.from_function(
            name="delete_file",
            description="Delete one or more files.",
            func=_safe(toolkit.delete_file),
            args_schema=DeleteFileArgs,
        ),
        StructuredTool.from_function(
            name="grep",
            description=(
                "Search file contents for a text or regex pattern. "
                "Returns up to max_grep_results matching lines, each shown "
                "with 2 lines of surrounding context (ripgrep -C 2 style): "
                "the file path and total line count as a header, then context "
                "lines numbered inline with '→' marking the match. Non-adjacent "
                "match groups within a file are separated by '--'. "
                "Use this to locate a function/class/variable before reading it "
                "with read_file — it's cheaper and gives you the exact line "
                "number to pass to read_file's offset parameter."
            ),
            func=_safe(toolkit.grep),
            args_schema=GrepArgs,
        ),
        StructuredTool.from_function(
            name="bash",
            description=(
                "Run a shell command in a disposable sandboxed container, "
                "scoped to the workspace root. Use for diagnostics — ls, "
                "grep -r, quick python -c checks, etc. Any tracked "
                "read-before-edit state is invalidated after this runs, "
                "since the command could have changed any file — re-read "
                "a file with read_file before editing it if you've just "
                "run a bash command."
            ),
            func=_safe(toolkit.bash),
            args_schema=BashArgs,
        ),
        StructuredTool.from_function(
            name="run_code",
            description=(
                "Run an executable file (e.g., a Python script, a bash script, or a pytest suite) in a disposable sandboxed container. "
                "Use runner='python' to execute a Python script, runner='bash' to execute a bash script, or runner='pytest' to run tests. "
                "CRITICAL: This tool is strictly for running files. Do NOT use it to execute raw bash commands. "
                "CRITICAL: The `path` parameter MUST be a valid path to a script or executable file (e.g., 'main.py' or 'script.sh'). DO NOT pass '.' (unless runner is pytest), a directory, or raw code. "
                "For runner='pytest', the path can be a specific file or a directory (e.g., '.')."
            ),
            func=_safe(toolkit.run_code),
            args_schema=RunCodeArgs,
        ),
        StructuredTool.from_function(
            name="run_python_snippet",
            description=(
                "Execute a short, single-purpose raw Python code string in the secure sandbox (rough guideline: under ~20 lines, no multi-step setup). "
                "Use this for quick checks: testing a block of logic, exploring an API, or verifying an assumption. "
                "For longer verification scripts — multiple assertions/checks, helper functions, or multi-step setup — use write_file to create a scratch script (e.g. scratch/verify_<name>.py) and run_code to execute it. That lets you patch a single bug with edit_file instead of regenerating the whole script from scratch on every retry."
            ),
            func=_safe(toolkit.execute_python_code),
            args_schema=ExecutePythonCodeArgs,
        ),
    ]

    if tool_list is None:
        tool_list = [tool.name for tool in tools]

    return [tool for tool in tools if tool.name in tool_list]


@tool
def add_sandbox_dependency(packages: list[str]) -> str:
    """
    Add one or more Python packages to the sandbox's dependencies and
    rebuild the sandbox image. Use this when run_code or run_tests fails
    with ModuleNotFoundError for a package that should reasonably be
    available — not for typos or one-off experiments.

    Rebuilding takes real time — expect this call to be slower than a
    normal tool call.
    """
    logger = logging.LoggerAdapter(base_logger)

    current = (
        settings.coding_cycle_config.sandbox_requirements_path.read_text().splitlines()
        if settings.coding_cycle_config.sandbox_requirements_path.exists() else []
    )
    new_pkgs = [p for p in packages if p not in current]
    if not new_pkgs:
        return f"No new packages — {packages} already in sandbox-requirements.txt."

    settings.coding_cycle_config.sandbox_requirements_path.write_text("\n".join(current + new_pkgs) + "\n")

    logger.info(f"[sandbox] rebuilding image: adding {new_pkgs}")
    result = subprocess.run(
        ["docker", "build", "-t", settings.coding_cycle_config.sandbox_image, "-f", "sandbox.Dockerfile", "."],
        cwd=settings.coding_cycle_config.sandbox_build_dir, capture_output=True, text=True, timeout=600,
    )
    if result.returncode != 0:
        settings.coding_cycle_config.sandbox_requirements_path.write_text("\n".join(current) + ("\n" if current else ""))
        return f"Added {new_pkgs} to requirements, but REBUILD FAILED, reverting changes:\n{result.stderr[-1500:]}"

    return f"Added {new_pkgs}, image rebuilt successfully."

# TODO: Update the tools' names. It may cause confusion with the actual routers used in the graph design
# TODO: When you update the tool names, make sure you are updating the routing logic in graph ( routers )

@tool
def coder_router(
    route: Literal['coder_task_done', 'report_to_manager'],
    coder_message_to_manager: Optional[str] = "",
    coder_message_to_tester: Optional[str] = "",
) -> dict:
    """
    Call this tool to exit your current coding round.

    Args:
        route:
            - 'coder_task_done': your implementation is complete and ready for the Tester.
              Also use this when you believe the Tester's feedback is incorrect (test error,
              not a code bug) — fill coder_message_to_tester to explain your position.
            - 'report_to_manager': you are blocked by a spec-level or architectural problem
              you cannot resolve alone (contradictory spec, missing dependency interface,
              global design decision needed). Do NOT use for runtime errors or missing imports
              you can fix yourself.
        coder_message_to_manager: Required when route='report_to_manager'. Describe:
            (1) what the spec says, (2) what the contradiction or gap is, (3) what decision
            you need from the Manager. Be specific — vague reports produce vague answers.
        coder_message_to_tester: Optional when route='coder_task_done' and you believe the
            Tester's previous feedback was wrong. Explain: (1) which test you dispute,
            (2) what the spec actually requires, (3) why your implementation is correct.
            The Tester is required to re-examine the spec before re-testing.
    """
    return {
        'route': route,
        'coder_message_to_manager': coder_message_to_manager,
        'coder_message_to_tester': coder_message_to_tester,
    }
    # NOTE: these returns won't update the state, its just for documentation ( unless using Command)

@tool
def tester_router(
    test_pass: bool,
    request_more_rounds: Annotated[bool, "Set to True EXPLICITLY if you need more rounds to finish testing (e.g. tests not yet run). Otherwise False."],
    tester_message_to_coder: Annotated[Optional[str], "Required when test_pass=False. Provide a clear summary of what failed."] = "",
    reason_for_more_rounds: Annotated[Optional[str], "Required when request_more_rounds=True. State what is incomplete."] = "",
) -> dict:
    """
    Call this tool when you have finished your testing round.

    Args:
        test_pass: Decision signal.
            - True: all test cases passed. The task is complete.
            - False: one or more tests failed. The coder must fix
              the code before you re-test.
        tester_message_to_coder: Required when test_pass=False.
            Provide a clear, structured summary of what failed: which test,
            what the expected vs. actual output was, and any relevant
            tracebacks. Leave empty when test_pass=True.
        request_more_rounds: Set to True EXPLICITLY if you cannot reach a sound verdict this
            round (e.g. tests not yet run or test script is broken). If you need more rounds, you MUST set this parameter to True, do not just mention it in the message. One-time extension — no second request.
        reason_for_more_rounds: Required when request_more_rounds=True.
            State what is incomplete and what you will do in the bonus rounds.
    """
    return {
        'test_pass': test_pass,
        'tester_message_to_coder': tester_message_to_coder,
        'request_more_rounds': request_more_rounds,
        'reason_for_more_rounds': reason_for_more_rounds,
    }

@tool
def manager_router(
    route: Literal['tier1', 'tier2'],
    analysis_report: Optional[str] = Field(
        default="",
        description=(
            "A structured summary of your investigation before routing. Include: "
            "(1) the exact problem the coder reported, "
            "(2) the root cause you identified, "
            "(3) your proposed resolution. "
            "This report is forwarded to the Tier 1 or Tier 2 phase so it starts with your context — "
            "be dense and precise. Leave empty only if the problem is completely self-evident."
        ),
    ),
) -> dict:
    """
    Route the coder's escalation to the appropriate manager tier.

    Call this tool AFTER you have investigated the coder's problem and written
    an analysis report. The analysis_report is passed to the next phase, so
    that phase does not need to repeat your investigation.

    Args:
        route: The tier to activate.
            - 'tier1': The coder has a question or needs clarification that
              can be answered directly (e.g., a paper detail, a design decision
              that is already settled, a quick factual lookup). The manager
              answers and returns control to the coder.
            - 'tier2': The current task has a fundamental problem that requires
              redesigning or restructuring tasks (e.g., a dependency is wrong,
              the task spec is inconsistent, a new task must be created).
              The manager enters full task-design mode.
        analysis_report: Your synthesized findings from the routing phase.
    """
    # it should match with state_schemas/CodingCycleState manager_route_decision options
    return {"route": route, "analysis_report": analysis_report or ""}


@tool
def manager_tier2_router(
    route: Literal['new_task_design', 'fix_other_task_spec', 'done'],
) -> str:
    """
    Control flow router for the Tier-2 (task design) loop.

    Call this tool when you have decided what to do next inside the Tier-2
    task-design phase.

    Args:
        route: The next step to take.
            - 'new_task_design': You need to write one or more new task specs.
              The manager will call write_task() in the next step. Use this
              when a gap requires a brand-new task to be added to the queue.
            - 'fix_other_task_spec': The newly created tasks expose conflicts
              with existing future or past task specs that must be updated
              before the new tasks are safe to run.
            - 'done': All task design and spec fixes are complete. The manager
              will update the DAG, rebuild the task queue, and dispatch the
              next task to the coder.
    """
    return route

@tool
def write_task(
    dag: Annotated[dict[str, list[str]], InjectedState('dag')],
    tool_call_id: Annotated[str, InjectedToolCallId],
    task_name: str = Field(description="Task Name"),
    task_spec: str = Field(description="The details of the task. Follow the same structure as the task you've read"),
    dependencies: list[str] = Field(default_factory=list, description="List of task names this task depends on. Use an empty list if this task has no dependencies."),
    # TODO: Maybe adding the task design part of system prompt from `PlannerB_DETAILED_TASK_WRITER_SYSTEM_PROMPT` here is needed.
) -> Command:
    """
    Write a new task spec to disk and register it in the DAG.
    The task file is saved under <coding_workspace_dir>/tasks/<task_name>.md.
    The DAG is updated so downstream scheduling can account for the new task.
    """
    logger = logging.LoggerAdapter(base_logger, extra={"tool": "write_task", "task": task_name})

    # ── 1. Write the task file ──────────────────────────────────────────────
    tasks_dir: Path = settings.coding_cycle_config.coding_workspace_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)

    task_file = tasks_dir / f"{task_name}.md"
    task_file.write_text(f"# Task: {task_name}\n\n{task_spec}", encoding="utf-8")
    logger.info("Task file written: %s", task_file)

    # ── 2. Add the new task to the DAG ─────────────────────────────────────
    updated_dag = {**dag, task_name: dependencies}
    logger.info("DAG updated with new task '%s' (deps: %s)", task_name, dependencies)


    # Validate the updated DAG is still acyclic / consistent
    try:
        get_execution_waves(updated_dag)
    except ValueError as exc:
        # Surface a clear error rather than silently corrupting the DAG
        logger.warning(f"⚠️ DAG is cyclic. The task continues, but you'd better take a look at it if it persists in later stages.\nError: {exc}")

    # ── 3. Persist updated DAG + record the new task name in state ──────────
    tool_msg = ToolMessage(content=f"Task {task_name} written to {task_file}", tool_call_id=tool_call_id)
    return Command(update={
        "dag": updated_dag,
        "new_created_task_list": [task_name],
        "manager_messages": [tool_msg]
    })


@tool
def log_project_update(
    changelog: Annotated[str, InjectedState('changelog')],
    tool_call_id: Annotated[str, InjectedToolCallId],
    entry: str = Field(description=(
        "The update/decision/convention to record. Format this as a structured Markdown block. "
        "Include sections like:\n"
        "- **Task**: Which task prompted this decision?\n"
        "- **Why**: What was the gap, issue, or question?\n"
        "- **Decision / Change**: What is the new convention or change?\n"
        "- **Impact**: How does this affect other agents or future tasks?\n"
        "Keep it clear and concise."
    )),
) -> Command:
    """
    Append a new update, decision, or shared convention to the global changelog.
    WARNING: Do not log every single answer or minor fix! ONLY log decisions 
    that matter for the rest of the agents, tasks, or the overall project 
    (e.g., shared conventions, global IO contracts, new architectural rules).
    
    This changelog is automatically injected into the Coder and Tester contexts.
    """
    logger = logging.LoggerAdapter(base_logger, extra={"tool": "log_project_update"})
    
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted_entry = f"## Update ({timestamp})\n{entry}\n\n"
    
    new_changelog = changelog + formatted_entry
    logger.info("Changelog state updated.")
    
    tool_msg = ToolMessage(content="Successfully logged the update to the changelog.", tool_call_id=tool_call_id)
    return Command(update={
        "changelog": new_changelog,
        "manager_messages": [tool_msg]
    })
