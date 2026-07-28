from __future__ import annotations
import asyncio
import logging
from typing import Annotated, List, Union, Optional, Tuple, Literal

from langchain.tools import InjectedState
from langchain_core.tools import tool, StructuredTool
from pydantic import Field
from tavily import AsyncTavilyClient

from src.agents.tools.file_ops import FileToolError, FileToolkit
from src.agents.tools.tools_schemas import *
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
    tool_config: Annotated[dict, InjectedState('tool_config')],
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



# ---- error handling wrapper ----
def _safe(fn):
    """Wrap a toolkit method so exceptions come back as a tool-result string
    (what the LLM sees and can react to) instead of crashing the graph node."""

    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except FileToolError as e:
            return f"ERROR: {type(e).__name__}: {e}"

    return wrapped


# ---- builders ----
def build_file_tools(toolkit: FileToolkit, tool_list: list = None) -> List[StructuredTool]:
    """Build read/write/edit/multi_edit/list/delete tools bound to one
    FileToolkit instance (i.e. one role, one root_dir)."""

    tools = [
        StructuredTool.from_function(
            name="read_file",
            description=(
                "Read a file. Full read by default; pass offset/limit for a "
                "windowed read around a known line range. Returns line-numbered "
                "content. Required before edit_file on the same file."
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
                "Apply several edits to one file atomically: either all "
                "succeed or none are written. Use this instead of multiple "
                "edit_file calls when making several related changes to the "
                "same file, to avoid a partial-failure state."
            ),
            func=_safe(toolkit.multi_edit),
            args_schema=MultiEditArgs,
        ),
        StructuredTool.from_function(
            name="list_directory",
            description="List files and subdirectories at a path.",
            func=_safe(toolkit.list_directory),
            args_schema=ListDirectoryArgs,
        ),
        StructuredTool.from_function(
            name="delete_file",
            description="Delete a file.",
            func=_safe(toolkit.delete_file),
            args_schema=DeleteFileArgs,
        ),
        StructuredTool.from_function(
            name="grep",
            description=(
                "Search file contents for a text or regex pattern. Returns "
                "'relative/path:line: matched line' for each hit, capped and "
                "truncated if there are too many results. Use this to find "
                "where a function/class/variable is defined or used — e.g. "
                "in a dependency file — before reading it with read_file."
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
                "Run a Python script or pytest suite in a disposable sandboxed container. "
                "Use runner='python' to execute a script normally, or runner='pytest' to run tests. "
                "The path can be a specific file or a directory (e.g., '.')."
            ),
            func=_safe(toolkit.run_code),
            args_schema=RunCodeArgs,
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
        return f"Added {new_pkgs} to requirements, but REBUILD FAILED:\n{result.stderr[-1500:]}"

    return f"Added {new_pkgs}, image rebuilt successfully."

@tool
def coder_task_done() -> str:
    """
    Call this tool when your task is done, and is ready to be delivered to the next agent.
    """

    return "TASK_DONE"

@tool
def tester_task_done(route: Literal['test_pass', 'report_to_coder']) -> str:
    """
    Call this tool when your task is done. Choose 'test_pass' if the tests passed, or 'report_to_coder' if the tests failed.
    """

    return route