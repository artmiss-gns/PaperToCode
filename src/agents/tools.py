from typing import Annotated, Union, List
from langchain.tools import InjectedState
from langchain_core.tools import tool
from src.core.config import settings
from src.rag.vectore_store import PaperRetriever
from pydantic import Field
from tavily import AsyncTavilyClient
from src.core.logger import get_logger
import logging
import re
import asyncio

base_logger = get_logger(name=__name__)
_qdrant_lock = asyncio.Lock()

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



tavily_client = AsyncTavilyClient(api_key=settings.tavily_api_key)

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


# @tool
# def validate_design_dag(base_design: Annotated[str, InjectedState("base_design")]) -> dict:
#     """Deterministically parses and validates the graph structure (DAG) of the current task list.
#     Checks for dependency cycles, structural breaks, and unresolved references.

#     Takes no direct arguments — automatically injects 'base_design' from state.

#     NOTE: This tool uses heuristic pattern-matching to catch obvious bugs quickly.
#     Because LLM output formatting can be non-deterministic, always cross-reference
#     and manually verify the task list yourself if this tool flags an error you cannot easily find.
#     """
#     logger = logging.LoggerAdapter(base_logger)
#     logger.info("🛠️ Calling validate_design_dag tools.")

#     def _extract_task_section(design_md: str) -> str | None:
#         # Captures everything under ## Task List until the next H2 section or end of string
#         match = re.search(r"##\s*Task List\s*\n(.*?)(?=\n##\s|\Z)", design_md, re.DOTALL | re.IGNORECASE)
#         return match.group(1) if match else None

#     def _clean_dependency_string(deps_raw: str) -> list[str]:
#         """Defensively extracts valid dependencies by stripping conversational notes,
#         parentheticals, and common markdown syntax leaks."""
#         deps_clean = deps_raw.strip().lower()
#         if deps_clean in ("none", "n/a", "-", "", "none.") or deps_clean.startswith("none"):
#             return []

#         # Strip trailing parenthetical explanations (e.g., "(also implicitly on...")
#         deps_raw = re.sub(r"\s*\(.*?\)", "", deps_raw)

#         # Split by commas or explicit conjunctions ("and")
#         raw_tokens = re.split(r",|\band\b", deps_raw, flags=re.IGNORECASE)

#         dependencies = []
#         for token in raw_tokens:
#             token = token.strip().strip("`").strip("'").strip('"').rstrip(".")
#             if not token or token.lower() in ("but the dependency is data-flow only", "none", "n/a"):
#                 continue

#             # Extract only valid Python variable/identifier substrings
#             ident_match = re.search(r"\b[a-zA-Z_][a-zA-Z0-9_*]*\b", token)
#             if ident_match:
#                 dependencies.append(ident_match.group(0))

#         return dependencies

#     def _parse_tasks(task_section: str) -> list[dict]:
#         # Split by blocks starting with 'Name:', accommodating markdown list prefixes and bolding variations
#         blocks = re.split(r"(?=\n\s*(?:-\s+|\*\s+|###\s+)?(?:\*\*)*Name(?:\*\*)*\s*:)", task_section, flags=re.IGNORECASE)

#         tasks = []
#         for block in blocks:
#             block = block.strip()
#             if not block:
#                 continue

#             name_match = re.search(r"(?:\*\*)*Name(?:\*\*)*\s*:\s*(.+)", block, re.IGNORECASE)
#             deps_match = re.search(r"(?:\*\*)*Depends on(?:\*\*)*\s*:\s*(.+)", block, re.IGNORECASE)

#             if not name_match:
#                 continue

#             # Isolate the first line of the field value to avoid capturing description paragraphs
#             name = name_match.group(1).split("\n")[0].strip().strip("`").rstrip(".")
#             deps_line = deps_match.group(1).split("\n")[0].strip() if deps_match else "none"

#             depends_on = _clean_dependency_string(deps_line)
#             tasks.append({"name": name, "depends_on": depends_on})
#         return tasks

#     def _validate_dag(design_md: str) -> dict:
#         section = _extract_task_section(design_md)
#         if section is None:
#             return {"parse_ok": False, "error": "No '## Task List' section found.", "valid": False}

#         tasks = _parse_tasks(section)
#         if not tasks:
#             return {
#                 "parse_ok": False,
#                 "error": "Task List found but no tasks parsed. Verify your markdown utilizes clear 'Name:' and 'Depends on:' fields.",
#                 "valid": False,
#             }

#         names = {t["name"] for t in tasks}
#         graph = {t["name"]: t["depends_on"] for t in tasks}

#         # Substring Fallback Optimization: Cross-reference dependencies against real task names
#         final_graph = {}
#         for task, deps in graph.items():
#             cleaned_deps = []
#             for dep in deps:
#                 if dep in names:
#                     cleaned_deps.append(dep)
#                 else:
#                     # If an LLM wrapped a valid task inside messy text, see if a valid task name substring exists
#                     matched_fallback = False
#                     for existing_name in names:
#                         if existing_name in dep:
#                             cleaned_deps.append(existing_name)
#                             matched_fallback = True
#                             break
#                     if not matched_fallback:
#                         cleaned_deps.append(dep)  # Keep as unresolved if it's entirely an alien token
#             final_graph[task] = cleaned_deps

#         unresolved = [
#             {"task": n, "unresolved_dependency": d}
#             for n, deps in final_graph.items() for d in deps if d not in names
#         ]

#         WHITE, GRAY, BLACK = 0, 1, 2
#         color = {n: WHITE for n in names}
#         cycle_path: list[str] = []

#         def dfs(node, path):
#             color[node] = GRAY
#             path.append(node)
#             for dep in final_graph.get(node, []):
#                 if dep not in final_graph:
#                     continue
#                 if color[dep] == GRAY:
#                     cycle_path.extend(path[path.index(dep):] + [dep])
#                     return True
#                 if color[dep] == WHITE and dfs(dep, path):
#                     return True
#             path.pop()
#             color[node] = BLACK
#             return False

#         has_cycle = any(color[n] == WHITE and dfs(n, []) for n in names)

#         return {
#             "parse_ok": True,
#             "tasks_found": len(tasks),
#             "task_names": sorted(names),
#             "unresolved_dependencies": unresolved,
#             "has_cycle": has_cycle,
#             "cycle_path": cycle_path,
#             "valid": not unresolved and not has_cycle,
#         }

#     return _validate_dag(base_design)


@tool
def submit_verdict() -> str:
    """Call this only when the design is fully okay and no structural,
    cross-task-breaking issues remain. Do not call this if any real
    problem remains — write that feedback as your response instead."""

    return "PASS"
