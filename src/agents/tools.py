from typing import Annotated
from langchain.tools import InjectedState
from langchain_core.tools import tool
from src.core.config import settings
from src.rag.vectore_store import PaperRetriever
from pydantic import Field
from tavily import AsyncTavilyClient
from langchain_core.runnables import RunnableConfig
from src.core.logger import get_logger
import logging

base_logger = get_logger(name=__name__)

@tool
def rag_search_tool(
    query_text: Annotated[str, Field(description="Highly specific technical keywords, variable names, or exact phrases to search for (e.g., 'scaled dot-product formula', 'layer normalization epsilon'). Do not use conversational questions.")],
    num_results: Annotated[int, Field(default=1, ge=1, le=5, description="Number of text chunks to retrieve. Use 1 for precise lookups, up to 3 or 4 for broader context.")] = 1,
    dense_limit: Annotated[int, InjectedState('dense_limit')] = 5,
    sparse_limit: Annotated[int, InjectedState('sparse_limit')] = 5,
    paper_arxiv_id: Annotated[str, InjectedState('paper_arxiv_id')] = None,
) -> str:
    """Retrieve exact text, mathematical formulas, and methodological details directly from the source paper vector store.

    CRITICAL USAGE RULES FOR AGENTS:
    1. Grounding: Use this tool to anchor your design, code, or evaluations in the paper's actual text rather than hallucinating or relying on prior knowledge.
    2. Use Cases: Ideal for looking up specific tensor dimensions, initialization schemes, architectural constraints, and hyperparameter values.
    3. Scope: The search is automatically restricted to the current paper being processed. Do not include the paper's title or authors in your query_text.

    Returns a formatted string containing the top relevant text chunks and their relevance scores.
    """
    try:
        output = ""
        retriever = PaperRetriever()
        results = retriever.search(
            query_text, paper_arxiv_id, num_results, dense_limit, sparse_limit
        )
        for point in results.points:
            output += f"Score: {point.score}\n"
            output += point.payload.get('text', '').strip() + "\n\n"
        return output
    except Exception as e:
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
    logger.debug(f"Searching the web for: {query}")
    logger.debug(f"tool_config: {tool_config}")

    response = await tavily_client.search(
        query=query,
        search_depth=tool_config.get('search_depth', 'basic'),       # ['basic', 'advanced', 'fast', 'ultra-fast'] # NOTE: we keep it to basic, but advanced is better for general web searches
        max_results=min(max_results, 4),    # Keep it tight. 3 is usually plenty for a specific gap . # NOTE: We hardcoded 4 above, later it should be in a config.py
        include_raw_content=False,  # Keep this False to prevent the 80K token explosion
        include_answer=False        # We just want the snippets, your worker LLM will synthesize it
    )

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
