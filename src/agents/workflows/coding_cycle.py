import logging
import httpx
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy
from src.agents.state_schemas import CodingCycleState
from src.agents.nodes import manager, coder, tester, HybridToolNode
from src.agents.tools.registry import MANAGER_TOOLS, CODER_TOOLS, TESTER_TOOLS
from src.agents.workflows.routers import workflow_manager_router, workflow_coder_router, workflow_tester_router
from src.core.logger import get_logger

base_logger = get_logger(__name__)

def create_coding_cycle_workflow(paper_arxiv_id: str = None, draw_and_save_graph=False):
    """Builds and compiles the Coding Cycle graph."""
    logger = logging.LoggerAdapter(base_logger, extra={"paper_arxiv_id": paper_arxiv_id, "workflow": "coding_cycle"})
    logger.info("🛠️ Building Coding Cycle workflow...")

    graph_builder = StateGraph(CodingCycleState)

    retry_policy = RetryPolicy(
        initial_interval=2.0,
        backoff_factor=2.0,
        max_attempts=3,
        retry_on=(
            ConnectionError, 
            TimeoutError, 
            httpx.RemoteProtocolError,
            httpx.ReadTimeout
        )
        # Note: it will ONLY retry on these specific network interruptions
    )

    # add nodes
    graph_builder.add_node('manager', manager, retry_policy=retry_policy)
    graph_builder.add_node("coder", coder, retry_policy=retry_policy)
    graph_builder.add_node("tester", tester, retry_policy=retry_policy)
    graph_builder.add_node("manager_tools", HybridToolNode(tools=MANAGER_TOOLS, messages_key='manager_messages'))
    graph_builder.add_node("coder_tools", HybridToolNode(tools=CODER_TOOLS, messages_key='coder_messages'))
    graph_builder.add_node("tester_tools", HybridToolNode(tools=TESTER_TOOLS, messages_key='tester_messages'))

    # add edges
    graph_builder.add_edge(START, 'manager')
    graph_builder.add_conditional_edges(
        'manager',
        workflow_manager_router,
        {
            'manager_tools': 'manager_tools',
            'manager': 'manager',
            'coder': 'coder',
            '__end__': END,
        }
    )
    graph_builder.add_edge('manager_tools', 'manager')

    graph_builder.add_conditional_edges(
        'coder',
        workflow_coder_router,
        {
            'manager': 'manager',
            'tester': 'tester',
            'coder_tools': 'coder_tools',
            'coder': 'coder',
        }
    )
    graph_builder.add_edge('coder_tools', 'coder')

    graph_builder.add_conditional_edges(
        'tester',
        workflow_tester_router,
        {
            'manager': 'manager',
            'coder': 'coder',
            'tester_tools': 'tester_tools',
            'tester': 'tester',
        }
    )
    graph_builder.add_edge('tester_tools', 'tester')

    graph = graph_builder.compile()
    
    if draw_and_save_graph:
        try:
            import sys
            function_name = sys._getframe().f_code.co_name
            png_bytes = graph.get_graph().draw_mermaid_png()
            with open(f".graphs/graph_structure_{function_name}.png", "wb") as f:
                f.write(png_bytes)
            print(f"Graph successfully saved to .graphs/graph_structure_{function_name}.png!")
        except Exception as e:
            print(f"Could not generate PNG: {e}")

    logger.info("✅ Coding Cycle workflow compiled successfully.")
    return graph
