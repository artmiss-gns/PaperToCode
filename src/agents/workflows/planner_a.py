import logging
from langgraph.graph import END, START, StateGraph
from src.agents.nodes import (
    plannerA_context_generation,
    plannerA_local_gap_filling,
    plannerA_synthesizer,
)
from src.agents.state_schemas import PlannerAState
from src.core.logger import get_logger


base_logger = get_logger(__name__)

def create_plannerA_workflow(paper_arxiv_id, draw_and_save_graph=False):
    """Builds and compiles the Planner A graph for constraint extraction."""
    logger = logging.LoggerAdapter(base_logger, extra={'arxiv_id': paper_arxiv_id, "workflow": "planner_a"})
    logger.info("🛠️ Building Planner A workflow...")

    graph_builder = StateGraph(PlannerAState)

    # nodes
    graph_builder.add_node("plannerA_context_generation", plannerA_context_generation)
    graph_builder.add_node("plannerA_local_gap_filling", plannerA_local_gap_filling)
    graph_builder.add_node("plannerA_synthesizer", plannerA_synthesizer)

    # edges
    graph_builder.add_edge(START, "plannerA_context_generation")
    graph_builder.add_edge("plannerA_context_generation", "plannerA_local_gap_filling")
    graph_builder.add_edge("plannerA_local_gap_filling", "plannerA_synthesizer")
    graph_builder.add_edge("plannerA_synthesizer", END)

    # compile
    plannerA_graph = graph_builder.compile()
    
    if draw_and_save_graph:
        try:
            import sys
            function_name = sys._getframe().f_code.co_name
            png_bytes = plannerA_graph.get_graph().draw_mermaid_png()
            with open(f".graphs/graph_structure_{function_name}.png", "wb") as f:
                f.write(png_bytes)
            print(f"Graph successfully saved to .graphs/graph_structure_{function_name}.png!")
        except Exception as e:
            print(f"Could not generate PNG: {e}")

    logger.info("✅ Planner A workflow compiled successfully.")
    return plannerA_graph
