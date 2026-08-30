import logging
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from src.agents.nodes import (
    plannerB_base_design,
    plannerB_base_design_eval,
    plannerB_base_design_format,
    plannerB_base_design_format,
    plannerB_gap_filler_synthesizer,
    plannerB_gap_filler_worker,
    plannerB_gap_finder,
    plannerB_task_writer,
    plannerB_task_eval,
    plannerB_task_eval_fixer,
)

from src.agents.state_schemas import (
    PlannerBBaseDesignerState,
    PlannerBGapFillerWorkerState,
    PlannerBState,
    PlannerBTaskWriterState,
    PlannerBTaskEvalState,
)

from src.agents.workflows.routers import workflow_base_design_eval_router, workflow_base_design_router,  workflow_planner_b_task_eval_router
from src.agents.workflows.dispatchers import task_writer_workflow_dispatcher, gap_filler_workflow_dispatcher, task_writer_dispatcher_node
from src.agents.tools.tools import rag_search_tool, submit_verdict, web_search_tavily
from src.core.logger import get_logger

base_logger = get_logger(__name__)


# ------ Gap Filler
async def create_plannerB_gap_filler_workflow(paper_arxiv_id, draw_and_save_graph=False):
    """Builds and compiles the Planner B Gap Filler graph."""
    logger = logging.LoggerAdapter(base_logger, extra={"paper_arxiv_id": paper_arxiv_id, "workflow": "planner_b_gap_filler"})
    logger.info("🛠️ Building Planner B Gap Filler workflow...")

    # ------------- worker subgraph -------------
    worker_builder = StateGraph(state_schema=PlannerBGapFillerWorkerState)
    worker_builder.add_node("worker", plannerB_gap_filler_worker)
    tools = [web_search_tavily]
    worker_builder.add_node("tools", ToolNode(tools=tools))

    worker_builder.add_edge(START, "worker")
    worker_builder.add_conditional_edges(
        "worker",
        tools_condition,
        path_map={
            "tools": "tools",
            "__end__": END,
        },
    )
    worker_builder.add_edge("tools", "worker")

    gap_filler_subgraph = worker_builder.compile()

    # ------------- main graph -------------
    graph_builder = StateGraph(state_schema=PlannerBState)

    # add nodes
    graph_builder.add_node('PlannerB_gap_finder', plannerB_gap_finder)
    graph_builder.add_node("PlannerB_gap_filler_worker_subgraph", gap_filler_subgraph)
    graph_builder.add_node("PlannerB_gap_filler_synthesizer", plannerB_gap_filler_synthesizer)

    # add edge
    graph_builder.add_edge(START, "PlannerB_gap_finder")
    graph_builder.add_conditional_edges(
        "PlannerB_gap_finder",
        gap_filler_workflow_dispatcher,  # returns list[Send("PlannerB_gap_filler_worker", {...})] or routes straight to synthesizer
        path_map=["PlannerB_gap_filler_synthesizer", "PlannerB_gap_filler_worker_subgraph"],
    )
    graph_builder.add_edge("PlannerB_gap_filler_worker_subgraph", "PlannerB_gap_filler_synthesizer")
    graph_builder.add_edge("PlannerB_gap_filler_synthesizer", END)

    # buidling graph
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

    logger.info("✅ Planner B Gap Filler workflow compiled successfully.")
    return graph

# -------------------- Designer --------------------
def create_plannerB_design_workflow(paper_arxiv_id, draw_and_save_graph=False):
    """Builds and compiles the Planner B Designer graph."""
    logger = logging.LoggerAdapter(base_logger, extra={"paper_arxiv_id": paper_arxiv_id, "workflow": "planner_b_designer"})
    logger.info("🛠️ Building Planner B Designer workflow...")

    graph_builder = StateGraph(state_schema=PlannerBBaseDesignerState)
    tools = [web_search_tavily, rag_search_tool, submit_verdict] # ! Make sure this tool list matches the tool list used in the nodes

    graph_builder.add_node('base_designer', plannerB_base_design)
    graph_builder.add_node('base_designer_eval', plannerB_base_design_eval)
    graph_builder.add_node("tools", ToolNode(tools=tools, messages_key='eval_message_history'))
    graph_builder.add_node('base_designer_formatter', plannerB_base_design_format)

    graph_builder.add_edge(START, 'base_designer')
    graph_builder.add_conditional_edges(
        'base_designer',
        workflow_base_design_router,
        {
            'base_designer_formatter': 'base_designer_formatter',
            'base_designer_eval': 'base_designer_eval',
        }
    )
    graph_builder.add_conditional_edges(
        'base_designer_eval',
        workflow_base_design_eval_router,
        {
            'tools': 'tools',
            'base_designer': 'base_designer',
            'base_designer_formatter': 'base_designer_formatter',
        }
    )
    graph_builder.add_edge("tools", "base_designer_eval")
    graph_builder.add_edge('base_designer_formatter', END)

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

    logger.info("✅ Planner B Designer workflow compiled successfully.")
    return graph


# ------ Task Writer
def create_detailed_task_writer_workflow(paper_arxiv_id, draw_and_save_graph=False):
    """Builds and compiles the Planner B Detailed Task Writer graph."""
    logger = logging.LoggerAdapter(base_logger, extra={"paper_arxiv_id": paper_arxiv_id, "workflow": "planner_b_task_writer"})
    logger.info("🛠️ Building Planner B Task Writer workflow...")

    # ------ task writer subgraph ------
    subgraph_builder = StateGraph(PlannerBTaskWriterState)
    subgraph_builder.add_node('task_writer', plannerB_task_writer)
    subgraph_builder.add_edge(START, 'task_writer')
    subgraph_builder.add_edge('task_writer', END)
    task_writer_subgraph = subgraph_builder.compile()

    # ------ main graph ------
    graph_builder = StateGraph(PlannerBBaseDesignerState)
    graph_builder.add_node('PlannerB_task_writer_subgraph', task_writer_subgraph)
    graph_builder.add_node("dispatcher", task_writer_dispatcher_node)

    graph_builder.add_edge(START, "dispatcher")
    graph_builder.add_conditional_edges(
        'dispatcher',
        task_writer_workflow_dispatcher,
        [END, 'PlannerB_task_writer_subgraph']
    )
    graph_builder.add_edge('PlannerB_task_writer_subgraph', 'dispatcher')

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

    logger.info("✅ Planner B Task Writer workflow compiled successfully.")
    return graph


# ------ Task Eval
def create_planner_b_task_eval_workflow(paper_arxiv_id, draw_and_save_graph=False):
    """Builds and compiles the Planner B Task Eval graph."""
    logger = logging.LoggerAdapter(base_logger, extra={"paper_arxiv_id": paper_arxiv_id, "workflow": "planner_b_task_eval"})
    logger.info("🛠️ Building Planner B Task Eval workflow...")

    graph_builder = StateGraph(PlannerBTaskEvalState)

    # add nodes
    graph_builder.add_node('task_eval', plannerB_task_eval)
    graph_builder.add_node('task_eval_fixer', plannerB_task_eval_fixer)

    # add edges
    graph_builder.add_edge(START, 'task_eval')
    graph_builder.add_conditional_edges(
        'task_eval',
        workflow_planner_b_task_eval_router,
        {
            '__end__': '__end__',
            'task_eval': 'task_eval',
            'task_eval_fixer': 'task_eval_fixer',
        }
    )
    graph_builder.add_edge('task_eval_fixer', 'task_eval')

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

    logger.info("✅ Planner B Task Eval workflow compiled successfully.")
    return graph


# ------ Full PlannerB
def create_plannerB_workflow(paper_arxiv_id, draw_and_save_graph=False):
    """Builds and compiles the Planner B graph."""
    logger = logging.LoggerAdapter(base_logger, extra={"paper_arxiv_id": paper_arxiv_id, "workflow": "planner_b"})
    logger.info("🛠️ Building Planner B workflow...")

    graph_builder = StateGraph(PlannerBState)
    graph_builder.add_node("gap_filler", create_plannerB_gap_filler_workflow(paper_arxiv_id))
    graph_builder.add_node("base_designer", create_plannerB_design_workflow(paper_arxiv_id))
    graph_builder.add_node("detailed_task_writer", create_detailed_task_writer_workflow(paper_arxiv_id))
    graph_builder.add_node("task_eval", create_planner_b_task_eval_workflow(paper_arxiv_id))

    graph_builder.add_edge(START, "gap_filler")
    graph_builder.add_edge("gap_filler", "base_designer")
    graph_builder.add_edge("base_designer", "detailed_task_writer")
    graph_builder.add_edge("detailed_task_writer", "task_eval")
    graph_builder.add_edge("task_eval", END)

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

    logger.info("✅ Planner B workflow compiled successfully.")
    return graph