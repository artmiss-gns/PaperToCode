from langgraph.graph import StateGraph, START, END
from src.agents.state_schemas import PlannerAState
from src.agents.nodes import plannerA_context_generation, plannerA_gap_filling, plannerA_synthesizer

paper_arxiv_id = '1706.03762'
graph_builder = StateGraph(PlannerAState)

# nodes
graph_builder.add_node("plannerA_context_generation", plannerA_context_generation)
graph_builder.add_node("plannerA_gap_filling", plannerA_gap_filling)
graph_builder.add_node("plannerA_synthesizer", plannerA_synthesizer)

# edges
graph_builder.add_edge(START, "plannerA_context_generation")
graph_builder.add_edge("plannerA_context_generation", "plannerA_gap_filling")
graph_builder.add_edge("plannerA_gap_filling", "plannerA_synthesizer")
graph_builder.add_edge("plannerA_synthesizer", END)

# compile
plannerA_graph = graph_builder.compile()

# run
# TODO store the output of Planner A in the db in another collectoin
# NOTE: In production, you don't do this, you can inherit the `paper_arxiv_id` automatically from the parent graph
plannerA_graph.invoke(
    {'paper_arxiv_id': paper_arxiv_id}
)