from src.rag.chunker import chunk_markdown_document
from src.rag.preprocess import fetch_paper, strip_latex_comments, SAVE_DIR
from src.core.config import settings
from src.rag.vectore_store import PaperVectorStore, PaperRetriever
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from src.agents.state_schemas import PlannerAState
from src.agents.nodes import plannerA_context_generation, plannerA_local_gap_filling, plannerA_synthesizer
load_dotenv()


def ingest_paper(paper_arxiv_id: str):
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


def query_db(query_text: str):
    retriever = PaperRetriever()
    results = retriever.search(query_text, 1)

    print(f"--- Fetched Chunks for Query: '{query_text}' ---\n")
    for hit in results.points:
        print(f"Score (RRF): {hit.score:.4f}")
        print(f"Section:     {hit.payload['header_path']}")
        # print(f"Text Snippet:\n{hit.payload['text']}")
        print("\n"*1)
        print("-" * 50)


def build_graph():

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

    # from IPython.display import Image, display
    # display(Image(plannerA_graph.get_graph().draw_mermaid_png()))
    # print(plannerA_graph.get_graph().draw_mermaid())

    return plannerA_graph

def main():
    # ingest a paper
    paper_arxiv_id = '1706.03762'
    ingest_paper(paper_arxiv_id)

    # build the graph
    plannerA_graph = build_graph()

    # run
    # TODO store the output of Planner A in the db in another collectoin
    # NOTE: In production, you don't do this, you can inherit the `paper_arxiv_id` automatically from the parent graph
    result = plannerA_graph.invoke(
        {'paper_arxiv_id': paper_arxiv_id}
    )

    print("---Planner A Results---\n")
    print(result['final_planning_context'])
    print("\n" + "-" * 50)


# TODO: Save each step of the system in a db

if __name__ == '__main__':
    main()
# tracer_provider.shutdown()
