from src.rag.qdrant_vector_store import QdrantVectorStore
from src.rag.preprocess import fetch_paper, strip_latex_comments, SAVE_DIR
from src.rag.chunker import chunk_markdown_document
from src.core.config import settings


def main():
    paper_arxiv_id = '1706.03762'
    fetch_paper(paper_arxiv_id)
    strip_latex_comments(paper_arxiv_id)

    vector_store_client = QdrantVectorStore()
    chunk_list = chunk_markdown_document(
        paper_file=SAVE_DIR / 'cleaned' / f'{paper_arxiv_id}_cleaned.md',
        chunk_size_low=settings.rag_config.chunk_size_low,
        chunk_size_high=settings.rag_config.chunk_size_high,
        chunk_hard_cap_limit=settings.rag_config.chunk_hard_cap_limit,
    )

    # NOTE: Does it work for all papers to use the first section's title as the name of the paper?
    paper_name = chunk_list[0].sections[0].title
    vector_store_client.add_chunks(chunk_list, paper_arxiv_id=paper_arxiv_id, paper_name=paper_name)

    # query
    query_text = 'Under what specific condition is a self-attention layer computationally faster than a recurrent layer?'
    results = vector_store_client.retrieve(query_text, 1)

    print(f"--- Fetched Chunks for Query: '{query_text}' ---\n")
    for hit in results.points:
        print(f"Score (RRF): {hit.score:.4f}")
        print(f"Section:     {hit.payload['header_path']}")
        # print(f"Text Snippet:\n{hit.payload['text']}")
        print("\n"*1)
        print("-" * 50)

main()
