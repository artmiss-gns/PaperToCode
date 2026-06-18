from src.core.models import get_gemini_client, get_qdrant_client
from src.core.config import settings
from fastembed import SparseTextEmbedding, SparseEmbedding
from qdrant_client import models
import uuid
from typing import List, Literal
from src.rag.chunker import Chunk
from google.genai import types
from pydantic import validate_call

class QdrantVectorStore:
    def __init__(self):
        self.qdrant_client = get_qdrant_client()
        self.gemini_client = get_gemini_client()
        self.sparse_model = SparseTextEmbedding(model_name=settings.rag_config.sparse_model_name)
        self.collection_name = settings.db.collection_name # db name
        self._create_collection()

    def _create_collection(self) -> None:
        if self.qdrant_client.collection_exists(collection_name=self.collection_name):
            print(f"Collection ({self.collection_name}) already exists. Skipping initialization.")
            return
        
        print("Creating collection.")
        self.qdrant_client.create_collection(
            collection_name=self.collection_name,
            # dense config
            vectors_config={
                'dense': models.VectorParams(
                    size=settings.rag_config.dense_dim, # Note, we are setting both model embed size and the db size the same, they can be different though
                    distance=models.Distance.COSINE,
                )
            },
            # sparse config
            sparse_vectors_config={
                'sparse': models.SparseVectorParams()
            }
        )

        print(f"Collection ({self.collection_name}) created successfully in Qdrant at {('persistent storage') if hasattr(settings.db, 'path') else ('memory')}.")

    @validate_call
    def get_dense_embedding(
        self, text_content: str | List[str] | List[Chunk], task_type: Literal['RETRIEVAL_DOCUMENT', 'RETRIEVAL_QUERY']
    ) -> List[list[float]]:
        if isinstance(text_content, list) and isinstance(text_content[0], Chunk):
            text_content = [chunk.raw_text for chunk in text_content]
        elif isinstance(text_content, list) and isinstance(text_content[0], str):
            pass
        elif isinstance(text_content, str):
            text_content = [text_content]

        contents = [types.Content(parts=[types.Part(text=t)]) for t in text_content]
        response = self.gemini_client.models.embed_content(
            model=settings.rag_config.dense_model_name, # NOTE, we are setting both model embed size and the db size the same, they can be different though
            contents=contents,
            config={
                "output_dimensionality": settings.rag_config.dense_dim,
                'task_type': task_type,
            }
        )
        return [emb.values for emb in response.embeddings]

    def get_sparse_embedding(self, text_content: str | List[str] | List[Chunk]) -> List[SparseEmbedding]:
        if isinstance(text_content, list) and isinstance(text_content[0], Chunk):
            text_content = [chunk.raw_text for chunk in text_content]
        elif isinstance(text_content, list) and isinstance(text_content[0], str):
            pass
        elif isinstance(text_content, str):
            text_content = [text_content]
        else:
            raise TypeError(f"Invalid type for text_content: {type(text_content)}. Expected str, List[str], or List[Chunk].")

        return list(self.sparse_model.embed(text_content))

    # FIXME: Separate add_chunks and retrieve methods when adding agents. Agent shouldn't have access to add_chunks() function
    def add_chunks(self, chunk_list: List[Chunk], paper_arxiv_id: str, paper_name: str, rewrite: bool = False):
        '''add chunks to the collection'''

        # TODO: Optimize the search for existing chunks
        # TODO: Add cacheing ?!

        existing_chunks, _ = self.qdrant_client.scroll(
            collection_name=self.collection_name,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key='paper_arxiv_id',
                        match=models.MatchValue(value=paper_arxiv_id)
                    )
                ]
            ),
            limit=1,
            with_payload=False,
            with_vectors=False
        )

        if existing_chunks:
            if not rewrite:
                print(f"Chunks for paper {paper_arxiv_id} already exist. Skipping chunk addition.")
                return
            else:
                print(f"Chunks for paper {paper_arxiv_id} already exist. Deleting existing chunks for rewrite.")
                self.qdrant_client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.FilterSelector(
                        filter=models.Filter(
                            must=[
                                models.FieldCondition(
                                    key="paper_arxiv_id",
                                    match=models.MatchValue(value=paper_arxiv_id)
                                )
                            ]
                        )
                    )
                )

        dense_vectors = self.get_dense_embedding(chunk_list, task_type="RETRIEVAL_DOCUMENT") # NOTE -> if you change the model, these values might change
        sparse_vectors = self.get_sparse_embedding(chunk_list)
        sparse_vectors = [models.SparseVector(
            indices=sv.indices,
            values=sv.values,
        ) for sv in sparse_vectors]

        payloads = []
        ids = []
        for index, chunk in enumerate(chunk_list):
            # constructing the payload
            payload = {
                'paper_arxiv_id': paper_arxiv_id,
                'paper_name': paper_name,
                'header_path': chunk.header_path_display,
                'chunk_id': index,
                'text': chunk.raw_text,
            }

            # constructing the point id
            unique_string = f"{paper_arxiv_id}_{index}"
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, unique_string))

            # add the itmes constructed above to the lists
            payloads.append(payload)
            ids.append(point_id)

        self.qdrant_client.upsert(
            collection_name=self.collection_name,
            points=models.Batch(
                ids=ids,
                vectors={
                    'dense': dense_vectors,
                    'sparse': sparse_vectors,
                },
                payloads=payloads
            )
        )
        print(f"added chunk {index}")

    def retrieve(self, query_text: str, num_results: int = 1):
        dense_query_response = self.get_dense_embedding(query_text, task_type="RETRIEVAL_QUERY") # NOTE -> if you change the model, these values might change
        sparse_query_response = self.get_sparse_embedding(query_text)
        sparse_query_response = [models.SparseVector(
            indices=sv.indices,
            values=sv.values,
        ) for sv in sparse_query_response]

        # TODO: we can use batch embedding here for requests when implementig the agents.
        dense_query_response = dense_query_response[0]
        sparse_query_response = sparse_query_response[0]

        search_results = self.qdrant_client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                # Sub-query 1: Search the sparse index
                models.Prefetch(
                    query=sparse_query_response,
                    using="sparse",
                    limit=settings.rag_config.sparse_top_k
                ),
                # Sub-query 2: Search the dense index 
                models.Prefetch(
                    query=dense_query_response,
                    using="dense",
                    limit=settings.rag_config.dense_top_k
                )
            ],
            # query=models.FusionQuery(fusion=models.Fusion.RRF),
            query=models.RrfQuery(
                rrf=models.Rrf(
                    weights=[settings.rag_config.rrf_dense_weight, settings.rag_config.rrf_sparse_weight] # e.g.: dense: 0.6, sparse: 0.4
                )
            ),
            limit=num_results,
        )

        return search_results