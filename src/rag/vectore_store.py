from qdrant_client import models
from src.core.clients import get_qdrant_client
from src.rag.embedder import DualEmbedder
from src.core.config import settings
from typing import List
from src.rag.chunker import Chunk
import uuid
from src.core.logger import get_logger

logger = get_logger(__name__)

class PaperVectorStore:
    """WRITE ONLY: Used by the ingestion pipeline to add new papers."""

    def __init__(self) -> None:
        self.qdrant_client = get_qdrant_client()
        self.embedder = DualEmbedder()
        self.collection_name = settings.db.collection_name
        self._create_collection()

    def _create_collection(self) -> None:
        if self.qdrant_client.collection_exists(collection_name=self.collection_name):
            logger.debug(f"Collection ({self.collection_name}) already exists. Skipping initialization.")
            return

        logger.debug(f"Creating collection {self.collection_name}")
        self.qdrant_client.create_collection(
            collection_name=self.collection_name,
            # dense config
            vectors_config={
                "dense": models.VectorParams(
                    size=settings.rag_config.dense_dim,  # Note, we are setting both model embed size and the db size the same, they can be different though
                    distance=models.Distance.COSINE,
                )
            },
            # sparse config
            sparse_vectors_config={"sparse": models.SparseVectorParams()},
        )

        # indexing paper_arxiv_id for fast filtering
        # currently, if you have created the db already, this block won't work becuase we check if the index already exists and return
        self.qdrant_client.create_payload_index(
            collection_name=self.collection_name,
            field_name="paper_arxiv_id",
            field_schema="keyword"
        )

        logger.info(
            f"Collection ({self.collection_name}) created successfully in Qdrant at {('persistent storage') if hasattr(settings.db, 'path') else ('memory')}."
        )

    def add_chunks(
        self,
        chunk_list: List[Chunk],
        paper_arxiv_id: str,
        paper_name: str,
        rewrite: bool = False,
    ) -> None:
        """add chunks to the collection"""

        # TODO: Optimize the search for existing chunks
        # TODO: Add cacheing ?!
        logger.debug(f"Add chunks to the collection {self.collection_name}")
        existing_chunks, _ = self.qdrant_client.scroll(
            collection_name=self.collection_name,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="paper_arxiv_id",
                        match=models.MatchValue(value=paper_arxiv_id),
                    )
                ]
            ),
            limit=1,
            with_payload=False,
            with_vectors=False,
        )

        if existing_chunks:
            if not rewrite:
                logger.debug(f"Chunks for paper {paper_arxiv_id} already exist. Skipping chunk addition.")
                return
            else:
                logger.debug(f"Chunks for paper {paper_arxiv_id} already exist. Deleting existing chunks for rewrite.")
                self.qdrant_client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.FilterSelector(
                        filter=models.Filter(
                            must=[
                                models.FieldCondition(
                                    key="paper_arxiv_id",
                                    match=models.MatchValue(value=paper_arxiv_id),
                                )
                            ]
                        )
                    ),
                )

        dense_vectors = self.embedder.get_dense_embedding(chunk_list, task_type="RETRIEVAL_DOCUMENT")  # NOTE -> if you change the model, these values might change
        sparse_vectors = self.embedder.get_sparse_embedding(chunk_list)
        sparse_vectors = [
            models.SparseVector(
                indices=sv.indices,
                values=sv.values,
            )
            for sv in sparse_vectors
        ]

        payloads = []
        ids = []
        for index, chunk in enumerate(chunk_list):
            # constructing the payload
            payload = {
                "paper_arxiv_id": paper_arxiv_id,
                "paper_name": paper_name,
                "header_path": chunk.header_path_display,
                "chunk_id": index,
                "text": chunk.raw_text,
            }

            # constructing the point id
            unique_string = f"{paper_arxiv_id}_{index}"
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, unique_string))

            # add the itmes constructed above to the lists
            payloads.append(payload)
            ids.append(point_id)

        logger.debug(f"Upserting {len(chunk_list)} chunks to the collection {self.collection_name}")
        self.qdrant_client.upsert(
            collection_name=self.collection_name,
            points=models.Batch(
                ids=ids,
                vectors={
                    "dense": dense_vectors,
                    "sparse": sparse_vectors,
                },
                payloads=payloads,
            ),
        )

        logger.info(f"Added {len(chunk_list)} chunks to the collection {self.collection_name}")


class PaperRetriever:
    def __init__(self) -> None:
        self.qdrant_client = get_qdrant_client()
        self.embedder = DualEmbedder()
        self.collection_name = settings.db.collection_name

    def search(self, query_text:str, paper_arxiv_id:str = None, num_results:int = 1, dense_limit:int = 5, sparse_limit:int = 5):
        logger.info(f"RAG -> Searching for query in the collection {self.collection_name}")


        query_arxiv_id_filter = None
        if paper_arxiv_id is not None:
            query_arxiv_id_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="paper_arxiv_id",
                        match=models.MatchValue(value=paper_arxiv_id),
                    )
                ]
            )

        dense_query_response = self.embedder.get_dense_embedding(query_text, task_type="RETRIEVAL_QUERY") # NOTE -> if you change the model, these values might change
        sparse_query_response = self.embedder.get_sparse_embedding(query_text)
        sparse_query_response = [models.SparseVector(
            indices=sv.indices,
            values=sv.values,
        ) for sv in sparse_query_response]

        # FIXME: we can use batch embedding here for requests when implementig the agents.
        dense_query_response = dense_query_response[0]
        sparse_query_response = sparse_query_response[0]

        search_results = self.qdrant_client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                # Sub-query 1: Search the dense index
                models.Prefetch(
                    query=dense_query_response,
                    using="dense",
                    limit=dense_limit
                ),
                # Sub-query 2: Search the sparse index
                models.Prefetch(
                    query=sparse_query_response,
                    using="sparse",
                    limit=sparse_limit,
                ),
            ],
            # query=models.FusionQuery(fusion=models.Fusion.RRF),
            query=models.RrfQuery(
                rrf=models.Rrf(
                    weights=[settings.rag_config.rrf_dense_weight, settings.rag_config.rrf_sparse_weight] # e.g.: dense: 0.6, sparse: 0.4
                )
            ),
            query_filter=query_arxiv_id_filter,
            limit=num_results,
        )

        return search_results

    def get_points_by_id(self, point_ids: List):
        """The exact method Planner A needs to pull raw text by ID."""
        logger.debug(f"RAG -> Getting points by ID: {point_ids}")
        return self.qdrant_client.retrieve(
            collection_name=self.collection_name,
            ids=point_ids,
            with_payload=True,
            with_vectors=False,
        )
