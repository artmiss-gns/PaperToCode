from src.core.clients import get_gemini_client, get_qdrant_client
from src.core.config import settings
from fastembed import SparseTextEmbedding, SparseEmbedding
import uuid
from typing import List, Literal
from src.rag.chunker import Chunk
from google.genai import types
from pydantic import validate_call
from src.core.logger import get_logger

logger = get_logger(__name__)

class DualEmbedder:
    """Handles all text-to-vector transformations (Dense + Sparse)."""

    def __init__(self) -> None:
        self.qdrant_client = get_qdrant_client()
        self.gemini_client = get_gemini_client()
        # TODO: It re-downloads the model every time, find a way to cache it
        self.sparse_model = SparseTextEmbedding(
            model_name=settings.rag_config.sparse_model_name
        )

    @validate_call
    def get_dense_embedding(
        self,
        text_content: str | List[str] | List[Chunk],
        task_type: Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"],
    ) -> List[list[float]]:
        logger.debug("Getting dense embedding")
        if isinstance(text_content, list) and isinstance(text_content[0], Chunk):
            text_content = [chunk.raw_text for chunk in text_content]
        elif isinstance(text_content, list) and isinstance(text_content[0], str):
            pass
        elif isinstance(text_content, str):
            text_content = [text_content]

        contents = [types.Content(parts=[types.Part(text=t)]) for t in text_content]
        response = self.gemini_client.models.embed_content(
            model=settings.rag_config.dense_model_name,  # NOTE, we are setting both model embed size and the db size the same, they can be different though
            contents=contents,
            config={
                "output_dimensionality": settings.rag_config.dense_dim,
                "task_type": task_type,
            },
        )
        return [emb.values for emb in response.embeddings]

    def get_sparse_embedding(
        self, text_content: str | List[str] | List[Chunk]
    ) -> List[SparseEmbedding]:
        logger.debug("Getting sparse embedding")
        if isinstance(text_content, list) and isinstance(text_content[0], Chunk):
            text_content = [chunk.raw_text for chunk in text_content]
        elif isinstance(text_content, list) and isinstance(text_content[0], str):
            pass
        elif isinstance(text_content, str):
            text_content = [text_content]
        else:
            raise TypeError(
                f"Invalid type for text_content: {type(text_content)}. Expected str, List[str], or List[Chunk]."
            )

        return list(self.sparse_model.embed(text_content))
