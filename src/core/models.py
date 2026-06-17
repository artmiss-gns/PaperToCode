# src/core/models.py
from google import genai  # Or whatever framework wrapper you are using
from qdrant_client import QdrantClient
from src.core.config import settings

def get_qdrant_client() -> QdrantClient:
    if hasattr(settings.db, 'location') and settings.db.location:
        return QdrantClient(location=settings.db.location)
    if hasattr(settings.db, 'path') and settings.db.path:
        return QdrantClient(path=settings.db.path)
    return QdrantClient(location=":memory:")

def get_gemini_client() -> genai.Client:
    return genai.Client(api_key=settings.gemini_api_key)


# 2. Model Registry Namespace (Clean interface for your agents)
class ModelRegistry:
    """
    Provides a clean interface for agents to request specific models.
    Keeps definitions centralized but evaluation lazy.
    """
    
    @classmethod
    def get_fast_model(cls):
        """Used for simple tasks like chunk parsing or summarization."""
        client = get_gemini_client()
        # Return your framework's wrapper instance
        return client.models.create(model="gemini-2.5-flash")

    @classmethod
    def get_reasoning_model(cls):
        """Used for complex agent loop routing and planning."""
        client = get_gemini_client()
        return client.models.create(model="gemini-2.5-pro")