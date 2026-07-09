# src/core/models.py
from google import genai
from qdrant_client import QdrantClient
from src.core.config import settings
from langchain_openai import ChatOpenAI
from langchain_deepseek import ChatDeepSeek
import atexit
import sys
from typing import Literal, Optional

def _close_qdrant_client():
    """Gracefully closes the global Qdrant client before Python shuts down."""
    client = sys.modules.get("QDRANT_GLOBAL_CLIENT")
    if client is not None:
        print("\nShutting down Qdrant connection gracefully...")
        try:
            client.close()
        except Exception:
            pass

# Register the cleanup function to run right before the script exits
atexit.register(_close_qdrant_client)

# TODO: When using docker in production, there is no need to hadnle the client this way.
def get_qdrant_client() -> QdrantClient:
    """Returns a bulletproof singleton instance of the Qdrant Client."""

    # Use Python's global system memory to bypass double-import file locks
    if "QDRANT_GLOBAL_CLIENT" not in sys.modules:
        if hasattr(settings.db, "path") and settings.db.path:
            print(f"Initializing local Qdrant engine at: {settings.db.path}")
            client = QdrantClient(path=str(settings.db.path))
        elif hasattr(settings.db, "location") and settings.db.location:
            print(f"Connecting to remote Qdrant at: {settings.db.location}")
            client = QdrantClient(location=settings.db.location)
        else:
            print("Initializing in-memory Qdrant database.")
            client = QdrantClient(location=":memory:")

        # Lock it into system memory
        sys.modules["QDRANT_GLOBAL_CLIENT"] = client

    return sys.modules["QDRANT_GLOBAL_CLIENT"]

def get_gemini_client():
    """Returns a singleton instance of the Gemini API Client."""
    return genai.Client(api_key=settings.gemini_api_key)


def get_deepseek_v4_flash(temperature=None, extra_body: dict = {}) -> ChatDeepSeek:
    """
    Returns the base ChatDeepSeek client.
    """

    if extra_body == {}:
        extra_body = {
            "chat_template_kwargs": {
                "thinking": False,
                "enable_thinking": False,
            },
        }

    extra_body["provider"] = {
            "allow_fallbacks": True,
            "order": ["baidu"],
            # "sort": "throughput" 
        }
    return ChatDeepSeek(
        base_url="https://openrouter.ai/api/v1",
        api_key=settings.openrouter_api_key,
        model="deepseek/deepseek-v4-flash",
        temperature=temperature,
        extra_body=extra_body,
    )
    # NOTE: Updated to use ChatDeepSeek client instead of ChatOpenAI because ChatOpenAI doens't show reasoning content

def get_deepseek_v4_pro(temperature=None, extra_body: Optional[dict] = None) -> ChatDeepSeek:
    """
    Returns the base ChatDeepSeek client.
    """
    if extra_body == {}:
        extra_body = {
            "chat_template_kwargs": {
                "thinking": False,
                "enable_thinking": False,
            }
        }
    return ChatDeepSeek(
        base_url="https://openrouter.ai/api/v1",
        api_key=settings.openrouter_api_key,
        model="deepseek/deepseek-v4-pro",
        temperature=temperature,
        extra_body=extra_body,
    )


# tencent/hy3:free
# openai/gpt-oss-120b:free
# poolside/laguna-m.1:free
# nvidia/nemotron-3-ultra-550b-a55b:free
def get_openrouter_client(
    model: str,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    top_p: Optional[float] = None,
    reasoning_effort: Optional[Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]] = None,
    reasoning_budget: Optional[int] = None,
    exclude_reasoning: bool = False,
    timeout: Optional[float] = None,
    max_retries: Optional[int] = None,
    extra_body: Optional[dict] = None,
) -> ChatOpenAI | ChatDeepSeek:
    """
    Returns a unified LangChain chat client configured for any model on OpenRouter.
    Uses ChatDeepSeek for DeepSeek models (to preserve reasoning_content)
    and ChatOpenAI for others.
    """
    body = extra_body or {}
    
    if not body and reasoning_effort is None and reasoning_budget is None:
        body = {
            "chat_template_kwargs": {
                "thinking": False,
                "enable_thinking": False,
            },
            "reasoning": {
                "exclude": True
            }
        }
    else:
        reasoning_config = {}
        if reasoning_effort is not None:
            reasoning_config["effort"] = reasoning_effort
        if reasoning_budget is not None:
            reasoning_config["max_tokens"] = reasoning_budget
        if exclude_reasoning:
            reasoning_config["exclude"] = True
            
        if reasoning_config:
            body["reasoning"] = reasoning_config

        # For provider compatibility (e.g. DeepInfra / Together)
        if reasoning_budget is not None:
            chat_template_kwargs = body.setdefault("chat_template_kwargs", {})
            chat_template_kwargs.setdefault("thinking_budget", reasoning_budget)
            chat_template_kwargs.setdefault("thinking", True)
            chat_template_kwargs.setdefault("enable_thinking", True)

    client_kwargs = {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": settings.openrouter_api_key,
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
        "timeout": timeout,
        "max_retries": max_retries,
        "extra_body": body,
    }

    if "deepseek" in model.lower():
        return ChatDeepSeek(**client_kwargs)
        
    return ChatOpenAI(**client_kwargs)