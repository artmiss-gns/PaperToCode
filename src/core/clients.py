# src/core/models.py
from google import genai
from qdrant_client import QdrantClient
from src.core.config import settings
from langchain_openai import ChatOpenAI
from langchain_deepseek import ChatDeepSeek
from langchain_openrouter import ChatOpenRouter
import atexit
import sys
from typing import Literal, Optional, Dict, Any
import copy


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


def get_deepseek_v4_flash(temperature=None, extra_body: dict = None, client: Literal['openai', 'deepseek'] = 'openai') -> ChatOpenAI | ChatDeepSeek:
    """
    Returns the base ChatDeepSeek client.
    """
    model = "deepseek/deepseek-v4-flash"
    body = copy.deepcopy(extra_body) if extra_body else {}

    if not body:
        body = {
            "chat_template_kwargs": {
                "thinking": False,
                "enable_thinking": False,
            },
        }

    # Apply model defaults, allowing task-specific settings to take precedence
    model_defaults = OPENROUTER_MODEL_DEFAULTS.get(model, {})
    default_extra_body = model_defaults.get("extra_body", {})
    if default_extra_body:
        merged_body = copy.deepcopy(default_extra_body)
        body = _deep_update(merged_body, body)

    client_kwargs = {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": settings.openrouter_api_key,
        "model": model,
        "temperature": temperature,
        "extra_body": body,
    }

    if client == 'deepseek':
        return ChatDeepSeek(**client_kwargs)
    # NOTE: Updated to use ChatDeepSeek client instead of ChatOpenAI because ChatOpenAI doens't show reasoning content
    else:
        return ChatOpenAI(**client_kwargs)

# tencent/hy3:free
# openai/gpt-oss-120b:free
# poolside/laguna-m.1:free
# nvidia/nemotron-3-ultra-550b-a55b:free
# xiaomi/mimo-v2.5-pro
def get_chatopenai_client(
    model: str,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    top_p: Optional[float] = None,
    reasoning_effort: Optional[Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]] = None,
    reasoning_budget: Optional[int] = None,
    exclude_reasoning: bool = False,
    timeout: Optional[float] = None,
    max_retries: Optional[int] = 5,
    extra_body: Optional[dict] = None,
) -> ChatOpenAI:
    """
    Returns a unified LangChain chat client configured for any model on OpenRouter.
    Uses ChatDeepSeek for DeepSeek models (to preserve reasoning_content)
    and ChatOpenAI for others.
    """
    body = copy.deepcopy(extra_body) if extra_body else {}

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

    # Apply model defaults, allowing task-specific settings to take precedence
    model_defaults = OPENROUTER_MODEL_DEFAULTS.get(model, {})
    
    # Merge extra_body defaults
    default_extra_body = model_defaults.get("extra_body", {})
    if default_extra_body:
        merged_body = copy.deepcopy(default_extra_body)
        body = _deep_update(merged_body, body)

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

    return ChatOpenAI(**client_kwargs)


# qwen/qwen3.7-flash
# google/gemini-3.7-flash
# ~deepseek/deepseek-v4-flash-latest
def get_openrouter_client(
    # model: str ='stealth/ox-alpha',
    model: str = '~deepseek/deepseek-v4-flash-latest', # default model
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    top_p: Optional[float] = None,
    reasoning_effort: Optional[Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]] = None,
    exclude_reasoning: bool = False,
    # provider_order: Optional[list[str]] = None,
    extra_model_kwargs: Optional[Dict[str, Any]] = None,
) -> ChatOpenRouter:
    """
    Returns a unified LangChain chat client specifically for OpenRouter.
    Avoids OpenAI-specific legacy parameters (like 'extra_body') that cause crashes.
    """
    # Base parameters supported natively by ChatOpenRouter
    client_kwargs = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
    }

    # OpenRouter now supports these directly on the class
    # if provider_order:
    #     client_kwargs["openrouter_provider"] = {"order": provider_order}

    reasoning_config = {}
    if exclude_reasoning:
        reasoning_config["exclude"] = True
    elif reasoning_effort is not None:
        reasoning_config["effort"] = reasoning_effort
        
    if reasoning_config:
        client_kwargs["reasoning"] = reasoning_config

    # 3. Filter out Nones to prevent Pydantic validation errors (like max_retries)
    client_kwargs = {k: v for k, v in client_kwargs.items() if v is not None}

    # Handle custom/advanced parameters using standard model_kwargs
    # If you have OPENROUTER_MODEL_DEFAULTS defined elsewhere, we merge them here.
    model_kwargs = {}
    
    # Safely pull from your global defaults if they exist
    if 'OPENROUTER_MODEL_DEFAULTS' in globals():
        model_defaults = OPENROUTER_MODEL_DEFAULTS.get(model, {})
        # Gracefully handle if your defaults still use the old 'extra_body' format
        if "extra_body" in model_defaults:
            model_kwargs = copy.deepcopy(model_defaults["extra_body"])
        elif "model_kwargs" in model_defaults:
            model_kwargs = copy.deepcopy(model_defaults["model_kwargs"])

    # Merge any specific task kwargs passed into this function
    if extra_model_kwargs:
        model_kwargs = _deep_update(model_kwargs, extra_model_kwargs)
        
    if model_kwargs:
        client_kwargs["model_kwargs"] = model_kwargs

    return ChatOpenRouter(**client_kwargs)


def _deep_update(d, u):
    """Recursively update dictionary d with values from u."""
    for k, v in u.items():
        if isinstance(v, dict) and k in d and isinstance(d[k], dict):
            _deep_update(d[k], v)
        else:
            d[k] = v
    return d


OPENROUTER_MODEL_DEFAULTS = {
    "deepseek/deepseek-v4-flash": {
        "extra_body": {
            "provider": {
                "order": ["gmicloud/fp8", "parasail/fp8", "baidu"],
                "sort": "throughput",
                "allow_fallbacks": False # ! this prevents from using other providers that are not in the list above
            }
        }
    },
    "~deepseek/deepseek-v4-flash-latest":{
        "extra_body": {
            "provider": {
                "order": ["baidu/fp8", "AtlasCloud", "Fireworks"],
                "allow_fallbacks": False # Strict routing prevents cache drops
            }
        }
    },
    "z-ai/glm-5.2": {
        "extra_body": {
            "provider": {
                "order": ["baidu/fp8", "streamlake/fp8"],
                "sort": "price",
                "allow_fallbacks": True
            }
        }
    },
    "qwen/qwen3.7-flash": {
        "extra_body": {
            "provider": {
                "sort": "throughput",
                "allow_fallbacks": True,
            }
        }
    },
}