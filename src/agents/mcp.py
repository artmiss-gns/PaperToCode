import os
from langchain_mcp_adapters.client import MultiServerMCPClient
from src.core.config import settings

MCP_CONFIG = {
    "serper": {
        "command": "serper-mcp-server", # added with
        "args": [],
        "env": {
            "SERPER_API_KEY": settings.serper_api_key,
            "PATH": os.environ.get("PATH", "")
        },
        "transport": "stdio",
    },
}

ACTIVE_WEB_SEARCH_TOOLS_LIST = [
    # --- Serper ----
    "google_search",
    "webpage_scrape",
    "google_search_scholar"
    # NOTE: if using image is added later on the stack, we can include "google_search_images"
]

mcp_client = MultiServerMCPClient(MCP_CONFIG)


async def get_web_search_mcp_tool() -> list:
    all_tools = await mcp_client.get_tools()
    return [tool for tool in all_tools if tool.name in ACTIVE_WEB_SEARCH_TOOLS_LIST]
