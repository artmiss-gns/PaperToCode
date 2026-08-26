# src/agents/tools/registry.py
"""
Singleton tool registry for coding_cycle.

Built once at import time. Coder and Tester each get their OWN FileToolkit
instance (own root_dir scope, own _read_hashes) — they are conceptually
separate sessions, not a shared toolkit. The same tool objects built here
must be used both in ToolNode(tools=...) at graph-construction time and in
llm.bind_tools(...) inside the node functions — if these ever diverge into
different FileToolkit instances, read-provenance tracking silently splits
across two toolkits that don't know about each other.

NOTE: When adding a new tool, also decide whether it belongs in
HybridToolNode._PARALLEL_SAFE in nodes.py. Read-only tools and independent
subprocess launchers → add the name there too. Write tools, stateful tools,
or tools that depend on a prior read → leave it out; sequential is safe.
"""

from src.agents.tools.file_ops import FileToolkit
from src.agents.tools.tools import (
    log_project_update,
    rag_search_tool,
    web_search_tavily,
    write_task,
    add_sandbox_dependency,
    build_file_tools, 
    tester_router,
    coder_router,
    manager_router,
    manager_tier2_router,
)
from src.core.config import settings


_ROOT_DIR = settings.coding_cycle_config.coding_workspace_dir
_FILE_TOOL_NAMES = [
    'read_file', 'write_file', 'edit_file', 'multi_edit',
    'list_directory', 'delete_file', 'grep', 'run_code',
    'tree', 'run_python_snippet'
]

# TODO: rag_search_tool is not needed for any of these, it can be removed, and added when the Validator node added in next versions.

# ! Make sure the tool list here matches the tools that are defined in the build_file_tools. 
# ---- Manager toolkit
manager_file_toolkit = FileToolkit(root_dir=_ROOT_DIR, max_grep_results=5, role='manager')
_manager_file_tools = build_file_tools(toolkit=manager_file_toolkit, tool_list=None) # tool list is None, hence the manager has access to all tools
MANAGER_FILE_TOOLS = [*_manager_file_tools]
MANAGER_TOOLS = MANAGER_FILE_TOOLS.copy() + [
    add_sandbox_dependency, rag_search_tool, web_search_tavily, manager_router, manager_tier2_router, 
    write_task, log_project_update,
]

# ---- Coder FileKit toolkit
coder_file_toolkit = FileToolkit(root_dir=_ROOT_DIR, max_grep_results=10, role="coder", denied_paths={"tasks/", 'tests/'})
_coder_file_tools = build_file_tools(toolkit=coder_file_toolkit, tool_list=_FILE_TOOL_NAMES)
CODER_TOOLS = [*_coder_file_tools, add_sandbox_dependency, coder_router, web_search_tavily]

# ---- Tester FileKit toolkit
tester_file_toolkit = FileToolkit(root_dir=_ROOT_DIR, max_grep_results=10, role="tester", denied_paths={"tasks/"})
_tester_file_tools = build_file_tools(toolkit=tester_file_toolkit, tool_list=_FILE_TOOL_NAMES)
TESTER_TOOLS = [*_tester_file_tools, add_sandbox_dependency, tester_router, web_search_tavily]