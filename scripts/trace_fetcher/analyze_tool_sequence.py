"""
This script fetches and analyzes the LangSmith tool sequence for a given project.

Usage:
    # 1. Compact Mode (Default)
    # Only shows the general flow (which Agent ran which LLM, and which tools were requested).
    # Fetches the latest trace automatically.
    python analyze_tool_sequence.py

    # 2. Detailed Mode
    # Shows full tool outputs and LLM reasoning.
    python analyze_tool_sequence.py --detailed

    # 3. Specify Trace ID
    # Pass a specific trace ID to analyze a particular execution trace.
    python analyze_tool_sequence.py <trace_id>
    python analyze_tool_sequence.py <trace_id> --detailed
"""

import os
import sys
from langsmith import Client
from dotenv import load_dotenv

load_dotenv("/Users/artmissg/Documents/Projects/paper-to-code/.env")

client = Client()

project = os.environ.get("LANGCHAIN_PROJECT", "default")
print(f"Fetching runs from project: {project}")

import argparse

parser = argparse.ArgumentParser(description="Fetch and analyze LangSmith tool sequence.")
parser.add_argument("trace_id", nargs="?", default=None, help="The trace ID to fetch. If not provided, retrieves the latest trace.")
parser.add_argument("--detailed", action="store_true", help="Show full tool outputs and LLM reasoning.")
args = parser.parse_args()

trace_id = args.trace_id

if not trace_id:
    # Get the latest trace
    root_runs = list(client.list_runs(
        project_name=project,
        execution_order=1,
        limit=1
    ))
    if root_runs:
        trace_id = str(root_runs[0].trace_id)
        print(f"Using latest Trace ID: {trace_id}")
    else:
        print("No traces found.")
        sys.exit(0)
else:
    print(f"Using provided Trace ID: {trace_id}")

# Fetch all runs in the trace
runs = list(client.list_runs(
    project_name=project,
    trace_id=trace_id
))

run_dict = {str(r.id): r for r in runs}
runs.sort(key=lambda r: r.start_time)

for run in runs:
    parent = run_dict.get(str(run.parent_run_id))
    # No fallback API call needed since we fetched the entire trace
    agent_name = parent.name if parent else "Unknown"

    if run.run_type == "tool":
        out_content = run.outputs.get("output", "") if run.outputs else ""
        if isinstance(out_content, dict):
            out_content = out_content.get("content", "")
        
        if isinstance(out_content, str):
            is_error = False
            if "ERROR:" in out_content or "Traceback (most recent call last):" in out_content:
                is_error = True
            elif "exit_code: " in out_content and not "exit_code: 0" in out_content:
                is_error = True
            
            status_icon = "❌ ERROR" if is_error else "✅ SUCCESS"
            print(f"\n[{run.start_time.strftime('%H:%M:%S')}] {status_icon} [Agent: {agent_name}] Tool Executed: {run.name}")
            
            snippet = out_content.strip()
            if snippet:
                if args.detailed:
                    if len(snippet) > 300:
                        snippet = snippet[:300] + "...\n[truncated]"
                    print(f"  Output:\n{snippet}")
                else:
                    first_line = snippet.split('\n')[0]
                    if len(first_line) > 80:
                        first_line = first_line[:77] + "..."
                    if first_line.startswith("$ ") and len(snippet.split('\n')) > 1:
                        next_line = snippet.split('\n')[1]
                        first_line = f"{first_line} | {next_line[:50]}"
                    print(f"  Output: {first_line}")

    if run.run_type == "llm":
        if run.outputs and "generations" in run.outputs:
            for gen in run.outputs["generations"]:
                if isinstance(gen, list) and len(gen) > 0: gen = gen[0]
                if not isinstance(gen, dict): continue
                
                msg = gen.get("message", {})
                kwargs = msg.get("kwargs", {})
                tool_calls = kwargs.get("tool_calls", [])
                
                if tool_calls:
                    print(f"\n[{run.start_time.strftime('%H:%M:%S')}] [Agent: {agent_name}] LLM Run: {run.name} ({str(run.id)[:8]})")
                    if args.detailed:
                        reasoning = kwargs.get('content', '')
                        if not reasoning or not str(reasoning).strip():
                            reasoning = "N/A"
                        print(f"Reasoning:\n{reasoning}")
                    for idx, tc in enumerate(tool_calls):
                        print(f"  {idx+1}. {tc.get('name')} (args: {list(tc.get('args', {}).keys())})")
