import argparse
import json
import os
import sys
from datetime import datetime
from langsmith import Client
from dotenv import load_dotenv

load_dotenv()

def print_structured_run(run, level: int = 0):
    # Root graph trace
    if level == 0:
        print(f"\n=== GRAPH TRACE: {run.name} ({run.id}) ===")
        return
        
    indent = "  " * (level - 1)
    
    # 1. Graph Nodes (usually depth 1)
    if run.run_type == "chain" and level == 1:
        print(f"\n{indent}➤ NODE: {run.name}")
        print(f"{indent}  Run ID: {run.id}")
        if run.inputs:
            state = run.inputs.get("input", run.inputs)
            if isinstance(state, dict):
                if not run.name.endswith("_tools"):
                    task_name = state.get("current_task_name", "")
                    if not task_name:
                        task_name = "Unknown"
                    
                    print(f"{indent}  Task: {task_name}")
                    
                    round_keys = {k: v for k, v in state.items() if k.endswith("_round")}
                    if round_keys:
                        print(f"{indent}  Round Limits:")
                        for k, v in round_keys.items():
                            print(f"{indent}      {k}: {v}")
                    
                    try:
                        state_str = json.dumps(state, default=str, indent=2)
                    except Exception:
                        state_str = str(state)
                    
                    state_str_indented = state_str.replace('\n', f'\n{indent}      ')
                    print(f"{indent}  📦 State:\n{indent}      {state_str_indented}")
            else:
                print(f"{indent}  Input fields: {run.inputs}")
                
    # 2. LLM Decisions
    elif run.run_type == "llm":
        if run.outputs and "generations" in run.outputs:
            v = run.outputs["generations"]
            if isinstance(v, list) and v:
                generation = v[0]
                if isinstance(generation, list) and generation:
                    generation = generation[0]
                
                if not isinstance(generation, dict):
                    return
                    
                message = generation.get("message", {})
                kwargs = message.get("kwargs", {})
                additional_kwargs = kwargs.get("additional_kwargs", {})
                
                # Print Reasoning
                reasoning = additional_kwargs.get("reasoning_content", "")
                if reasoning:
                    reasoning_str = str(reasoning).replace('\n', f'\n{indent}      ')
                    print(f"{indent}🧠 Reasoning:\n{indent}      {reasoning_str}")
                
                # Extract Tool Calls
                tool_calls = kwargs.get("tool_calls", [])
                if tool_calls:
                    for tc in tool_calls:
                        args = tc.get("args", {})
                        args_str = ", ".join([f"{k}={repr(val)[:40]}..." if len(repr(val))>40 else f"{k}={repr(val)}" for k, val in args.items()])
                        print(f"{indent}🤖 Decision: {tc.get('name')}({args_str})")
                else:
                    # If it didn't call a tool, maybe it just replied text
                    content = kwargs.get("content", "")
                    if content:
                        content_str = str(content).replace('\n', ' ')
                        preview = (content_str[:100] + "...") if len(content_str) > 100 else content_str
                        print(f"{indent}🤖 Response: {preview}")
                        
    # 3. Tool Executions
    elif run.run_type == "tool":
        out_str = "OK"
        out_full = "OK"
        if run.error:
            out_str = f"ERROR: {run.error}"
            out_full = f"ERROR: {run.error}"
        elif run.outputs and "output" in run.outputs:
            out_content = run.outputs.get("output", "")
            # LangGraph sometimes wraps tool outputs in a dict with 'content'
            if isinstance(out_content, dict) and "content" in out_content:
                out_content = out_content["content"]
                
            out_val = str(out_content).replace("\n", " ")
            out_str = (out_val[:80] + "...") if len(out_val) > 80 else out_val
            
            if isinstance(out_content, (dict, list)):
                try:
                    out_full = json.dumps(out_content, default=str, indent=2)
                except:
                    out_full = str(out_content)
            else:
                out_full = str(out_content)
                
        try:
            in_full = json.dumps(run.inputs, default=str, indent=2)
        except:
            in_full = str(run.inputs)
             
        print(f"{indent}🛠️  Executed {run.name} -> {out_str}")
        print(f"{indent}  Run ID: {run.id}")
        
        in_str_indented = in_full.replace('\n', f'\n{indent}      ')
        out_full_indented = out_full.replace('\n', f'\n{indent}      ')
        
        print(f"{indent}  📥 Inputs:\n{indent}      {in_str_indented}")
        print(f"{indent}  📤 Outputs:\n{indent}      {out_full_indented}")

def main():
    parser = argparse.ArgumentParser(description="Fetch and structure LangSmith traces (High-Level).")
    parser.add_argument("--trace-id", type=str, help="Specific Trace ID to fetch", default=None)
    parser.add_argument("--project", type=str, help="LangSmith project name (defaults to LANGCHAIN_PROJECT or 'default')", default=os.environ.get("LANGCHAIN_PROJECT", "default"))
    parser.add_argument("--limit", type=int, help="Number of recent traces to show if trace-id is not provided", default=1)
    parser.add_argument("--types", type=str, help="Comma separated run types to filter (e.g. llm,chain,tool)", default="llm,tool,agent,chain")
    parser.add_argument("--output", "-o", type=str, help="Optional file path to save the output instead of printing to console", default=None)
    args = parser.parse_args()

    if args.output:
        sys.stdout = open(args.output, "w", encoding="utf-8")

    # Client looks for LANGSMITH_API_KEY environment variable
    client = Client()
    allowed_types = [t.strip() for t in args.types.split(",")]

    runs = []
    if args.trace_id:
        trace_ids = [t.strip() for t in args.trace_id.split(",") if t.strip()]
        print(f"Fetching trace hierarchy for Trace IDs: {trace_ids}...\n")
        # Fetch all runs associated with the trace tree
        for tid in trace_ids:
            runs.extend(list(client.list_runs(project_name=args.project, trace_id=tid)))
        
        # Output trace IDs at the very top for the UI to parse
        print(f"=== TRACE IDS: {', '.join(trace_ids)} ===")
    else:
        print(f"Fetching latest {args.limit} trace(s) from project '{args.project}'...\n")
        # Get root runs first to find the trace IDs
        root_runs = list(client.list_runs(
            project_name=args.project, 
            is_root=True, 
            limit=args.limit
        ))
        
        if not root_runs:
            print("No traces found.")
            return
            
        trace_ids = [str(r.id) for r in root_runs]
        print(f"=== TRACE IDS: {', '.join(trace_ids)} ===")
        
        for root in root_runs:
            print(f"Discovered Trace ID: {root.id} (Name: {root.name})")
            # Fetch the whole tree for this trace
            runs.extend(client.list_runs(project_name=args.project, trace_id=root.id))
        print("-" * 50 + "\n")

    if not runs:
        print("No runs found for the given criteria.")
        return
        
    # Sort by start_time to keep chronological order
    runs.sort(key=lambda r: r.start_time or datetime.min)
    
    for run in runs:
        # Filter for relevant run types
        if run.run_type in allowed_types:
            # Compute indentation depth based on dotted_order
            depth = len(run.dotted_order.split('.')) - 1 if run.dotted_order else 0
            
            # Avoid printing deeply nested / noisy tools unless they are important
            if run.run_type == "tool" and depth > 4:
                continue
                
            print_structured_run(run, level=depth)

if __name__ == "__main__":
    main()
