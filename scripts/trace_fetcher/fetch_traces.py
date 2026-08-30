import argparse
import json
import os
import sys
import shutil
from datetime import datetime
from pathlib import Path
from langsmith import Client
from dotenv import load_dotenv

load_dotenv()

def safe_json_dumps(obj):
    try:
        return json.dumps(obj, indent=2)
    except:
        return str(obj)

def extract_message_content(messages):
    """Extracts content from a list of Langchain message dicts."""
    if not isinstance(messages, list):
        return safe_json_dumps(messages)
    
    out = []
    for m in messages:
        if isinstance(m, dict) and "content" in m:
            role = m.get("id", [""])[-1] if isinstance(m.get("id"), list) else "message"
            content = m.get("content", "")
            out.append(f"### {role}\n```\n{content}\n```\n")
        else:
            out.append(f"```json\n{safe_json_dumps(m)}\n```\n")
    return "\n".join(out)

def format_run_markdown(run) -> str:
    md = []
    md.append(f"# [{run.run_type.upper()}] {run.name}")
    md.append(f"**Run ID**: {run.id}")
    md.append(f"**Start Time**: {run.start_time}")
    md.append(f"**End Time**: {run.end_time}")
    if run.error:
        md.append(f"**Error**: `{run.error}`")
    md.append("---\n")

    # Inputs
    if run.inputs:
        md.append("## Inputs\n")
        for k, v in run.inputs.items():
            md.append(f"### {k}")
            if isinstance(v, list) and v and isinstance(v[0], dict) and "content" in v[0]:
                md.append(extract_message_content(v))
            else:
                val_str = safe_json_dumps(v) if isinstance(v, (dict, list)) else str(v)
                md.append(f"```json\n{val_str}\n```\n")

    # Outputs
    if run.outputs:
        md.append("\n## Outputs\n")
        for k, v in run.outputs.items():
            if k == "generations" and isinstance(v, list) and v:
                generation = v[0]
                if isinstance(generation, list) and generation:
                    generation = generation[0]
                
                if isinstance(generation, dict):
                    text = generation.get("text", "")
                    message = generation.get("message", {})
                    kwargs = message.get("kwargs", {})
                    
                    tool_calls = kwargs.get("tool_calls", [])
                    if tool_calls:
                        md.append("### Tool Calls (Decisions)\n")
                        for tc in tool_calls:
                            args = tc.get("args", {})
                            md.append(f"**{tc.get('name')}**:\n```json\n{safe_json_dumps(args)}\n```\n")
                    
                    content = kwargs.get("content", text)
                    if content:
                        md.append("### Content / Reasoning\n")
                        md.append(f"```\n{content}\n```\n")
                    continue
            
            md.append(f"### {k}")
            if isinstance(v, list) and v and isinstance(v[0], dict) and "content" in v[0]:
                md.append(extract_message_content(v))
            else:
                val_str = safe_json_dumps(v) if isinstance(v, (dict, list)) else str(v)
                md.append(f"```json\n{val_str}\n```\n")
            
    return "\n".join(md)

def main():
    parser = argparse.ArgumentParser(description="Fetch full LangSmith traces and export them to a folder as markdown.")
    parser.add_argument("--trace-id", type=str, help="Specific Trace ID to fetch", default=None)
    parser.add_argument("--project", type=str, help="LangSmith project name", default=os.environ.get("LANGCHAIN_PROJECT", "default"))
    parser.add_argument("--limit", type=int, help="Number of recent traces to show if trace-id is not provided", default=1)
    parser.add_argument("--types", type=str, help="Comma separated run types to filter", default="llm,tool,agent,chain")
    
    default_out_dir = Path(__file__).parent / "fetched_traces"
    parser.add_argument("--output-dir", type=str, help="Base directory to save traces", default=str(default_out_dir))
    args = parser.parse_args()

    client = Client()
    allowed_types = [t.strip() for t in args.types.split(",")]

    target_trace_ids = []
    
    if args.trace_id:
        target_trace_ids = [t.strip() for t in args.trace_id.split(",") if t.strip()]
        print(f"Fetching trace for Trace IDs: {target_trace_ids}...")
    else:
        print(f"Fetching latest {args.limit} trace(s) from project '{args.project}'...")
        root_runs = list(client.list_runs(
            project_name=args.project, 
            is_root=True, 
            limit=args.limit
        ))
        if not root_runs:
            print("No traces found.")
            return
            
        for root in root_runs:
            print(f"Discovered Trace ID: {root.id} (Name: {root.name})")
            target_trace_ids.append(str(root.id))

    base_out_dir = Path(args.output_dir)
    base_out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nProcessing Trace IDs: {target_trace_ids}")
    
    all_runs = []
    for trace_id in target_trace_ids:
        runs = list(client.list_runs(project_name=args.project, trace_id=trace_id))
        if runs:
            all_runs.extend(runs)
            
    if not all_runs:
        print("  No runs found for the provided traces.")
        return
        
    # Sort all runs chronologically
    all_runs.sort(key=lambda r: r.start_time or datetime.min)
    
    # Filter and aggregate
    counter = 1
    saved_count = 0
    all_md_content = []
    for run in all_runs:
        if run.run_type in allowed_types:
            all_md_content.append(format_run_markdown(run))
            all_md_content.append("\n\n---\n---\n\n")  # Large separator between runs
            counter += 1
            saved_count += 1
            
    # Use the first trace ID or a combined name
    filename_id = target_trace_ids[0] if len(target_trace_ids) == 1 else "merged_" + target_trace_ids[0][:8]
    filepath = base_out_dir / f"trace_{filename_id}.md"
    
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("".join(all_md_content))
            
    print(f"  Saved {saved_count} runs into {filepath}")

if __name__ == "__main__":
    main()
