"""
Extract Task Trace
==================

This script connects to LangSmith and extracts the LLM input/output payloads for a specific 
agent phase (coder, tester, manager, planner) during a specific coding task. It outputs a 
clean, LLM-readable Markdown file to the `fetched_traces/` directory.

Usage Examples:
---------------
1. Extract the Coder phase for the 'beam_search' task:
   $ python scripts/trace_fetcher/extract_task_trace.py --task beam_search --agent coder

2. Extract the Manager phase for the 'positional_encoding' task, and exclude reasoning tokens:
   $ python scripts/trace_fetcher/extract_task_trace.py --task positional_encoding --agent manager --exclude-reasoning

Arguments:
----------
  --task              The exact name of the task as it appears in the dag (e.g., beam_search)
  --agent             The agent stage to extract (coder, tester, manager, planner)
  --limit             Number of recent root traces to scan (default: 10)
  --outdir            Directory to save the markdown file (default: fetched_traces)
  --include-reasoning Include `<think>` reasoning tokens in the markdown output
  --tool-max-lines    Maximum number of lines to show for tool calls and outputs (default: 50)

example:
╰─❯ python3 scripts/trace_fetcher/extract_task_trace.py --task beam_search --agent coder --tool-max-lines 5
"""

import re
import os
import json
import argparse
from langsmith import Client
from dotenv import load_dotenv

def clean_text(text):
    if not isinstance(text, str):
        text = str(text)
    # Collapse 3 or more newlines into just 2
    text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
    # Collapse 10 or more spaces into 4
    text = re.sub(r' {10,}', '    ', text)
    return text.strip()

def truncate_lines(text, max_lines=50):
    if not isinstance(text, str):
        text = str(text)
    lines = text.split('\n')
    if len(lines) > max_lines:
        return '\n'.join(lines[:max_lines]) + f"\n... [TRUNCATED {len(lines) - max_lines} lines]"
    return text

def truncate_tool_args(tool_calls, max_lines=50):
    if not isinstance(tool_calls, list):
        return tool_calls
    import copy
    tcs = copy.deepcopy(tool_calls)
    for tc in tcs:
        args = tc.get("args", {})
        if isinstance(args, dict):
            for k, v in args.items():
                if isinstance(v, str):
                    lines = v.split('\n')
                    if len(lines) > max_lines:
                        args[k] = '\n'.join(lines[:max_lines]) + f"\n... [TRUNCATED {len(lines) - max_lines} lines]"
    return tcs

def truncate_str(text, max_len=1000):
    if not isinstance(text, str):
        text = str(text)
    if len(text) > max_len:
        return text[:max_len] + f"\n... [TRUNCATED {len(text) - max_len} chars]"
    return text



def main():
    parser = argparse.ArgumentParser(description="Extract LangSmith LLM trace for a specific task and agent stage.")
    parser.add_argument("--task", required=True, help="The name of the task (e.g., beam_search)")
    parser.add_argument("--agent", required=True, choices=["coder", "tester", "manager", "planner"], help="The agent stage to extract (e.g., coder, tester, manager)")
    parser.add_argument("--limit", type=int, default=10, help="Number of root traces to check")
    parser.add_argument("--outdir", default="/Users/artmissg/Documents/Projects/paper-to-code/scripts/trace_fetcher/fetched_traces", help="Directory to save the markdown file")
    parser.add_argument("--include-reasoning", action="store_true", help="Include reasoning tokens in the extracted logs")
    parser.add_argument("--tool-max-lines", type=int, default=50, help="Maximum number of lines for tool calls and outputs")
    
    args = parser.parse_args()
    
    load_dotenv("/Users/artmissg/Documents/Projects/paper-to-code/.env")
    
    client = Client()
    project = os.environ.get("LANGCHAIN_PROJECT", "default")
    print(f"Fetching runs from project: {project}")
    print(f"Looking for Task: '{args.task}' | Agent: '{args.agent}'")
    
    # Find root runs
    root_runs = list(client.list_runs(
        project_name=project,
        execution_order=1,
        limit=args.limit
    ))
    
    found = False
    os.makedirs(args.outdir, exist_ok=True)
    artifact_path = os.path.join(args.outdir, f"extracted_{args.task}_{args.agent}_trace.md")
    
    with open(artifact_path, "w", encoding="utf-8") as f:
        f.write(f"# {args.task.replace('_', ' ').title()} - {args.agent.title()} Phase Trace\n\n")
    
        for root in root_runs:
            runs = list(client.list_runs(
                project_name=project,
                trace_id=root.trace_id
            ))
            
            # Sort runs by start time to keep them chronological
            runs.sort(key=lambda r: (r.start_time))
            
            matching_llm_runs = []
            for run in runs:
                if run.run_type == "llm":
                    tags = run.tags or []
                    agent_match = any(args.agent in t.lower() for t in tags)
                    task_match = any(args.task in t for t in tags)
                    
                    if agent_match and task_match:
                        matching_llm_runs.append(run)
                        
            if not matching_llm_runs:
                continue
                
            # To prevent printing the entire chat history multiple times (since LangGraph appends to it),
            # we only need to extract the LAST LLM run for this agent/task. 
            # Its 'inputs' will contain the entire conversation history, and its 'outputs' the final response.
            final_run = matching_llm_runs[-1]
            print(f"Found {len(matching_llm_runs)} {args.agent} LLM runs for {args.task}. Extracting the full linear trace from the final run: {final_run.id}")
            
            found = True
            run = final_run
            
            f.write(f"## LLM Run ID: {run.id} (Final Run containing full trace)\n")
            f.write(f"**Start Time:** {run.start_time}\n\n")
            
            # Write Inputs
            f.write("### Inputs (Prompts)\n\n")
            inputs = run.inputs.get("messages", [])
            
            # Handle batch arrays by taking the first sequence
            if isinstance(inputs, list) and len(inputs) > 0 and isinstance(inputs[0], list):
                inputs = inputs[0]
                
            if isinstance(inputs, list):
                for idx, msg in enumerate(inputs):
                    if not isinstance(msg, dict):
                        continue
                    
                    msg_id = msg.get("id", [])
                    msg_type = msg_id[-1] if isinstance(msg_id, list) and msg_id else "Message"
                    kwargs = msg.get("kwargs", {})
                    content = kwargs.get("content", "")
                    
                    # Exclude system prompt
                    if msg_type == "SystemMessage":
                        continue
                        
                    # Truncate large task spec HumanMessages
                    if msg_type == "HumanMessage" and len(content) > 300 and args.task in content:
                        if "<run_spec>" in content or "Active task name:" in content or "The task you should check:" in content:
                            content = f"[TASK SPECIFICATION FOR '{args.task}' OMITTED FOR BREVITY]"
                    
                    f.write(f"**{msg_type} (Message {idx+1})**:\n")
                    if content:
                        content = clean_text(content)
                        # Truncate content for ToolMessage
                        if msg_type == "ToolMessage":
                            content = truncate_lines(content, max_lines=args.tool_max_lines)
                        f.write("```text\n")
                        f.write(content + "\n")
                        f.write("```\n\n")
                    
                    # Sometimes AIMessages in history have tool calls
                    tool_calls = kwargs.get("tool_calls", [])
                    if tool_calls:
                        tool_calls = truncate_tool_args(tool_calls, max_lines=args.tool_max_lines)
                        tc_str = json.dumps(tool_calls, indent=2)
                        f.write("**Tool Calls:**\n```json\n")
                        f.write(truncate_lines(tc_str, max_lines=args.tool_max_lines) + "\n")
                        f.write("```\n\n")
            else:
                f.write("```json\n" + truncate_lines(json.dumps(run.inputs, indent=2), args.tool_max_lines) + "\n```\n\n")
            
            # Write Outputs
            f.write("### Outputs (Response)\n\n")
            outputs = run.outputs or {}
            generations = outputs.get("generations", [])
            if generations and len(generations) > 0 and len(generations[0]) > 0:
                message = generations[0][0].get("message", {})
                kwargs = message.get("kwargs", {})
                
                content = kwargs.get("content", "")
                if content:
                    content = clean_text(content)
                    # Prevent absolutely massive AIMessages (e.g. huge code dumps) from breaking the markdown completely, cap at 15000 chars.
                    content = truncate_str(content, max_len=15000)
                    
                    f.write("**AIMessage (Content)**:\n")
                    f.write("```text\n")
                    f.write(content + "\n")
                    f.write("```\n\n")
                
                if args.include_reasoning:
                    additional_kwargs = kwargs.get("additional_kwargs", {})
                    reasoning = additional_kwargs.get("reasoning_content", "")
                    if reasoning:
                        f.write("**Reasoning (Thinking Process)**:\n")
                        f.write("<think>\n")
                        f.write(str(reasoning) + "\n")
                        f.write("</think>\n\n")
                        
                tool_calls = kwargs.get("tool_calls", [])
                if tool_calls:
                    tool_calls = truncate_tool_args(tool_calls, max_lines=args.tool_max_lines)
                    tc_str = json.dumps(tool_calls, indent=2)
                    f.write("**Tool Calls:**\n```json\n")
                    f.write(truncate_lines(tc_str, max_lines=args.tool_max_lines) + "\n")
                    f.write("```\n\n")
            else:
                f.write("```json\n" + truncate_lines(json.dumps(outputs, indent=2), args.tool_max_lines) + "\n```\n\n")
            
            f.write("---\n\n")
                        
            if found:
                # Stop after processing the first trace that contains what we need
                break
    
    if found:
        print(f"Trace saved to {artifact_path}")
    else:
        print(f"Could not find any {args.agent} LLM runs for {args.task}.")
        os.remove(artifact_path) # cleanup empty file

if __name__ == "__main__":
    main()
