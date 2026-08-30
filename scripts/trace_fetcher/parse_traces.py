import os
import glob
import re
import json
from datetime import datetime

def find_ai_messages(data, messages_dict):
    if isinstance(data, dict):
        if data.get('type') == 'ai' or data.get('type') == 'AIMessageChunk':
            msg_id = data.get('id')
            usage = data.get('usage_metadata')
            if msg_id and usage:
                # Some message ids might be lists in dict format, but in json it's a list. Use str(msg_id)
                messages_dict[str(msg_id)] = data
        for key, value in data.items():
            find_ai_messages(value, messages_dict)
    elif isinstance(data, list):
        for item in data:
            find_ai_messages(item, messages_dict)

def parse_traces(directory):
    trace_files = glob.glob(os.path.join(directory, 'trace_*.md'))
    
    results = []
    
    for file_path in trace_files:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # Parse Start and End Time
        # Since merged traces might have multiple start/end times, find all and take diff of min/max if possible
        start_times = re.findall(r'\*\*Start Time\*\*: (.*)', content)
        end_times = re.findall(r'\*\*End Time\*\*: (.*)', content)
        
        execution_time_minutes = None
        if start_times and end_times:
            try:
                start_dt = [datetime.fromisoformat(t.strip()) for t in start_times]
                end_dt = [datetime.fromisoformat(t.strip()) for t in end_times]
                start_time = min(start_dt)
                end_time = max(end_dt)
                execution_time_minutes = (end_time - start_time).total_seconds() / 60.0
            except Exception as e:
                pass
                
        # Parse all json blocks to extract unique AI messages
        messages_dict = {}
        json_blocks = re.findall(r'```json\n(.*?)\n```', content, re.DOTALL)
        for block in json_blocks:
            try:
                data = json.loads(block)
                find_ai_messages(data, messages_dict)
            except json.JSONDecodeError:
                pass
        
        # Also, try to find markdown-based usage metadata in case they are not inside json blocks
        # e.g., if there are any that weren't captured
        
        input_tokens = 0
        output_tokens = 0
        total_tokens = 0
        cached_tokens = 0
        
        for msg_id, msg in messages_dict.items():
            usage = msg.get('usage_metadata', {})
            input_tokens += usage.get('input_tokens', 0)
            output_tokens += usage.get('output_tokens', 0)
            total_tokens += usage.get('total_tokens', 0)
            
            details = usage.get('input_token_details', {})
            cached_tokens += details.get('cache_read', 0)
            
        # Tool call frequencies
        read_file_count = 0
        run_python_snippet_count = 0
        
        for msg_id, msg in messages_dict.items():
            tool_calls = msg.get('tool_calls', [])
            for tc in tool_calls:
                name = tc.get('name')
                if name == 'read_file':
                    read_file_count += 1
                elif name == 'run_python_snippet':
                    run_python_snippet_count += 1
        
        # Try to find old trace metrics by counting raw "name": "read_file" occurrences as fallback for older traces
        # because older traces might not have proper json blocks for tools or they were raw markdown
        raw_read_file_count = len(re.findall(r'"name":\s*"read_file"', content))
        if read_file_count == 0 and raw_read_file_count > 0:
            read_file_count = raw_read_file_count
            
        # Calculate tokens from raw text if messages_dict is empty (for older traces without full JSON state)
        if len(messages_dict) == 0:
            raw_input = sum(map(int, re.findall(r'"input_tokens":\s*(\d+)', content)))
            raw_output = sum(map(int, re.findall(r'"output_tokens":\s*(\d+)', content)))
            raw_total = sum(map(int, re.findall(r'"total_tokens":\s*(\d+)', content)))
            raw_cached = sum(map(int, re.findall(r'"cache_read":\s*(\d+)', content)))
            input_tokens = raw_input
            output_tokens = raw_output
            total_tokens = raw_total
            cached_tokens = raw_cached
            
        
        results.append({
            'file': os.path.basename(file_path),
            'execution_time_min': execution_time_minutes,
            'input_tokens': input_tokens,
            'output_tokens': output_tokens,
            'total_tokens': total_tokens,
            'cached_tokens': cached_tokens,
            'cache_hit_rate': (cached_tokens / input_tokens) * 100 if input_tokens > 0 else 0,
            'read_file_count': read_file_count,
            'run_python_snippet_count': run_python_snippet_count,
            'rounds': len(messages_dict)
        })
        
    return results

def main():
    directory = '/Users/artmissg/Documents/Projects/paper-to-code/scripts/trace_fetcher/fetched_traces'
    results = parse_traces(directory)
    
    results.sort(key=lambda x: x['total_tokens'], reverse=True)
    
    with open(os.path.join(directory, 'trace_analysis_report.md'), 'w', encoding='utf-8') as f:
        f.write("# Trace Analysis Report\n\n")
        f.write("| File | Execution Time (min) | Total Tokens | Input Tokens | Output Tokens | Cache Hit Rate | `read_file` Calls | `run_python_snippet` Calls | AI Rounds |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        
        for r in results:
            exec_time = f"{r['execution_time_min']:.2f}" if r['execution_time_min'] else "N/A"
            f.write(f"| {r['file']} | {exec_time} | {r['total_tokens']:,} | {r['input_tokens']:,} | {r['output_tokens']:,} | {r['cache_hit_rate']:.1f}% | {r['read_file_count']} | {r['run_python_snippet_count']} | {r['rounds']} |\n")

if __name__ == '__main__':
    main()
