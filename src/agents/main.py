import asyncio
from functools import partial
import json
import logging
import httpx

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Send, RetryPolicy
from langchain.messages import AIMessage
from src.agents.nodes import (
    plannerB_base_design,
    plannerB_base_design_eval,
    plannerB_base_design_format,
    plannerB_base_design_format,
    plannerB_gap_filler_synthesizer,
    plannerB_gap_filler_worker,
    plannerB_gap_finder,
    plannerB_task_writer,
    plannerB_task_eval,
    plannerB_task_eval_fixer,
)
from src.agents.nodes import (
    plannerA_context_generation,
    plannerA_local_gap_filling,
    plannerA_synthesizer,
    coder, tester, manager,
    HybridToolNode,
)
from src.agents.state_schemas import (
    PlannerAState,
    PlannerBBaseDesignerState,
    PlannerBGapFillerWorkerState,
    PlannerBState,
    PlannerBTaskWriterState,
    PlannerBTaskEvalState,
    CodingCycleState,
)
from src.agents.tools.tools import rag_search_tool, submit_verdict, web_search_tavily
from src.agents.tools.registry import CODER_TOOLS, TESTER_TOOLS, MANAGER_TOOLS
from src.agents.utils import extract_section, ingest_paper
from src.core.clients import _close_qdrant_client
from src.core.logger import get_logger
from src.core.config import settings
import sys
from pathlib import Path

load_dotenv(override=True)
base_logger = get_logger(__name__)

# --- temp utils ----
def get_plannerA_context():
    '''Planner A context. Gaps not'''
    with open('.saved_content/plannerA_context.md', 'r') as file:
        context = file.read()
    return context

def get_base_context():
    '''gaps filled'''
    with open('.saved_content/base_context.md', 'r') as file:
        context = file.read()
    return context

def get_base_formatted_design():
    with open('.saved_content/formatted_design.json', 'r') as file:
        context = file.read()
    return context

def get_design_dag_metadata():
    with open('.saved_content/design_dag_metadata.json', 'r', encoding='utf-8') as file:
        return json.load(file)

def get_execution_waves():
    with open('.saved_content/execution_waves.json', 'r', encoding='utf-8') as file:
        return json.load(file)

def get_detailed_tasks_json():
    with open('.saved_content/task_details.json', 'r', encoding='utf-8') as file:
        return json.load(file)

# -------------------- Planner A --------------------

async def plannerA(paper_arxiv_id):
    logger = logging.LoggerAdapter(base_logger, extra={'arxiv_id': paper_arxiv_id})

    # prepare, chunk and adds to db
    ingest_paper(paper_arxiv_id)

    graph_builder = StateGraph(PlannerAState)

    # nodes
    graph_builder.add_node("plannerA_context_generation", plannerA_context_generation)
    graph_builder.add_node("plannerA_local_gap_filling", plannerA_local_gap_filling)
    graph_builder.add_node("plannerA_synthesizer", plannerA_synthesizer)

    # edges
    graph_builder.add_edge(START, "plannerA_context_generation")
    graph_builder.add_edge("plannerA_context_generation", "plannerA_local_gap_filling")
    graph_builder.add_edge("plannerA_local_gap_filling", "plannerA_synthesizer")
    graph_builder.add_edge("plannerA_synthesizer", END)

    # compile
    plannerA_graph = graph_builder.compile()

    state = PlannerAState(
        paper_arxiv_id=paper_arxiv_id,
    )

    result = plannerA_graph.invoke(state)

    # save in file
    with open(".saved_content/plannerA_context.md", "w", encoding="utf-8") as f:
        f.write(result['final_planning_context'])
    logger.info("Saved PlannerA Output")

    return result


# -------------------- Planner B --------------------


# ------ Gap Filler

def dispatch_gap_filler_workers(state: PlannerBState):
    if not state.gap_list:
        return "PlannerB_gap_filler_synthesizer"

    send_commands = []
    for gap in state.gap_list[:10]: # NOTE: We set a hard limit of 10 gaps to avoid too many workers
        send_commands.append(
            Send(
                "PlannerB_gap_filler_worker_subgraph",
                PlannerBGapFillerWorkerState(
                    paper_arxiv_id=state.paper_arxiv_id,
                    context=state.base_context,
                    gap=gap,
                # {
                #     'paper_arxiv_id': state.paper_arxiv_id,
                #     'context': state.base_context,
                #     'gap': gap,
                # }
                )
            )
        )
    return send_commands


async def plannerB_gap_filler(paper_arxiv_id):
    logger = logging.LoggerAdapter(base_logger, extra={'arxiv_id': paper_arxiv_id})

    # ------------- worker subgraph -------------
    worker_builder = StateGraph(state_schema=PlannerBGapFillerWorkerState)
    worker_builder.add_node("worker", plannerB_gap_filler_worker)
    tools = [web_search_tavily]
    worker_builder.add_node("tools", ToolNode(tools=tools))

    worker_builder.add_edge(START, "worker")
    worker_builder.add_conditional_edges(
        "worker",
        tools_condition,
        path_map={
            "tools": "tools",
            "__end__": END,
        },
    )
    worker_builder.add_edge("tools", "worker")

    gap_filler_subgraph = worker_builder.compile()

    # ------------- main graph -------------
    graph_builder = StateGraph(state_schema=PlannerBState)

    # add nodes
    graph_builder.add_node('PlannerB_gap_finder', plannerB_gap_finder)
    graph_builder.add_node("PlannerB_gap_filler_worker_subgraph", gap_filler_subgraph)
    graph_builder.add_node("PlannerB_gap_filler_synthesizer", plannerB_gap_filler_synthesizer)

    # add edge
    graph_builder.add_edge(START, "PlannerB_gap_finder")
    graph_builder.add_conditional_edges(
        "PlannerB_gap_finder",
        dispatch_gap_filler_workers,  # returns list[Send("PlannerB_gap_filler_worker", {...})] or routes straight to synthesizer
        path_map=["PlannerB_gap_filler_synthesizer", "PlannerB_gap_filler_worker_subgraph"],
    )
    graph_builder.add_edge("PlannerB_gap_filler_worker_subgraph", "PlannerB_gap_filler_synthesizer")
    graph_builder.add_edge("PlannerB_gap_filler_synthesizer", END)

    # buidling graph
    graph = graph_builder.compile()

    try:
        png_bytes = graph.get_graph().draw_mermaid_png()
        with open("graph_structure.png", "wb") as f:
            f.write(png_bytes)
        print("Graph successfully saved to graph_structure.png!")
    except Exception as e:
        print(f"Could not generate PNG: {e}")

    plannerB_state = {
        'paper_arxiv_id': paper_arxiv_id,
        'base_context': get_plannerA_context(),
    }

    result = await graph.ainvoke(plannerB_state)

    # save results
    with open('.saved_content/base_context.md', 'w', encoding='utf-8') as f:
        f.write(result['base_context'])

    logger.info("Saved Based Context")

# -------------------- Designer --------------------

def base_design_eval_route(state: PlannerBBaseDesignerState, messages_key: str = "eval_message_history"):
    if isinstance(state, list):
        ai_message = state[-1]
    elif (isinstance(state, dict) and (messages := state.get(messages_key, []))) or (messages := getattr(state, messages_key, [])):
        ai_message = messages[-1]
    else:
        msg = f"No messages found in input state to tool_edge: {state}"
        raise ValueError(msg)

    if (
        hasattr(ai_message, "tool_calls")
        and len(ai_message.tool_calls) > 0
        and (not any(tc.get("name") == "submit_verdict" for tc in ai_message.tool_calls))
    ):
        return "tools"
    if state.base_design_eval_pass:
        return "base_designer_formatter"
    else:
        return "base_designer"

def base_design_route(state: PlannerBBaseDesignerState):
    if state.is_final_round:
        return "base_designer_formatter"
    else:
        return "base_designer_eval"

async def plannerB_design():
    graph_builder = StateGraph(state_schema=PlannerBBaseDesignerState)
    tools = [web_search_tavily, rag_search_tool, submit_verdict] # ! Make sure this tool list matches the tool list used in the nodes

    graph_builder.add_node('base_designer', plannerB_base_design)
    graph_builder.add_node('base_designer_eval', plannerB_base_design_eval)
    graph_builder.add_node("tools", ToolNode(tools=tools, messages_key='eval_message_history'))
    graph_builder.add_node('base_designer_formatter', plannerB_base_design_format)

    graph_builder.add_edge(START, 'base_designer')
    graph_builder.add_conditional_edges(
        'base_designer',
        base_design_route,
        {
            'base_designer_formatter': 'base_designer_formatter',
            'base_designer_eval': 'base_designer_eval',
        }
    )
    graph_builder.add_conditional_edges(
        'base_designer_eval',
        base_design_eval_route,
        {
            'tools': 'tools',
            'base_designer': 'base_designer',
            'base_designer_formatter': 'base_designer_formatter',
        }
    )
    graph_builder.add_edge("tools", "base_designer_eval")
    graph_builder.add_edge('base_designer_formatter', END)

    graph = graph_builder.compile()

    try:
        png_bytes = graph.get_graph().draw_mermaid_png()
        with open("graph_structure.png", "wb") as f:
            f.write(png_bytes)
        print("Graph successfully saved to graph_structure.png!")
    except Exception as e:
        print(f"Could not generate PNG: {e}")

    paper_arxiv_id = '1706.03762'
    state = PlannerBBaseDesignerState(
        paper_arxiv_id=paper_arxiv_id,
        base_context=get_base_context(),
    )

    result = await graph.ainvoke(state)

    # Store base design raw text
    base_design = result["base_design"]
    with open(".saved_content/base_design.md", "w") as f:
        f.write(base_design)

    # Store base design formatted text
    formatted_design = result["formatted_design"]
    with open(".saved_content/formatted_design.json", "w") as f:
        json.dump(formatted_design, f, indent=4)

    # Store the parsed DAG layout
    design_dag_metadata = result["design_dag_metadata"]
    with open(".saved_content/design_dag_metadata.json", "w", encoding="utf-8") as f:
        json.dump(design_dag_metadata, f, indent=4, default=str)

    # Store the execution layers/waves
    execution_waves = result["execution_waves"]
    with open(".saved_content/execution_waves.json", "w", encoding="utf-8") as f:
        json.dump(execution_waves, f, indent=4, default=str)

    print(result)

# ------ Strcutred output formatter ( separate run )

async def base_design_structured_output_formatter():
    import json

    with open('.saved_content/base_design.md', 'r') as f:
        base_context = f.read()

    paper_arxiv_id = '1706.03762'
    state = PlannerBBaseDesignerState(
        paper_arxiv_id=paper_arxiv_id,
        base_context=get_base_context(),
        base_design=base_context,
    )

    design = await plannerB_base_design_format(state)

    # formatted_design = design["formatted_design"]
    # with open(".saved_content/formatted_design.json", "w") as f:
    #     json.dump(formatted_design, f, indent=4)


# ------ Task Writer

def dispatch_task_writer_workers(state: PlannerBBaseDesignerState):
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "role": "dispatcher"})
    if state.task_group_level >= len(state.execution_waves):
        logger.info(f"route to END")
        return "__end__"

    logger.info(f"Dispatching tasks level {state.task_group_level}")
    current_level_tasks_name = state.execution_waves[state.task_group_level]  # get the tasks for current level
    formatted_design = state.formatted_design
    tasks: dict = formatted_design['tasks']
    send_commands = []
    for task_name in current_level_tasks_name:
        task = tasks[task_name]
        shared_task_context = "## Paper Summary:\n" + formatted_design['paper_summary'] + '\n\n'
        shared_task_context += "## Shared Conventions:\n" + formatted_design['shared_conventions'] + '\n\n'
        shared_task_context += "## Paper Gloabal I/O:\n" + formatted_design['global_io_contract'] + '\n\n'
        shared_task_context += "## Paper Assumptions:\n" + '\n'.join([assumption.get('text', "") for assumption in formatted_design['assumptions']]) + '\n\n'
        dependencies = ""
        for dp in task['depends_on']:
            dep_name = formatted_design['tasks'][dp]['name']
            dependencies += "## " + dep_name + '\n'
            dependencies += ('Task Description:\n' + formatted_design['tasks'][dp]['description']) + '\n'
            dependencies += ('Task Outputs:\n' + formatted_design['tasks'][dp]['outputs']) + '\n'
 
            # Full detailed spec written in a previous wave (DAG order guarantees this exists before a dependent task is dispatched).
            detailed_dependent_task = state.tasks_detailed_spec[dp]
 
            for section_name, label in [
                ("Interface", "Task Interface (as implemented)"),
                ("Algorithm", "Task Algorithm (as implemented)"),
                ("Numerical Behavior", "Task Numerical Behavior (as implemented)"),
            ]:
                extracted = extract_section(detailed_dependent_task, section_name, task_name=dep_name)
                if extracted:
                    dependencies += f'\n\n{label}:\n{extracted}\n'
 
            dependencies += '\n'
 
        task_writer_state = PlannerBTaskWriterState(
            paper_arxiv_id=state.paper_arxiv_id,
            task=task,
            shared_task_context=shared_task_context,
            dependency_interfaces=dependencies,
        )
        send_commands.append(Send("PlannerB_task_writer_subgraph", task_writer_state))
    if not send_commands:
        raise RuntimeError(f"⛔️ No tasks found!")
    return send_commands


def _dispatcher_node(state: PlannerBBaseDesignerState):
    """
    It just helps with routing to the task writer subgraph or the end
    """
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "role": "dispatcher node"})
    logger.info("_dispatcher_node")
    return{'task_group_level': state.task_group_level+1}


async def detailed_task_writer():

    # ------ task writer subgraph ------
    subgraph_builder = StateGraph(PlannerBTaskWriterState)
    subgraph_builder.add_node('task_writer', plannerB_task_writer)
    subgraph_builder.add_edge(START, 'task_writer')
    subgraph_builder.add_edge('task_writer', END)
    task_writer_subgraph = subgraph_builder.compile()

    # ------ main graph ------
    graph_builder = StateGraph(PlannerBBaseDesignerState)
    graph_builder.add_node('PlannerB_task_writer_subgraph', task_writer_subgraph)
    graph_builder.add_node("dispatcher", _dispatcher_node)

    graph_builder.add_edge(START, "dispatcher")
    graph_builder.add_conditional_edges(
        'dispatcher',
        dispatch_task_writer_workers,
        [END, 'PlannerB_task_writer_subgraph']
    )
    graph_builder.add_edge('PlannerB_task_writer_subgraph', 'dispatcher')

    graph = graph_builder.compile()

    try:
        png_bytes = graph.get_graph().draw_mermaid_png()
        with open("graph_structure.png", "wb") as f:
            f.write(png_bytes)
        print("Graph successfully saved to graph_structure.png!")
    except Exception as e:
        print(f"Could not generate PNG: {e}")


    paper_arxiv_id = '1706.03762'
    # should come from the previous step, but we load it for now.
    with open('.saved_content/formatted_design.json', 'r') as f:
        formatted_design = json.load(f)
    state = PlannerBBaseDesignerState(
        paper_arxiv_id=paper_arxiv_id,
        base_context=get_base_context(),
        base_design=get_base_formatted_design(),
        formatted_design=formatted_design,
        design_dag_metadata=get_design_dag_metadata(),
        execution_waves=get_execution_waves(),
    )

    response = await graph.ainvoke(state)

    # saving all detailed tasks in file
    tasks_detailed_spec = response.get("tasks_detailed_spec", {})

    with open(".saved_content/task_details.md", "w", encoding="utf-8") as file:
        file.write("# Detailed Task Specifications\n\n")
        for task_name, spec in tasks_detailed_spec.items():
            file.write(f"# Task: {task_name}\n\n")
            file.write(spec)
            file.write("\n\n" + "=" * 80 + "\n\n")

    # writing each task in a separate file
    for task_name, spec in tasks_detailed_spec.items():
        with open(f"{settings.coding_cycle_config.coding_workspace_dir}/tasks/{task_name}.md", "w", encoding="utf-8") as file:
            file.write(f"# Task: {task_name}\n\n")
            file.write(spec)

    # saving as JSON to access each task individually
    with open(".saved_content/task_details.json", "w", encoding="utf-8") as file:
        json.dump(tasks_detailed_spec, file, indent=4)

    print("Saved all detailed task specs to task_details.md and task_details.json")

    return response


# ------ Task Eval

def task_eval_router(state: PlannerBTaskEvalState):
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "role": "dispatcher"})
    if (state.current_task_index >= len(state.tasks_names)):
        # all tasks are evaled. Eval inremented current_task_index by one, and there is no more task left
        return "__end__"
    elif state.task_eval_pass:
        # submit_verdict() is called. Moving to next task
        return "task_eval"
    return "task_eval_fixer"

async def task_eval(paper_arxiv_id):
    graph_builder = StateGraph(PlannerBTaskEvalState)

    # add nodes
    graph_builder.add_node('task_eval', plannerB_task_eval)
    graph_builder.add_node('task_eval_fixer', plannerB_task_eval_fixer)

    # add edges
    graph_builder.add_edge(START, 'task_eval')
    graph_builder.add_conditional_edges(
        'task_eval',
        task_eval_router,
        {
            '__end__': '__end__',
            'task_eval': 'task_eval',
            'task_eval_fixer': 'task_eval_fixer',
        }
    )
    graph_builder.add_edge('task_eval_fixer', 'task_eval')

    graph = graph_builder.compile()

    try:
        function_name = sys._getframe().f_code.co_name
        png_bytes = graph.get_graph().draw_mermaid_png()
        with open(f".graphs/graph_structure_{function_name}.png", "wb") as f:
            f.write(png_bytes)
        print(f"Graph successfully saved to .graphs/graph_structure_{function_name}.png!")
    except Exception as e:
        print(f"Could not generate PNG: {e}")

    tasks_names = []
    for wave in get_execution_waves():
        tasks_names.extend(wave)


    # test_tasks = tasks_names[-1:]
    # state = PlannerBTaskEvalState(
    #     paper_arxiv_id=paper_arxiv_id,
    #     tasks_detailed_spec={k:v for k,v in get_detailed_tasks_json().items() if k in test_tasks},
    #     tasks_names=test_tasks,
    # )
    
    state = PlannerBTaskEvalState(
        paper_arxiv_id=paper_arxiv_id,
        tasks_detailed_spec=get_detailed_tasks_json(),
        tasks_names=tasks_names,
    )

    response = await graph.ainvoke(state)

    # saving all evaled tasks in file
    tasks_detailed_spec = response.get("tasks_detailed_spec", {})
    with open(".saved_content/final_task_list.md", "w", encoding="utf-8") as file:
        file.write("# Detailed Task Specifications\n\n")
        for task_name, spec in tasks_detailed_spec.items():
            file.write(f"# Task: {task_name}\n\n")
            file.write(spec)
            file.write("\n\n" + "=" * 80 + "\n\n")

    # save each task in an individual file
    for task_name, spec in tasks_detailed_spec.items():
        with open(f"{settings.coding_cycle_config.coding_workspace_dir}/tasks/{task_name}.md", "w", encoding="utf-8") as file:
            file.write(f"# Task: {task_name}\n\n")
            file.write(spec)


# -------------------- Coding Cycle --------------------

def coder_router(state: CodingCycleState, messages_key: str = "coder_messages"):
    logger = logging.LoggerAdapter(base_logger, extra={'arxiv_id': state.paper_arxiv_id, 'router': 'coder_router'})

    messages = getattr(state, messages_key, []) if hasattr(state, messages_key) else state.get(messages_key, [])
    if messages and hasattr(messages[-1], 'tool_calls') and len(messages[-1].tool_calls) > 0:
        for tc in messages[-1].tool_calls:
            if tc.get('name') == 'coder_router':
                if tc.get('args')['route'] == 'coder_task_done':
                    return 'tester'
                elif tc.get('args')['route'] == 'report_to_manager':
                    return 'manager'
        return 'coder_tools'
    else:
        logger.warning("⚠️ This case should not happen logically. routing to coder.")
        return 'coder'

def tester_router(state: CodingCycleState, messages_key: str = 'tester_messages'):
    logger = logging.LoggerAdapter(base_logger, extra={'arxiv_id': state.paper_arxiv_id, 'router': 'tester_router'})
    
    messages:list[AIMessage] = getattr(state, messages_key, []) if hasattr(state, messages_key) else state.get(messages_key, [])
    if messages and hasattr(messages[-1], 'tool_calls') and len(messages[-1].tool_calls) > 0:
        # there is a tool call
        for tc in messages[-1].tool_calls:
            if tc.get('name') == 'tester_router':
                if tc.get('args').get('request_more_rounds'):
                    return 'tester'
                if tc.get('args')['test_pass']:
                    return 'manager'
                else:
                    return 'coder'
        return 'tester_tools'
    else:
        logger.warning("⚠️ This case should not happen logically. routing to tester.")
        return 'tester'

def manager_router(state: CodingCycleState, messages_key: str = 'manager_messages'):
    logger = logging.LoggerAdapter(base_logger, extra={'arxiv_id': state.paper_arxiv_id, 'router': 'manager_router'})
    # NOTE: Most of the routing happens inside the node via the state fields. Its an interesting point to compare with previous ways later.
    # TODO: Its actually a good idea to review this type of design ( routing based on tool calls ) later.
 
    messages = getattr(state, messages_key, []) if hasattr(state, messages_key) else state.get(messages_key, [])
    if messages and hasattr(messages[-1], 'tool_calls') and len(messages[-1].tool_calls) > 0:
        # ALL tool calls (even manager_router) must be executed by manager_tools so the LLM gets a ToolMessage back.
        return 'manager_tools'

    if state.all_tasks_done:
        return '__end__'

    if state.pop_new_task or state.manager_route_decision == 'tier2' or state.manager_route_decision == 'tier1':
        return 'manager'
        
    return 'coder'

async def coding_cycle(paper_arxiv_id: str):

    retry_policy = RetryPolicy(
        initial_interval=2.0,
        backoff_factor=2.0,
        max_attempts=3,
        retry_on=(
            ConnectionError, 
            TimeoutError, 
            httpx.RemoteProtocolError,
            httpx.ReadTimeout
        )
        # Note: it will ONLY retry on these specific network interruptions
    )

    graph_builder = StateGraph(CodingCycleState)

    # add nodes
    graph_builder.add_node('manager', manager, retry_policy=retry_policy)
    graph_builder.add_node("coder", coder, retry_policy=retry_policy)
    graph_builder.add_node("tester", tester, retry_policy=retry_policy)
    graph_builder.add_node("manager_tools", HybridToolNode(tools=MANAGER_TOOLS, messages_key='manager_messages'))
    graph_builder.add_node("coder_tools", HybridToolNode(tools=CODER_TOOLS, messages_key='coder_messages'))
    graph_builder.add_node("tester_tools", HybridToolNode(tools=TESTER_TOOLS, messages_key='tester_messages'))

    # add edges
    graph_builder.add_edge(START, 'manager')
    graph_builder.add_conditional_edges(
        'manager',
        manager_router,
        {
            'manager_tools': 'manager_tools',
            'manager': 'manager',
            'coder': 'coder',
            '__end__': '__end__',
        }
    )
    graph_builder.add_edge('manager_tools', 'manager')

    graph_builder.add_conditional_edges(
        'coder',
        coder_router,
        {
            'manager': 'manager',
            'tester': 'tester',
            'coder_tools': 'coder_tools',
            'coder': 'coder',
        }
    )
    graph_builder.add_edge('coder_tools', 'coder')

    graph_builder.add_conditional_edges(
        'tester',
        tester_router,
        {
            'manager': 'manager',
            'coder': 'coder',
            'tester_tools': 'tester_tools',
            'tester': 'tester',
        }
    )
    graph_builder.add_edge('tester_tools', 'tester')


    graph = graph_builder.compile()

    # get the graph image
    try:
        function_name = sys._getframe().f_code.co_name
        png_bytes = graph.get_graph().draw_mermaid_png()
        with open(f".graphs/graph_structure_{function_name}.png", "wb") as f:
            f.write(png_bytes)
        print(f"Graph successfully saved to .graphs/graph_structure_{function_name}.png!")
    except Exception as e:
        print(f"Could not generate PNG: {e}")


    # state = CodingCycleState(
    #     paper_arxiv_id=paper_arxiv_id,
    #     current_task_name='task_detail', # is needed ?
    #     current_task_spec=task_detail, # # is needed ?
    #     coder_task_done=False, # is needed ?
    #     test_task_done=False, # is needed ?
    # )


    # response = await graph.ainvoke(
    #     state
    # )

    # return response
    
    return graph

    

if __name__ == "__main__":
    # insure some folders exist
    files_to_create = [
        ".graphs/",
        ".saved_content/"
    ]
    for file_path in files_to_create:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)


    paper_arxiv_id = '1706.03762'
    _close_qdrant_client() # Run once immediately to ensure no lingering client

    # asyncio.run(plannerA(paper_arxiv_id=paper_arxiv_id))
    # asyncio.run(plannerB_gap_filler(paper_arxiv_id))
    # asyncio.run(plannerB_design())
    # asyncio.run(detailed_task_writer())
    # asyncio.run(task_eval(paper_arxiv_id))
    asyncio.run(coding_cycle(paper_arxiv_id=paper_arxiv_id))
    # CRITICAL: Add GraphRecursionError  and Checkpointing for HumanInTheLoop for  recursion limit.


# TODO: Add explicit Error Handling