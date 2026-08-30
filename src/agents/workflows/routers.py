import logging
from langchain.messages import AIMessage
from src.core.logger import get_logger
from src.agents.state_schemas import PlannerBState, CodingCycleState, PlannerBBaseDesignerState, PlannerBTaskEvalState

base_logger = get_logger(__name__)

# --- Planner B Routers 
def workflow_base_design_eval_router(state: PlannerBBaseDesignerState, messages_key: str = "eval_message_history"):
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

def workflow_base_design_router(state: PlannerBBaseDesignerState):
    if state.is_final_round:
        return "base_designer_formatter"
    else:
        return "base_designer_eval"

def workflow_planner_b_task_eval_router(state: PlannerBTaskEvalState):
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "role": "dispatcher"})
    if (state.current_task_index >= len(state.tasks_names)):
        # all tasks are evaled. Eval inremented current_task_index by one, and there is no more task left
        return "__end__"
    elif state.task_eval_pass:
        # submit_verdict() is called. Moving to next task
        return "task_eval"
    return "task_eval_fixer"


# --- Coding Cycle Routers

def workflow_coder_router(state: CodingCycleState, messages_key: str = "coder_messages"):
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

def workflow_tester_router(state: CodingCycleState, messages_key: str = 'tester_messages'):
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

def workflow_manager_router(state: CodingCycleState, messages_key: str = 'manager_messages'):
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