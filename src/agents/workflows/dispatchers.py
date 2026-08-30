import logging
from langgraph.types import Send
from src.core.logger import get_logger
from src.agents.state_schemas import PlannerBState, PlannerBGapFillerWorkerState, PlannerBTaskWriterState, PlannerBBaseDesignerState
from src.agents.utils import extract_section

base_logger = get_logger(__name__)

# --- plannerB gap filler 
def gap_filler_workflow_dispatcher(state: PlannerBState):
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

def task_writer_workflow_dispatcher(state: PlannerBBaseDesignerState):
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


def task_writer_dispatcher_node(state: PlannerBBaseDesignerState):
    """
    It just helps with routing to the task writer subgraph or the end
    """
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "role": "dispatcher node"})
    logger.info("_dispatcher_node")
    return{'task_group_level': state.task_group_level+1}