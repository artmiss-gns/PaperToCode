from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage
from typing import Annotated, Any, Optional, Literal
from langgraph.graph.message import add_messages
import operator

# TODO: add a brief description of each field in each state. e.g. what each field represents, and etc.

class PlannerAState(BaseModel):
    paper_arxiv_id: str
    anchor_context: str = ""
    core_sections_context: str = ""
    core_sections_point_ids: list[str] = Field(default_factory=list)
    final_planning_context: str = ""


class PlannerBState(BaseModel):
    paper_arxiv_id: Annotated[str, lambda left, right: left if left else right] # the annotation is added to prevent collision when running subgraphs. It basically says keep whatever value you have.
    base_context: str
    base_design: str = ""
    gap_list: list[str] = Field(default_factory=list)
    filled_gaps_list: Annotated[list[str], operator.add] = Field(default_factory=list)
    
    # --- Planner B Outputs (Passed between subgraphs) ---
    formatted_design: dict[str, Any] = Field(default_factory=dict) # The structured JSON output of the design (tasks, IO contract, assumptions)
    design_dag_metadata: dict[str, list[str]] = Field(default_factory=dict) # Maps task names to their dependencies for topological sorting
    execution_waves: list[list[str]] = Field(default_factory=list) # 2D array of tasks grouped by execution order (wave 0 runs first, etc.)
    tasks_detailed_spec: Annotated[dict[str, str], lambda existing, new: {**existing, **new}] = Field(default_factory=dict) # Maps task names to their detailed Markdown specifications
    tasks_names: list[str] = Field(default_factory=list) # A flat list of all task names extracted from the execution waves

class PlannerBGapFillerWorkerState(BaseModel):
    '''This state is used to track the progress of a worker node fixing a gap'''
    paper_arxiv_id: str
    context: str
    gap: str
    tool_config: dict = Field(default_factory=dict)
    tool_count: int = 0
    messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)
    filled_gaps_list: list[str] = Field(default_factory=list)
    # since we switched to subgraph, both of the states should have this shared field,
    # so that the parent can merge results from multiple workers via reducer

class PlannerBBaseDesignerState(BaseModel):
    paper_arxiv_id: Annotated[str, lambda left, right: left if left else right] # the annotation is added to prevent collision when running subgraphs. It basically says keep whatever value you have.
    base_context: str # planner A gap filled ( at start, planner A context is given to it and the gaps are filled)
    base_design: str = ""
    base_design_eval: str = ""
    base_design_eval_pass: bool = False
    is_final_round: bool = False # when the maximum eval round is reached
    tool_config: dict = Field(default_factory=dict)
    eval_message_history: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)
    # the fix -> Re-added the `add_messages` reducer. Previously, omitting it caused
    # single ToolMessages to overwrite the entire history during tool loops
    # (causing Agent Amnesia and infinite loops). We now append safely during
    # evaluations and use `Overwrite([])` in the parent node to explicitly reset
    # the state for new rounds.

    eval_round_count: int = 0 # the number of times the base design has been evaluated. used to limit the number of evaluation runs
    tool_call_count: int = 0

    # Structuor Formtter Agent
    formatted_design: dict[str, Any] = Field(default_factory=dict)
    design_dag_metadata: dict[str, list[str]] = Field(default_factory=dict)
    execution_waves: list[list[str]] = Field(default_factory=list)
    tasks_names: list[str] = Field(default_factory=list)

    # Detailed Tasks list
    tasks_detailed_spec: Annotated[dict[str, str], lambda existing, new: {**existing, **new}] = Field(default_factory=dict) # {'task_name': details}
    task_group_level: int = -1 # used for running dependent tasks parallel and in order based on DAG

    # FIXME: this state has fields that are unrelated to it. They should be moved to a separate State and subgraph

class PlannerBTaskWriterState(BaseModel):
    paper_arxiv_id: str
    task: dict                  # full TaskSpec for THIS task
    shared_task_context: str    # paper_summary + shared_conventions + global_io_contract + assumptions, joined
    dependency_interfaces: str  # name, description, outputs
    tasks_detailed_spec: dict = Field(default_factory=dict) # output, filled by the node / SHOULD BE THE SAME NAME AS IT'S PARRENT NODE REDUCER FIELD


class PlannerBTaskEvalState(BaseModel):
    paper_arxiv_id: str
    tasks_detailed_spec: Annotated[dict[str, str], lambda existing, new: {**existing, **new}] = Field(default_factory=dict) # {'task_name': details}

    # Task eval fields
    tasks_names: list[str] = Field(default_factory=list)
    current_task_index: int = 0
    task_eval: str = ""
    task_eval_pass: bool = False
    task_eval_message_history: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)
    task_eval_round_count: int = 0
    is_task_eval_final_round: bool = False

class CodingCycleState(BaseModel):
    # --- Core Context ---
    paper_arxiv_id: str
    dag: dict[str, list[str]] = Field(default_factory=dict)
    # NOTE: the task run order is not based on the DAG, its based on the task_queue. DAG is only used to check dependencies
    task_queue: list = Field(default_factory=list)
    current_task_name: str = ""
    current_task_spec: str = ""
    all_tasks_done: bool = False
    changelog: str = ""

    # --- Message Histories ---
    manager_messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)
    coder_messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)
    tester_messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)

    # --- Communication Channels ---
    coder_message_to_manager: str = ""
    coder_message_to_tester: str = ""  # coder's rebuttal / note to tester; populated via coder_router(coder_message_to_tester=...)
    manager_response_to_coder: str = ""
    tester_fix_request: str = ""

    # --- Manager State ---
    manager_route_decision: Optional[Literal['tier1', 'tier2', ""]] = "" # it should match with tools/manager_router route options
    manager_tier2_router_decision: Optional[Literal['new_task_design', 'fix_other_task_spec', 'done', '']] = "" # it should match with tools/manager_tier2_router route options
    manager_analysis_report: str = "" # stores the analysis report from the routing phase for Tier 1/2
    manager_tier_initialized: bool = False # used to reset the manager's context if tier1/2 is chosen
    new_created_task_list: Annotated[list[str], operator.add] = Field(default_factory=list)
    manager_dag_rebuild: bool = False # to rebuild the DAG in the Task Done phase of manager
    pop_new_task: bool = True # to pop new task. Used in some special cases, like Tier 2 in manager
    task_done: bool = False # when a task written by coder works and test passes ( the main task running in the workflow)

    # --- Rounds / Limits ---
    coder_round: int = 1 # how many times coder can call tools, run, analyze... . It is added to prevent infinite-loops of run and fix
    tester_round: int = 1
    tester_bonus_rounds: int = 0 # additional rounds requested by the tester
    coder_tester_round: int = 0 # coder tester calls limit

    # Manager rounds
    manager_core_round: int = 1 # should start from 1, because adding to the round happens at the end of the node, in it's return statement
    manager_tier1_round: int = 1
    manager_tier2_design_round: int = 1
    manager_tier2_fix_round: int = 1