from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage
from typing import Annotated, Any, Optional, Literal
from langgraph.graph.message import add_messages
import operator


class PlannerAState(BaseModel):
    paper_arxiv_id: str
    anchor_context: str = ""
    core_sections_context: str = ""
    core_sections_point_ids: list[str] = Field(default_factory=list)
    final_planning_context: str = ""


class PlannerBState(BaseModel):
    paper_arxiv_id: Annotated[str, lambda left, right: left if left else right] # the annotation is added to prevent collision when running subgraphs. It basically says keep whatever value you have.
    base_context: str
    gap_list: list[str] = Field(default_factory=list)
    filled_gaps_list: Annotated[list[str], operator.add] = Field(default_factory=list)
    base_design: str = ""

class PlannerBGapFillerWorkerState(BaseModel):
    '''This state is used to track the progress of a worker node fixing a gap'''
    paper_arxiv_id: str
    context: str
    gap: str
    tool_config: dict = Field(default_factory=dict)
    tool_count: int = 0
    messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)
    filled_gaps_list: list[str] = Field(default_factory=list)
    # since we switched to subgraph, both of the states should have this shared feild,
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

    # Detailed Tasks list
    tasks_detailed_spec: Annotated[dict[str, str], lambda existing, new: {**existing, **new}] = Field(default_factory=dict) # {'task_name': details}
    task_group_level: int = -1 # used for running dependent tasks parallel and in order based on DAG


    # FIXME: this state is having fileds that are unrelated to it. They should be moeved to a separate State and subgraph

class PlannerBTaskWriterState(BaseModel):
    paper_arxiv_id: str
    task: dict                  # full TaskSpec for THIS task
    shared_task_context: str    # paper_summary + shared_conventions + global_io_contract + assumptions, joined
    dependency_interfaces: str  # name, description, outputs
    tasks_detailed_spec: list[str] = Field(default_factory=list) # output, filled by the node / SHOULD BE THE SAME NAME AS IT'S PARRENT NODE REDUCER FIELD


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

    # --- Message Histories ---
    manager_messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)
    coder_messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)
    tester_messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)

    # --- Communication Channels ---
    coder_message_to_manager: str = ""
    manager_response_to_coder: str = ""
    tester_fix_request: str = ""

    # --- Manager State ---
    manager_route_decision: Optional[Literal['tier1', 'tier2', ""]] = "" # it should match with tools/manager_router route options
    manager_tier2_router_decision: Optional[Literal['new_task_design', 'fix_other_task_spec', 'done', '']] = "" # it should match with tools/manager_tier2_router route options
    new_created_task_list: Annotated[list[str], operator.add] = Field(default_factory=list)
    manager_dag_rebuild: bool = False # to rebuild the DAG in the Task Done phase of manager
    pop_new_task: bool = True # to pop new task. Used in some special cases, like Tier 2 in manager
    task_done: bool = False # when a task written by coder works and test passes ( the main task running in the workflow)

    # --- Coder State ---
    coder_route_decision: Optional[Literal['coder_task_done', 'report_to_manager', ""]] = "" # it should match with tools/coder_router route options

    # --- Tester State ---
    tester_route_decision: Optional[Literal['test_pass', 'report_to_coder', ""]] = "" # it should match with tools/tester_router route options

    # --- Rounds / Limits ---
    coder_round: int = 1 # how many times coder can call tools, run, analyze... . It is added to prevent infinite-loops of run and fix
    tester_round: int = 1
    coder_tester_round: int = 0 # coder tester calls limit