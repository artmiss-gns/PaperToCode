from pydantic import BaseModel, Field
from typing import List


class FilterOutput(BaseModel):
    reasoning: str = Field(
        description="Reasoning over all titles, about which ones should be picked"
    )
    index: List[int] = Field(
        description="The list contining the index of chosen headings"
    )


class PlannerA_LocalGapFillingAgentOutput(BaseModel):
    reasoning: str = Field(
        ...,
        description="Analyze the current context. Explicitly state what architectural details, formulas, or tensor shapes are missing and why you need them to build the code."
    )
    search_queries: List[str] = Field(
        default_factory=list,
        description="A list of keyword-dense, declarative search strings optimized for vector retrieval. Leave empty if no architectural gaps exist."
    )


class PlannerB_GlobalGapFillingOutput(BaseModel):
    '''Schema for the gaps. Ouptut is the list of gaps found by the agent'''

    reasoning: str = Field(
        ...,
        description="Reasoning over all gaps, identifying which ones should be filled and why."
    )
    gap_list: List[str] = Field(
        ...,
        description="A list of the gaps that need to be filled."
    )


# ------------- PlannerB Structure Formatter -------------

class Assumption(BaseModel):
    text: str = Field(description="The assumption, verbatim as written in the design document.")

class TaskSpec(BaseModel):
    name: str = Field(description="The task's unique name exactly as it appears in the document.")
    depends_on: list[str] = Field(description="Task names this task depends on. Empty list if 'none'.")
    description: str = Field(description="The task's Description field, verbatim.")
    paper_reference: str = Field(description="The task's Paper reference field, verbatim.")
    inputs: str = Field(description="The task's Inputs field, verbatim.")
    outputs: str = Field(description="The task's Outputs field, verbatim.")
    reads_from_shared_conventions: str = Field(description="The task's 'Reads from shared conventions' field, verbatim.")
    check_condition: str = Field(description="The task's Check condition field, verbatim.")
    open_questions: str = Field(description="The task's Open questions field, verbatim.")
    notes_for_task_writer: str = Field(description="The task's Notes for task writer field, verbatim.")

class FormattedDesign(BaseModel):
    paper_summary: str = Field(description="The '## Paper Summary' section, verbatim.")
    shared_conventions: str = Field(description="The '## Shared Conventions' section, verbatim.")
    global_io_contract: str = Field(description="The '## Global I/O Contract' section, verbatim.")
    assumptions: list[Assumption] = Field(description="Each bullet from '## Assumptions Requiring Verification'.")
    tasks: dict[str, TaskSpec] = Field(description="Every task from '## Task List', keyed by task name.")


# ------------- Codding Cycle -------------
class ManagerDonePhaseTaskList(BaseModel):
    task_list: list[str] = Field(description='task list with the corrected order. the first element will be the next running task')


class DAG_Schema(BaseModel):
    reasoning: str = Field(
        ...,
        description="Reasoning over all the tasks and dependencies, updating the dependencies based on the new task."
    )
    dag: dict[str, list[str]] = Field(
        ...,
        description="The updated DAG."
    )
