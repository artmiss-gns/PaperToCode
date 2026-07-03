from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage
from typing import Annotated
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
    plannerA_context: str
    gap_list: list[str] = Field(default_factory=list)
    filled_gaps_list: Annotated[list[str], operator.add] = Field(default_factory=list)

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
