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
