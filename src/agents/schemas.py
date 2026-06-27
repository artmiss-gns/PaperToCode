from pydantic import BaseModel, Field
from typing import List


class FilterOutput(BaseModel):
    reasoning: str = Field(
        description="Reasoning over all titles, about which ones should be picked"
    )
    index: List[int] = Field(
        description="The list contining the index of chosen headings"
    )

class GapFillingAgentOutput(BaseModel):
    reasoning: str = Field(
        ..., 
        description="Analyze the current context. Explicitly state what architectural details, formulas, or tensor shapes are missing and why you need them to build the code."
    )
    search_queries: List[str] = Field(
        default_factory=list,
        description="A list of keyword-dense, declarative search strings optimized for vector retrieval. Leave empty if no architectural gaps exist."
    )