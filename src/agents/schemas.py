from pydantic import BaseModel, Field
from typing import List


class FilterOutput(BaseModel):
    reasoning: str = Field(
        description="Reasoning over all titles, about which ones should be picked"
    )
    index: List[int] = Field(
        description="The list contining the index of chosen headings"
    )
