from pydantic import BaseModel, Field


class PlannerAState(BaseModel):
    paper_arxiv_id: str
    anchor_context: str = "" 
    core_sections_context: str = ""
    core_sections_point_ids: list[str] = []
    final_planning_context: str = ""
