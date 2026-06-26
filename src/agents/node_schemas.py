from pydantic import BaseModel


class PlannerAState(BaseModel):
    paper_arxiv_id: str
    initial_context: str
