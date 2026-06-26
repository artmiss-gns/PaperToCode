from src.agents.node_schemas import PlannerAState
from langchain_core.messages import HumanMessage, SystemMessage
from src.rag.rag_utils import get_headings, get_unique_heading, format_heading
from src.agents.prompts import PLANNER_A_SYSTEM_MESSAGE
from src.core.clients import get_deepseek_v4_flash
from src.agents.schemas import FilterOutput
from src.rag.vectore_store import PaperRetriever

def node_planner_a(state: PlannerAState):
    paper_arxiv_id = state.paper_arxiv_id
    headings = get_headings(paper_arxiv_id)
    unique_heading = get_unique_heading(headings)
    llm_input = format_heading(unique_heading)

    user_message = f"Here is the list of headings: \n{llm_input}"
    message = [
        SystemMessage(content=PLANNER_A_SYSTEM_MESSAGE),
        HumanMessage(content=user_message),
    ]
    llm = get_deepseek_v4_flash()
    llm = llm.with_structured_output(schema=FilterOutput)
    response = llm.invoke(message)

    picked_headings = []
    for index in response.index:
        print(unique_heading[index])
        picked_headings.append(unique_heading[index])

    # getting the chunk ids
    point_ids = []
    for h in headings:
        if h.header_path in picked_headings:
            point_ids.append(h.point_id)

    # retrive the points
    retriever = PaperRetriever()
    points = retriever.get_points_by_id(point_ids=point_ids)

    # put it together
    text = ""
    for point in points:
        text += point.payload.get("text", "") + "\n\n"

    return {"initial_context": text}
