from src.agents.node_schemas import PlannerAState
from langchain_core.messages import HumanMessage, SystemMessage
from src.rag.rag_utils import get_headings, get_unique_heading, format_heading
from src.agents.prompts import (
    PLANNER_A_ANCHOR_IDENTIFIER_SYSTEM_MESSAGE,
    PLANNER_A_ENGINEERING_IDENTIFIER_SYSTEM_MESSAGE,
    PLANNER_A_GAP_FILLING_SYSTEM_MESSAGE
)
from src.core.clients import get_deepseek_v4_flash
from src.agents.schemas import FilterOutput, GapFillingAgentOutput
from src.rag.vectore_store import PaperRetriever

def node_planner_a(state: PlannerAState):
    paper_arxiv_id = state.paper_arxiv_id
    headings = get_headings(paper_arxiv_id)
    unique_heading = get_unique_heading(headings)
    llm_input = format_heading(unique_heading)

    # TODO : Handle the case where headings report is empty
    user_message = f"Here is the list of headings: \n{llm_input}"
    message = [
        SystemMessage(content=PLANNER_A_ANCHOR_IDENTIFIER_SYSTEM_MESSAGE),
        HumanMessage(content=user_message),
    ]
    llm = get_deepseek_v4_flash()
    llm = llm.with_structured_output(schema=FilterOutput)
    response = llm.invoke(message)

    picked_headings = []
    for index in response.index:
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

    # ---- Part 2: getting the core sections ----
    user_message = f"Here is the list of headings: \n{llm_input}"
    message = [
        SystemMessage(content=PLANNER_A_ENGINEERING_IDENTIFIER_SYSTEM_MESSAGE.format(anchor_context=text)),
        HumanMessage(content=user_message),
    ]
    llm = get_deepseek_v4_flash()
    llm = llm.with_structured_output(schema=FilterOutput)
    response = llm.invoke(message)

    picked_headings = []
    for index in response.index:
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
    core_sections_contex = ""
    for point in points:
        core_sections_contex += point.payload.get("text", "") + "\n\n"

    return {"core_sections_contex": core_sections_contex, "core_sections_point_ids": point_ids}


def node_gap_filling(state: PlannerAState):
    message = [
        SystemMessage(content=PLANNER_A_GAP_FILLING_SYSTEM_MESSAGE.format(anchor_context=state.anchor_context, core_sections_context=state.core_sections_context)),
        HumanMessage(content="Analyze the provided contexts and generate the required search queries."),
    ]
    llm = get_deepseek_v4_flash()
    llm = llm.with_structured_output(schema=GapFillingAgentOutput)
    response = llm.invoke(message)

    # FIXME: After adding batch retrival, match this part to that
    updated_core_context = state.core_sections_context
    updated_point_ids = state.core_sections_point_ids
    for query in response.search_queries:
        retriever = PaperRetriever()
        r = retriever.search(query_text=query, num_results=1)
        if r.points[0].id not in state.core_sections_point_ids:
            updated_core_context += r.points[0].payload.get("text", "") + "\n\n"
            updated_point_ids.append(r.points[0].id)

    return {"core_sections_context": updated_core_context, "core_sections_point_ids": updated_point_ids}
