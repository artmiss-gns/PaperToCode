from src.agents.state_schemas import PlannerAState
from langchain_core.messages import HumanMessage, SystemMessage
from src.rag.rag_utils import get_headings, get_unique_heading, format_heading
from src.agents.prompts import (
    PLANNER_A_ANCHOR_IDENTIFIER_SYSTEM_MESSAGE,
    PLANNER_A_ENGINEERING_IDENTIFIER_SYSTEM_MESSAGE,
    PLANNER_A_LOCAL_GAP_FILLING_SYSTEM_MESSAGE,
    PLANNER_A_SYNTHESIZER_SYSTEM_MESSAGE,
)
from src.core.clients import get_deepseek_v4_flash
from src.agents.schemas import FilterOutput, GapFillingAgentOutput
from src.rag.vectore_store import PaperRetriever
from src.core.logger import get_logger
import logging

base_logger = get_logger(__name__)

def plannerA_context_generation(state: PlannerAState):
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "graph": "plannerA"})
    logger.info("Starting plannerA_context_generation")
    
    paper_arxiv_id = state.paper_arxiv_id
    headings = get_headings(paper_arxiv_id)
    unique_heading = get_unique_heading(headings)
    llm_input = format_heading(unique_heading)

    logger.debug("Headings: %s", headings)
    logger.debug("Unique Headings: %s", unique_heading)
    logger.debug("Formatted Heading: %s", llm_input)

    # TODO : Handle the case where headings report is empty
    user_message = f"Here is the list of headings: \n{llm_input}"
    message = [
        SystemMessage(content=PLANNER_A_ANCHOR_IDENTIFIER_SYSTEM_MESSAGE),
        HumanMessage(content=user_message),
    ]
    llm = get_deepseek_v4_flash()
    llm = llm.with_structured_output(schema=FilterOutput)
    logger.info("Calling LLM for anchor context generation")
    response = llm.invoke(
        message,
        config={
            "tags": ["planner-a", "anchor-step"],
            "metadata": {"arxiv_id": paper_arxiv_id},
        }
    )

    picked_headings = []
    for index in response.index:
        picked_headings.append(unique_heading[index])

    # getting the chunk ids
    point_ids = []
    for h in headings:
        if h.header_path in picked_headings:
            point_ids.append(h.point_id)

    # retrive the points
    logger.info(f"Retrieving {len(point_ids)} points")
    retriever = PaperRetriever()
    points = retriever.get_points_by_id(point_ids=point_ids)

    # put it together
    anchor_context = ""
    for point in points:
        anchor_context += point.payload.get("text", "") + "\n\n"

    # ---- Part 2: getting the core sections ----
    user_message = f"Here is the list of headings: \n{llm_input}"
    message = [
        SystemMessage(content=PLANNER_A_ENGINEERING_IDENTIFIER_SYSTEM_MESSAGE.format(anchor_context=anchor_context)),
        HumanMessage(content=user_message),
    ]
    llm = get_deepseek_v4_flash()
    llm = llm.with_structured_output(schema=FilterOutput)
    logger.info("Calling LLM for core context generation")
    response = llm.invoke(
        message,
        config={
            "tags": ["planner-a", 'core-step'],
            "metadata": {"arxiv_id": paper_arxiv_id},
        }
    )

    picked_headings = []
    for index in response.index:
        picked_headings.append(unique_heading[index])

    # getting the chunk ids
    point_ids = []
    for h in headings:
        if h.header_path in picked_headings:
            point_ids.append(h.point_id)

    # retrive the points
    logger.info(f"Retrieving {len(point_ids)} points")
    retriever = PaperRetriever()
    points = retriever.get_points_by_id(point_ids=point_ids)

    # put it together
    core_sections_context = ""
    for point in points:
        core_sections_context += point.payload.get("text", "") + "\n\n"

    return {"anchor_context": anchor_context, "core_sections_context": core_sections_context, "core_sections_point_ids": point_ids}


def plannerA_local_gap_filling(state: PlannerAState):
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "graph": "plannerA"})
    logger.info("Starting plannerA_local_gap_filling")

    message = [
        SystemMessage(content=PLANNER_A_LOCAL_GAP_FILLING_SYSTEM_MESSAGE.format(anchor_context=state.anchor_context, core_sections_context=state.core_sections_context)),
        HumanMessage(content="Analyze the provided contexts and generate the required search queries."),
    ]
    llm = get_deepseek_v4_flash()
    llm = llm.with_structured_output(schema=GapFillingAgentOutput)
    logger.info("Calling LLM for gap filling")
    response = llm.invoke(
        message,
        config={
            "tags": ["planner-a", "gap-filling-step"],
            "metadata": {"arxiv_id": state.paper_arxiv_id},
        }
    )

    logger.debug("Search Queries: %s", response.search_queries)

    # FIXME: After adding batch retrival, match this part to that
    updated_core_context = state.core_sections_context
    updated_point_ids = state.core_sections_point_ids
    logger.debug(f"Querying Retriver to get missing information: {response.search_queries}")
    for query in response.search_queries:
        retriever = PaperRetriever()
        r = retriever.search(query_text=query, num_results=1)
        if r.points[0].id not in state.core_sections_point_ids:
            logger.debug("PlannerA Local Gap filler: found a chunk, adding to core_context")
            updated_core_context += r.points[0].payload.get("text", "") + "\n\n"
            updated_point_ids.append(r.points[0].id)

    return {"core_sections_context": updated_core_context, "core_sections_point_ids": updated_point_ids}


def plannerA_synthesizer(state:PlannerAState):
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "graph": "plannerA"})
    logger.info("Starting plannerA_synthesizer")
    logger.debug("Anchor Context: %s", state.anchor_context)
    logger.debug("Core Sections Context: %s", state.core_sections_context)
    human_message = \
        "## Anchor Context:" + "\n\n" + state.anchor_context + "\n\n" \
        "## Core Sections Context:" + "\n\n" + state.core_sections_context
    message = [
        SystemMessage(content=PLANNER_A_SYNTHESIZER_SYSTEM_MESSAGE),
        HumanMessage(content=human_message)
    ]
    llm_extra_body = {
        "chat_template_kwargs": {
            "thinking": True,
            "enable_thinking": True,
            "thinking_budget": 6000,
        }
    }

    llm = get_deepseek_v4_flash(extra_body=llm_extra_body)
    logger.info("Calling LLM for synthesis")
    response = llm.invoke(
        message,
        config={
            "tags": ["planner-a", "synthesis-step"],
            "metadata": {"arxiv_id": state.paper_arxiv_id},
        }
    )

    return {"final_planning_context": response.content}