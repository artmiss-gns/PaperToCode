import logging
import json
import re

from langchain.messages import AIMessage
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Overwrite

from src.agents.prompts import (
    PLANNER_A_ANCHOR_IDENTIFIER_SYSTEM_MESSAGE,
    PLANNER_A_ENGINEERING_IDENTIFIER_SYSTEM_MESSAGE,
    PLANNER_A_LOCAL_GAP_FILLING_SYSTEM_MESSAGE,
    PLANNER_A_SYNTHESIZER_SYSTEM_MESSAGE,
    PLANNER_B_GAP_FILLER_WORKER_SYSTEM_MESSAGE,
    PLANNER_B_GAP_IDENTIFIER_SYSTEM_MESSAGE,
    PlannerB_BASE_DESIGNER_EVAL_SYSTEM_PROMPT,
    PlannerB_BASE_DESIGNER_SYSTEM_PROMPT,
    PlannerB_GAP_FILLER_SYNTHESIZER_SYSTEM_MESSAGE,
    PlannerB_LLM_FORMATTER_SYSTEM_PROMPT,
    PlannerB_DETAILED_TASK_WRITER_SYSTEM_PROMPT,
    PlannerB_DETAILED_TASK_WRITER_HUMAN_MESSAGE,
    PlannerB_TASK_EVAL_SYSTEM_PROMPT,
    PlannerB_TASK_EVAL_FIXER_SYSTEM_PROMPT,
    MANAGER_SYSTEM_PROMPT,
    CODER_SYSTEM_PROMPT,
    TESTER_SYSTEM_PROMPT,
)
from src.agents.schemas import (
    FilterOutput,
    PlannerA_LocalGapFillingAgentOutput,
    PlannerB_GlobalGapFillingOutput,
    FormattedDesign,
)
from src.agents.state_schemas import (
    PlannerAState,
    PlannerBBaseDesignerState,
    PlannerBGapFillerWorkerState,
    PlannerBState,
    PlannerBTaskWriterState,
    PlannerBTaskEvalState,
    CodingCycleState,
)
from src.agents.utils import extract_design_dag, get_execution_waves, validate_design_dag
from src.agents.tools.tools import(
    rag_search_tool,
    web_search_tavily,
    submit_verdict,
    build_file_tools,
    add_sandbox_dependency,
    coder_task_done,
    tester_task_done,
)
from src.agents.tools.registry import (
    coder_file_toolkit, CODER_TOOLS,
    tester_file_toolkit, TESTER_TOOLS,
)
from src.agents.tools.file_ops import FileToolkit
from src.core.clients import get_deepseek_v4_flash, get_chatopenai_client, get_openrouter_client
from src.core.config import settings
from src.core.logger import get_logger
from src.rag.rag_utils import format_heading, get_headings, get_unique_heading
from src.rag.vectore_store import PaperRetriever

base_logger = get_logger(__name__)

# -------------------------------- Planner A --------------------------------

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
    llm = llm.with_structured_output(schema=PlannerA_LocalGapFillingAgentOutput)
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


# -------------------------------- Planner B --------------------------------

# -------- Gap filler
async def plannerB_gap_finder(state: PlannerBState):
    '''This node identifies gaps in the research paper using the context from Planner A'''
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "graph": "plannerB"})
    logger.info("Planner B - Gap Finder Started")

    human_message = "Here is the context from the research paper:\n\n" + state.base_context
    message = [
        SystemMessage(content=PLANNER_B_GAP_IDENTIFIER_SYSTEM_MESSAGE),
        HumanMessage(content=human_message)
    ]

    # llm = get_deepseek_v4_flash()

    # ! for some reason the DeepSeekChat client has some problems with structured output
    llm = get_chatopenai_client(
        model="deepseek/deepseek-v4-flash",
        exclude_reasoning=True,
    )
    llm = llm.with_structured_output(schema=PlannerB_GlobalGapFillingOutput)
    response = await llm.ainvoke(
        message,
        config={
            'tags': ['planner-b', "gap-finder"],
            "metadata": {"arxiv_id": state.paper_arxiv_id},
        }
    )

    logger.info(f"Number of gaps found: {len(response.gap_list)}")

    return {
        'gap_list': response.gap_list
    }


async def plannerB_gap_filler_worker(state: PlannerBGapFillerWorkerState):
    '''This node is called in parallel, fixing one gap from the list'''
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "graph": "plannerB"})
    logger.info("Planner B - Gap Filler Worker Started")

    # if tool call is the last response
    if (state.messages) and (isinstance(state.messages[-1], ToolMessage)):
        state.tool_count += 1

    messages = [
        SystemMessage(content=PLANNER_B_GAP_FILLER_WORKER_SYSTEM_MESSAGE.format(context=state.context)),
        HumanMessage(content=state.gap),
    ]
    messages.extend(state.messages)

    tool_config = {
        'search_depth': 'advanced'
    }
    # ! This hyperparameter is set inplace here. Later on we should it put it in the config.py
    if tool_config["search_depth"] == 'advanced':
        MAX_TOOL_CALLS = 1
    else:
        MAX_TOOL_CALLS = 2

    if state.tool_count >= MAX_TOOL_CALLS:
        messages.append(
            HumanMessage(content=(
                "[SYSTEM INSTRUCTION] You have reached the maximum search limit. "
                "Do NOT call any more tools. Synthesize your final answer using ONLY the "
                "information gathered above, or clearly state 'UNRESOLVED: Information not found in search.'"
                "The tools are also disabled."
            ))
        )

    # Setting the tools
    tools = [web_search_tavily]
    llm = get_deepseek_v4_flash()

    if state.tool_count >= MAX_TOOL_CALLS:
        logger.debug("Max tries reached. Forcing final text synthesis.")
    else:
        llm = llm.bind_tools(tools)

    # Calling the llm
    logger.debug("Calling LLM in gap filler worker")
    response = await llm.ainvoke(
        messages,
        config={
            "tags": ["planner-b", "gap-filler-worker"],
            "metadata": {"arxiv_id": state.paper_arxiv_id},
        },
    )

    return {
        "messages": [response],
        "tool_count": state.tool_count,
        "tool_config": tool_config,
        "filled_gaps_list": [f"Gap: {state.gap}\nSolution: {response.content}"] # This will update the Parrent node when reducer is called
    }


async def plannerB_gap_filler_synthesizer(state: PlannerBState):
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "graph": "plannerB"})
    logger.info("Planner B - Synthesizing gap filler worker outputs")

    message = [
        SystemMessage(content=PlannerB_GAP_FILLER_SYNTHESIZER_SYSTEM_MESSAGE),
        HumanMessage(content=f"Here is the list of gap filler worker outputs (Ruturn empty string if no gap is provided):\n\n{'\n'.join(state.filled_gaps_list)}"),
    ]
    llm = get_deepseek_v4_flash()
    response = await llm.ainvoke(
        message,
        config={
            "tags": ["planner-b", "gap-filler-synthesizer"],
            "metadata": {"arxiv_id": state.paper_arxiv_id},
        },
    )

    return {"base_context": state.base_context + "\n" + response.content}


# -------- Designer

async def plannerB_base_design(state: PlannerBBaseDesignerState):
    '''Design the base design.md for each individual task writer'''
    # FIXME: Upgrade Planner B prompt to infer implicit ML engineering realities.
    # Currently, if Planner A correctly omits a standard component because the paper
    # glossed over it (e.g., Attention Is All You Need omits the encoder padding mask entierly),
    # Planner B blindly passes the design forward. It should find these gaps. Maybe Meta Prompting helps?
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "graph": "plannerB"})
    logger.info("🤖 Planner B - Designing base design")

    # IDEA: Adding the first run huge thinking to the context of next runs
    if state.base_design_eval == "":
        # first run
        fix_mode = False
        messages = [
            SystemMessage(content=PlannerB_BASE_DESIGNER_SYSTEM_PROMPT),
            HumanMessage(content=f"Context from Planner A:\n\n{state.base_context}"),
        ]
    else:
        # eval -> fix needed
        fix_mode = True
        messages = [
            SystemMessage(content=PlannerB_BASE_DESIGNER_SYSTEM_PROMPT),
            HumanMessage(content=f"Context from Planner A:\n\n{state.base_context}"),
            HumanMessage(content=f"Your previous design:\n\n{state.base_design}"),
            HumanMessage(content=f"Eval result: {state.base_design_eval}"),
        ]

    # TODO LATER: make the budget dynamic based on the paper difficulty
    token_budget = (
        settings.plannerB_config.designer_thinking_budget_fix
        if fix_mode else
        settings.plannerB_config.designer_thinking_budget_initial
    )

    extra_body = {
        "chat_template_kwargs": {
            "thinking": True,
            "enable_thinking": True,
            # "thinking_budget": token_budget,
        },

        # OpenRouter's official parameter to ensure reasoning tokens are included in the response
        "reasoning": {
            # "max_tokens": token_budget,
            "exclude": False
        },
        "reasoning_effort": settings.plannerB_config.designer_reasoning_effort,
    }
    # TODO: Upgrade to better models later.
    # llm = get_deepseek_v4_flash(extra_body=extra_body, client='deepseek')

    llm = get_chatopenai_client(
        # model='deepseek/deepseek-v4-flash',
        model='z-ai/glm-5.2',
        reasoning_effort=settings.plannerB_config.designer_reasoning_effort,
        extra_body=extra_body,
    )

    response = await llm.ainvoke(
        messages,
        config={
            "tags": ["planner-b", "base-designer"],
            "metadata": {"arxiv_id": state.paper_arxiv_id},
        },
    )

    return {
        "base_design": response.content,
        "eval_message_history": Overwrite([]),  # Reset the eval message history for next run  # IDEA: Adding the previous fix request to history
        "eval_round_count": state.eval_round_count+1,
        "tool_call_count": 0 # Reset the tool call count for the next run
    }


async def plannerB_base_design_eval(state: PlannerBBaseDesignerState):
    '''Evaluates the base design.'''
    # TODO: Use a different model family for evaluation than the one used for designing
    # CRITICAL: The model we use or the way we use does not catch all bugs. the current design has some bugs and the eval can't catch it
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "graph": "plannerB"})
    logger.info(f"🤖 Planner B - Evaluating base design - Round {state.eval_round_count} out of {settings.plannerB_config.max_eval_rounds}")
    logger.info(f"Tool call count: {state.tool_call_count}")

    is_final_round = state.eval_round_count >= settings.plannerB_config.max_eval_rounds
    is_final_tool_call = state.tool_call_count >= settings.plannerB_config.max_tool_calls_per_round - 1
    tools_exhausted = state.tool_call_count >= settings.plannerB_config.max_tool_calls_per_round

    # Construct messages
    messages = [
        SystemMessage(content=PlannerB_BASE_DESIGNER_EVAL_SYSTEM_PROMPT),
        HumanMessage(content=f"Context from Planner A:\n\n{state.base_context}"),
        HumanMessage(content=f"Your previous eval feedback:\n\n{state.base_design_eval}") if state.base_design_eval else None,
        HumanMessage(content=f"Design you should eval:\n\n{state.base_design}"),
        HumanMessage(content=f"DAG Validation Results:\n {validate_design_dag(state.base_design)}")
    ]
    messages = [m for m in messages if m is not None] # just to filter out None messages
    messages.extend(state.eval_message_history) # append previous messages ( tool call, too results,...)

    # add round and tool call counts
    final_directive = f"Eval Round {state.eval_round_count} out of {settings.plannerB_config.max_eval_rounds}.\n"
    final_directive += f"Tool Call {state.tool_call_count} out of {settings.plannerB_config.max_tool_calls_per_round}.\n\n"

    if is_final_round:
            final_directive += """\
    This is the final review round for this design. The designer will not get
    another revision after this one, so focus only on genuine structural,
    cross-task-breaking bugs — missing required interface fields,
    contradicting assumptions between tasks, a cycle in the dependency graph.
    Write these directly as your response, addressing every critical
    structural issue you've found so the designer can fix all of them in this
    one pass. Do not raise cosmetic, stylistic, or minor issues here.

    If nothing structurally blocking remains, do not write feedback — call
    submit_verdict with passed=True instead. This tool is used only when the
    design is fully okay; if any real structural issue remains, just write it
    as your response."""

    if not tools_exhausted and is_final_tool_call:
        final_directive += """\
    You have one tool call remaining for this review. After this, you must
    reach a conclusion using only the information you already have — no
    further tool use is allowed. Use this last call only if it would resolve
    a genuine structural, cross-task-breaking uncertainty; if what remains is
    a minor or cosmetic doubt, treat it as an accepted risk instead.

    Once this call resolves (or if you skip it), conclude the review: if a
    real structural problem remains, write it directly as your response for
    the designer to fix; if the design is fully okay, call submit_verdict
    with passed=True."""

    messages.append(HumanMessage(content=final_directive.strip()))

    # setting up tools
    tools = [web_search_tavily, rag_search_tool, submit_verdict]
    tool_config = {
        'search_depth': 'advanced',
        'num_results': 1, # ! setting to 1 to avoid excessive results
    }

    extra_body = {
        "chat_template_kwargs": {
            "thinking": True,
            "enable_thinking": True,
            # "thinking_budget": settings.plannerB_config.eval_thinking_budget,
        },

        # OpenRouter's official parameter to ensure reasoning tokens are included in the response
        "reasoning": {
            # "max_tokens": settings.plannerB_config.eval_thinking_budget,
            "exclude": False
        },
        "reasoning_effort": settings.plannerB_config.eval_reasoning_effort,
    }

    # TODO: Upgrade to better models later.
    llm = get_deepseek_v4_flash(extra_body=extra_body, client='openai')

    # llm = get_chatopenai_client(
    #     model='z-ai/glm-5.2',
    #     # reasoning_budget=settings.plannerB_config.eval_thinking_budget,
    #     reasoning_effort=settings.plannerB_config.eval_reasoning_effort,
    #     extra_body=extra_body,
    # )

    tools = [submit_verdict] if tools_exhausted else tools
    llm = llm.bind_tools(tools)
    response = await llm.ainvoke(
        messages,
        config={
            "tags": ["planner-b", "base-designer-eval"],
            "metadata": {"arxiv_id": state.paper_arxiv_id},
        },
    )

    # Last verdict check
    verdict_call = any(tc["name"] == "submit_verdict" for tc in response.tool_calls)

    if verdict_call:
        base_design_eval_pass = True
        base_design_eval = state.base_design_eval  # unchanged, no feedback needed
    elif response.tool_calls:
        base_design_eval_pass = False
        base_design_eval = state.base_design_eval  # still researching
    else:
        base_design_eval_pass = False
        base_design_eval = response.content  # concluded fail, feedback given directly

    # Note: when submit_verdict() is called, the state won't go through the tools node,
    # We directly update the state (base_design_eval_pass = True) and then the router
    # Will move us to next state. (the tool conditon in our custom router ignores tool calls with "submit_verdict" name)

    # Worst case (design never passes before the round budget is exhausted):
    # eval runs X times, designer runs X+1 times — the +1 is the final fix
    # applied after the last eval verdict, which then skips straight to the
    # formatter without another eval pass. If eval passes early, both counts
    # are simply wherever the pass occurred.

    return {
        "base_design_eval": base_design_eval,
        "base_design_eval_pass": base_design_eval_pass,
        "tool_config": tool_config,
        "eval_message_history": [response],
        # "tool_call_count": state.tool_call_count+1 if (response.tool_calls and not verdict_call) else state.tool_call_count,
        "tool_call_count": state.tool_call_count + len([tc for tc in response.tool_calls if tc["name"] != "submit_verdict"]),
        "is_final_round": is_final_round,
    }

async def plannerB_base_design_format(state: PlannerBBaseDesignerState):
    # TODO: only tested on light-LaTeX papers (Transformer). Before trusting on
    # denser-math papers, check "verbatim, no paraphrasing" still holds under
    # structured output. If not, consider a deterministic fallback for prose fields.
    # Also add validate_formatted_design() (checks LLM's depends_on /
    # task names against extracted_dag) if a real mismatch ever shows up.
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "graph": "plannerB"})
    logger.info("🤖 Planner B - base design format")


    extracted_dag = extract_design_dag(state.base_design)
    execution_waves = get_execution_waves(extracted_dag)

    extra_body = {
        "chat_template_kwargs": {
            "thinking": False,
            "enable_thinking": False,
        }
    }
    llm = get_deepseek_v4_flash(extra_body=extra_body, temperature=0.0, client='openai') # NOTE: temperature set to 0.0 to avoid randomness
    llm = llm.with_structured_output(schema=FormattedDesign, method="json_schema")
    # For DeepSeekChat client, method='function_calling' doesn't work. And overal, json_schema fits this task better

    # llm = get_chatopenai_client(
    #     model='deepseek/deepseek-v4-flash',
    #     exclude_reasoning=True,
    #     temperature=0,
    # ).with_structured_output(schema=FormattedDesign, method="json_schema")

    response = await llm.ainvoke(
        [
            SystemMessage(content=PlannerB_LLM_FORMATTER_SYSTEM_PROMPT),
            HumanMessage(content=f"Base Design: \n\n{state.base_design}"),
        ],
        config={
            "tags": ["planner-b", "base-design-formatter"],
            "metadata": {"arxiv_id": state.paper_arxiv_id},
        },
    )

    return {
        "formatted_design": response.model_dump(),
        "design_dag_metadata": extracted_dag,
        "execution_waves": execution_waves,
    }

# -------- Detailed Task writer

async def plannerB_task_writer(state: PlannerBTaskWriterState):
    '''Detailed Task Writer'''
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "graph": "plannerB"})
    logger.info("🤖 Planner B - detailed task writer")

    human_message = PlannerB_DETAILED_TASK_WRITER_HUMAN_MESSAGE.format(
        shared_task_context=state.shared_task_context,
        dependency_context=state.dependency_interfaces,
        task_name=state.task['name'],
        task_description=state.task['description'],
        task_paper_reference=state.task['paper_reference'],
        task_inputs=state.task['inputs'],
        task_outputs=state.task['outputs'],
        task_reads_from_shared_conventions=state.task['reads_from_shared_conventions'],
        task_check_condition=state.task['check_condition'],
        task_open_questions=state.task['open_questions'],
        task_notes_for_task_writer=state.task['notes_for_task_writer']
    )

    messages = [
            SystemMessage(content=PlannerB_DETAILED_TASK_WRITER_SYSTEM_PROMPT),
            HumanMessage(content=human_message),
        ]

    extra_body = {
        "chat_template_kwargs": {
            "thinking": True,
            "enable_thinking": True,
            "thinking_budget": settings.plannerB_config.task_writer_thinking_budget,
        },

        # Use OpenRouter's official, normalized parameters
        "reasoning": {
            "thinking_budget": settings.plannerB_config.task_writer_thinking_budget,
            "exclude": False  # Keeps reasoning tokens visible so ChatDeepSeek can read them
            }
        }
    # llm = get_deepseek_v4_flash(extra_body=extra_body, client='deepseek')

    # NOTE: z-ai/glm-5.2 and sonnet 5 performed best, for later full version we can use z-ai/glm-5.2, its much cheaper than sonnet
    llm = get_chatopenai_client(
        model='z-ai/glm-5.2',
        # model='nvidia/nemotron-3-ultra-550b-a55b:free',
        # reasoning_budget=settings.plannerB_config.task_writer_thinking_budget,
        reasoning_effort=settings.plannerB_config.task_writer_reasoning_effort,
        exclude_reasoning=False,
    )

    task_name = state.task['name']
    response = await llm.ainvoke(
        messages,
        config={
            "tags": ["planner-b", "detailed-task-writer", task_name],
            "metadata": {"arxiv_id": state.paper_arxiv_id, "task_name": task_name},
        },
    )

    return {
        "tasks_detailed_spec": {task_name: response.content},
    }


# -------- Detailed Task Eval

async def plannerB_task_eval(state: PlannerBTaskEvalState):
    # For now, we just check in-task checks
    # TODO: Add corss-task check/eval

    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "graph": "plannerB"})
    logger.info(f"🤖 Planner B - Task Eval - Task: {state.tasks_names[state.current_task_index]} - Round {state.task_eval_round_count} out of {settings.plannerB_config.max_task_eval_rounds}")

    is_final_round = state.task_eval_round_count >= settings.plannerB_config.max_task_eval_rounds # final round for the current task, not all tasks

    task_name = state.tasks_names[state.current_task_index] # the eval always read from by `current_task_index`, this value is updated when submit_verdict is called ore max_task_eval_rounds exceeds.
    task = state.tasks_detailed_spec[task_name]
    task_context = f"# {task_name}\n\n{task}"

    # Construct messages
    messages = [
        SystemMessage(content=PlannerB_TASK_EVAL_SYSTEM_PROMPT),
        HumanMessage(content=f"The task you should check:\n\n{task_context}"),
        *state.task_eval_message_history,
    ]

    final_directive = f"Eval Round {state.task_eval_round_count} out of {settings.plannerB_config.max_task_eval_rounds}.\n"
    if is_final_round:
        final_directive += "This is the final review round. Do whatever important check left. If no check left and we are okay, call submit_verdict tool."
    messages.append(HumanMessage(content=final_directive.strip()))

    llm = get_chatopenai_client(
        model="deepseek/deepseek-v4-flash",
        # model='z-ai/glm-5.2',
        exclude_reasoning=False,
        reasoning_budget=settings.plannerB_config.task_eval_reasoning_effort,
    )

    tools = [submit_verdict]
    llm = llm.bind_tools(tools)
    response = await llm.ainvoke(
        messages,
        config={
            "tags": ["planner-b", "task-eval", task_name],
            "metadata": {"arxiv_id": state.paper_arxiv_id, "task_name": task_name},
        },
    )

    # check if the llm called submit_verdict
    verdict_call = any(tc["name"] == "submit_verdict" for tc in response.tool_calls)

    if verdict_call:
        task_eval_pass = True
        task_eval = state.task_eval  # unchanged, no feedback needed
        current_task_index = state.current_task_index+1
        task_eval_round_count = 0 # reset for next task
        task_eval_message_history = Overwrite([]) # reseting the message history
    elif (state.task_eval_round_count >= settings.plannerB_config.max_task_eval_rounds) and (not verdict_call):
        logger.info("⚠️ Max task eval rounds reached! The agent didn't call the submit_verdict tool, manually setting task_eval_pass = True")
        task_eval_pass = True
        task_eval = state.task_eval  # unchanged, no feedback needed
        current_task_index = state.current_task_index+1
        task_eval_round_count = 0
        task_eval_message_history = Overwrite([]) # reseting the message history
    else:
        # Fixer should fix the bug
        task_eval_pass = False
        task_eval = response.content  # concluded fail, feedback given directly
        current_task_index = state.current_task_index # No change
        task_eval_message_history = [response]
        task_eval_round_count = state.task_eval_round_count # no change

    return {
        "task_eval": task_eval,
        "task_eval_pass": task_eval_pass,
        "task_eval_message_history": task_eval_message_history,
        "is_task_eval_final_round": is_final_round,
        "current_task_index": current_task_index,
        "task_eval_round_count": task_eval_round_count
    }


async def plannerB_task_eval_fixer(state: PlannerBTaskEvalState):
    """Fixes the fix stated by task eval node"""
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "graph": "plannerB"})
    logger.info(f"🤖 Planner B - Task Eval Fixer - Task: {state.tasks_names[state.current_task_index]} - Round {state.task_eval_round_count} out of {settings.plannerB_config.max_task_eval_rounds}")

    task_name = state.tasks_names[state.current_task_index]
    task = state.tasks_detailed_spec[task_name]
    task_context = f"# {task_name}\n\n{task}"

    messages = [
        SystemMessage(content=PlannerB_TASK_EVAL_FIXER_SYSTEM_PROMPT),
        HumanMessage(content=f"Task:\n{task_context}"),
        HumanMessage(content=f"Eval Fix Request:\n{state.task_eval}"),
    ]

    llm = get_chatopenai_client(
        model='deepseek/deepseek-v4-flash',
        # model='z-ai/glm-5.2',
        exclude_reasoning=False,
        reasoning_budget=settings.plannerB_config.task_eva_fix_reasoning_effort,
    )

    response = await llm.ainvoke(
        messages,
        config={
            "tags": ["planner-b", "task-eval-fixer", task_name],
            "metadata": {"arxiv_id": state.paper_arxiv_id, "task_name": task_name},
        },
    )

    return {
        "tasks_detailed_spec": {task_name: response.content},
        "task_eval_message_history": Overwrite([
            HumanMessage(content=f"The spec has been updated based on your previous feedback:\n{state.task_eval}\n\nPlease review the updated task.")
        ]),
        "task_eval_round_count": state.task_eval_round_count+1,
    }

# -------------------------------- Coding Loop --------------------------------

async def manager(state: CodingCycleState):

    # previous task is done, pop new task (also works for the first run)
    if state.task_done:
        task_name = state.task_stack.pop(0)
        task_spec = state.tasks.get(task_name)

        return {
            'task_stack': state.task_stack, # if new task is popped
            'current_task_name': task_name,
            'current_task_spec': task_spec,
            'task_done': False,
        }
    else:
        messages = [
            SystemMessage(content=MANAGER_SYSTEM_PROMPT),
        ]

        return {
            "coder_messages": Overwrite([]),
            "tester_messages": Overwrite([]),
            "task_done": False,
            "tester_fix_request": "",
            'coder_round': 1,
            'tester_round': 1,
            'coder_tester_round': 1,
        }

async def coder(state: CodingCycleState):
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "graph": "CodingCycle"})
    logger.info(f"🤖 Coder Agent - Task: {state.current_task_name}")
    logger.info(f"round {state.coder_round} out of {settings.coding_cycle_config.coder_round_limit}.")
    logger.info(f"coder-tester round {state.coder_tester_round} out of {settings.coding_cycle_config.coder_tester_round_limit}.")
    

    is_final_coder_round = state.coder_round >= settings.coding_cycle_config.coder_round_limit
    is_final_coder_tester_round = state.coder_tester_round >= settings.coding_cycle_config.coder_tester_round_limit

    # --- Constructing the messages
    system_message = CODER_SYSTEM_PROMPT + '\n'
    system_message += f"Coder Round {state.coder_round} out of {settings.coding_cycle_config.coder_round_limit}.\n"
    system_message += f"Coder-Tester Round {state.coder_tester_round} out of {settings.coding_cycle_config.coder_tester_round_limit}.\n"

    if is_final_coder_round:
        system_message += "This is your last round. You should fix the remaining issues and call the task_done tool"
    if is_final_coder_tester_round:
        system_message += "This is the last coder-tester round."

    messages = [
        SystemMessage(content=system_message),
        HumanMessage(content=f"The Task:\n{state.current_task_name}\n{state.current_task_spec}"),
        *state.coder_messages,
    ]
    if state.tester_fix_request:
        messages.append(
            HumanMessage(
                content=f"The tester has some feedback on your code. Please fix it.\n\n{state.tester_fix_request}"
            )
        )
    # ! Some Context Engineering is needed here. Do we need to reset the coder's history after tester response.
    # ! Or maybe summarizing it 
    # TODO: make the final_directive text better

    # ----- setup the tools
    tools = CODER_TOOLS
    # NOTE: Do not define the tools here, define them in the registry.py file

    # ? Should I remove this condition?
    if is_final_coder_round:
        tools = [coder_task_done]

    llm = get_chatopenai_client(
        # model="nvidia/nemotron-3-ultra-550b-a55b:free",
        model="deepseek/deepseek-v4-flash",
        exclude_reasoning=False,
        reasoning_effort=settings.coding_cycle_config.coder_reasoning_effort,
    )

    # llm = get_openrouter_client(
    #     # model="nvidia/nemotron-3-ultra-550b-a55b:free",
    #     model="deepseek/deepseek-v4-flash",
    #     exclude_reasoning=False,
    #     reasoning_effort=settings.coding_cycle_config.coder_reasoning_effort,
    # )
    llm = llm.bind_tools(tools)

    response: AIMessage = await llm.ainvoke(
        messages,
        config={
            "tags": ["coding-cycle", "coder", state.current_task_name],
            "metadata": {"arxiv_id": state.paper_arxiv_id, "task_name": state.current_task_name},
        },
    )

    # check if task_done is called
    is_task_done = any(tc["name"] == "coder_task_done" for tc in response.tool_calls)

    return {
        # 'coder_messages': [response] if not is_task_done else Overwrite([]),
        'coder_messages': [response],
        'tester_messages': Overwrite([]), # clearing the tester messages. It is not done in its own state due to routing problems when the message history is cleared
        'tester_round': 1, # reset the tester round to zero
        'coder_task_done': is_task_done,
        'coder_round': state.coder_round+1,
        'coder_tester_round': state.coder_tester_round+1 if is_task_done else state.coder_tester_round
    }
    

async def tester(state: CodingCycleState):
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "graph": "CodingCycle"})
    logger.info(f"🤖 Tester Agent - Task: {state.current_task_name}")
    logger.info(f"round {state.tester_round} out of {settings.coding_cycle_config.tester_round_limit}.")
    logger.info(f"coder-tester round {state.coder_tester_round} out of {settings.coding_cycle_config.coder_tester_round_limit}.")

    is_final_tester_round = state.tester_round >= settings.coding_cycle_config.tester_round_limit
    is_final_coder_tester_round = state.coder_tester_round >= settings.coding_cycle_config.coder_tester_round_limit 


    # --- Constructing the messages (llm input)
    system_message = TESTER_SYSTEM_PROMPT + '\n'
    system_message += f"Test Round {state.tester_round} out of {settings.coding_cycle_config.tester_round_limit}.\n"
    system_message += f"Coder Tester Round {state.coder_tester_round} out of {settings.coding_cycle_config.coder_tester_round_limit}.\n"

    if is_final_tester_round:
        system_message += "This is your last round. You should give the final feedback. and call the task_done tool"
    if is_final_coder_tester_round:
        system_message += "This is the last coder-tester round."

    messages = [
        SystemMessage(content=system_message),
        HumanMessage(content=f"The Task:\n{state.current_task_name}\n{state.current_task_spec}"),
        *state.tester_messages,
    ]
    if state.tester_fix_request:
        messages.append(
            HumanMessage(
                content=(
                    f"You previously raised this feedback, and the coder has applied some changes.\n"
                    f"This is your last feedback: {state.tester_fix_request}\n\n"
                    "Check wether the test cases work now, and there is no more case to test"
                )
            )
        )

    # ----- setup the tools
    tools = TESTER_TOOLS
    # NOTE: Do not define the tools here, define them in the registry.py file

    if is_final_tester_round:
        tools = [tester_task_done]

    # ----- setup llm
    llm = get_chatopenai_client(
        # model="nvidia/nemotron-3-ultra-550b-a55b:free",
        model="deepseek/deepseek-v4-flash",
        exclude_reasoning=False,
        reasoning_effort=settings.coding_cycle_config.tester_reasoning_effort,
    )
    # llm = get_openrouter_client(
    #     # model="nvidia/nemotron-3-ultra-550b-a55b:free",
    #     model="deepseek/deepseek-v4-flash",
    #     exclude_reasoning=False,
    #     reasoning_effort=settings.coding_cycle_config.tester_reasoning_effort,
    # )
    llm = llm.bind_tools(tools)

    # ----- call llm
    response: AIMessage = await llm.ainvoke(
        messages,
        config={
            "tags": ["coding-cycle", "tester", state.current_task_name],
            "metadata": {"arxiv_id": state.paper_arxiv_id, "task_name": state.current_task_name},
        },
    )

    # check if task_done is called
    tester_fix_request = "" # Default to empty
    is_task_done = any(tc["name"] == "tester_task_done" for tc in response.tool_calls)
    # ! is_task_done is basically useless in the tester, because the routing checks only the tool calls

    if not is_task_done:
        tester_fix_request = response.content

    return {
        # 'tester_messages': [response] if not is_task_done else Overwrite([]),
        'tester_messages': [response],
        'coder_messages': Overwrite([]), # clearing the coder messages. It is not done in its own state due to routing problems when the message history is cleared
        'tester_fix_request': tester_fix_request,
        'coder_round': 0,
        'test_task_done': is_task_done,
        'tester_round': state.tester_round+1
    }