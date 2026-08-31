import asyncio
import logging
import json
import re
import datetime
from pathlib import Path
from typing import Any

from langchain.messages import AIMessage
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import ToolRuntime, get_config_list
from langgraph.types import Overwrite
from langchain_core.runnables import RunnableConfig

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
    CODER_ESCALATION_SUMMARY_SYSTEM_PROMPT,
    CODING_CONVENTIONS,
)
from src.agents.schemas import (
    FilterOutput,
    PlannerA_LocalGapFillingAgentOutput,
    PlannerB_GlobalGapFillingOutput,
    FormattedDesign,
    ManagerDonePhaseTaskList,
    DAG_Schema,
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
from src.agents.utils import (
    extract_design_dag,
    get_execution_waves,
    validate_design_dag,
    get_task,
    git_commit_task,
    git_drop_task_changes,
)
from src.agents.tools.tools import(
    rag_search_tool,
    web_search_tavily,
    submit_verdict,
    build_file_tools,
    add_sandbox_dependency,
    coder_router,
    tester_router,
    manager_router,
    manager_tier2_router,
    write_task,
    log_project_update,
)
from src.agents.tools.registry import (
    coder_file_toolkit, CODER_TOOLS,
    tester_file_toolkit, TESTER_TOOLS,
    manager_file_toolkit, MANAGER_FILE_TOOLS,
)
from src.core.clients import get_deepseek_v4_flash, get_chatopenai_client, get_openrouter_client
from src.core.config import settings
from src.core.logger import get_logger
from src.rag.rag_utils import format_heading, get_headings, get_unique_heading
from src.rag.vectore_store import PaperRetriever

base_logger = get_logger(__name__)

# TODO: fix the chat client for plannerA and plannerB, similar to the coder chat client.

# -------------------------------- HybridToolNode --------------------------------

class HybridToolNode(ToolNode):
    """
    ToolNode subclass that applies the same execution strategy as Claude Code:
    - Tools that are purely read-only or independently safe run concurrently
      (asyncio.gather) — parallel reads, web searches, run_code calls.
    - Any batch that contains a state-mutating tool (file writes, task writes,
      dependency installs) runs fully sequentially in declared order.

    The sequential path preserves read-before-edit ordering enforced by
    FileToolkit._read_hashes and avoids race conditions on shared files.
    Only _afunc (the async path used by LangGraph) is overridden; the sync
    path (_func) is intentionally left as-is (thread-pool, rarely hit).
    """

    # Tools safe to run concurrently: reads, searches, independent subprocesses.
    # NOTE: when adding a new tool to registry.py, also add its name here
    # if it is purely read-only or spawns an independent subprocess with no shared
    # file state. Write tools, tools that depend on a prior read, and anything with
    # side-effects must NOT be added — they default to sequential, which is safe.
    _PARALLEL_SAFE: frozenset[str] = frozenset({
        "read_file",
        "list_directory",
        "grep",
        "tree",
        "run_code",          # each call spawns its own isolated docker container
        "run_python_snippet",
        "web_search_tavily",
        "rag_search_tool",
    })

    async def _afunc(
        self,
        input: list | dict | Any,
        config: RunnableConfig,
        runtime: ToolRuntime,
    ) -> Any:
        tool_calls, input_type = self._parse_input(input)
        config_list = get_config_list(config, len(tool_calls))

        tool_runtimes = []
        for call, cfg in zip(tool_calls, config_list, strict=False):
            state = self._extract_state(input, cfg)
            tool_runtimes.append(ToolRuntime(
                state=state,
                tool_call_id=call["id"],
                config=cfg,
                context=runtime.context,
                store=runtime.store,
                stream_writer=runtime.stream_writer,
                tools=list(self.tools_by_name.values()),
                execution_info=runtime.execution_info,
                server_info=runtime.server_info,
            ))

        coros = [
            self._arun_one(call, input_type, tool_runtime)
            for call, tool_runtime in zip(tool_calls, tool_runtimes, strict=False)
        ]

        all_parallel_safe = all(
            call["name"] in self._PARALLEL_SAFE for call in tool_calls
        )

        if all_parallel_safe and len(coros) > 1:
            base_logger.debug(
                "HybridToolNode: running %d tool calls in parallel: %s",
                len(tool_calls),
                [c["name"] for c in tool_calls],
            )
            outputs = await asyncio.gather(*coros)
        else:
            if len(coros) > 1:
                base_logger.debug(
                    "HybridToolNode: running %d tool calls sequentially: %s",
                    len(tool_calls),
                    [c["name"] for c in tool_calls],
                )
            outputs = []
            for coro in coros:
                outputs.append(await coro)

        return self._combine_tool_outputs(outputs, input_type)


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
    llm = get_openrouter_client(model=settings.plannerA_config.model)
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
    llm = get_openrouter_client(model=settings.plannerA_config.model)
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
    llm = get_openrouter_client(model=settings.plannerA_config.model)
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

    llm = get_openrouter_client(model=settings.plannerA_config.model, extra_model_kwargs=llm_extra_body)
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

    # llm = get_openrouter_client(model=settings.plannerA_config.model)

    # ! for some reason the DeepSeekChat client has some problems with structured output
    llm = get_openrouter_client(
        model=settings.plannerB_config.model,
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
    llm = get_openrouter_client(model=settings.plannerA_config.model)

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
    llm = get_openrouter_client(model=settings.plannerA_config.model)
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

    llm = get_openrouter_client(
        model=settings.plannerB_config.model,
        # model='z-ai/glm-5.2',
        reasoning_effort=settings.plannerB_config.designer_reasoning_effort,
        extra_model_kwargs=extra_body,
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
    # ! The model we use or the way we use does not catch all bugs. the current design has some bugs and the eval can't catch it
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

    llm = get_openrouter_client(
        # model='z-ai/glm-5.2',
        model=settings.plannerB_config.model,
        # reasoning_budget=settings.plannerB_config.eval_thinking_budget,
        reasoning_effort=settings.plannerB_config.eval_reasoning_effort,
        extra_model_kwargs=extra_body,
    )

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
    llm = get_openrouter_client(
        model=settings.plannerB_config.model,
        temperature=0.0,
        reasoning_effort="none",
        extra_model_kwargs=extra_body
    ) # temperature set to 0.0 to avoid randomness
    llm = llm.with_structured_output(schema=FormattedDesign, method="json_schema")
    # For DeepSeekChat client, method='function_calling' doesn't work. And overal, json_schema fits this task better

    # llm = get_openrouter_client(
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
        "tasks_names": [task for wave in execution_waves for task in wave],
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


    # NOTE: z-ai/glm-5.2 and sonnet 5 performed best, for later full version we can use z-ai/glm-5.2, its much cheaper than sonnet
    llm = get_openrouter_client(
        model=settings.plannerB_config.model,
        # model='z-ai/glm-5.2',
        reasoning_effort=settings.plannerB_config.task_writer_reasoning_effort,
        exclude_reasoning=True,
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

    llm = get_openrouter_client(
        model=settings.plannerB_config.model,
        # model='z-ai/glm-5.2',
        exclude_reasoning=True,
        reasoning_effort=settings.plannerB_config.task_eval_reasoning_effort,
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

    llm = get_openrouter_client(
        model=settings.plannerB_config.model,
        # model='z-ai/glm-5.2',
        exclude_reasoning=True,
        reasoning_effort=settings.plannerB_config.task_eva_fix_reasoning_effort,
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
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "graph": "CodingCycle"})
    logger.info(f"[bold magenta]🤖 Manager Agent[/]")
    # logger.info(f"round {state.coder_round} out of {settings.coding_cycle_config.coder_round_limit}.")
    # logger.info(f"coder-tester round {state.coder_tester_round} out of {settings.coding_cycle_config.coder_tester_round_limit}.")

    # TODO: manager_messages accumulates raw tool outputs across rounds within a phase. 
    # Consider a findings-log/compaction approach (summarize old tool results instead of 
    # carrying full raw output forward) to reduce token growth and re-read confusion.

    if state.pop_new_task:
        # this special field is set to True in only special cases.
        # for example when manager Tier 2 creates a new task
        logger.info("📋 Manager - Popping new task from queue (pop_new_task=True)")
        
        if not state.task_queue:
            logger.info("🎉 Manager - Task queue is empty! All coding tasks are complete.")
            return {'all_tasks_done': True}
            
        task_name = state.task_queue.pop(0)
        task_spec = get_task(task_name)
        logger.info(f"📋 Manager - New task: {task_name}")
        return {
            'task_queue': state.task_queue,
            'current_task_name': task_name,
            'current_task_spec': task_spec,
            'task_done': False,
            'pop_new_task': False,
            'coder_round': 1,
            'tester_round': 1,
            'coder_tester_round': 0,

            # clearing other arguments once more just in case
            'manager_messages': Overwrite([]),
            'coder_messages': Overwrite([]),
            'tester_messages': Overwrite([]),
            'new_created_task_list': Overwrite([]),
            'manager_route_decision': '',
            'manager_tier2_router_decision': '',
            'manager_dag_rebuild': False,
            'coder_task_done': False,
            'test_task_done': False,
            'tester_fix_request': '',
            'coder_message_to_manager': '',
        }

    elif state.task_done:
        logger.info(f"[bold black on bright_green] ✅ Manager - Task done: {state.current_task_name}. Committing and popping next task. [/]")
        # git commit
        if state.current_task_name:
            git_commit_task(state.current_task_name)

        # previous task is done, commit the changes, and pop new task
        if not state.task_queue:
            logger.info("🎉 Manager - Task queue is empty! All coding tasks are complete.")
            return {'all_tasks_done': True}

        task_name = state.task_queue.pop(0)
        task_spec = get_task(task_name)
        logger.info(f"📋 Manager - Next task: {task_name}")

        return {
            'task_queue': state.task_queue, # if new task is popped
            'current_task_name': task_name,
            'current_task_spec': task_spec,
            'task_done': False,
            'coder_round': 1,
            'tester_round': 1,
            'coder_tester_round': 0,

            # clearing other arguments once more just in case
            'pop_new_task': False,
            'manager_messages': Overwrite([]),
            'coder_messages': Overwrite([]),
            'tester_messages': Overwrite([]),
            'new_created_task_list': Overwrite([]),
            'manager_route_decision': '',
            'manager_tier2_router_decision': '',
            'manager_dag_rebuild': False,
            'tester_fix_request': '',
            'coder_message_to_manager': '',
        }

    # ------------ coder is reporting to manager ------------

    # ------- TIER 1 -> No new task is needed. Information/Answer is provided to the coder
    # NOTE: TIER1 can be a waste of recourses a bit, since the manager routing phase has already (probably) found the answer.
    elif state.manager_route_decision == 'tier1':
        logger.info("🔵 Manager - Tier 1: Answering coder's query.")
        logger.info(f"round {state.manager_tier1_round} out of {settings.coding_cycle_config.manager_tier1_round_limit}.")

        is_final_tier1_round = state.manager_tier1_round >= settings.coding_cycle_config.manager_tier1_round_limit
        # TODO: Add Human-in-the-Loop(Or another AI decide) interrupt here when round limit is exhausted without 
        # a satisfactory decision. Should allow the user to grant additional investigation 
        # rounds (extend limit) rather than forcing a possibly-premature decision. 

        # checking if this is the first run, coming from Routing Decision
        if state.manager_tier_initialized:
            # just resetting the messages history
            return{
                'manager_tier_initialized': False,
                'manager_messages': Overwrite([])
            }

        rounds_remaining = settings.coding_cycle_config.manager_tier1_round_limit - state.manager_tier1_round
        run_stats = (
            f"<run_stats>\n"
            f"Manager tier-1 round: {state.manager_tier1_round}/{settings.coding_cycle_config.manager_tier1_round_limit}"
            f" ({rounds_remaining} remaining)\n"
            f"</run_stats>\n"
        )

        final_directives = ""
        if is_final_tier1_round:
            final_directives += (
                "This is your LAST round.\n"
                "You must reason through your final answer based on the information you have gathered so far"
                " and provide your final answer to the coder without calling any more tools."
            )

        messages = [
            SystemMessage(content=MANAGER_SYSTEM_PROMPT)
        ]

        changelog = state.changelog
        if changelog:
            messages.append(SystemMessage(
                content=f"<changelog>\n{changelog.strip()}\n</changelog>"
            ))

        # Static per-task context — forms the stable cache-key prefix
        messages.append(HumanMessage(
            content=(
                f"Mode: TIER 1 — Answer the Coder's Question\n\n"
                f"Active task: {state.current_task_name}\n"
                f"Task spec:\n{state.current_task_spec}\n"
            )
        ))

        messages.extend(state.manager_messages)

        # Dynamic per-round context — injected last to keep older messages cacheable
        dynamic_content = (
            f"<coder_report>\n{state.coder_message_to_manager}\n</coder_report>\n\n"
            f"Routing analysis (from prior investigation):\n{state.manager_analysis_report}\n\n"
        )
        dynamic_content += run_stats
        messages.append(HumanMessage(content=dynamic_content.strip()))
        
        if final_directives:
            messages.append(SystemMessage(content=final_directives.strip()))

        llm = get_openrouter_client(
        model=settings.coding_cycle_config.model,
        exclude_reasoning=True,
            reasoning_effort=settings.coding_cycle_config.manager_reasoning_effort,
        )
        tools = MANAGER_FILE_TOOLS.copy()
        tools.extend(
            [add_sandbox_dependency, rag_search_tool, web_search_tavily, log_project_update]
        )

        if is_final_tier1_round:
            # Do not bind tools to force text response
            pass
        else:
            llm = llm.bind_tools(tools)

        # answer of the question
        response = await llm.ainvoke(
            messages,
            config={
                "tags": ["coding-cycle", "manager/Tier 1 answer"],
                "metadata": {"arxiv_id": state.paper_arxiv_id, "task_name": state.current_task_name},
            },
        )
        
        has_tools = hasattr(response, 'tool_calls') and bool(response.tool_calls) # to check if a tool is called
        
        # just answer to the coder
        return {
            'manager_response_to_coder': response.content,
            "manager_messages": [response],
            "coder_messages": Overwrite([]),
            "tester_messages": Overwrite([]),
            "task_done": False,
            "tester_fix_request": "",
            'manager_route_decision': '' if not has_tools else state.manager_route_decision, # no tool calls = means answer found and end of tier 1 => clear the route decision
            'manager_tier1_round': 1 if not has_tools else state.manager_tier1_round + 1, # resetting to 1 ( default value )
            # rounds are NOT reset here: manager is just answering, coder/tester continue their current rounds
        }

    # ------- TIER 2 -> Task Design
    elif state.manager_route_decision == 'tier2' and state.manager_tier2_router_decision == 'new_task_design':
        logger.info("🟠 Manager - Tier 2: Task Design phase.")
        logger.info(f"round {state.manager_tier2_design_round} out of {settings.coding_cycle_config.manager_tier2_design_round_limit}.")

        is_final_tier2_design_round = state.manager_tier2_design_round >= settings.coding_cycle_config.manager_tier2_design_round_limit
        # TODO: Add Human-in-the-Loop(Or another AI decide) interrupt here when round limit is exhausted without 
        # a satisfactory decision. Should allow the user to grant additional investigation 
        # rounds (extend limit) rather than forcing a possibly-premature decision.

        # checking if this is the first run, coming from Routing Decision
        if state.manager_tier_initialized:
            # just resetting the messages history
            return{
                'manager_tier_initialized': False,
                'manager_messages': Overwrite([])
            }

        rounds_remaining = settings.coding_cycle_config.manager_tier2_design_round_limit - state.manager_tier2_design_round
        run_stats = (
            f"<run_stats>\n"
            f"Manager tier-2 task-design round: {state.manager_tier2_design_round}/{settings.coding_cycle_config.manager_tier2_design_round_limit}"
            f" ({rounds_remaining} remaining)\n"
            f"</run_stats>\n"
        )

        final_directives = ""
        if is_final_tier2_design_round:
            final_directives += (
                "This is your LAST round.\n"
                "You must reason through your final answer based on the information you have gathered so far "
                "and call the manager_tier2_router tool.\n"
                "Note: If you need more tasks to design, you can choose manager_tier2_router with route='new_task_design' again "
                "and finish your work. But ONLY If it's needed for that purpose"
            )

        messages = [
            SystemMessage(content=MANAGER_SYSTEM_PROMPT)
        ]

        changelog = state.changelog
        if changelog:
            messages.append(SystemMessage(
                content=f"<changelog>\n{changelog.strip()}\n</changelog>"
            ))

        # Static per-task context — forms the stable cache-key prefix
        messages.append(HumanMessage(
            content=(
                f"Mode: TIER 2 — Task Redesign (New Task Design sub-phase)\n\n"
                f"Dropped task: {state.current_task_name}\n"
                f"Dropped task spec:\n{state.current_task_spec}\n\n"
                f"Current DAG (for dependency reference):\n{state.dag}\n"
            )
        ))

        messages.extend(state.manager_messages)

        # Dynamic per-round context — injected last to keep older messages cacheable
        dynamic_content = (
            f"Routing analysis (from prior investigation):\n{state.manager_analysis_report}\n\n"
            f"Tasks already created so far this session: {state.new_created_task_list}\n\n"
        )
        dynamic_content += run_stats
        messages.append(HumanMessage(content=dynamic_content.strip()))
        
        if final_directives:
            messages.append(SystemMessage(content=final_directives.strip()))

        llm = get_openrouter_client(
        model=settings.coding_cycle_config.model,
        exclude_reasoning=True,
            reasoning_effort=settings.coding_cycle_config.manager_reasoning_effort,
        )
        tools = MANAGER_FILE_TOOLS.copy()
        tools.extend(
            [add_sandbox_dependency, write_task, manager_tier2_router]
        )

        if is_final_tier2_design_round:
            tools = [manager_tier2_router]
            llm = llm.bind_tools(tools, strict=True, tool_choice="manager_tier2_router")
        else:
            llm = llm.bind_tools(tools, strict=False)

        response = await llm.ainvoke(
            messages,
            config={
                "tags": ["coding-cycle", "manager/task design"],
                "metadata": {"arxiv_id": state.paper_arxiv_id, "task_name": state.current_task_name},
            },
        )

        # check for manager_tier2_router tool call
        manager_tier2_router_decision = state.manager_tier2_router_decision
        is_router_called = False
        if (response.tool_calls):
            for tc in response.tool_calls:
                if tc["name"] == "manager_tier2_router":
                    manager_tier2_router_decision = tc["args"]["route"]
                    is_router_called = True
                    if len(response.tool_calls) > 1:
                        logger.warning('⚠️ The agent calls more than one tool, but we are only considering the manager_router. THIS IS A BUG')
                    break
            # NOTE: The llm can choose the route=done, which shouldn't logically happen.

        # TODO+: Add a guardrail: if the LLM never calls manager_tier2_router, the loop won't terminate.
        #  No safe deterministic fallback yet for when the forced final-round 
        # tool call is missing/malformed. Currently trusting model output as-is. 
        # Needs proper fallback logic before production use (e.g. default route + escalation).

        return {
            'manager_messages': [response],
            'manager_tier2_router_decision': manager_tier2_router_decision,
            'manager_tier2_design_round': 1 if is_router_called else state.manager_tier2_design_round + 1
        }

    # ------- TIER 2 -> Fix Future/Past tasks
    elif state.manager_route_decision == 'tier2' and state.manager_tier2_router_decision == 'fix_other_task_spec':
        logger.info("🟠 Manager - Tier 2: Fixing future/past task specs.")
        logger.info(f"round {state.manager_tier2_fix_round} out of {settings.coding_cycle_config.manager_tier2_fix_round_limit}.")

        is_final_tier2_fix_round = state.manager_tier2_fix_round >= settings.coding_cycle_config.manager_tier2_fix_round_limit
        # TODO: Add Human-in-the-Loop(Or another AI decide) interrupt here when round limit is exhausted without 
        # a satisfactory decision. Should allow the user to grant additional investigation 
        # rounds (extend limit) rather than forcing a possibly-premature decision. 

        rounds_remaining = settings.coding_cycle_config.manager_tier2_fix_round_limit - state.manager_tier2_fix_round
        run_stats = (
            f"<run_stats>\n"
            f"Manager tier-2 fix round: {state.manager_tier2_fix_round}/{settings.coding_cycle_config.manager_tier2_fix_round_limit}"
            f" ({rounds_remaining} remaining)\n"
            f"</run_stats>\n"
        )

        final_directives = ""
        if is_final_tier2_fix_round:
            final_directives += (
                "This is your LAST round.\n"
                "You must reason through your final answer based on the information you have gathered so far "
                "and call the manager_tier2_router tool with route=done.\n"
                "Note: If you need to fix more tasks, you can choose manager_tier2_router with route='fix_other_task_spec' again "
                "and finish your work. But ONLY If it's needed for that purpose"
            )

        messages = [
            SystemMessage(content=MANAGER_SYSTEM_PROMPT)
        ]

        changelog = state.changelog
        if changelog:
            messages.append(SystemMessage(
                content=f"<changelog>\n{changelog.strip()}\n</changelog>"
            ))

        # Static per-task context — forms the stable cache-key prefix
        messages.append(HumanMessage(
            content=(
                f"Mode: TIER 2 — Fix Future/Past tasks phase (New Task Design sub-phase)\n\n"
                f"Dropped task: {state.current_task_name}\n\n"
                f"Current DAG (for dependency reference):\n{state.dag}\n"
            )
        ))

        messages.extend(state.manager_messages)

        # Dynamic per-round context — injected last to keep older messages cacheable
        dynamic_content = (
            f"Routing analysis (from prior investigation):\n{state.manager_analysis_report}\n\n"
            f"The new tasks that are created:\n{state.new_created_task_list}\n\n"
        )
        dynamic_content += run_stats
        messages.append(HumanMessage(content=dynamic_content.strip()))
        
        if final_directives:
            messages.append(SystemMessage(content=final_directives.strip()))

        llm = get_openrouter_client(
        model=settings.coding_cycle_config.model,
        exclude_reasoning=True,
            reasoning_effort=settings.coding_cycle_config.manager_reasoning_effort,
        )
        tools = MANAGER_FILE_TOOLS.copy()
        tools.extend(
            [add_sandbox_dependency, manager_tier2_router, log_project_update]
        )
        
        if is_final_tier2_fix_round:
            tools = [manager_tier2_router]
            llm = llm.bind_tools(tools, strict=True, tool_choice="manager_tier2_router")
        else:
            llm = llm.bind_tools(tools, strict=False)

        response = await llm.ainvoke(
            messages,
            config={
                "tags": ["coding-cycle", "manager/Fix Future or Past tasks"],
                "metadata": {"arxiv_id": state.paper_arxiv_id, "task_name": state.current_task_name},
            },
        )

        # check for manager_tier2_router tool call
        manager_tier2_router_decision = state.manager_tier2_router_decision
        is_router_called = False
        if (response.tool_calls):
            for tc in response.tool_calls:
                if tc["name"] == "manager_tier2_router":
                    manager_tier2_router_decision = tc["args"]["route"]
                    is_router_called = True
                    if len(response.tool_calls) > 1:
                        logger.warning('⚠️ The agent calls more than one tool, but we are only considering the manager_router. THIS IS A BUG')
                    break

        # TODO+: Add a guardrail: if the LLM never calls manager_tier2_router, the loop won't terminate.
        #  No safe deterministic fallback yet for when the forced final-round 
        # tool call is missing/malformed. Currently trusting model output as-is. 
        # Needs proper fallback logic before production use (e.g. default route + escalation).

        return {
            'manager_messages': [response],
            'manager_tier2_router_decision': manager_tier2_router_decision,
            'manager_dag_rebuild': True, # to rebuild the DAG in the next step
            'manager_tier2_fix_round': 1 if is_router_called else state.manager_tier2_fix_round + 1
        }

    # ------- TIER 2 -> Task Done
    elif state.manager_route_decision == 'tier2' and state.manager_tier2_router_decision == 'done':
        logger.info("🟠 Manager - Tier 2: Task Done phase.")
        if state.manager_dag_rebuild:
            logger.info("🔧 Manager - Tier 2 Done: Rebuilding DAG.")
            # fixing the DAG with the llm
            # NOTE: since the tasks are now derived from the task_queue, there is no need to check for cycles.
            # It is only used to check what tasks depend on each other
            messages = [
                SystemMessage(content=MANAGER_SYSTEM_PROMPT),
                *state.manager_messages,
                HumanMessage(f"Task Done phase. Fixing the DAG"),
                HumanMessage(f"The current DAG:\n {state.dag}"),
            ]

            llm = get_openrouter_client(
        model=settings.coding_cycle_config.model,
        exclude_reasoning=True,
                reasoning_effort=settings.coding_cycle_config.manager_reasoning_effort,
            )
            llm = llm.with_structured_output(DAG_Schema, method='json_schema')

            response = await llm.ainvoke(
                messages,
                config={
                    "tags": ["coding-cycle", "manager/task done/DAG fix"],
                    "metadata": {"arxiv_id": state.paper_arxiv_id, "task_name": state.current_task_name},
                },
            )
            return {
                'manager_dag_rebuild': False,
                'dag': response.dag,
            }

        elif state.new_created_task_list:
            logger.info(f"🔧 Manager - Tier 2 Done: Updating task queue with {len(state.new_created_task_list)} new task(s).")
            messages = [
                SystemMessage(content=MANAGER_SYSTEM_PROMPT),
                *state.manager_messages,
                HumanMessage(f"Task Done phase. Fixing the task queue."),
                HumanMessage(f"The current task queue is:\n {state.task_queue}")
            ]

            llm = get_openrouter_client(
        model=settings.coding_cycle_config.model,
        exclude_reasoning=True,
                reasoning_effort=settings.coding_cycle_config.manager_reasoning_effort,
            )
            llm = llm.with_structured_output(ManagerDonePhaseTaskList, method='json_schema')

            response = await llm.ainvoke(
                messages,
                config={
                    "tags": ["coding-cycle", "manager/task done"],
                    "metadata": {"arxiv_id": state.paper_arxiv_id, "task_name": state.current_task_name},
                },
            )

            new_task_queue = response.task_list

            return {
                'task_queue': new_task_queue,
                'new_created_task_list': Overwrite([]),
            }

        else:
            logger.info("✅ Manager - Tier 2 Done: DAG and task queue finalized.")
            # after dag is re-created, and the task queue is updated
            return {
                'manager_route_decision': '',
                'manager_tier2_router_decision': '',
                'manager_response_to_coder': '',
                'pop_new_task': True,
                'manager_messages': Overwrite([]),
                'coder_messages': Overwrite([]),
                'tester_messages': Overwrite([]),
                'tester_fix_request': "",
                'coder_round': 1,
                'tester_round': 1,
                'coder_tester_round': 1,
            }
        # TODO: There should also be a limit on coder-manager calls for one task. (when its stuck)

    # ------------ Manager Core (+Routing decision) ------------
    else:
        logger.info(f"🔀 Manager Core Phase. Coder query: {(state.coder_message_to_manager or "")[:150]!r}...")
        logger.info(f"round {state.manager_core_round} out of {settings.coding_cycle_config.manager_core_round_limit}.")

        is_final_manager_core_round = state.manager_core_round >= settings.coding_cycle_config.manager_core_round_limit
        # TODO: Add Human-in-the-Loop(Or another AI decide) interrupt here when round limit is exhausted without 
        # a satisfactory decision. Should allow the user to grant additional investigation 
        # rounds (extend limit) rather than forcing a possibly-premature decision. 

        # --- Constructing the messages
        rounds_remaining = settings.coding_cycle_config.manager_core_round_limit - state.manager_core_round
        run_stats = (
            f"<run_stats>\n"
            f"Manager core round: {state.manager_core_round}/{settings.coding_cycle_config.manager_core_round_limit}"
            f" ({rounds_remaining} remaining)\n"
            f"</run_stats>\n"
        )

        final_directives = ""
        if is_final_manager_core_round:
            final_directives += (
                "This is your LAST round.\n"
                "You must reason through your final answer based on the information you have gathered so far"
                " and call the manager_router tool"
            )

        messages = [
            SystemMessage(content=MANAGER_SYSTEM_PROMPT)
        ]

        # Inject changelog — overrides task spec on any conflict
        changelog = state.changelog
        if changelog:
            messages.append(SystemMessage(
                content=f"<changelog>\n{changelog.strip()}\n</changelog>"
            ))

        # Static per-task context — forms the stable cache-key prefix
        messages.append(HumanMessage(
            content=(
                f"Mode: MANAGER CORE\n\n"
                f"Active task name:\n{state.current_task_name}\n\n"
                f"Active task spec:\n{state.current_task_spec}\n\n"
                f"DAG for your reference to find relevant tasks:\n{state.dag}\n"
            )
        ))

        messages.extend(state.manager_messages)

        # Dynamic per-round context — injected last to keep older messages cacheable
        # Coder's escalation report goes here (changes on each manager invocation)
        dynamic_content = f"Coder's escalation report:\n{state.coder_message_to_manager}\n\n"
        dynamic_content += run_stats
        messages.append(HumanMessage(content=dynamic_content.strip()))
        
        if final_directives:
            messages.append(SystemMessage(content=final_directives.strip()))

        llm = get_openrouter_client(
        model=settings.coding_cycle_config.model,
        exclude_reasoning=True,
            reasoning_effort=settings.coding_cycle_config.manager_reasoning_effort,
        )
        tools = MANAGER_FILE_TOOLS.copy()
        tools.extend(
            [rag_search_tool, web_search_tavily, add_sandbox_dependency, manager_router, log_project_update]
        )

        if is_final_manager_core_round:
            tools = [manager_router]
            llm = llm.bind_tools(tools, strict=True, tool_choice="manager_router")
        else:
            llm = llm.bind_tools(tools, strict=True) # forcing the schema, because sometimes it hallucinated in the dev

        response = await llm.ainvoke(
            messages,
            config={
                "tags": ["coding-cycle", "manager / Manager Core"],
                "metadata": {"arxiv_id": state.paper_arxiv_id, "task_name": state.current_task_name},
            },
        )

        # check for manager_router tool call — now returns a dict with route + analysis_report
        manager_route_decision = state.manager_route_decision
        analysis_report = ""
        is_router_called = False
        if (response.tool_calls):
            for tc in response.tool_calls:
                if tc["name"] == "manager_router":
                    manager_route_decision = tc["args"]["route"]
                    analysis_report = tc["args"].get("analysis_report", "")
                    is_router_called = True

                    if manager_route_decision == 'tier2':
                        # drop the changes from the last task, new task is going to be designed
                        git_drop_task_changes(state.current_task_name)
                        logger.info(f"🗑️ Dropped work-in-progress for task: {state.current_task_name}")

                    if len(response.tool_calls) > 1:
                        logger.warning('⚠️ The agent calls more than one tool, but we are only considering the manager_router. THIS IS A BUG')
                    break

        # TODO+: Add a guardrail: if the LLM never calls manager_router, the loop won't terminate.
        #  No safe deterministic fallback yet for when the forced final-round 
        # tool call is missing/malformed. Currently trusting model output as-is. 
        # Needs proper fallback logic before production use (e.g. default route + escalation).
        
        # Save the analysis report to state so Tier 1/2 can inject it into their first prompt,
        # and Overwrite manager_messages to just the LLM response so ToolNode can process the tool call.
        return {
            "manager_messages": Overwrite([response]) if is_router_called else [response], # Overwrite the messages if routing decision is made
            "manager_analysis_report": analysis_report,
            'manager_route_decision': manager_route_decision,
            'manager_tier_initialized': bool(analysis_report), # when analysis report is written ( routes to tier1/2 after it)
            'manager_tier2_router_decision': 'new_task_design' if manager_route_decision == 'tier2' else '',
            "task_done": False,
            'manager_core_round': 1 if is_router_called else state.manager_core_round+1 # resetting to 1 if exiting this phase ( 1 is the default value)
        }
        # after this, it will route to the manager first condition, popping the new task

async def coder(state: CodingCycleState):
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "graph": "CodingCycle"})
    logger.info(f"[bold cyan]🤖 Coder Agent - Task: {state.current_task_name}({state.current_task_name}.md)[/]")
    logger.info(f"round {state.coder_round} out of {settings.coding_cycle_config.coder_round_limit}.")
    logger.info(f"coder-tester round {state.coder_tester_round} out of {settings.coding_cycle_config.coder_tester_round_limit}.")
    

    is_final_coder_round = state.coder_round >= settings.coding_cycle_config.coder_round_limit
    is_final_coder_tester_round = state.coder_tester_round >= settings.coding_cycle_config.coder_tester_round_limit

    # --- Constructing the messages
    rounds_remaining = settings.coding_cycle_config.coder_round_limit - state.coder_round
    ct_remaining = settings.coding_cycle_config.coder_tester_round_limit - state.coder_tester_round

    run_stats = (
        f"<run_stats>\n"
        f"Tool-use round: {state.coder_round}/{settings.coding_cycle_config.coder_round_limit}"
        f" ({rounds_remaining} remaining)\n"
        f"Coder-Tester cycle: {state.coder_tester_round}/{settings.coding_cycle_config.coder_tester_round_limit}"
        f" ({ct_remaining} remaining)\n"
        f"</run_stats>\n"
    )

    # Final-round directives — injected last so they are the freshest context
    # ? Changing it ti one round BEFORE the final_round, so it has one chance to call a tool or sth
    final_directives: list[str] = []
    if is_final_coder_round:
        final_directives.append(
            "This is your LAST tool-use round. You MUST call coder_router now:\n"
            "  • route='coder_task_done'  — your implementation is complete.\n"
            "  • route='report_to_manager' — you are blocked and need architectural help.\n"
            "Do not attempt more file edits; call the router immediately."
        )
    if is_final_coder_tester_round:
        final_directives.append(
            "This is the LAST Coder-Tester cycle. If the Tester still rejects your code "
            "after this round, the task will be escalated automatically."
        )

    messages = [
        SystemMessage(content=CODER_SYSTEM_PROMPT + "\n" + CODING_CONVENTIONS)
    ]

    # Inject changelog — overrides task spec on any conflict
    changelog = state.changelog
    if changelog:
        messages.append(SystemMessage(
            content=f"<changelog>\n{changelog.strip()}\n</changelog>"
        ))

    # Static per-task context — forms the stable cache-key prefix
    # Only the task spec here; round-varying feedback goes after state.coder_messages
    messages.append(HumanMessage(
        content=f"Active task name:\n{state.current_task_name}\n"
                f"Active task spec:\n{state.current_task_spec}\n"
                f"DAG for your reference:\n{state.dag}\n"
        )
    )

    messages.extend(state.coder_messages)

    # Dynamic per-round context — injected last to keep older messages cacheable
    dynamic_content = ""

    # Manager's answer to a prior escalation
    if state.manager_response_to_coder:
        dynamic_content += (
            "## Manager's Response to Your Escalation\n\n"
            f"{state.manager_response_to_coder}\n\n"
            "Apply this answer directly. If it introduces a new convention, "
            "the Manager has already logged it to changelog.md.\n\n"
        )

    # Tester's failure report — prompt coder to diagnose before acting
    if state.tester_fix_request:
        dynamic_content += (
            "## Tester Feedback\n\n"
            f"{state.tester_fix_request}\n\n"
            "Before acting, diagnose the root cause:\n"
            "- Code bug → fix the implementation, then call coder_router(route='coder_task_done').\n"
            "- Spec contradiction → escalate via coder_router(route='report_to_manager').\n"
            "- Test error → explain why the test is wrong (reference the spec), "
            "then call coder_router(route='coder_task_done') unchanged.\n"
            # TODO: If explanation is needed for tester, it should be added in the coder_router
        )

    dynamic_content += run_stats
    messages.append(HumanMessage(content=dynamic_content.strip()))
    
    if final_directives:
        messages.append(SystemMessage(content="\n\n".join(final_directives)))

    # ----- setup the tools
    tools = CODER_TOOLS
    # NOTE: Do not define the tools here, define them in the registry.py file

    llm = get_openrouter_client(
        model=settings.coding_cycle_config.model,
        exclude_reasoning=True,
        reasoning_effort=settings.coding_cycle_config.coder_reasoning_effort,
    )

    if is_final_coder_round:
        tools = [coder_router]
        llm = llm.bind_tools(tools, strict=True, tool_choice="coder_router")
    else:
        llm = llm.bind_tools(tools, strict=True) # forcing the schema, because sometimes it hallucinated in the dev

    response: AIMessage = await llm.ainvoke(
        messages,
        config={
            "tags": ["coding-cycle", "coder", state.current_task_name],
            "metadata": {"arxiv_id": state.paper_arxiv_id, "task_name": state.current_task_name},
        },
    )

    # ----- Parse coder_router tool call
    coder_route = ""
    coder_message_to_manager = ""
    coder_message_to_tester = ""
    for tc in response.tool_calls:
        if tc["name"] == "coder_router":
            coder_route = tc["args"].get("route") or ""
            coder_message_to_manager = tc["args"].get("coder_message_to_manager") or ""
            coder_message_to_tester = tc["args"].get("coder_message_to_tester") or ""
            break

    # ----- Auto-escalate if round limit exceeded and coder didn't call the router
    if is_final_coder_round and coder_route is None:
        logger.warning("⚠️ Coder exceeded round limit without calling coder_router. Auto-escalating to manager.")
        coder_route = "report_to_manager"

        # Ask the LLM to summarize what went wrong, using the full coder context
        summarizer_llm = get_openrouter_client(
        model=settings.coding_cycle_config.model,
        exclude_reasoning=True,
            reasoning_effort=settings.coding_cycle_config.coder_reasoning_effort,
        )
        summary_messages = [
            SystemMessage(content=(CODER_ESCALATION_SUMMARY_SYSTEM_PROMPT)),
            HumanMessage(content=f"Task: {state.current_task_name}\n\n{state.current_task_spec}"),
            *state.coder_messages,
            HumanMessage(content="Write the escalation report to the manager now."),
        ]
        summary_response = await summarizer_llm.ainvoke(
            summary_messages,
            config={
                "tags": ["coding-cycle", "coder/auto-escalation-summary"],
                "metadata": {"arxiv_id": state.paper_arxiv_id, "task_name": state.current_task_name},
            },
        )
        coder_message_to_manager = summary_response.content
        logger.info(f"📋 Auto-escalation summary generated: {coder_message_to_manager[:200]!r}...")

    logger.info(f"🔀 Coder route: {coder_route!r}")

    return {
        'coder_messages': [response],
        'manager_messages': Overwrite([]),  # reset the manager messages (a fresh manager context each time)
        'tester_messages': Overwrite([]),   # clearing the tester messages
        'tester_round': 1,                  # reset tester round whenever coder runs
        'coder_round': state.coder_round + 1,
        'coder_tester_round': state.coder_tester_round + 1 if (coder_route == 'coder_task_done') else state.coder_tester_round,
        # manager reporting
        'coder_message_to_manager': coder_message_to_manager if (coder_route == 'report_to_manager') else "",
        'coder_message_to_tester': coder_message_to_tester,
        'manager_response_to_coder': "",   # clear the manager's previous answer once coder has seen it
        'tester_fix_request': "" if coder_route else state.tester_fix_request,  # only reset when routing out of the coder
        'tester_bonus_rounds': 0
    }
    
async def tester(state: CodingCycleState):
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "graph": "CodingCycle"})
    tester_limit = settings.coding_cycle_config.tester_round_limit + state.tester_bonus_rounds # main limit + bonus if requested with tester_router(request_more_rounds=True)
    logger.info(f"[bold yellow]🤖 Tester Agent - Task: {state.current_task_name}({state.current_task_name}.md)[/]")
    logger.info(f"Tester round {state.tester_round}/{tester_limit}.")
    logger.info(f"Coder-Tester cycle {state.coder_tester_round}/{settings.coding_cycle_config.coder_tester_round_limit}.")

    is_final_tester_round = state.tester_round >= tester_limit
    is_final_coder_tester_round = state.coder_tester_round >= settings.coding_cycle_config.coder_tester_round_limit

    # --- Constructing the messages (llm input)
    tester_rounds_remaining = tester_limit - state.tester_round
    ct_remaining = settings.coding_cycle_config.coder_tester_round_limit - state.coder_tester_round


    # Final-round directives
    final_directives: list[str] = []
    if is_final_tester_round:
        final_directives.append(
            "This is your LAST tool-use round. You MUST call tester_router now:\n"
            "  • test_pass=True   — all requirements are met, task is complete.\n"
            "  • test_pass=False  — provide your final structured failure report.\n"
            "  • request_more_rounds=True — if you strictly need more rounds to finish testing.\n"
            "Do not run more tests; call the router immediately with your verdict or request for more rounds."
        )
    if is_final_coder_tester_round:
        final_directives.append(
            "This is the LAST Coder-Tester cycle. This is your final chance to validate. "
            "Your verdict here is final."
        )
    # TODO: After Coder_Tester round is reached, what should happen exactly? Tester should test_pass=False, and Coder escalates to manager

    messages = [
        SystemMessage(content=TESTER_SYSTEM_PROMPT)
    ]

    # Inject changelog — overrides task spec on any conflict
    changelog = state.changelog
    if changelog:
        messages.append(SystemMessage(
            content=f"<changelog>\n{changelog.strip()}\n</changelog>"
        ))

    # Static per-task context — forms the stable cache-key prefix
    # Only the task spec here; round-varying feedback goes after state.tester_messages
    messages.append(HumanMessage(
        content=f"Active task name:\n{state.current_task_name}\n"
                f"Active task spec:\n{state.current_task_spec}"
        )
    )

    messages.extend(state.tester_messages)  # adding the message history

    # Dynamic per-round context — injected last to keep older messages cacheable
    dynamic_content = ""

    if state.tester_fix_request:
        dynamic_content += (
            "## Your Previous Feedback (Sent to Coder)\n"
            f"{state.tester_fix_request}\n\n"
            "The Coder has applied changes. Re-run your existing test file "
            f"(tests/{state.current_task_name}_test.py) and check whether the failures "
            "are resolved. If new issues appear, document them all before routing.\n\n"
        )

    if state.coder_message_to_tester:
        dynamic_content += (
            "## Coder's Note:\n\n"
            f"{state.coder_message_to_tester}\n\n"
        )
    run_stats = (
        "<run_stats>\n"
        f"Tester round: {state.tester_round}/{tester_limit}"
        f" ({tester_rounds_remaining} remaining)\n"
        f"Coder-Tester cycle: {state.coder_tester_round}/{settings.coding_cycle_config.coder_tester_round_limit}"
        f" ({ct_remaining} remaining)\n"
        f"</run_stats>\n"
    )

    if state.tester_bonus_rounds > 0:
        run_stats += (
            "\n> [!WARNING] BONUS ROUNDS ACTIVE\n"
            "> You are currently operating in your requested bonus rounds. "
            "> You must finalize your decision (pass or fail) and run your tests ASAP. "
            "> There are no further extensions available.\n"
        )

    dynamic_content += run_stats
    messages.append(HumanMessage(content=dynamic_content.strip()))
    
    if final_directives:
        messages.append(SystemMessage(content="\n\n".join(final_directives)))

    # ----- setup the tools
    tools = TESTER_TOOLS
    # NOTE: Do not define the tools here, define them in the registry.py file

    # ----- setup llm
    llm = get_openrouter_client(
        model=settings.coding_cycle_config.model,
        exclude_reasoning=True,
        reasoning_effort=settings.coding_cycle_config.tester_reasoning_effort,
    )
    if is_final_tester_round:
        tools = [tester_router]
        llm = llm.bind_tools(tools, strict=False, tool_choice="tester_router")
    else:
        llm = llm.bind_tools(tools, strict=False)

    # ----- call llm
    response: AIMessage = await llm.ainvoke(
        messages,
        config={
            "tags": ["coding-cycle", "tester", state.current_task_name],
            "metadata": {"arxiv_id": state.paper_arxiv_id, "task_name": state.current_task_name},
        },
    )

    # ----- Parse tester_router tool call
    tester_fix_request = state.tester_fix_request
    test_passed = False
    request_more_rounds = False

    for tc in response.tool_calls:
        if tc["name"] == "tester_router":
            # Checking for a request for more rounds.
            request_more_rounds = tc['args'].get('request_more_rounds', False)
            if request_more_rounds:
                reason_for_more_rounds = tc['args'].get('reason_for_more_rounds') or ""
                logger.info(f"⏳ Tester - Requesting more rounds, reason: {reason_for_more_rounds}")

            else:
                test_passed = tc["args"].get("test_pass", False)
                if test_passed:
                    logger.info("✅ Tester - Test passed. Setting task_done=True for manager.")
                else:
                    tester_fix_request = tc["args"].get("tester_message_to_coder") or ""
                    logger.info("❌ Tester - Test failed. Reporting to coder.")
            
            # --- Log metrics for the tester node ---
            try:
                project_root = Path(__file__).resolve().parent.parent.parent
                metrics_file = project_root / "logs" / "tester_metrics.jsonl"
                metrics_file.parent.mkdir(exist_ok=True, parents=True)
                
                log_entry = {
                    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "arxiv_id": state.paper_arxiv_id,
                    "task_name": state.current_task_name,
                    "tester_round": state.tester_round,
                    "test_passed": test_passed,
                    "fix_request": None if test_passed else tester_fix_request,
                    "request_more_rounds": request_more_rounds,
                    "reason_for_more_rounds": reason_for_more_rounds if request_more_rounds else None
                }
                with open(metrics_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(log_entry) + "\n")
            except Exception as e:
                logger.error(f"Failed to write tester metrics: {e}")

            break

    return {
        # 'tester_messages': [response] if not is_task_done else Overwrite([]),
        'tester_messages': [response],
        'coder_messages': Overwrite([]),  # clearing the coder messages. It is not done in its own state due to routing problems when the message history is cleared
        'tester_fix_request': "" if test_passed else tester_fix_request, # resetting the value if test is passes.
        'coder_round': 0,
        'task_done': test_passed,  # the main task passed the test, going to the manager to pop next one
        'tester_round': state.tester_round + 1,
        'tester_bonus_rounds': 0 if test_passed else (settings.coding_cycle_config.tester_bonus_rounds if request_more_rounds else state.tester_bonus_rounds),
        'coder_message_to_tester': '' if state.task_done else state.coder_message_to_tester, # resetting if task is done
    }