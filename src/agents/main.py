import asyncio
import json
import logging
from pathlib import Path
from pickle import FALSE

from dotenv import load_dotenv
from src.agents.workflows.planner_a import create_plannerA_workflow
from src.agents.workflows.planner_b import create_plannerB_workflow
from src.agents.workflows.coding_cycle import create_coding_cycle_workflow
from src.agents.state_schemas import PlannerAState, PlannerBState, CodingCycleState
from src.agents.utils import ingest_paper
from src.core.clients import _close_qdrant_client
from src.core.logger import get_logger
from src.core.config import settings

load_dotenv(override=True)
base_logger = get_logger(__name__)

async def run_pipeline(paper_arxiv_id: str, draw_graphs: bool = False):
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": paper_arxiv_id, "phase": "orchestrator"})
    
    # 0. Setup and Ingestion
    logger.info("🏁 Starting Paper-to-Code Pipeline")
    _close_qdrant_client() # Run once immediately to ensure no lingering client
    
    # Ensure directories exist
    dirs_to_create = [
        ".graphs",
        ".saved_content",
        f"{settings.coding_cycle_config.coding_workspace_dir}/tasks"
    ]
    for d in dirs_to_create:
        Path(d).mkdir(parents=True, exist_ok=True)

    # 1. Planner A Phase
    logger.info("--- 🚀 Phase 1: Planner A ---")
    ingest_paper(paper_arxiv_id) 
    
    plannerA_workflow = create_plannerA_workflow(paper_arxiv_id, draw_and_save_graph=draw_graphs)
    plannerA_state = PlannerAState(paper_arxiv_id=paper_arxiv_id)
    plannerA_result = await plannerA_workflow.ainvoke(plannerA_state)
    
    final_context = plannerA_result.get('final_planning_context', '')
    if not final_context or not final_context.strip():
        logger.error("❌ Planner A failed to generate a valid base context. Aborting pipeline.")
        raise ValueError("Planner A generated an empty context. Check logs for LLM failures.")
    
    with open(".saved_content/plannerA_context.md", "w", encoding="utf-8") as f:
        f.write(final_context)
    
    # 2. Planner B Phase
    logger.info("--- 🚀 Phase 2: Planner B ---")
    plannerB_workflow = create_plannerB_workflow(paper_arxiv_id, draw_and_save_graph=draw_graphs)
    plannerB_state = PlannerBState(paper_arxiv_id=paper_arxiv_id, base_context=final_context)
    plannerB_result = await plannerB_workflow.ainvoke(plannerB_state)
    
    execution_waves = plannerB_result.get("execution_waves", [])
    if not execution_waves:
        logger.error("❌ Planner B failed to generate execution waves. Aborting pipeline.")
        raise ValueError("Planner B generated empty execution waves. Tasks were not properly formatted.")
        
    design_dag = plannerB_result.get("design_dag_metadata")
    if not design_dag:
        logger.error("❌ Planner B failed to generate DAG metadata. Aborting pipeline.")
        raise ValueError("Planner B generated an empty DAG.")
    
    # Save outputs
    with open('.saved_content/base_context.md', 'w', encoding='utf-8') as f:
        f.write(plannerB_result.get('base_context', ''))
    with open(".saved_content/base_design.md", "w") as f:
        f.write(plannerB_result.get("base_design", ""))
    with open(".saved_content/formatted_design.json", "w") as f:
        json.dump(plannerB_result.get("formatted_design", {}), f, indent=4)
    with open(".saved_content/design_dag_metadata.json", "w", encoding="utf-8") as f:
        json.dump(plannerB_result.get("design_dag_metadata", {}), f, indent=4, default=str)
    with open(".saved_content/execution_waves.json", "w", encoding="utf-8") as f:
        json.dump(plannerB_result.get("execution_waves", []), f, indent=4, default=str)
    with open(".saved_content/task_details.json", "w", encoding="utf-8") as file:
        json.dump(plannerB_result.get("tasks_detailed_spec", {}), file, indent=4)
    
    # 3. Coding Cycle Phase
    logger.info("--- 🚀 Phase 3: Coding Cycle ---")
    coding_cycle_workflow = create_coding_cycle_workflow(paper_arxiv_id, draw_and_save_graph=draw_graphs)
    
    # Flatten the execution waves into a single queue for the coder
    execution_waves = plannerB_result.get("execution_waves", [])
    task_queue = [task for wave in execution_waves for task in wave]

    coding_cycle_state = CodingCycleState(
        paper_arxiv_id=paper_arxiv_id,
        dag=plannerB_result.get("design_dag_metadata"),
        task_queue=task_queue
    )
    
    coding_cycle_result = await coding_cycle_workflow.ainvoke(coding_cycle_state)
    logger.info("✅ Pipeline Execution Complete.")

if __name__ == "__main__":
    paper_arxiv_id = '1706.03762'
    asyncio.run(run_pipeline(paper_arxiv_id=paper_arxiv_id, draw_graphs=True))