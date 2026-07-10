import re
import logging

def extract_design_dag(design_md: str) -> dict[str, list[str]]:
    """
    Deterministically extracts the Directed Acyclic Graph (DAG) from the design.md text.
    Assumes the DAG has already been validated for cycles by the Eval loop.

    Returns:
        dict: A mapping of { "task_name": ["dependency_1", "dependency_2"] }
    """

    match = re.search(r"##\s*Task List\s*\n(.*?)(?=\n##\s|\Z)", design_md, re.DOTALL | re.IGNORECASE)
    if not match:
        return {}

    task_section = match.group(1)
    blocks = re.split(r"(?=\n\s*(?:-\s+|\*\s+|###\s+)?(?:\*\*)*Name(?:\*\*)*\s*:)", task_section, flags=re.IGNORECASE)

    dag = {}
    for block in blocks:
        block = block.strip()
        if not block:
            continue

        name_match = re.search(r"(?:\*\*)*Name(?:\*\*)*\s*:\s*(.+)", block, re.IGNORECASE)
        deps_match = re.search(r"(?:\*\*)*Depends on(?:\*\*)*\s*:\s*(.+)", block, re.IGNORECASE)

        if not name_match:
            continue

        # Extract clean task name
        name = name_match.group(1).split("\n")[0].strip().strip("`").rstrip(".")

        # Extract and clean dependencies
        deps_line = deps_match.group(1).split("\n")[0].strip() if deps_match else "none"
        deps_clean = deps_line.lower()

        if deps_clean in ("none", "n/a", "-", "", "none.") or deps_clean.startswith("none"):
            dag[name] = []
            continue

        # Strip parentheticals (e.g. "task_a (for the shape)") and split by commas or "and"
        deps_raw = re.sub(r"\s*\(.*?\)", "", deps_line)
        raw_tokens = re.split(r",|\band\b", deps_raw, flags=re.IGNORECASE)

        dependencies = []
        for token in raw_tokens:
            token = token.strip().strip("`").strip("'").strip('"').rstrip(".")
            if not token or token.lower() in ("none", "n/a"):
                continue

            # Grab just the valid identifier name
            ident_match = re.search(r"\b[a-zA-Z_][a-zA-Z0-9_*]*\b", token)
            if ident_match:
                dependencies.append(ident_match.group(0))

        dag[name] = dependencies

    return dag


def get_execution_waves(dag: dict[str, list[str]]) -> list[list[str]]:
    """
    Performs a topological sort on the DAG to group tasks into parallel execution waves.
    """
    # Create a working copy of the dependencies
    pending = {task: set(deps) for task, deps in dag.items()}
    execution_waves = []

    while pending:
        # Find all tasks that have 0 remaining dependencies
        ready_tasks = [task for task, deps in pending.items() if not deps]

        if not ready_tasks:
            # The Eval agent should have caught this, but it's a safe fallback guardrail
            raise ValueError(f"Cycle detected or missing dependencies in remaining tasks: {pending}")

        # Add these tasks as the next execution wave
        execution_waves.append(ready_tasks)

        # Remove the ready tasks from the pending dictionary entirely
        for task in ready_tasks:
            del pending[task]

        # Remove the completed tasks from the dependency lists of all remaining tasks
        for task, deps in pending.items():
            deps.difference_update(ready_tasks)

    return execution_waves



def extract_interface_section(task_detailed_spec: str, task_name: str = "") -> str:
    """
    Pulls the '## Interface' section out of a Task Writer's markdown output.
    Relies on the prompt's output_format contract: '## Interface' is always
    followed eventually by the next '## ' heading (or end of string).
    """
    logger = logging.getLogger(__name__)

    match = re.search(
        r"##\s*Interface\s*\n(.*?)(?=\n##\s|\Z)",
        task_detailed_spec,
        re.DOTALL | re.IGNORECASE,
    )
    if not match:
        logger.warning(
            "⚠️ Could not extract '## Interface' section for dependency task=%r. "
            "Falling back to empty string — downstream task will not see this "
            "dependency's exact signature. First 200 chars: %r",
            task_name,
            task_detailed_spec[:200],
        )
        return ""
    return match.group(1).strip()