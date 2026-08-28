# Paper-to-Code: Autonomous Multi-Agent Implementation of Academic Papers

## Overview
Paper-to-Code is a multi-agent system that tries to turn ML/NLP research papers into working code implementations, using LangGraph to coordinate separate agents for planning, task decomposition, and implementation. The architecture uses topological task sorting, map-reduce style gap filling, and an adversarial evaluation loop to try to keep the generated implementation faithful to the paper's constraints.

The RAG ingestion pipeline, Planner A, and Planner B have all been built and validated end-to-end on one test paper ("Attention Is All You Need"). The Coding Cycle (Manager → Coder → Tester) is now also complete. Generalizing reliably across arbitrary papers is the current focus.

## System Architecture

The workflow decouples high-level reasoning from structured execution.

### 1. Document Processing & Retrieval-Augmented Generation (RAG)
Before planning begins, the paper is ingested into a vector database for targeted retrieval.
* **Intelligent Chunking Strategy**: Instead of naive text splitting, the system parses the markdown header tree to detect topical boundaries (e.g., H2 sections). Chunks are accumulated dynamically to hit a token sweet spot (1200–1500 tokens). Crucially, the chunker isolates and protects "special chunks" (like LaTeX math blocks, tables, and algorithms) from being blindly split, maintaining mathematical integrity.
* **Dual-Embedding Vector Store**: Uses Qdrant for both dense and sparse retrieval. Dense embeddings are generated using Gemini models, while sparse embeddings use `Qdrant/bm25` (via `fastembed`). Switching to batch upserting reduced ingestion time from **10.5 seconds to 3 seconds — a ~3.5× speed improvement** over per-item upserts.
* **Weighted Hybrid Search**: Implements weighted Reciprocal Rank Fusion (RRF) with a 70/30 split favoring dense embeddings over sparse, tuned for retrieval on technical engineering queries.

### 2. Planner A: Constraint Extraction
Planner A establishes the ground truth by identifying the core architectural blueprints of the paper.

![Planner A Design](assets/planner_a.png)

* **Heading-Based Extraction**: Currently, the system synthesizes the Abstract, Introduction, and Conclusion to understand the core contribution. It then strategically selects relevant section headings that represent the model's structural implementation (excluding evaluation, related work, etc.). *(Note: Upgrading this to Anthropic's "Context Enrichment" method is planned for future iterations to replace the current heading-based selection).*
* **Unconstrained Synthesis**: Extracts the core engineering constraints using free-form text generation, deliberately avoiding premature structured output (JSON) which has been empirically shown to degrade reasoning quality in LLMs.

### 3. Planner B: Map-Reduce Gap Filling & DAG-Based Design
Planner B transforms the high-level synthesis into a concrete, executable software architecture.

![Planner B Design](assets/planner_b.png)

* **Map-Reduce Gap Filling**: The initial synthesis often misses mechanical details (e.g., tensor dimensions, hidden layer wiring). Planner B uses a Map-Reduce technique: a "Gap Finder" identifies missing details, dispatches them to parallel "Gap Filler Workers", and a "Synthesizer" merges the resolved facts into a dense technical context.
* **Base Designer & Decoupled Formatting**: A central architect LLM drafts the dependency graph (DAG) and establishes mandatory "Shared Conventions". Crucially, the system decouples unconstrained architectural reasoning from strict schema serialization to preserve the model's reasoning capacity. A regex parser extracts the DAG directly from the markdown output, which is then fed to a zero-temperature formatting agent to reduce extraction errors.
* **Parallel Detailed Task Writers**: Giving all implementation tasks to a single agent causes "attention dilution" (where the LLM hallucinates logic across component boundaries). To solve this, the validated DAG is resolved via Kahn's Algorithm into **Parallel Execution Waves**. Each task is handed to an isolated Detailed Task Writer that *only* sees its specific dependencies and the shared conventions.
* **Adversarial Evaluation Loop**: An independent critic model (e.g., DeepSeek V4 Flash) uses an adversarial debate protocol to actively "break" the design, checking for structural-analogy inconsistencies and parameter-ownership contradictions.
* **Intent-Based Routing**: Transitions out of the evaluation loop using semantic tool signaling (`submit_verdict`), allowing the LLM to autonomously signal convergence rather than relying on brittle, hardcoded iteration limits.

---

### 4. Coding Cycle: Multi-Agent Execution Pipeline

The Coding Cycle is the execution engine of the system. It receives the task queue and DAG produced by Planner B and implements the paper's code task-by-task using three specialized agents: **Manager**, **Coder**, and **Tester**. All agents run inside a shared [LangGraph](https://github.com/langchain-ai/langgraph) state machine (`CodingCycleState`) with separate message histories to prevent context contamination.

#### High-Level Loop

```
START → Manager → Coder ⇌ Tester → Manager (commit & pop next task) → ... → END
```

The Manager drives the outer loop; the Coder and Tester form the inner adversarial loop for each individual task.

![Coding Cycle Overview](assets/coding_cycle.png)

#### Agent Roles

**Manager** (`manager` node, `MANAGER_SYSTEM_PROMPT`)

The Manager is the "brain" of the coding cycle. It receives the full task queue and DAG from Planner B and orchestrates execution from start to finish. When a task completes, the Manager commits the code changes via `git_commit_task` and pops the next task off the queue. When problems arise that the Coder cannot resolve, the Manager is the authority.

The Manager operates in a **tiered escalation model** with three distinct sub-phases, selected by routing tool calls:

- **Manager Core (Routing Phase)**: Triggered whenever the Coder escalates a problem. The Manager investigates using file tools (`grep`, `read_file`, `web_search_tavily`, `rag_search_tool`, `log_project_update`) and then calls `manager_router` to classify the problem:
  - `tier1`: The coder has a question answerable without restructuring the task graph (a paper detail, a settled design decision, a clarification). The Manager answers and returns control to the Coder.
  - `tier2`: The current task has a fundamental problem that requires redesigning or adding tasks to the graph.

- **Tier 1 — Direct Answer**: The Manager answers the Coder's question using its file tools and the project changelog. On the final round, tools are stripped and a `tool_choice` forced call ensures termination.

- **Tier 2 — Task Redesign**: A multi-step sub-phase for structural fixes, navigated by `manager_tier2_router`:
  - `new_task_design`: Manager calls `write_task()` to create a new task spec on disk and register it in the DAG. Multiple tasks can be created across multiple rounds.
  - `fix_other_task_spec`: After designing new tasks, the Manager inspects and patches future or past task specs that conflict with the new structure.
  - `done`: Finalizes changes: rebuilds the DAG (via structured LLM output → `DAG_Schema`), reorders the task queue so new tasks run first (via `ManagerDonePhaseTaskList`), then drops the failed task's git changes and dispatches the next task.

The Manager's message context is reset at the start of each tier phase (`Overwrite([])`) to prevent stale tool-call accumulation from crossing phase boundaries. A **global changelog** (`log_project_update`) is appended to and injected into all three agents' contexts so architectural decisions made by the Manager propagate automatically to the Coder and Tester.

![Manager Tiered Architecture](assets/manager.png)

---

**Coder** (`coder` node, `CODER_SYSTEM_PROMPT`)

The Coder is a disciplined Software Engineer operating inside a sandboxed Docker container. It receives one task spec at a time and implements it exactly as described. It does **not** have architectural authority; it escalates ambiguities to the Manager.

Key behaviors:
- Reads the task spec and any explicitly listed dependency interfaces from its context.
- Writes, edits, and runs code using the `FileToolkit` file tools (`write_file`, `edit_file`, `multi_edit`, `grep`, `read_file`, `run_code`, `run_python_snippet`, `bash`).
- On completion, calls `coder_router(route='coder_task_done')` to hand off to the Tester.
- On architectural ambiguity, calls `coder_router(route='report_to_manager')` with a precise escalation report.
- On receiving Tester feedback, diagnoses the root cause before acting: code bug → fix and resubmit; spec contradiction → escalate to Manager; incorrect test → assert position via `coder_message_to_tester` and resubmit unchanged.

The Coder has **access denied** to `tasks/` (Manager-owned) and `tests/` (Tester-owned). It operates with a dual round budget: an inner tool-use round limit (`coder_round`) and an outer Coder-Tester cycle limit (`coder_tester_round`). If the round limit is exhausted without a router call, an auto-escalation summarizer LLM generates an escalation report and routes to the Manager automatically.

---

**Tester** (`tester` node, `TESTER_SYSTEM_PROMPT`)

The Tester is a rigorous QA Engineer. Its job is to validate the Coder's implementation against the task spec independently — not to agree with the Coder.

Testing protocol (strict order):
1. **Phase 1 — Black-Box**: Derives the public interface from the spec *before* looking at the implementation. Writes tests to `tests/<task_name>_test.py` covering happy paths, edge cases specified in the spec, and error conditions.
2. **Phase 2 — Gray-Box** (only on test failure): Reads the implementation to determine whether the code is wrong or the test is wrong. Uses `grep` before `read_file` to keep context clean.
3. **Phase 3 — Verdict**: Calls `tester_router(test_pass=True/False)`. On failure, sends a structured failure report (failing test, spec quote, actual output) to the Coder. Can request one-time bonus rounds with `request_more_rounds=True` if the test file was not yet executed. The Tester's persisted test file (`tests/<task_name>_test.py`) is never deleted; only scratch files are cleaned up.

The Tester has **access denied** to `tasks/` (Manager-owned). It also has a `tester_bonus_rounds` mechanism: when `request_more_rounds=True` is signaled, a fixed number of extra rounds is granted (configured in `settings.coding_cycle_config.tester_bonus_rounds`). Every verdict is logged to `logs/tester_metrics.jsonl` for tracing.

---

#### Tool Infrastructure

**`HybridToolNode`** (`nodes.py`)

A custom `ToolNode` subclass that implements a hybrid execution strategy inspired by Claude Code:
- **Parallel execution** (`asyncio.gather`): Used when all tool calls in a batch are in the `_PARALLEL_SAFE` set (reads, searches, `run_code` — each spawns its own isolated Docker container).
- **Sequential execution**: Used when any batch contains a state-mutating tool (file writes, `edit_file`, `add_sandbox_dependency`). This preserves `read_before_edit` ordering enforced by `FileToolkit._read_hashes` and avoids race conditions on shared files.

Each agent has its own `HybridToolNode` instance bound to a dedicated `FileToolkit`:

| Agent | Root Dir | Denied Paths | Max Grep Results |
|---|---|---|---|
| Manager | `coding_workspace_dir` | — | 5 |
| Coder | `coding_workspace_dir` | `tasks/`, `tests/` | 10 |
| Tester | `coding_workspace_dir` | `tasks/` | 10 |

**`FileToolkit`** (`file_ops.py`)

The `FileToolkit` class enforces safe file access within a scoped root directory:
- **Path escape protection**: All paths are resolved and verified to stay within `root_dir`. Attempts to escape are rejected with `PathEscapeError`.
- **Read-before-edit enforcement**: `edit_file` and `multi_edit` require a prior `read_file` call in the same session (`NotReadError` if skipped, `StaleReadError` if the file changed on disk since the read).
- **Atomic multi-edit**: `multi_edit` validates all `old_string → new_string` pairs in sequence before writing anything to disk. The entire batch either succeeds or fails.
- **Docker sandbox**: `run_code` and `run_python_snippet` execute inside a disposable Docker container (`sandbox.Dockerfile`). `add_sandbox_dependency` rebuilds the sandbox image with new Python packages. `write_file` uses explicit `fsync` before returning to ensure the Docker bind-mount sees the complete file before code execution starts.

**Routing tools** (`tools.py`)

The routing tools are LLM-callable tools whose arguments are read by the graph's Python router functions from the state to drive control flow:
- `coder_router(route, coder_message_to_manager, coder_message_to_tester)` — signals Coder intent.
- `tester_router(test_pass, request_more_rounds, tester_message_to_coder, reason_for_more_rounds)` — signals Tester verdict.
- `manager_router(route, analysis_report)` — routes Coder escalations to Tier 1 or Tier 2.
- `manager_tier2_router(route)` — controls the Tier 2 sub-loop (`new_task_design` / `fix_other_task_spec` / `done`).
- `write_task(task_name, task_spec, dependencies)` — writes a new task `.md` file and registers it in the DAG via `Command(update=...)`, directly updating LangGraph state.
- `log_project_update(entry)` — appends a structured entry to the shared `changelog` state field, which is auto-injected into all subsequent Coder, Tester, and Manager prompts.

#### Context Management

A key engineering challenge is preventing token bloat across multi-round agent loops. The system uses several techniques:

- **Separate message histories**: Each agent maintains its own message list (`manager_messages`, `coder_messages`, `tester_messages`) in `CodingCycleState`. These are never mixed.
- **`exclude_reasoning=True`**: All coding cycle LLM clients suppress chain-of-thought / reasoning tokens from the message history (they are used only during generation). This prevents reasoning traces from accumulating in subsequent rounds.
- **`Overwrite([])`**: LangGraph's `Overwrite` reducer is used to hard-reset message lists at task boundaries and phase transitions (e.g., Coder resets `tester_messages` when it runs; Manager resets `coder_messages` and `tester_messages` when starting a Tier phase).
- **Static/dynamic prompt split**: Each agent separates stable context (task spec, DAG) from dynamic context (round stats, escalation report). Stable content is placed earlier in the message list to maximize prompt caching benefits. Dynamic content (changing each round) is appended last.
- **Round budgets with forced termination**: Each agent has configurable round limits. On the final round, all tools except the router tool are stripped and `tool_choice` is forced, guaranteeing the loop terminates.

#### State Schema (`CodingCycleState`)

Key fields tracked across the loop:

| Field | Description |
|---|---|
| `task_queue` | Ordered list of remaining task names |
| `current_task_name` / `current_task_spec` | The active task being implemented |
| `dag` | Full dependency graph (task → list of dependencies) |
| `changelog` | Append-only log of global decisions injected into all agents |
| `manager_messages` / `coder_messages` / `tester_messages` | Per-agent message histories |
| `manager_route_decision` | Active tier (`''`, `'tier1'`, `'tier2'`) |
| `manager_tier2_router_decision` | Active Tier 2 sub-phase |
| `manager_analysis_report` | Investigation summary passed from Core to Tier 1/2 |
| `coder_message_to_manager` | Escalation report from Coder |
| `coder_message_to_tester` | Coder's rebuttal to a disputed test |
| `tester_fix_request` | Failure report from Tester back to Coder |
| `manager_response_to_coder` | Manager's answer injected into Coder's next round |
| `task_done` | Set to `True` by Tester on `test_pass=True`; triggers Manager to commit + pop next task |
| `all_tasks_done` | Set to `True` by Manager when `task_queue` is empty; routes to `END` |
| `coder_round` / `tester_round` / `coder_tester_round` | Per-agent and outer-loop round counters |
| `pop_new_task` | Signal for Manager to skip LLM invocation and directly pop the next task |

---

## Engineering Decisions & Optimizations

This section documents significant design decisions, discovered bugs, and applied fixes that shaped the current implementation. These are distilled from `ADR.md` and `notes.md`.

### Context Engineering & Token Caching (ADR 0010, 0015, 0016)

Achieving high prompt cache hit rates is critical in a system where agents run for dozens of rounds per task, each re-sending a large stable context prefix.

**Static/dynamic message split** — Each agent constructs its message list in a fixed order: system prompt → changelog → static task context (task spec, DAG) → accumulated message history → dynamic per-round content (round stats, escalation report, tester feedback). Only the tail changes each round. This keeps the large prefix identical across turns, which is what LLM prompt caching requires. This change alone drove cache hit rates from **~77.5% to ~86.1% (+8.6 pp)**, reducing total tokens by **~320K (−13%)** and cutting execution time by **~6 minutes (−18%)** on the benchmark run.

**Strict provider routing (ADR 0015)** — OpenRouter's dynamic fallback routing drops the entire cache when a request is redirected to a different backend server (the cache is localized to a specific physical provider). Disabling fallbacks (`allow_fallbacks: False`) and pinning specific provider endpoints sacrifices minor uptime guarantees in exchange for consistent cache hits across the **100K+ token context windows** that accumulate during long coding tasks. A single fallback event effectively forces the provider to re-process the entire history from scratch.

**Chunked file reads & denied paths (ADR 0016)** — Agents were previously discovered to aggressively explore unrelated files and read entire large files into context, causing both token bloat and cache invalidation. The fix was three-layered:
1. `FileToolkit.denied_paths` enforces scope at the tool layer — the LLM cannot list or read forbidden paths (e.g., Coder cannot see `tasks/` or `tests/`). Negative prompt instructions ("do not read files you don't need") had backfired due to the ironic process effect.
2. `read_file` returns line-numbered content with offset/limit support; agents are instructed to always `grep` first to find the exact line range before committing to a full read.
3. The project DAG is injected directly into each agent's context, giving it a topological map without requiring filesystem exploration.

---

### Reasoning Token Exclusion (ADR 0011)

**The bug:** All coding cycle LLMs had `exclude_reasoning` set to `False` (default). Reasoning-capable models (DeepSeek, GLM) emit their chain-of-thought as part of the `AIMessage` response. LangGraph appended this full `AIMessage` — including **8,000+ reasoning tokens** — to the state's message history on every round. In a 10-round task, that silently added **80K+ tokens of accumulated noise** to the context, causing "lost in the middle" failures where agents ignored core instructions buried in the growing history.

**The fix:** `exclude_reasoning=True` is set on all coding cycle LLM clients. The model still reasons internally on the provider's side; the reasoning is stripped from the API response before the `AIMessage` is appended to LangGraph state. This keeps the message history lean without removing the reasoning benefit.

---

### Tester Behavioral Discovery & Overhaul (ADR 0012)

After fixing the reasoning token bug, the Tester's actual behavior became visible for the first time in clean logs. Two problems were found:

1. **Vanity testing** — The Tester was treating "write a test file" as the end goal rather than "determine whether the implementation satisfies the spec." In the `beam_search` benchmark task, it declared the code as passing without ever running its own test against the real implementation.
2. **Scenario over-engineering** — It spent its reasoning budget deriving algebraic proofs and searching for mathematically precise edge cases instead of running fast, pragmatic tests.

**The fix:** The `TESTER_SYSTEM_PROMPT` was rewritten to:
- Enforce a strict **Phase 1 (Black-Box) → Phase 2 (Gray-Box only on failure) → Phase 3 (Verdict)** protocol.
- Explicitly frame the job as "determine whether the real implementation satisfies the spec," with the test file as a tool, not the deliverable.
- Add `request_more_rounds` to `tester_router` for the legitimately rare case where a calibration requires extra rounds — with a one-time, non-renewable extension.

---

### Batched Tool Call Prompting (ADR 0008)

Fine-tuned reasoning models default to waiting for a success confirmation between a `write_file` call and the subsequent `run_code` call — using two separate turns. This wasted one round-trip per test cycle. The system prompts for all three agents now include an explicit `<multiple_tool_calls>` block with `✅`/`❌` examples mandating that `write_file` (or `edit_file`) and `run_code` be batched into a single response turn. The LangGraph `HybridToolNode` executes them sequentially with a guaranteed write-before-execute order, so there is no race condition.

---

### `run_python_snippet` Tool (ADR 0014)

Agents frequently needed to perform quick exploratory checks (test a library API, validate a tensor shape). Without a dedicated tool they would either write a temp file + run + delete (wasting 3 tool calls and context tokens on file operations) or write fragile bash one-liners. `run_python_snippet` provides a direct path for short, single-purpose Python snippets executed in the Docker sandbox.

**Refinement:** The tool description and prompts explicitly forbid using it for scripts longer than ~20 lines. A typo in a long snippet previously forced a full regeneration since the snippet executes statelessly. For multi-step scripts, agents are directed to `write_file` + `run_code` + `edit_file` instead, allowing incremental patches rather than full rewrites.

---

### Sandbox Optimizations (ADR 0009)

The `sandbox.Dockerfile` uses `uv` for Python dependency management and forces CPU-only PyTorch wheels via `--extra-index-url https://download.pytorch.org/whl/cpu`. Standard pip downloads of CUDA binaries (**~2.5 GB**) regularly timed out on certain network/VPN configurations. CPU-only wheels reduce the download to **~150 MB — a ~17× size reduction** — and `uv`'s fast resolver makes sandbox rebuilds reliably complete within the Docker timeout.

---

### `Overwrite([])` vs. Append Reducers — State Reset Bug

An early version of the Planner B eval loop used a plain `list[BaseMessage]` field (no reducer) on `eval_message_history`, intending to "naturally wipe" history on each new eval round. In practice, when a `ToolMessage` was returned from a tool node, LangGraph's default overwrite behavior replaced the *entire* message history with just that one `ToolMessage`, causing agent amnesia mid-tool-loop and an infinite retry cycle.

**Fix:** Restored the standard `add_messages` reducer on all message history fields. Explicit resets are done with `Overwrite([])` returned from the node that owns the reset boundary — this bypasses the reducer intentionally and only when a reset is actually desired.

---

### Decoupled Reasoning & Serialization (Planner B Designer)

Forcing LLMs to emit schema-constrained output (JSON mode, function-call-only mode) measurably degrades reasoning quality because grammar constraints filter legal next-tokens from the first output token onward — leaving no room to reason before committing to a serialized answer. The effect is capacity-dependent: smaller models take the hardest hits (e.g., Claude Haiku 4.5 dropped **~36 points** on a hard math benchmark under JSON constraints), while frontier models are more resistant but not immune — even the strongest models show a real drop on the hardest tasks. Decoupling reasoning from serialization recovers **~80–90% of the lost accuracy** in tested cases.

The system addresses this by splitting every structured extraction into two steps:
1. **Free-form reasoning step** — the LLM produces markdown output with no schema constraint.
2. **Deterministic extraction/formatting step** — a regex parser or zero-temperature formatting agent converts the markdown to the required schema.

This is why the Planner B pipeline is Designer → (regex DAG extraction) → Formatter, rather than a single structured-output call.

---

### Benchmark: ADR 0011–0016 Combined Impact (ADR 0017)

After applying all the above optimizations, a comparative benchmark was run on the `attention_is_all_you_need` scenario:

| Metric | Before (2026-08-19) | After (2026-08-27) | Change |
|:---|:---|:---|:---|
| Execution Time | ~33 min | **~27 min** | ⏱️ −6 min (−18%) |
| Total Tokens | ~2.52M | **~2.20M** | 📉 −320K tokens (−13%) |
| Input Tokens | ~2.22M | **~1.88M** | −340K tokens |
| Cache Hit Rate | ~77.5% | **~86.1%** | 🎯 +8.6 pp |
| Output Tokens | ~281.6K | ~309K | +27.4K (richer outputs) |

The increase in output tokens is expected — with more context cache hits, agents spend fewer tokens re-explaining context and more tokens on actual implementation work.

---

## Technical Stack
* **Orchestration**: LangGraph
* **Vector Store**: Qdrant (Local Persistent / Docker)
* **Embeddings**: Gemini (Dense), fastembed Qdrant/BM25 (Sparse)
* **LLM Providers**: Multi-provider support (OpenRouter, Gemini, Anthropic) allowing asymmetric model delegation (e.g., differing model families for Design vs. Evaluation to reduce self-preference bias).
* **Sandbox**: Docker (isolated container per code execution, `run_code` / `run_python_snippet`)
* **Web Search**: Tavily API

## Getting Started
*(Setup instructions, environment variables, and run commands to be added)*
