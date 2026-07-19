# Paper-to-Code: Autonomous Multi-Agent Implementation of Academic Papers

## Overview
Paper-to-Code is a multi-agent system that tries to turn ML/NLP research papers into working code implementations, using LangGraph to coordinate separate agents for planning, task decomposition, and implementation. The architecture uses topological task sorting, map-reduce style gap filling, and an adversarial evaluation loop to try to keep the generated implementation faithful to the paper's constraints.

The RAG ingestion pipeline, Planner A, and Planner B have all been built and validated end-to-end on one test paper ("Attention Is All You Need"). Generalizing reliably across arbitrary papers is the current focus, keeping independently-written components consistent with each other is the main open problem right now. The execution pipeline (Manager → Coder → Tester) is still being built.

## System Architecture

The workflow decouples high-level reasoning from structured execution.

### 1. Document Processing & Retrieval-Augmented Generation (RAG)
Before planning begins, the paper is ingested into a vector database for targeted retrieval.
* **Intelligent Chunking Strategy**: Instead of naive text splitting, the system parses the markdown header tree to detect topical boundaries (e.g., H2 sections). Chunks are accumulated dynamically to hit a token sweet spot (1200–1500 tokens). Crucially, the chunker isolates and protects "special chunks" (like LaTeX math blocks, tables, and algorithms) from being blindly split, maintaining mathematical integrity.
* **Dual-Embedding Vector Store**: Uses Qdrant for both dense and sparse retrieval. Dense embeddings are generated using Gemini models, while sparse embeddings use `Qdrant/bm25` (via `fastembed`). Batch upserting cut retrieval latency significantly compared to per-item upserts.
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
* **Parallel Detailed Task Writers**: Giving all implementation tasks to a single agent causes "attention dilution" (where the LLM hallucinates logic across component boundaries). To solve this, the validated DAG is resolved via Kahn’s Algorithm into **Parallel Execution Waves**. Each task is handed to an isolated Detailed Task Writer that *only* sees its specific dependencies and the shared conventions.
* **Adversarial Evaluation Loop**: An independent critic model (e.g., DeepSeek V4 Flash) uses an adversarial debate protocol to actively "break" the design, checking for structural-analogy inconsistencies and parameter-ownership contradictions.
* **Intent-Based Routing**: Transitions out of the evaluation loop using semantic tool signaling (`submit_verdict`), allowing the LLM to autonomously signal convergence rather than relying on brittle, hardcoded iteration limits.

### 4. Execution Pipeline (In Progress)
Once the design is finalized, it is handed off to the execution sub-graph (Manager -> Coder -> Tester).
* **Iterative Coding & Testing**: The Manager routes individual tasks based on the DAG to the Coder. The Coder produces the implementation, which is validated by the Tester. Test failures are routed back to the Coder with execution feedback. The Manager retains the freedom to make higher-level routing decisions based on the test status.
* **Paper Faithfulness Check**: A dedicated verification node rigorously tests the compiled implementation against the original academic constraints to ensure mathematical and architectural fidelity.

*(You can see the planned execution topology in the attached execution diagram).*

## Technical Stack
* **Orchestration**: LangGraph
* **Vector Store**: Qdrant (Local Persistent / Docker)
* **Embeddings**: Gemini (Dense), fastembed Qdrant/BM25 (Sparse)
* **LLM Providers**: Multi-provider support (OpenRouter, Gemini, Anthropic) allowing asymmetric model delegation (e.g., differing model families for Design vs. Evaluation to reduce self-preference bias).

## Getting Started
*(Setup instructions, environment variables, and run commands to be added)*
