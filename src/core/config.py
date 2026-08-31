from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import BaseModel, Field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class QdrantConfig(BaseModel):
    """Database connection and schema settings."""

    collection_name: str = "paper_chunks"
    path: Path = PROJECT_ROOT / ".qdrant_storage"  # Local persistent storage path
    # TODO: Convert the mode to Docker after first version

    # location: str = ":memory:"
    # --- QDRANT CONNECTION OPTIONS REFERENCE ---
    # 1. In-Memory (Ephemeral, fast for testing/Notebooks, data wipes on exit):
    #    location = ":memory:"
    #
    # 2. Local Persistent Storage (No Docker, writes to a local directory):
    #    - Note: Pass this string to QdrantClient(path=...) instead of location=...*
    #    path = "./qdrant_storage"
    #
    # 3. Local Docker Container (Standard for development):
    #    location = "http://localhost:6333"
    #
    # 4. Qdrant Cloud Cluster (Production cloud instance):
    #    location = "https://your-cluster-id.cloud.qdrant.io:6333"
    # -------------------------------------------


class RAGConfig(BaseModel):
    # Chunk size settings
    chunk_size_low: int = 1200
    chunk_size_high: int = 1500
    chunk_hard_cap_limit: int = 2000

    # Embedding model identifiers and dimensions
    dense_model_name: str = "gemini-embedding-001"
    dense_dim: int = 768
    sparse_model_name: str = "Qdrant/bm25"

    # Algorithm tuning parameters
    rrf_dense_weight: float = 0.6
    rrf_sparse_weight: float = 0.4


class PlannerAConfig(BaseModel):
    model: str = "~deepseek/deepseek-v4-flash-latest"


class PlannerBConfig(BaseModel):
    model: str = "~deepseek/deepseek-v4-flash-latest"
    max_eval_rounds: int = 4
    max_tool_calls_per_round: int = 3
    designer_thinking_budget_initial: int = 15000
    designer_thinking_budget_fix: int = 6000
    eval_thinking_budget: int = 12000
    task_writer_thinking_budget: int = 12000

    designer_reasoning_effort: str = "high" # the first run was in "max", so if performance dropped, make it "max"
    eval_reasoning_effort: str = "high"
    task_writer_reasoning_effort: str = "high"

    # task eval
    task_eval_reasoning_effort: str = 'high' # deepseek v4 flash 
    task_eva_fix_reasoning_effort: str = 'high' # deepseek v4 flash
    max_task_eval_rounds: int = 2


class CodingCycleConfig(BaseModel):
    model: str = "~deepseek/deepseek-v4-flash-latest"
    coding_workspace_dir: Path = PROJECT_ROOT / "workspace_sandbox"
    sandbox_requirements_path: Path = PROJECT_ROOT / "sandbox-requirements.txt"
    sandbox_build_dir: Path = PROJECT_ROOT # repo root, where sandbox.Dockerfile lives
    sandbox_image: str = "paper2code-sandbox:latest"
    max_output_chars: int = 4000
    coder_tester_round_limit: int = 5

    coder_reasoning_effort: str = 'high'
    manager_reasoning_effort: str = 'max' 
    tester_reasoning_effort: str = 'high' 
    max_coding_rounds: int = 4

    # --- Round Limits
    coder_round_limit: int = 18
    tester_round_limit: int = 10
    manager_core_round_limit: int = 7
    manager_tier1_round_limit: int = 4
    manager_tier2_design_round_limit: int = 5
    manager_tier2_fix_round_limit: int = 4
    tester_bonus_rounds: int = 3 # ! Currently hard coded, later on, it can be determined by the manager

class AppSettings(BaseSettings):
    """
    The root configuration object.
    It automatically reads from environment variables or a .env file.
    """

    # Keys
    gemini_api_key: str = Field(validation_alias="GEMINI_API_KEY")
    nvidia_api_key: str = Field(validation_alias="NVIDIA_API_KEY")
    groq_api_key: str = Field(validation_alias="GROQ_API_KEY")
    cerebras_api_key: str = Field(validation_alias="CEREBRAS_API_KEY")
    openmodel_api_key: str = Field(validation_alias="OPENMODEL_API_KEY")
    openrouter_api_key: str = Field(validation_alias="OPENROUTER_API_KEY")
    serper_api_key: str = Field(validation_alias="SERPER_API_KEY")
    tavily_api_key: str = Field(validation_alias="TAVILY_API_KEY")

    # Sub-configs
    db: QdrantConfig = QdrantConfig()
    rag_config: RAGConfig = RAGConfig()
    plannerA_config: PlannerAConfig = PlannerAConfig()
    plannerB_config: PlannerBConfig = PlannerBConfig()

    # Tells Pydantic to look for a .env file in the root directory
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Coding Cycle 
    coding_cycle_config: CodingCycleConfig = CodingCycleConfig()

settings = AppSettings()
