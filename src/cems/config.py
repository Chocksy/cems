"""Configuration for CEMS.

Environment Variables for CLI (client mode):
    - CEMS_API_URL: URL of CEMS server (e.g., https://cems.example.com)
    - CEMS_API_KEY: User API key for authentication
    - CEMS_ADMIN_KEY: Admin key for user management (optional)

Environment Variables for Server:
    - OPENROUTER_API_KEY: Fallback API key when CEMS_LLM_API_KEY is unset
    - CEMS_DATABASE_URL: PostgreSQL connection URL for user management

    Optional model provider configuration (any OpenAI-compatible endpoint):
    - CEMS_LLM_BASE_URL: Chat completions base URL (default: https://openrouter.ai/api/v1)
    - CEMS_LLM_API_KEY: API key for the LLM endpoint
    - CEMS_LLM_MODEL: Model for maintenance (default: qwen/qwen3-32b)
    - CEMS_SUMMARY_MODEL, CEMS_DEDUP_MODEL, CEMS_REFLECTION_MODEL, CEMS_DISTILLATION_MODEL:
      per-job models on OpenRouter (ignored on other hosts)
    - CEMS_EMBEDDING_BASE_URL: Embeddings base URL (defaults to CEMS_LLM_BASE_URL)
    - CEMS_EMBEDDING_API_KEY: API key for embeddings (defaults to the LLM key)
    - CEMS_EMBEDDING_MODEL: Embedding model (default: openai/text-embedding-3-small)
    - CEMS_EMBEDDING_DIMENSION: Vector dimension (default: 1536)
    - CEMS_ENABLE_AGENTIC_SEARCH: Allow mode=agentic search (default: true)
"""

import os
from pathlib import Path
from urllib.parse import urlparse

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class CEMSConfig(BaseSettings):
    """CEMS configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="CEMS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # =========================================================================
    # Debug Mode - CRITICAL: Let exceptions bubble up in development
    # =========================================================================
    debug_mode: bool = Field(
        default=True,  # ON by default - we want to see errors during development
        description="When True, exceptions bubble up instead of being silently caught. "
                    "Set to False only in production to enable fallbacks.",
    )

    # =========================================================================
    # Client Settings (for CLI and other HTTP clients)
    # =========================================================================
    api_url: str | None = Field(
        default=None,
        description="CEMS server URL (e.g., https://cems.example.com)",
    )
    api_key: str | None = Field(
        default=None,
        description="User API key for authentication",
    )

    # User identification (for server mode)
    user_id: str = Field(default="default", description="Current user ID")
    default_scope: str = Field(
        default="shared",
        description="Default scope for new memories ('shared' or 'personal')",
    )

    # Storage paths
    storage_dir: Path = Field(
        default=Path.home() / ".cems",
        description="Base directory for CEMS storage",
    )

    # =========================================================================
    # Model Provider Settings
    # =========================================================================
    # Any OpenAI-compatible endpoint works: OpenRouter (default), Ollama,
    # vLLM, LiteLLM, Azure OpenAI. Embeddings default to the LLM endpoint.
    llm_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        description="OpenAI-compatible base URL for chat completions",
    )
    llm_api_key: str | None = Field(
        default=None,
        description="API key for the LLM endpoint. Falls back to OPENROUTER_API_KEY",
    )
    llm_model: str = Field(
        default="qwen/qwen3-32b",
        description="Model for maintenance ops (provider/model on OpenRouter, plain name elsewhere)",
    )
    # OpenRouter-only per-job models. Non-OpenRouter hosts use llm_model (see model_for).
    # Set them in the deploy env, not just here, so the model watchdog can see them.
    summary_model: str = Field(default="google/gemini-3.5-flash-lite", description="Session summary extraction")
    dedup_model: str = Field(default="google/gemini-3.5-flash-lite", description="Duplicate/conflict classifier")
    reflection_model: str = Field(default="google/gemini-3.5-flash-lite", description="Observation reflection")
    distillation_model: str = Field(
        default="google/gemini-2.5-flash-lite", description="Distillation and orphan topic assignment"
    )
    embedding_base_url: str | None = Field(
        default=None,
        description="OpenAI-compatible base URL for embeddings. Defaults to llm_base_url",
    )
    embedding_api_key: str | None = Field(
        default=None,
        description="API key for the embeddings endpoint. Defaults to the LLM key",
    )
    embedding_model: str = Field(
        default="openai/text-embedding-3-small",
        description="Embedding model name",
    )
    embedding_dimension: int = Field(
        default=1536,
        description="Vector dimension. Must match the embedding model and the database column",
    )
    enable_agentic_search: bool = Field(
        default=True,
        description="Allow mode=agentic search (needs a long-context model)",
    )

    def resolved_llm_api_key(self) -> str | None:
        """API key for the LLM endpoint, falling back to OPENROUTER_API_KEY."""
        return self.llm_api_key or os.getenv("OPENROUTER_API_KEY")

    def model_for(self, openrouter_default: str) -> str:
        """Return the OpenRouter-specific model on OpenRouter hosts, else the configured llm_model."""
        return openrouter_default if is_openrouter_host(self.llm_base_url) else self.llm_model

    def resolved_embedding_base_url(self) -> str:
        """Embeddings base URL, defaulting to the LLM endpoint."""
        return self.embedding_base_url or self.llm_base_url

    def resolved_embedding_api_key(self) -> str | None:
        """API key for embeddings, defaulting to the LLM key."""
        return self.embedding_api_key or self.resolved_llm_api_key()

    # =========================================================================
    # Vector Store Settings (pgvector - unified with PostgreSQL)
    # =========================================================================
    # pgvector uses the same PostgreSQL database as metadata storage
    # No separate vector store URL needed - uses CEMS_DATABASE_URL
    hybrid_vector_weight: float = Field(
        default=0.4,  # Reduced from 0.7 to favor BM25 for entity matching (temporal queries)
        description="Weight for vector similarity in hybrid search (0-1). Text gets 1-vector_weight.",
    )

    # =========================================================================
    # Graph/Relations Settings
    # =========================================================================
    # Relations are now stored in PostgreSQL memory_relations table
    enable_graph: bool = Field(
        default=True,
        description="Enable memory relations for relationship tracking",
    )

    # =========================================================================
    # Scheduler Settings
    # =========================================================================
    enable_scheduler: bool = Field(
        default=True,
        description="Enable background maintenance jobs",
    )
    nightly_hour: int = Field(default=3, description="Hour for nightly consolidation (0-23)")
    weekly_day: str = Field(default="sun", description="Day for weekly summarization")
    weekly_hour: int = Field(default=4, description="Hour for weekly summarization")
    monthly_day: int = Field(default=1, description="Day of month for monthly reindex")
    monthly_hour: int = Field(default=5, description="Hour for monthly reindex")

    # =========================================================================
    # Retrieval Settings (5-Stage Inference Pipeline)
    # =========================================================================
    enable_query_synthesis: bool = Field(
        default=False,  # EXPERIMENT: Disable LLM query expansion (was slowing down eval)
        description="Enable LLM query expansion (Stage 1 of retrieval pipeline)",
    )
    enable_preference_synthesis: bool = Field(
        default=True,  # Always expand preference queries to bridge semantic gap
        description=(
            "Force query synthesis for preference/recommendation queries even when the "
            "server-level enable_query_synthesis is False. A per-request "
            "enable_query_synthesis=False opt-out still wins."
        ),
    )
    enable_forced_synthesis: bool = Field(
        default=True,
        description="Forced LLM query expansion (synthesis and preference HyDE) for temporal, preference and aggregation queries. Set false on CPU-only local LLMs where each call takes tens of seconds. A per-request enable_query_synthesis/enable_hyde=False opt-out still wins",
    )
    # Optional LLM enrichment (intent, decomposition, synthesis, HyDE) in the
    # retrieval path. Bounded so a slow provider degrades to the original query
    # well inside client deadlines (e.g. Gooseherd's 5s) instead of timing out.
    retrieval_llm_budget_seconds: float = Field(
        default=2.0,
        gt=0,
        allow_inf_nan=False,
        description="Total wall-clock budget for optional LLM enrichment per retrieval request",
    )
    retrieval_llm_timeout_seconds: float = Field(
        default=2.0,
        gt=0,
        allow_inf_nan=False,
        description="Per-request provider timeout for retrieval LLM calls (no retries)",
    )
    retrieval_llm_max_tokens: int = Field(
        default=512,
        gt=0,
        description="Max response tokens for retrieval rewrites (maintenance calls are unaffected)",
    )
    retrieval_llm_max_concurrency: int = Field(
        default=4,
        gt=0,
        description="Max in-flight retrieval LLM calls per process; extra requests skip enrichment",
    )
    relevance_threshold: float = Field(
        default=0.45,  # Raised from 0.4 to reduce noise (post-RRF scores max ~0.52)
        description="Minimum similarity score to include in results (Stage 3)",
    )
    score_gap_ratio: float = Field(
        default=0.5,
        description="Adaptive cutoff: drop results scoring below this fraction of the top result",
    )
    default_max_tokens: int = Field(
        default=4000,
        description="Default token budget for retrieval results (Stage 5)",
    )
    max_candidates_per_query: int = Field(
        default=150,  # Increased from 75 for better Recall@All
        description="Max candidates per vector search query",
    )
    # =========================================================================
    # QMD-Style Retrieval Settings (strong-signal skip, lexical stream, RRF)
    # =========================================================================
    # Strong signal detection - skip expansion when BM25 has high confidence
    strong_signal_threshold: float = Field(
        default=0.85,
        description="Skip query expansion if top BM25 score >= this threshold",
    )
    strong_signal_gap: float = Field(
        default=0.15,
        description="AND gap to second result >= this (ensures clear winner)",
    )

    # Lexical stream - add BM25 alongside vector search
    enable_lexical_in_inference: bool = Field(
        default=True,
        description="Add BM25 stream alongside vector in inference pipeline",
    )

    # RRF weights - protect original query from expansion noise
    rrf_original_weight: float = Field(
        default=2.0,
        description="Weight for original query lists in RRF (vector + lexical)",
    )
    rrf_expansion_weight: float = Field(
        default=1.0,
        description="Weight for expansion query lists in RRF",
    )
    rrf_top_rank_bonus_r1: float = Field(
        default=0.05,
        description="Bonus added to rank 1 items in RRF",
    )
    rrf_top_rank_bonus_r23: float = Field(
        default=0.02,
        description="Bonus added to rank 2-3 items in RRF",
    )

    # Query decomposition (multi-topic prompts)
    enable_query_decomposition: bool = Field(
        default=True,
        description="Decompose multi-topic prompts into focused sub-queries",
    )
    max_decomposed_queries: int = Field(
        default=3,
        description="Maximum number of sub-queries from decomposition",
    )
    rrf_decomposition_weight: float = Field(
        default=1.5,
        description="RRF weight for decomposed sub-queries (between original=2.0 and expansion=1.0)",
    )

    # =========================================================================
    # Scoring Penalty Settings
    # =========================================================================
    # These penalties help prioritize memories from the same category/project.
    # They're designed for multi-project, multi-category production usage.
    # Set to False for benchmarks with uniform categories (e.g., LongMemEval).
    enable_project_penalty: bool = Field(
        default=True,
        description="Apply 0.8x penalty for different-project memories (1.3x boost for same-project)",
    )
    project_penalty_factor: float = Field(
        default=0.8,
        description="Multiplier for different-project memories",
    )
    project_boost_factor: float = Field(
        default=1.3,
        description="Multiplier for same-project memories (boost)",
    )

    # =========================================================================
    # Decay Settings
    # =========================================================================
    stale_days: int = Field(default=30, description="Days before memory is considered stale")
    archive_days: int = Field(default=60, description="Days before memory is archived")
    hot_access_threshold: int = Field(
        default=5,
        description="Access count to consider memory 'hot'",
    )
    duplicate_similarity_threshold: float = Field(
        default=0.92,
        description="Cosine similarity threshold for duplicate detection (legacy — see dedup thresholds)",
    )
    dedup_automerge_threshold: float = Field(
        default=0.98,
        description="Auto-merge without LLM above this similarity (near-exact duplicates only)",
    )
    dedup_llm_threshold: float = Field(
        default=0.80,
        description="Lower bound for LLM classification tier (0.80-0.98 range)",
    )

    # =========================================================================
    # Server Settings
    # =========================================================================
    server_host: str = Field(default="localhost", description="MCP server host")
    server_port: int = Field(default=8765, description="MCP server port")
    mcp_public_url: str | None = Field(
        default=None,
        description="Public URL for the MCP wrapper (e.g., https://mcp-cems.example.com/mcp). "
                    "Exposed via /api/config/setup for client auto-discovery.",
    )

    # =========================================================================
    # PostgreSQL Settings (required for HTTP mode)
    # =========================================================================
    database_url: str | None = Field(
        default=None,
        description="PostgreSQL connection URL. If set, uses PostgreSQL for user management.",
    )
    admin_key: str | None = Field(
        default=None,
        description="Admin API key for user management. Required for /admin/* endpoints.",
    )


def is_openrouter_host(url: str) -> bool:
    """True when the endpoint is OpenRouter (enables OpenRouter-only extras)."""
    return urlparse(url).hostname == "openrouter.ai"
