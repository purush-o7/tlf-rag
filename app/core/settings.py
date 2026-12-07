"""Settings, read from the environment and `.env` (see `.env.example`)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    environment: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: list[str] = []

    # --- providers ---
    anthropic_api_key: str = ""          # empty: the SDK resolves credentials itself
    voyage_api_key: str = ""

    # --- models ---
    llm_model: str = "claude-opus-5-5"
    llm_fallbacks: bool = True           # server-side refusal fallback (beta)
    frame_effort: str = "low"            # lens framing is a short structured task
    answer_effort: str = "medium"
    judge_effort: str = "low"
    embed_model: str = "voyage-4-large"
    embed_dim: int = 1024
    rerank_model: str = "rerank-2.5"

    # --- data ---
    data_dir: Path = DATA_DIR

    # --- retrieval (defaults tuned in the testbed; see docs/PIPELINE.md) ---
    # map mode (the default): Claude writes search questions from the knowledge map
    map_guided: bool = True    # show Claude the knowledge map; False is the eval's no-map ablation
    map_terms: str = "topics"  # which map Claude reads: "topics" (data/tags/topics.json, falls back to "tags" when absent) or "tags" (every canonical tag)
    map_search: str = "hybrid" # how each question retrieves: "hybrid" (dense + BM25) or "dense"
    map_pool: int = 30         # candidates per question
    k_rrf: int = 10            # RRF constant for fusing the per-question (or per-lens) lists
    hybrid_k_rrf: int = 60     # RRF constant for dense + BM25
    rerank_pool: int = 30      # candidates handed to the reranker
    min_tag_freq: int = 2      # tags used by fewer units are left out of the vocabulary
    # tlf mode (blind lens fusion, kept for comparison)
    pool: int = 15             # candidates per lens
    tilt: float = 0.75         # share of lens weight from the LLM's importance score (rest uniform)
    enrich: float = 0.5        # how far resolved tags pull the lens query
    dedup: float = 0.95        # drop resolved tags this similar to one already kept
    k_tags: int = 8            # canonical tags resolved per lens

    # --- limits ---
    rate_limit_per_minute: int = 20      # per IP, on the endpoints that call paid APIs
    max_query_chars: int = 1000

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"


@lru_cache
def get_settings() -> Settings:
    return Settings()
