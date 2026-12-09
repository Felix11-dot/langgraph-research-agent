"""Runtime configuration, read from environment variables (and an optional .env file).

Everything has a sensible default so the agent runs fully offline with zero setup:
  * no LLM_MODEL       -> deterministic "offline" reasoning (heuristic planner/synthesiser)
  * no TAVILY_API_KEY  -> web search falls back to Wikipedia, then to a local simulated corpus
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is optional; if present, load variables from .env
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - optional dependency
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def _env_int(name: str, default: int) -> int:
    """Read an int env var, falling back to the default on bad input."""
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass
class Settings:
    # --- Reasoning -------------------------------------------------------
    # LangChain "provider:model" string, e.g. "openai:gpt-4o-mini",
    # "google_genai:gemini-2.0-flash", "anthropic:claude-3-5-haiku-latest".
    # Empty -> offline heuristic mode.
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "").strip())

    # --- Tools -----------------------------------------------------------
    # auto | tavily | wikipedia | simulated
    web_backend: str = field(default_factory=lambda: os.getenv("WEB_SEARCH_BACKEND", "auto").lower())
    tavily_api_key: str = field(default_factory=lambda: os.getenv("TAVILY_API_KEY", ""))
    knowledge_base_dir: Path = DATA_DIR / "knowledge_base"
    web_corpus_path: Path = DATA_DIR / "web_corpus.json"
    tool_timeout_s: float = 8.0
    tool_retries: int = 1  # extra attempts after the first failure

    # Fault injection for demos/tests: comma-separated tool names that should
    # raise on their first attempt (e.g. "web_search") so graceful recovery is visible.
    fault_injection: str = field(default_factory=lambda: os.getenv("FAULT_INJECTION", ""))

    # --- Agent loop ------------------------------------------------------
    max_research_iterations: int = field(default_factory=lambda: _env_int("MAX_RESEARCH_ITERATIONS", 2))
    max_sub_questions: int = 3
    results_per_tool: int = 3
    # A sub-question counts as "covered" when a finding contains at least
    # this fraction of its content words.
    coverage_threshold: float = 0.5
    # Stricter bar for answering a follow-up purely from earlier turns' findings.
    memory_threshold: float = 0.75
    max_query_chars: int = 500

    # --- Persistence -----------------------------------------------------
    checkpoint_db: str = field(default_factory=lambda: os.getenv("CHECKPOINT_DB", str(PROJECT_ROOT / "checkpoints.sqlite")))


# A single module-level settings object; tests may replace fields on it.
settings = Settings()
