"""Runtime settings read from the environment (and a local .env file if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    base_url: str = "https://api.groq.com/openai/v1"
    api_key: str = ""
    model: str = ""
    judge_model: str = ""
    """Model used for relevance judging. Empty means the same as `model`. A different model from
    the one that generated the data avoids the judge favouring its own writing."""
    cache_dir: Path = Path("cache/llm")
    judge_base_url: str = ""
    judge_api_key: str = ""
    """Optional separate provider for the judge. Empty means the same endpoint and key as above."""
    rpm: int = 0
    """Max requests per minute this client may send (0 = unlimited). Shared by all threads."""
    judge_rpm: int = 0
    """Same, for the judge client (0 = use `rpm`)."""

    def for_judge(self) -> Settings:
        return replace(
            self,
            model=self.judge_model or self.model,
            base_url=self.judge_base_url or self.base_url,
            api_key=self.judge_api_key or self.api_key,
            rpm=self.judge_rpm or self.rpm,
        )


def load_settings() -> Settings:
    """Build Settings from LLM_BASE_URL, LLM_API_KEY, LLM_MODEL and LLM_CACHE_DIR."""
    load_dotenv()
    defaults = Settings()
    return Settings(
        base_url=os.environ.get("LLM_BASE_URL", defaults.base_url).rstrip("/"),
        api_key=os.environ.get("LLM_API_KEY", ""),
        model=os.environ.get("LLM_MODEL", ""),
        judge_model=os.environ.get("LLM_JUDGE_MODEL", ""),
        judge_base_url=os.environ.get("LLM_JUDGE_BASE_URL", "").rstrip("/"),
        judge_api_key=os.environ.get("LLM_JUDGE_API_KEY", ""),
        cache_dir=Path(os.environ.get("LLM_CACHE_DIR", str(defaults.cache_dir))),
        rpm=int(os.environ.get("LLM_RPM", "0") or 0),
        judge_rpm=int(os.environ.get("LLM_JUDGE_RPM", "0") or 0),
    )
