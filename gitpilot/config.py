"""Configuration management for GitPilot."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


class Settings(BaseModel):
    """Validated runtime settings for GitPilot."""

    project_root: Path = PROJECT_ROOT
    gemini_api_key: str = Field(default="", repr=False)
    gemini_model: str = "gemini-3.5-flash-lite"
    fallback_models: list[str] = Field(default_factory=list)
    groq_api_key: str = Field(default="", repr=False)
    openai_api_key: str = Field(default="", repr=False)
    ollama_base_url: str = "http://127.0.0.1:11434"
    github_token: str = Field(default="", repr=False)
    github_default_repo: str = ""
    allowed_workspaces: list[Path] = Field(default_factory=list)
    db_path: Path = PROJECT_ROOT / "gitpilot_state.db"
    command_timeout_sec: int = 30
    max_output_chars: int = 4000

    def effective_model_chain(self) -> list[str]:
        """Return deduplicated primary + fallback model specs in priority order."""
        chain: list[str] = []
        for item in [self.gemini_model, *self.fallback_models]:
            cleaned = item.strip()
            if cleaned and cleaned not in chain:
                chain.append(cleaned)
        return chain or ["gemini-3.5-flash-lite"]


def _parse_workspaces(raw: str, project_root: Path) -> list[Path]:
    if not raw.strip():
        return [project_root.parent.resolve()]
    paths: list[Path] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned:
            paths.append(Path(cleaned).expanduser().resolve())
    return paths or [project_root.parent.resolve()]


def load_settings(
    env_file: Path | None = None,
    require_api_key: bool = True,
) -> Settings:
    """Load settings from .env and environment variables."""
    target_env = env_file or (PROJECT_ROOT / ".env")
    if target_env.exists():
        load_dotenv(target_env, override=False)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if require_api_key and (not api_key or api_key == "your_gemini_api_key_here"):
        raise ConfigError(
            f"GEMINI_API_KEY is missing or still a placeholder in {target_env}."
        )

    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    raw_fallbacks = os.getenv("GITPILOT_FALLBACK_MODELS", "gemini-2.5-flash,gemini-2.5-flash-lite")
    fallback_models = [m.strip() for m in raw_fallbacks.split(",") if m.strip()]
    workspaces = _parse_workspaces(os.getenv("GITPILOT_WORKSPACES", ""), PROJECT_ROOT)

    return Settings(
        project_root=PROJECT_ROOT,
        gemini_api_key=api_key,
        gemini_model=model,
        fallback_models=fallback_models,
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip(),
        github_token=os.getenv("GITHUB_TOKEN", "").strip(),
        github_default_repo=os.getenv("GITHUB_DEFAULT_REPO", "").strip(),
        allowed_workspaces=workspaces,
        db_path=Path(os.getenv("GITPILOT_DB_PATH", str(PROJECT_ROOT / "gitpilot_state.db"))),
        command_timeout_sec=int(os.getenv("GITPILOT_TIMEOUT_SEC", "30")),
        max_output_chars=int(os.getenv("GITPILOT_MAX_OUTPUT_CHARS", "4000")),
    )
