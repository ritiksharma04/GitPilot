"""FastAPI backend, SSE live log streaming, and local web UI for GitPilot."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from gitpilot.agent import GitPilotAgent, RateLimitExhaustedError
from gitpilot.config import ConfigError, Settings, load_settings
from gitpilot.memory import StateStore
from gitpilot.tools.local_repo import build_read_tools

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    session_id: str = Field(default="web_default", min_length=1, max_length=64)
    runtime_config: dict[str, Any] | None = None


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    tool_calls: list[dict[str, Any]]
    model_used: str = ""
    hops: list[dict[str, Any]] = Field(default_factory=list)
    duration_ms: int = 0


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI application (supports injecting test settings)."""
    resolved_settings = settings or load_settings(require_api_key=False)
    store = StateStore(resolved_settings.db_path)
    read_tools = {fn.__name__: fn for fn in build_read_tools(resolved_settings)}

    app = FastAPI(title="GitPilot", version="0.2.0")
    agent_holder: dict[str, GitPilotAgent | None] = {"agent": None}

    def _has_any_llm_key(cfg: dict[str, Any] | None, base: Settings) -> bool:
        if any([base.gemini_api_key, base.groq_api_key, base.openai_api_key]):
            return True
        if not cfg:
            return False
        if any(str(cfg.get(k, "")).strip() for k in ("gemini_api_key", "groq_api_key", "openai_api_key")):
            return True
        return str(cfg.get("gemini_model", "")).startswith("ollama:")

    def _get_agent(runtime_config: dict[str, Any] | None = None) -> GitPilotAgent:
        active_settings = settings or load_settings(require_api_key=False)
        if not _has_any_llm_key(runtime_config, active_settings):
            raise ConfigError(
                "No LLM API key configured. Add GEMINI_API_KEY in .env or connect an account in Settings."
            )
        if agent_holder["agent"] is None:
            agent_holder["agent"] = GitPilotAgent(active_settings, store=store)
        return agent_holder["agent"]

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "mode": "multi-agent",
            "model": resolved_settings.gemini_model,
            "model_chain": resolved_settings.effective_model_chain(),
            "github_configured": bool(resolved_settings.github_token),
            "github_default_repo": resolved_settings.github_default_repo,
            "workspaces": [str(w) for w in resolved_settings.allowed_workspaces],
        }

    @app.get("/api/projects")
    async def list_projects(workspaces: str = "") -> dict[str, Any]:
        # Direct tool call — zero LLM API tokens used!
        if workspaces.strip():
            custom_paths = [
                Path(p.strip()).expanduser().resolve()
                for p in workspaces.split(",")
                if p.strip()
            ]
            valid = [p for p in custom_paths if p.exists() and p.is_dir()]
            if valid:
                custom_settings = resolved_settings.model_copy(update={"allowed_workspaces": valid})
                custom_read = {fn.__name__: fn for fn in build_read_tools(custom_settings)}
                return custom_read["list_local_projects"]()
        return read_tools["list_local_projects"]()

    @app.get("/api/history")
    async def list_history(limit: int = 20) -> dict[str, Any]:
        return {"runs": store.list_runs(limit=max(1, min(limit, 50)))}

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest) -> ChatResponse:
        try:
            agent = _get_agent(req.runtime_config)
        except ConfigError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        try:
            result = await agent.chat(
                req.prompt, session_id=req.session_id, overrides=req.runtime_config
            )
            return ChatResponse(
                session_id=result.session_id,
                reply=result.reply,
                tool_calls=result.tool_calls,
                model_used=result.model_used,
                hops=result.hops,
                duration_ms=result.duration_ms,
            )
        except RateLimitExhaustedError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Agent error: {exc}") from exc

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest) -> StreamingResponse:
        try:
            agent = _get_agent(req.runtime_config)
        except ConfigError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        async def event_gen() -> AsyncGenerator[str, None]:
            try:
                async for event in agent.chat_stream(
                    req.prompt, session_id=req.session_id, overrides=req.runtime_config
                ):
                    yield f"data: {json.dumps(event)}\n\n"
            except RateLimitExhaustedError as exc:
                yield f"data: {json.dumps({'type': 'error', 'code': 429, 'message': str(exc)})}\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run("gitpilot.app:app", host="127.0.0.1", port=8000, reload=False)
