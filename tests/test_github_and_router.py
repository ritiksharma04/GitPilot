"""Offline unit tests for Stage 5 GitHub tools, model router, and SSE streaming."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from gitpilot.agent import GitPilotAgent
from gitpilot.app import create_app
from gitpilot.config import Settings
from gitpilot.llm_router import OpenAICompatibleLlm, build_adk_model, parse_model_spec
from gitpilot.security import SecurityError, redact_secrets, validate_repo_slug
from gitpilot.tools.github_remote import build_github_read_tools, build_github_write_tools


class TestGitHubAndRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.settings = Settings(
            gemini_api_key="test-gemini-key",
            gemini_model="gemini-3.5-flash-lite",
            fallback_models=["groq:llama-3.3-70b-versatile"],
            groq_api_key="test-groq-key",
            github_token="ghp_secret_token_12345",
            github_default_repo="ritiksharma04/gitpilot-sandbox",
            allowed_workspaces=[self.root],
            db_path=self.root / "state.db",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_repo_slug_and_secret_redaction(self) -> None:
        self.assertEqual(validate_repo_slug("owner/repo.git"), "owner/repo")
        with self.assertRaises(SecurityError):
            validate_repo_slug("https://github.com/owner/repo")
        redacted = redact_secrets("failed with ghp_secret_token_12345", ["ghp_secret_token_12345"])
        self.assertNotIn("ghp_secret_token_12345", redacted)
        self.assertIn("[REDACTED]", redacted)

    def test_github_read_and_pr_guard(self) -> None:
        read_tools = {fn.__name__: fn for fn in build_github_read_tools(self.settings)}
        write_tools = {fn.__name__: fn for fn in build_github_write_tools(self.settings)}

        blocked_pr = write_tools["github_create_pull_request"](
            "ritiksharma04/gitpilot-sandbox", "Bad PR", "body", "main"
        )
        self.assertIn("error", blocked_pr)
        blocked_clone = write_tools["github_clone_repo"]("ritiksharma04/gitpilot-sandbox", "../escape")
        self.assertIn("error", blocked_clone)

        fake_clone_proc = MagicMock(returncode=0, stdout="Cloning into 'gitpilot-sandbox'...", stderr="")
        with patch("gitpilot.tools.github_remote.subprocess.run", return_value=fake_clone_proc) as mock_run:
            cloned = write_tools["github_clone_repo"]("ritiksharma04/gitpilot-sandbox")
        self.assertTrue(cloned["cloned"])
        self.assertIn("https://github.com/ritiksharma04/gitpilot-sandbox.git", mock_run.call_args[0][0])

        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.json.return_value = [
            {"number": 1, "state": "open", "title": "Fix bug", "labels": [], "html_url": "https://gh/1"},
            {"number": 2, "state": "open", "title": "PR item", "pull_request": {}, "labels": []},
        ]
        fake_client = MagicMock()
        fake_client.__enter__.return_value.request.return_value = fake_resp

        with patch("gitpilot.tools.github_remote.httpx.Client", return_value=fake_client):
            res = read_tools["github_list_issues"]()
        self.assertEqual(res["count"], 1)
        self.assertIn("[UNTRUSTED REPO DATA: issue#1]", res["issues"][0]["title"])

    def test_model_spec_and_router(self) -> None:
        self.assertEqual(parse_model_spec("groq:llama-3.3-70b-versatile"), ("groq", "llama-3.3-70b-versatile"))
        self.assertEqual(parse_model_spec("gemini-3.5-flash-lite"), ("gemini", "gemini-3.5-flash-lite"))
        self.assertIsInstance(build_adk_model("groq:llama-3.3-70b-versatile", self.settings), OpenAICompatibleLlm)
        self.assertIsInstance(build_adk_model("ollama:qwen2.5-coder:7b", self.settings), OpenAICompatibleLlm)

    def test_openai_compatible_llm_tool_call_translation(self) -> None:
        from google.adk.models import LlmRequest
        from google.genai import types

        llm = build_adk_model("groq:llama-3.3-70b-versatile", self.settings)
        req = LlmRequest(
            model="llama-3.3-70b-versatile",
            contents=[types.Content(role="user", parts=[types.Part(text="List projects")])],
        )

        fake_resp = MagicMock(status_code=200)
        fake_resp.json.return_value = {
            "choices": [{
                "message": {
                    "content": "Checking...",
                    "tool_calls": [{
                        "id": "call_1",
                        "function": {"name": "list_local_projects", "arguments": "{}"},
                    }],
                }
            }]
        }

        async def _fake_post(*_args, **_kwargs):
            return fake_resp

        fake_client = MagicMock()
        fake_client.__aenter__.return_value.post = _fake_post

        async def _collect():
            with patch("gitpilot.llm_router.httpx.AsyncClient", return_value=fake_client):
                return [r async for r in llm.generate_content_async(req)]

        responses = asyncio.run(_collect())
        self.assertEqual(len(responses), 1)
        parts = responses[0].content.parts
        self.assertEqual(parts[0].text, "Checking...")
        self.assertEqual(parts[1].function_call.name, "list_local_projects")

    def test_agent_model_hopping_on_429(self) -> None:
        agent = GitPilotAgent(self.settings)

        class _FakeEvent:
            author = "gitpilot"

            def get_function_calls(self):
                return []

            def get_function_responses(self):
                return []

            def is_final_response(self):
                return True

            @property
            def content(self):
                from google.genai import types
                return types.Content(role="model", parts=[types.Part(text="Recovered via Groq!")])

        class _FailingRunner:
            async def run_async(self, **_kwargs):
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
                yield  # pragma: no cover

        class _OkRunner:
            async def run_async(self, **_kwargs):
                yield _FakeEvent()

        def _fake_build_runner(model_spec: str, _settings: Settings):
            return _FailingRunner() if "gemini" in model_spec else _OkRunner()

        with patch.object(agent, "_build_runner", side_effect=_fake_build_runner):
            result = asyncio.run(agent.chat("Hello"))

        self.assertEqual(result.reply, "Recovered via Groq!")
        self.assertEqual(result.model_used, "groq:llama-3.3-70b-versatile")
        self.assertEqual(len(result.hops), 1)

    def test_sse_stream_endpoint_with_fake_agent(self) -> None:
        app = create_app(self.settings)
        client = TestClient(app)
        health = client.get("/api/health").json()
        self.assertTrue(health["github_configured"])
        self.assertEqual(health["mode"], "multi-agent")

        async def _fake_stream(*_args, **_kwargs):
            yield {"type": "status", "message": "Running on gemini-3.5-flash-lite"}
            yield {
                "type": "reply",
                "session_id": "s1",
                "reply": "All good",
                "tool_calls": [],
                "model_used": "gemini-3.5-flash-lite",
                "hops": [],
                "duration_ms": 12,
            }

        with patch("gitpilot.app.GitPilotAgent.chat_stream", side_effect=_fake_stream):
            resp = client.post("/api/chat/stream", json={"prompt": "hi", "session_id": "s1"})
        self.assertEqual(resp.status_code, 200)
        self.assertIn("All good", resp.text)

        # Workspace override via UI settings
        ws2 = self.root / "custom_ws"
        (ws2 / "demo-repo").mkdir(parents=True)
        r_ws = client.get(f"/api/projects?workspaces={ws2}")
        self.assertEqual(r_ws.status_code, 200)
        self.assertEqual([p["name"] for p in r_ws.json()["projects"]], ["demo-repo"])
        overridden = GitPilotAgent(self.settings)._apply_overrides({"allowed_workspaces": str(ws2)})
        self.assertEqual(overridden.allowed_workspaces, [ws2.resolve()])
