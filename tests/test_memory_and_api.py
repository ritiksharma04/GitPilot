"""Tests for SQLite StateStore and FastAPI endpoints (0 LLM API tokens)."""

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from gitpilot.app import create_app
from gitpilot.config import Settings
from gitpilot.memory import StateStore


class TestMemoryAndAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name).resolve()
        (self.ws / "sample-app").mkdir()
        self.db_path = self.ws / "test_state.db"

        self.settings = Settings(
            project_root=self.ws,
            gemini_api_key="",
            allowed_workspaces=[self.ws],
            db_path=self.db_path,
        )
        self.app = create_app(self.settings)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_state_store_roundtrip(self) -> None:
        store = StateStore(self.db_path)
        run_id = store.record_run(
            session_id="s1",
            user_prompt="List projects",
            tool_calls=[{"name": "list_local_projects", "args": {}}],
            reply="Found 1 project.",
            status="ok",
        )
        self.assertGreater(run_id, 0)
        runs = store.list_runs()
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["tool_calls"][0]["name"], "list_local_projects")

    def test_fastapi_endpoints_zero_tokens(self) -> None:
        r_ui = self.client.get("/")
        self.assertEqual(r_ui.status_code, 200)
        self.assertIn("GitPilot", r_ui.text)

        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["mode"], "multi-agent")

        r_projects = self.client.get("/api/projects")
        self.assertEqual(r_projects.status_code, 200)
        names = [p["name"] for p in r_projects.json()["projects"]]
        self.assertIn("sample-app", names)

        r_history = self.client.get("/api/history")
        self.assertEqual(r_history.status_code, 200)
        self.assertEqual(r_history.json()["runs"], [])


if __name__ == "__main__":
    unittest.main()
