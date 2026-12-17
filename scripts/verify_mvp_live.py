"""Minimal live end-to-end verification of GitPilotAgent (uses 1 compact prompt)."""

import asyncio
import subprocess
import sys
import tempfile
from pathlib import Path

from gitpilot.agent import GitPilotAgent
from gitpilot.config import load_settings
from gitpilot.memory import StateStore


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    )
    return proc.stdout.strip()


async def main() -> int:
    base_settings = load_settings(require_api_key=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        ws = Path(tmpdir).resolve()
        repo = ws / "demo-buggy-app"
        repo.mkdir()

        _git(repo, "init", "-b", "main")
        _git(repo, "config", "user.email", "verify@gitpilot.local")
        _git(repo, "config", "user.name", "GitPilot Verify")

        (repo / "math_utils.py").write_text(
            "def add(a: int, b: int) -> int:\n    return a * b\n",
            encoding="utf-8",
        )
        (repo / "test_math_utils.py").write_text(
            "import unittest\nfrom math_utils import add\n\n"
            "class TestMath(unittest.TestCase):\n"
            "    def test_add(self):\n"
            "        self.assertEqual(add(2, 3), 5)\n",
            encoding="utf-8",
        )
        _git(repo, "add", "math_utils.py", "test_math_utils.py")
        _git(repo, "commit", "-m", "Initial commit")

        test_settings = base_settings.model_copy(
            update={
                "allowed_workspaces": [ws],
                "db_path": ws / "verify_state.db",
            }
        )
        store = StateStore(test_settings.db_path)
        agent = GitPilotAgent(test_settings, store=store)

        prompt = (
            "In repo 'demo-buggy-app': read math_utils.py and test_math_utils.py, "
            "create branch 'fix/add', fix the bug in math_utils.py, "
            "run 'python -m unittest', and commit the fix."
        )
        result = await agent.chat(prompt, session_id="live_verify")

        called = [tc["name"] for tc in result.tool_calls]
        branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
        log = _git(repo, "log", "-n", "2", "--oneline")

        print(f"Tools called: {called}")
        print(f"Current branch: {branch}")
        print(f"Git log:\n{log}")
        print(f"Agent reply:\n{result.reply}")

        assert branch == "fix/add", f"Expected branch fix/add, got {branch}"
        assert "create_feature_branch" in called
        assert "write_or_update_file" in called
        assert "run_repo_tests" in called
        assert "commit_local_changes" in called
        assert len(store.list_runs()) == 1
        print("\nLIVE_VERIFY_OK")
        return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
