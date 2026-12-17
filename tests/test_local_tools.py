"""Integration tests for local repo & dev tools against a real temporary Git repo."""

import subprocess
import tempfile
import unittest
from pathlib import Path

from gitpilot.config import Settings
from gitpilot.tools.local_dev import build_dev_tools
from gitpilot.tools.local_repo import build_read_tools


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


class TestLocalTools(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name).resolve()
        self.repo = self.ws / "demo-project"
        self.repo.mkdir()

        _git(self.repo, "init", "-b", "main")
        _git(self.repo, "config", "user.email", "test@gitpilot.local")
        _git(self.repo, "config", "user.name", "GitPilot Test")

        (self.repo / "calc.py").write_text(
            "def add(a: int, b: int) -> int:\n    return a - b  # intentional bug\n",
            encoding="utf-8",
        )
        (self.repo / "test_calc.py").write_text(
            "import unittest\nfrom calc import add\n\n"
            "class TestCalc(unittest.TestCase):\n"
            "    def test_add(self):\n"
            "        self.assertEqual(add(2, 3), 5)\n",
            encoding="utf-8",
        )
        (self.repo / ".env").write_text("TOP_SECRET=xyz\n", encoding="utf-8")
        _git(self.repo, "add", "calc.py", "test_calc.py")
        _git(self.repo, "commit", "-m", "Initial commit")

        self.settings = Settings(
            project_root=self.ws,
            gemini_api_key="test-key",
            allowed_workspaces=[self.ws],
            db_path=self.ws / "state.db",
        )
        self.read_tools = {fn.__name__: fn for fn in build_read_tools(self.settings)}
        self.dev_tools = {fn.__name__: fn for fn in build_dev_tools(self.settings)}

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_read_tools_and_secret_blocking(self) -> None:
        projects = self.read_tools["list_local_projects"]()["projects"]
        self.assertEqual(len(projects), 1)
        self.assertEqual(projects[0]["branch"], "main")

        overview = self.read_tools["get_repo_overview"]("demo-project")
        self.assertEqual(overview["repo"], "demo-project")
        self.assertTrue(overview["has_tests_dir"])

        files = self.read_tools["list_repo_files"]("demo-project")["files"]
        self.assertIn("calc.py", files)
        self.assertNotIn(".env", files)

        secret_read = self.read_tools["read_repo_file"]("demo-project", ".env")
        self.assertIn("error", secret_read)

        search = self.read_tools["search_in_repo"]("demo-project", "intentional bug")
        self.assertEqual(len(search["matches"]), 1)
        self.assertEqual(search["matches"][0]["file"], "calc.py")

    def test_safe_dev_workflow_blocks_main_and_commits_on_feature_branch(self) -> None:
        # 1. Writing or committing on main must be refused
        blocked_write = self.dev_tools["write_or_update_file"](
            "demo-project", "calc.py", "def add(a, b): return a + b\n"
        )
        self.assertIn("error", blocked_write)

        blocked_commit = self.dev_tools["commit_local_changes"]("demo-project", "Should fail")
        self.assertIn("error", blocked_commit)

        # 2. Initial tests should fail due to bug
        fail_run = self.dev_tools["run_repo_tests"]("demo-project", "python -m unittest")
        self.assertFalse(fail_run["passed"])

        # 3. Create feature branch, fix bug, re-run tests, check diff, and commit
        branch_res = self.dev_tools["create_feature_branch"]("demo-project", "fix/add-bug")
        self.assertEqual(branch_res["status"], "ok")

        write_res = self.dev_tools["write_or_update_file"](
            "demo-project",
            "calc.py",
            "def add(a: int, b: int) -> int:\n    return a + b\n",
        )
        self.assertEqual(write_res["status"], "ok")

        diff_res = self.read_tools["get_git_diff"]("demo-project")
        self.assertIn("return a + b", diff_res["diff"])

        pass_run = self.dev_tools["run_repo_tests"]("demo-project", "python -m unittest")
        self.assertTrue(pass_run["passed"])

        commit_res = self.dev_tools["commit_local_changes"]("demo-project", "Fix addition bug")
        self.assertEqual(commit_res["status"], "committed")
        self.assertEqual(commit_res["branch"], "fix/add-bug")
        self.assertTrue(len(commit_res["commit_hash"]) >= 7)

        # Verify untracked .env was NOT staged or committed
        tracked = subprocess.run(
            ["git", "ls-files", ".env"],
            cwd=self.repo,
            capture_output=True,
            text=True,
        )
        self.assertEqual(tracked.stdout.strip(), "")

    def test_unborn_repo_blocks_write_until_branch_created(self) -> None:
        fresh = self.ws / "fresh-repo"
        fresh.mkdir()
        _git(fresh, "init", "-b", "main")
        blocked = self.dev_tools["write_or_update_file"]("fresh-repo", "app.py", "x = 1\n")
        self.assertIn("error", blocked)


if __name__ == "__main__":
    unittest.main()
