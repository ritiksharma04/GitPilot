"""Unit tests for code-enforced security guards."""

import os
import tempfile
import unittest
from pathlib import Path

from gitpilot.security import (
    SecurityError,
    parse_allowlisted_command,
    resolve_file_path,
    resolve_repo_path,
    validate_branch_name,
)


class TestSecurity(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name).resolve()
        self.repo = self.ws / "sample-repo"
        self.repo.mkdir()
        (self.repo / "main.py").write_text("print('hi')\n", encoding="utf-8")
        (self.repo / ".env").write_text("SECRET=123\n", encoding="utf-8")
        (self.repo / ".env.example").write_text("SECRET=placeholder\n", encoding="utf-8")
        (self.repo / "secret.pem").write_text("PRIVATE\n", encoding="utf-8")
        (self.repo / ".git").mkdir()
        (self.repo / ".git" / "config").write_text("[core]\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_resolve_repo_path_allows_shorthand_and_blocks_escape(self) -> None:
        resolved = resolve_repo_path("sample-repo", [self.ws])
        self.assertEqual(resolved, self.repo)

        with self.assertRaises(SecurityError):
            resolve_repo_path(str(self.ws.parent), [self.ws])

    def test_resolve_file_path_blocks_secrets_and_traversal(self) -> None:
        self.assertEqual(
            resolve_file_path(self.repo, "main.py").name,
            "main.py",
        )
        self.assertEqual(
            resolve_file_path(self.repo, ".env.example").name,
            ".env.example",
        )
        for blocked in (".env", "secret.pem", ".git/config", "../outside.txt"):
            with self.subTest(blocked=blocked):
                with self.assertRaises(SecurityError):
                    resolve_file_path(self.repo, blocked)

    def test_validate_branch_name_blocks_protected(self) -> None:
        self.assertEqual(validate_branch_name("feat/readme-fix"), "feat/readme-fix")
        for bad in ("main", "master", "MAIN", "", "bad branch", "-flag", "a..b"):
            with self.subTest(bad=bad):
                with self.assertRaises(SecurityError):
                    validate_branch_name(bad)

    def test_parse_allowlisted_command(self) -> None:
        self.assertEqual(parse_allowlisted_command("pytest -q"), ["pytest", "-q"])
        self.assertEqual(
            parse_allowlisted_command("python -m unittest discover"),
            ["python", "-m", "unittest", "discover"],
        )
        self.assertEqual(
            parse_allowlisted_command("python -m py_compile gitpilot/app.py"),
            ["python", "-m", "py_compile", "gitpilot/app.py"],
        )
        if os.name == "nt":
            self.assertEqual(
                parse_allowlisted_command(r"python -m py_compile gitpilot\app.py"),
                ["python", "-m", "py_compile", r"gitpilot\app.py"],
            )
        for bad in ("rm -rf .", "pytest && whoami", "python -c 'print(1)'", "powershell"):
            with self.subTest(bad=bad):
                with self.assertRaises(SecurityError):
                    parse_allowlisted_command(bad)


if __name__ == "__main__":
    unittest.main()
