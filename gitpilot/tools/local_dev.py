"""Safe local development tools (feature-branch enforced, allowlisted tests)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from gitpilot.config import Settings
from gitpilot.security import (
    PROTECTED_BRANCHES,
    SecurityError,
    parse_allowlisted_command,
    resolve_file_path,
    resolve_repo_path,
    truncate_text,
    validate_branch_name,
)


def _current_branch(repo_dir: Path) -> str | None:
    if not (repo_dir / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        timeout=10,
        shell=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def build_dev_tools(settings: Settings) -> list[Any]:
    """Create bound local development tools with code-enforced Git and execution safety."""

    def create_feature_branch(repo_path: str, branch_name: str) -> dict[str, Any]:
        """Create and switch to a new feature branch (refuses main/master)."""
        try:
            repo_dir = resolve_repo_path(repo_path, settings.allowed_workspaces)
            clean_branch = validate_branch_name(branch_name)
        except SecurityError as exc:
            return {"error": str(exc)}

        if not (repo_dir / ".git").exists():
            return {"error": f"'{repo_dir.name}' is not a git repository."}

        # Check if branch already exists
        exists = subprocess.run(
            ["git", "rev-parse", "--verify", clean_branch],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            shell=False,
        )
        args = ["checkout", clean_branch] if exists.returncode == 0 else ["checkout", "-b", clean_branch]
        proc = subprocess.run(
            ["git", *args],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=10,
            shell=False,
        )
        if proc.returncode != 0:
            return {"error": proc.stderr.strip() or proc.stdout.strip()}

        return {"status": "ok", "repo": repo_dir.name, "branch": clean_branch}

    def write_or_update_file(repo_path: str, file_path: str, content: str) -> dict[str, Any]:
        """Create or update a file in a local repo. Blocked on protected branches (main/master)."""
        try:
            repo_dir = resolve_repo_path(repo_path, settings.allowed_workspaces)
            branch = _current_branch(repo_dir)
            is_git = (repo_dir / ".git").exists()
            if is_git and (branch is None or branch.lower() in PROTECTED_BRANCHES):
                return {
                    "error": (
                        f"Refusing to write on protected/unborn branch '{branch or 'HEAD'}'. "
                        "Call create_feature_branch first."
                    )
                }
            target = resolve_file_path(repo_dir, file_path, for_write=True)
        except SecurityError as exc:
            return {"error": str(exc)}

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {
            "status": "ok",
            "file": file_path,
            "branch": branch or "no-git",
            "bytes_written": len(content.encode("utf-8")),
        }

    def run_repo_tests(repo_path: str, command: str = "python -m unittest") -> dict[str, Any]:
        """Run an allowlisted test/check command inside a local repository with timeout."""
        try:
            repo_dir = resolve_repo_path(repo_path, settings.allowed_workspaces)
            parts = parse_allowlisted_command(command)
        except SecurityError as exc:
            return {"error": str(exc)}

        # Use the active Python interpreter when 'python'/'python3' is requested
        if parts[0].lower() in {"python", "python3"}:
            parts = [sys.executable, *parts[1:]]

        try:
            proc = subprocess.run(
                parts,
                cwd=repo_dir,
                capture_output=True,
                text=True,
                timeout=settings.command_timeout_sec,
                shell=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "passed": False,
                "error": f"Command timed out after {settings.command_timeout_sec}s.",
            }
        except FileNotFoundError as exc:
            return {"passed": False, "error": f"Executable not found: {exc}"}

        combined = "\n".join(part for part in (proc.stdout.strip(), proc.stderr.strip()) if part)
        return {
            "command": command,
            "exit_code": proc.returncode,
            "passed": proc.returncode == 0,
            "output": truncate_text(combined or "(no output)", settings.max_output_chars),
        }

    def commit_local_changes(repo_path: str, message: str) -> dict[str, Any]:
        """Stage and commit local changes on the current feature branch (blocked on main/master)."""
        msg = (message or "").strip()
        if not msg:
            return {"error": "Commit message cannot be empty."}
        try:
            repo_dir = resolve_repo_path(repo_path, settings.allowed_workspaces)
        except SecurityError as exc:
            return {"error": str(exc)}

        if not (repo_dir / ".git").exists():
            return {"error": f"'{repo_dir.name}' is not a git repository."}

        branch = _current_branch(repo_dir)
        if branch is None or branch.lower() in PROTECTED_BRANCHES:
            return {
                "error": (
                    f"Refusing to commit on protected/unknown branch '{branch}'. "
                    "Switch to a feature branch first."
                )
            }

        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=10,
            shell=False,
        )
        if status.returncode != 0:
            return {"error": status.stderr.strip() or "Could not inspect repository status."}

        safe_paths: list[str] = []
        for line in status.stdout.splitlines():
            if len(line) < 4:
                continue
            rel = line[3:].strip()
            if " -> " in rel:
                rel = rel.split(" -> ", 1)[1].strip()
            rel = rel.strip('"')
            try:
                resolve_file_path(repo_dir, rel, for_write=True)
                safe_paths.append(rel)
            except SecurityError:
                continue

        if not safe_paths:
            return {"error": "No safe changes to commit."}

        subprocess.run(
            ["git", "add", "--", *safe_paths],
            cwd=repo_dir,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
            shell=False,
        )

        proc = subprocess.run(
            ["git", "commit", "-m", msg],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=15,
            shell=False,
        )
        if proc.returncode != 0:
            return {"error": proc.stderr.strip() or proc.stdout.strip()}

        hash_proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            shell=False,
        )
        return {
            "status": "committed",
            "branch": branch,
            "commit_hash": hash_proc.stdout.strip(),
            "message": msg,
        }

    return [
        create_feature_branch,
        write_or_update_file,
        run_repo_tests,
        commit_local_changes,
    ]
