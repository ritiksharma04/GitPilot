"""Read-only local repository inspection tools (token-efficient & sandboxed)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from gitpilot.config import Settings
from gitpilot.security import (
    IGNORED_DIRS,
    SecurityError,
    resolve_file_path,
    resolve_repo_path,
    truncate_text,
    wrap_untrusted,
)


def _run_git(repo_dir: Path, args: list[str], timeout: int = 10) -> tuple[int, str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        timeout=timeout,
        shell=False,
    )
    out = proc.stdout.strip() or proc.stderr.strip()
    return proc.returncode, out


def _get_git_status_summary(repo_dir: Path) -> dict[str, Any]:
    if not (repo_dir / ".git").exists():
        return {"is_git_repo": False, "branch": None, "dirty": False, "changed_files": 0}

    rc_branch, branch = _run_git(repo_dir, ["rev-parse", "--abbrev-ref", "HEAD"])
    rc_status, status_out = _run_git(repo_dir, ["status", "--porcelain"])
    changed = [line for line in status_out.splitlines() if line.strip()] if rc_status == 0 else []
    return {
        "is_git_repo": True,
        "branch": branch if rc_branch == 0 else "unknown",
        "dirty": len(changed) > 0,
        "changed_files": len(changed),
    }


def build_read_tools(settings: Settings) -> list[Any]:
    """Create bound read-only local repository tools for the ADK agent."""

    def list_local_projects() -> dict[str, Any]:
        """List local projects inside configured workspaces with git branch and dirty status."""
        projects: list[dict[str, Any]] = []
        for ws in settings.allowed_workspaces:
            if not ws.exists() or not ws.is_dir():
                continue
            for entry in sorted(ws.iterdir(), key=lambda p: p.name.lower()):
                if not entry.is_dir() or entry.name.startswith("."):
                    continue
                git_info = _get_git_status_summary(entry)
                projects.append(
                    {
                        "name": entry.name,
                        "path": str(entry),
                        **git_info,
                    }
                )
        return {"workspaces": [str(w) for w in settings.allowed_workspaces], "projects": projects}

    def get_repo_overview(repo_path: str) -> dict[str, Any]:
        """Get a compact overview of a local project: git branch, recent commits, top entries, and test setup."""
        try:
            repo_dir = resolve_repo_path(repo_path, settings.allowed_workspaces)
        except SecurityError as exc:
            return {"error": str(exc)}

        git_info = _get_git_status_summary(repo_dir)
        commits: list[str] = []
        if git_info["is_git_repo"]:
            rc, log_out = _run_git(repo_dir, ["log", "-n", "5", "--oneline"])
            if rc == 0 and log_out:
                commits = log_out.splitlines()

        top_entries = []
        for item in sorted(repo_dir.iterdir(), key=lambda p: p.name.lower()):
            if item.name in IGNORED_DIRS or item.is_symlink():
                continue
            top_entries.append(f"{item.name}/" if item.is_dir() else item.name)

        has_tests = (repo_dir / "tests").is_dir() or any(
            p.name.startswith("test_") for p in repo_dir.glob("*.py")
        )
        return {
            "repo": repo_dir.name,
            "path": str(repo_dir),
            **git_info,
            "recent_commits": [wrap_untrusted("git_log", "\n".join(commits))] if commits else [],
            "top_entries": top_entries[:40],
            "has_tests_dir": has_tests,
        }

    def list_repo_files(repo_path: str, subdir: str = "", max_depth: int = 2) -> dict[str, Any]:
        """List files in a local repository up to max_depth (capped for token efficiency)."""
        try:
            repo_dir = resolve_repo_path(repo_path, settings.allowed_workspaces)
            base = (repo_dir / subdir).resolve() if subdir else repo_dir
            if not base.is_relative_to(repo_dir) or not base.exists() or not base.is_dir():
                return {"error": f"Invalid subdirectory: '{subdir}'"}
        except SecurityError as exc:
            return {"error": str(exc)}

        depth_limit = max(1, min(max_depth, 4))
        files: list[str] = []

        def _walk(current: Path, depth: int) -> None:
            if len(files) >= 150 or depth > depth_limit:
                return
            for item in sorted(current.iterdir(), key=lambda p: p.name.lower()):
                if item.name in IGNORED_DIRS or item.is_symlink():
                    continue
                if item.name.lower() == ".env" or (
                    item.name.lower().startswith(".env.") and item.name.lower() != ".env.example"
                ):
                    continue
                rel = str(item.relative_to(repo_dir)).replace("\\", "/")
                if item.is_dir():
                    files.append(f"{rel}/")
                    _walk(item, depth + 1)
                else:
                    files.append(rel)
                if len(files) >= 150:
                    return

        _walk(base, 1)
        return {"repo": repo_dir.name, "files": files, "truncated": len(files) >= 150}

    def read_repo_file(
        repo_path: str, file_path: str, start_line: int = 1, end_line: int = 120
    ) -> dict[str, Any]:
        """Read a bounded line range from a file inside a local repository (secrets blocked)."""
        try:
            repo_dir = resolve_repo_path(repo_path, settings.allowed_workspaces)
            target = resolve_file_path(repo_dir, file_path, for_write=False)
        except SecurityError as exc:
            return {"error": str(exc)}

        start = max(1, start_line)
        end = max(start, min(end_line, start + 200))

        try:
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            return {"error": f"Failed to read file: {exc}"}

        selected = lines[start - 1 : end]
        numbered = "\n".join(f"{idx}: {line}" for idx, line in enumerate(selected, start=start))
        bounded = truncate_text(numbered, settings.max_output_chars)
        return {
            "file": file_path,
            "total_lines": len(lines),
            "showing_lines": f"{start}-{min(end, len(lines))}",
            "content": wrap_untrusted(file_path, bounded),
        }

    def search_in_repo(repo_path: str, query: str, max_results: int = 20) -> dict[str, Any]:
        """Search for a case-insensitive text substring across files in a local repository."""
        q = (query or "").strip()
        if not q:
            return {"error": "Search query cannot be empty."}
        try:
            repo_dir = resolve_repo_path(repo_path, settings.allowed_workspaces)
        except SecurityError as exc:
            return {"error": str(exc)}

        limit = max(1, min(max_results, 40))
        q_lower = q.lower()
        matches: list[dict[str, Any]] = []

        for root, dirs, filenames in os.walk(repo_dir):
            if len(matches) >= limit:
                break
            dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
            for fname in sorted(filenames):
                if len(matches) >= limit:
                    break
                item = Path(root) / fname
                if item.is_symlink():
                    continue
                rel = str(item.relative_to(repo_dir)).replace("\\", "/")
                try:
                    resolve_file_path(repo_dir, rel)
                except SecurityError:
                    continue
                if item.stat().st_size > 256_000:
                    continue
                try:
                    text = item.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for lineno, line in enumerate(text.splitlines(), start=1):
                    if q_lower in line.lower():
                        matches.append({"file": rel, "line": lineno, "text": line.strip()[:160]})
                        if len(matches) >= limit:
                            break

        return {"query": q, "matches": matches, "truncated": len(matches) >= limit}

    def get_git_diff(repo_path: str, staged: bool = False) -> dict[str, Any]:
        """Show the current git diff (unstaged by default, or staged=True) for a local repo."""
        try:
            repo_dir = resolve_repo_path(repo_path, settings.allowed_workspaces)
        except SecurityError as exc:
            return {"error": str(exc)}

        if not (repo_dir / ".git").exists():
            return {"error": f"'{repo_dir.name}' is not a git repository."}

        args = ["diff", "--cached"] if staged else ["diff"]
        rc, diff_out = _run_git(repo_dir, args)
        if rc != 0:
            return {"error": diff_out}
        if not diff_out:
            return {"repo": repo_dir.name, "diff": "(no changes)"}
        return {
            "repo": repo_dir.name,
            "diff": wrap_untrusted("git_diff", truncate_text(diff_out, settings.max_output_chars)),
        }

    return [
        list_local_projects,
        get_repo_overview,
        list_repo_files,
        read_repo_file,
        search_in_repo,
        get_git_diff,
    ]
