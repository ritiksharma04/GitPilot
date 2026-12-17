"""Code-enforced security, path sandboxing, and Git safety guards."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from pathlib import Path

_REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")

PROTECTED_BRANCHES = frozenset({"main", "master"})

IGNORED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        "node_modules",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
    }
)

BLOCKED_FILENAMES = frozenset(
    {
        ".env",
        ".env.local",
        ".env.production",
        ".env.development",
        "id_rsa",
        "id_ed25519",
    }
)

BLOCKED_EXTENSIONS = frozenset({".pem", ".key", ".p12", ".pfx", ".pyc"})

_SHELL_METACHARS = (";", "&&", "||", "|", ">", "<", "`", "$(", "\n", "\r")


class SecurityError(PermissionError):
    """Raised when an operation violates GitPilot's safety policy."""


def resolve_repo_path(repo_path: str, allowed_workspaces: list[Path]) -> Path:
    """Resolve a local repo path and enforce that it resides inside allowed_workspaces."""
    raw = (repo_path or "").strip()
    if not raw:
        raise SecurityError("Repository path cannot be empty.")

    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        # Allow shorthand like "GitPilot" or "my-app" relative to the first workspace
        for base in allowed_workspaces:
            joined = (base / candidate).resolve()
            if joined.exists() and joined.is_dir():
                candidate = joined
                break
        else:
            candidate = (allowed_workspaces[0] / candidate).resolve()
    else:
        candidate = candidate.resolve()

    if not any(candidate == ws or candidate.is_relative_to(ws) for ws in allowed_workspaces):
        raise SecurityError(
            f"Access denied: '{candidate}' is outside allowed workspaces."
        )

    if not candidate.exists() or not candidate.is_dir():
        raise SecurityError(f"Repository directory does not exist: '{candidate}'")

    return candidate


def resolve_file_path(repo_dir: Path, file_path: str, for_write: bool = False) -> Path:
    """Resolve a file path inside repo_dir while blocking traversal and sensitive files."""
    raw = (file_path or "").strip()
    if not raw:
        raise SecurityError("File path cannot be empty.")

    repo_resolved = repo_dir.resolve()
    target = (repo_resolved / raw).resolve()

    if not target.is_relative_to(repo_resolved) or target == repo_resolved:
        raise SecurityError(f"Path traversal blocked: '{file_path}'")

    rel_parts = target.relative_to(repo_resolved).parts
    if any(part in IGNORED_DIRS for part in rel_parts):
        raise SecurityError(f"Access to protected/ignored directory is blocked: '{file_path}'")

    name_lower = target.name.lower()
    if name_lower in BLOCKED_FILENAMES or name_lower.startswith(".env."):
        if name_lower != ".env.example":
            raise SecurityError(f"Access to sensitive file is blocked: '{file_path}'")

    if target.suffix.lower() in BLOCKED_EXTENSIONS:
        raise SecurityError(f"Access to blocked file type is blocked: '{file_path}'")

    if not for_write:
        if not target.exists() or not target.is_file():
            raise SecurityError(f"File does not exist: '{file_path}'")

    return target


def validate_branch_name(branch_name: str) -> str:
    """Validate a feature branch name and reject protected branches."""
    cleaned = (branch_name or "").strip()
    if not cleaned:
        raise SecurityError("Branch name cannot be empty.")
    if cleaned.lower() in PROTECTED_BRANCHES:
        raise SecurityError(f"Refusing to operate on protected branch '{cleaned}'.")
    if cleaned.startswith("-") or ".." in cleaned or any(ch.isspace() for ch in cleaned):
        raise SecurityError(f"Invalid branch name: '{cleaned}'.")
    return cleaned


def parse_allowlisted_command(command: str) -> list[str]:
    """Parse and validate a test/check command against a strict allowlist."""
    raw = (command or "").strip()
    if not raw:
        raise SecurityError("Command cannot be empty.")

    if any(meta in raw for meta in _SHELL_METACHARS):
        raise SecurityError("Shell chaining/redirection operators are not allowed.")

    # posix=False preserves Windows backslashes in file paths
    raw_parts = shlex.split(raw, posix=(os.name != "nt"))
    parts = [
        p[1:-1] if len(p) >= 2 and p[0] == p[-1] and p[0] in {"'", '"'} else p
        for p in raw_parts
    ]
    if not parts:
        raise SecurityError("Command cannot be empty.")

    head = Path(parts[0]).name.lower()
    if head in {"pytest", "ruff", "flake8"}:
        return parts

    if head in {"python", "python3"} and len(parts) >= 3 and parts[1] == "-m":
        module = parts[2].lower()
        if module in {"pytest", "unittest", "py_compile", "ruff", "flake8"}:
            return parts

    raise SecurityError(
        f"Command '{raw}' is not allowlisted. Allowed: pytest, python -m pytest/unittest/py_compile, ruff, flake8."
    )


def truncate_text(text: str, max_chars: int) -> str:
    """Truncate text cleanly to conserve LLM context and API quota."""
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"{text[:max_chars]}\n... [truncated {omitted} chars]"


def wrap_untrusted(label: str, content: str) -> str:
    """Wrap repository content as untrusted data to mitigate prompt injection."""
    return f"[UNTRUSTED REPO DATA: {label}]\n{content}\n[/UNTRUSTED REPO DATA]"


def validate_repo_slug(repo_slug: str) -> str:
    """Validate a GitHub 'owner/repo' slug."""
    cleaned = (repo_slug or "").strip().removesuffix(".git")
    if not _REPO_SLUG_RE.match(cleaned) or ".." in cleaned:
        raise SecurityError(f"Invalid GitHub repository slug: '{repo_slug}'. Expected 'owner/repo'.")
    return cleaned


def redact_secrets(text: str, secrets: list[str]) -> str:
    """Scrub any known secret tokens from text before returning or logging."""
    result = text
    for secret in secrets:
        if secret and len(secret) >= 6:
            result = result.replace(secret, "[REDACTED]")
    return result


def get_current_branch(repo_dir: Path) -> str | None:
    """Return the active Git branch name, or None if not a Git repo / unborn HEAD."""
    if not (repo_dir / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        timeout=10,
        shell=False,
        check=False,
    )
    branch = proc.stdout.strip()
    return branch if proc.returncode == 0 and branch and branch != "HEAD" else None
