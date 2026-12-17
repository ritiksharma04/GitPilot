"""Stage 5: Scoped GitHub REST API and safe feature-branch push tools."""

from __future__ import annotations

import functools
import os
import subprocess
from typing import Any, Callable

import httpx

from gitpilot.config import Settings
from gitpilot.security import (
    PROTECTED_BRANCHES,
    SecurityError,
    get_current_branch,
    redact_secrets,
    resolve_repo_path,
    truncate_text,
    validate_branch_name,
    validate_repo_slug,
    wrap_untrusted,
)

GITHUB_API_BASE = "https://api.github.com"


def _resolve_slug(repo_slug: str, settings: Settings) -> str:
    candidate = (repo_slug or settings.github_default_repo or "").strip()
    if not candidate:
        raise ValueError("Repository slug is required (e.g. 'owner/gitpilot-sandbox').")
    return validate_repo_slug(candidate)


def _safe_tool(settings: Settings) -> Callable[[Callable[..., dict[str, Any]]], Callable[..., dict[str, Any]]]:
    """Return {"error": ...} instead of raising so the ADK agent can recover gracefully."""
    def decorator(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
            try:
                return fn(*args, **kwargs)
            except (SecurityError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                return {"error": redact_secrets(str(exc), [settings.github_token])}
        return wrapper
    return decorator


def _github_request(
    method: str,
    path: str,
    settings: Settings,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    require_token: bool = False,
) -> Any:
    token = settings.github_token.strip()
    if require_token and not token:
        raise SecurityError("GITHUB_TOKEN is not configured. Add it in .env or Settings.")

    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "GitPilot-Agent",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        with httpx.Client(base_url=GITHUB_API_BASE, timeout=15.0) as client:
            resp = client.request(method, path, headers=headers, params=params, json=json_body)
    except httpx.HTTPError as exc:
        raise RuntimeError(redact_secrets(f"GitHub network error: {exc}", [token])) from exc

    if resp.status_code >= 400:
        detail = redact_secrets(resp.text[:400], [token])
        raise RuntimeError(f"GitHub API {resp.status_code}: {detail}")
    return resp.json()


def build_github_read_tools(settings: Settings) -> list[Any]:
    """Build read-only GitHub inspection tools."""
    guard = _safe_tool(settings)

    @guard
    def github_get_repo_info(repo_slug: str = "") -> dict[str, Any]:
        """Get metadata for a GitHub repository ('owner/repo')."""
        slug = _resolve_slug(repo_slug, settings)
        data = _github_request("GET", f"/repos/{slug}", settings)
        return {
            "full_name": data.get("full_name"),
            "private": data.get("private"),
            "default_branch": data.get("default_branch"),
            "open_issues_count": data.get("open_issues_count"),
            "description": wrap_untrusted("repo_description", data.get("description") or ""),
            "html_url": data.get("html_url"),
        }

    @guard
    def github_list_issues(
        repo_slug: str = "", state: str = "open", limit: int = 15
    ) -> dict[str, Any]:
        """List issues (excluding pull requests) for a GitHub repository."""
        slug = _resolve_slug(repo_slug, settings)
        safe_limit = max(1, min(int(limit), 30))
        items = _github_request(
            "GET",
            f"/repos/{slug}/issues",
            settings,
            params={"state": state, "per_page": safe_limit},
        )
        issues = [
            {
                "number": it["number"],
                "state": it["state"],
                "title": wrap_untrusted(f"issue#{it['number']}", it.get("title", "")),
                "labels": [lb.get("name") for lb in it.get("labels", [])],
                "html_url": it.get("html_url"),
            }
            for it in items
            if "pull_request" not in it
        ]
        return {"repo": slug, "count": len(issues), "issues": issues}

    @guard
    def github_list_pull_requests(
        repo_slug: str = "", state: str = "open", limit: int = 15
    ) -> dict[str, Any]:
        """List pull requests for a GitHub repository."""
        slug = _resolve_slug(repo_slug, settings)
        safe_limit = max(1, min(int(limit), 30))
        items = _github_request(
            "GET",
            f"/repos/{slug}/pulls",
            settings,
            params={"state": state, "per_page": safe_limit},
        )
        prs = [
            {
                "number": pr["number"],
                "state": pr["state"],
                "head": pr.get("head", {}).get("ref"),
                "base": pr.get("base", {}).get("ref"),
                "title": wrap_untrusted(f"pr#{pr['number']}", pr.get("title", "")),
                "html_url": pr.get("html_url"),
            }
            for pr in items
        ]
        return {"repo": slug, "count": len(prs), "pull_requests": prs}

    @guard
    def github_get_pr_diff(repo_slug: str = "", pr_number: int = 1) -> dict[str, Any]:
        """Get changed files and truncated patches for a GitHub pull request."""
        slug = _resolve_slug(repo_slug, settings)
        files = _github_request(
            "GET", f"/repos/{slug}/pulls/{int(pr_number)}/files", settings, params={"per_page": 25}
        )
        summary = []
        for f in files:
            patch = truncate_text(f.get("patch") or "(binary or large diff)", 800)
            summary.append(
                {
                    "filename": f.get("filename"),
                    "status": f.get("status"),
                    "additions": f.get("additions"),
                    "deletions": f.get("deletions"),
                    "patch": wrap_untrusted(f"pr_patch:{f.get('filename')}", patch),
                }
            )
        return {"repo": slug, "pr_number": int(pr_number), "files": summary}

    return [
        github_get_repo_info,
        github_list_issues,
        github_list_pull_requests,
        github_get_pr_diff,
    ]


def build_github_write_tools(settings: Settings) -> list[Any]:
    """Build guarded GitHub write tools (feature-branch push, PR creation, and repo clone)."""
    guard = _safe_tool(settings)

    @guard
    def push_feature_branch(repo_path: str, remote: str = "origin") -> dict[str, Any]:
        """Push the current local feature branch to remote (never main/master)."""
        repo_dir = resolve_repo_path(repo_path, settings.allowed_workspaces)
        branch = get_current_branch(repo_dir)
        if not branch:
            raise SecurityError("Cannot push from detached, unborn, or non-git directory.")
        validate_branch_name(branch)

        safe_remote = (remote or "origin").strip()
        if any(ch.isspace() for ch in safe_remote) or safe_remote.startswith("-"):
            raise SecurityError(f"Invalid remote name: '{remote}'.")

        # shortcut: relies on local git credential helper for HTTPS push; UI PATs apply to REST API calls
        proc = subprocess.run(
            ["git", "push", "-u", safe_remote, branch],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        out = redact_secrets((proc.stdout + "\n" + proc.stderr).strip(), [settings.github_token])
        return {
            "repo": repo_dir.name,
            "branch": branch,
            "remote": safe_remote,
            "pushed": proc.returncode == 0,
            "output": truncate_text(out, settings.max_output_chars),
        }

    @guard
    def github_create_pull_request(
        repo_slug: str,
        title: str,
        body: str,
        head_branch: str,
        base_branch: str = "main",
    ) -> dict[str, Any]:
        """Open a pull request on GitHub from a feature branch (never main/master)."""
        slug = _resolve_slug(repo_slug, settings)
        safe_head = validate_branch_name(head_branch)
        safe_base = (base_branch or "main").strip()
        if safe_head.lower() in PROTECTED_BRANCHES:
            raise SecurityError(f"Refusing PR from protected branch '{safe_head}'.")

        pr = _github_request(
            "POST",
            f"/repos/{slug}/pulls",
            settings,
            json_body={
                "title": title.strip()[:200],
                "body": body.strip()[:4000],
                "head": safe_head,
                "base": safe_base,
            },
            require_token=True,
        )
        return {
            "repo": slug,
            "number": pr.get("number"),
            "state": pr.get("state"),
            "head": safe_head,
            "base": safe_base,
            "html_url": pr.get("html_url"),
        }

    @guard
    def github_clone_repo(repo_slug: str = "", target_dir_name: str = "") -> dict[str, Any]:
        """Clone a GitHub repository ('owner/repo') into the primary allowed workspace."""
        slug = _resolve_slug(repo_slug, settings)
        folder = (target_dir_name or slug.split("/", 1)[1]).strip()
        if not folder or "/" in folder or "\\" in folder or ".." in folder or folder.startswith("-") or any(ch.isspace() for ch in folder):
            raise SecurityError(f"Invalid target directory name: '{folder}'.")
        if not settings.allowed_workspaces:
            raise SecurityError("No allowed workspace configured.")

        ws = settings.allowed_workspaces[0].resolve()
        dest = (ws / folder).resolve()
        if dest.parent != ws:
            raise SecurityError(f"Path traversal blocked: '{folder}'.")
        if dest.exists():
            raise SecurityError(f"Destination already exists: '{dest}'.")

        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        # shortcut: relies on local git credential helper for private repo HTTPS clone
        proc = subprocess.run(
            ["git", "clone", f"https://github.com/{slug}.git", str(dest)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        out = redact_secrets((proc.stdout + "\n" + proc.stderr).strip(), [settings.github_token])
        return {
            "repo": slug,
            "cloned": proc.returncode == 0,
            "path": str(dest),
            "output": truncate_text(out, settings.max_output_chars),
        }

    return [push_feature_branch, github_create_pull_request, github_clone_repo]
