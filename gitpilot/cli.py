"""Interactive terminal CLI for GitPilot."""

from __future__ import annotations

import argparse
import asyncio
import sys

from gitpilot.agent import GitPilotAgent, RateLimitExhaustedError
from gitpilot.config import ConfigError, load_settings


async def _run_cli(single_prompt: str | None, session_id: str) -> int:
    try:
        settings = load_settings(require_api_key=True)
    except ConfigError as exc:
        print(f"Configuration error: {exc}")
        return 1

    agent = GitPilotAgent(settings)
    print(f"GitPilot Local MVP ready (model: {settings.gemini_model})")
    print(f"Workspaces: {', '.join(str(w) for w in settings.allowed_workspaces)}")

    if single_prompt:
        try:
            res = await agent.chat(single_prompt, session_id=session_id)
            for tc in res.tool_calls:
                print(f"  [tool] {tc['name']}({tc['args']})")
            print(f"\n{res.reply}\n")
            return 0
        except RateLimitExhaustedError as exc:
            print(f"\n[Rate Limit] {exc}")
            return 2

    print("Type your request, or 'exit' to quit.\n")
    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return 0

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("Bye!")
            return 0

        try:
            res = await agent.chat(user_input, session_id=session_id)
            for tc in res.tool_calls:
                print(f"  [tool] {tc['name']}({tc['args']})")
            print(f"\nGitPilot>\n{res.reply}\n")
        except RateLimitExhaustedError as exc:
            print(f"\n[Rate Limit] {exc}\n")
        except Exception as exc:
            print(f"\n[Error] {exc}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="GitPilot Local MVP CLI")
    parser.add_argument("-p", "--prompt", help="Run a single prompt and exit.")
    parser.add_argument("-s", "--session", default="cli_session", help="Session ID.")
    args = parser.parse_args()
    sys.exit(asyncio.run(_run_cli(args.prompt, args.session)))


if __name__ == "__main__":
    main()
