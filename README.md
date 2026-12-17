# GitPilot

An autonomous, security-first AI engineering harness for inspecting local repositories, fixing issues on feature branches, running tests, and opening GitHub Pull Requests—with **multi-agent delegation**, **automatic multi-provider model hopping**, **live SSE execution logs**, and **bring-your-own-account UI settings**.

---

## Key Capabilities

- **Multi-Agent Orchestration (Google ADK):**
  - `gitpilot` coordinator delegates read-only inspection to `repo_inspector` and guarded writes/tests/PRs to `code_maintainer`.
- **Multi-Provider LLM Router & Model Hopping:**
  - Supports **Gemini** (`gemini-3.5-flash-lite`, `gemini-2.5-flash`), **Groq** (`groq:...`), **OpenAI** (`openai:...`), and local **Ollama** (`ollama:...`) with zero extra dependencies.
  - Automatically hops to the next configured model/provider on `429` rate limits, `503` outages, or timeouts.
- **Stage 5 GitHub Integration:**
  - Read repo metadata, open issues, PRs, and PR diffs; push feature branches and open Pull Requests via scoped fine-grained PAT (`GITHUB_TOKEN`).
- **Live Animated Execution Trace & BYOK UI:**
  - Centered, distraction-free workspace inspired by [learnharness](https://github.com/amosblomqvist/learnharness).
  - Streams agent transfers, tool calls, and model hops in real time over SSE (`/api/chat/stream`).
  - **Connect Account** modal lets any user plug in their own LLM keys and GitHub PAT in browser `localStorage` without editing `.env`.
- **Code-Enforced Security Guards (`gitpilot/security.py`):**
  - Workspace path sandboxing & directory traversal blocking.
  - Sensitive file blocking (`.env`, `.env.*`, `id_rsa`, `id_ed25519`, `.pem`, `.key`).
  - Hard Python block on editing, committing, pushing, or opening PRs from `main` / `master`.
  - Allowlisted test/lint commands only (`pytest`, `ruff`, `flake8`, `python -m pytest/unittest/py_compile/ruff/flake8`).
  - Prompt-injection mitigation (`[UNTRUSTED REPO DATA]` wrapping) and automatic secret redaction.

---

## Architecture

```text
Web UI (Centered Stream + Live SSE Logs + BYOK Settings)  /  CLI
                          │
                          ▼
            FastAPI Backend (gitpilot/app.py)
        ├── /api/projects, /api/history, /api/health (0 LLM tokens)
        └── /api/chat & /api/chat/stream (SSE)
                          │
                          ▼
        GitPilot Coordinator + Model Router (gitpilot/agent.py, llm_router.py)
        ├── repo_inspector  ──▶ Local Read Tools + GitHub Read Tools
        └── code_maintainer ──▶ Feature Branch / Edit / Test / Commit / Push / PR Tools
                          │
                          ▼
          SQLite Telemetry & Audit Log (gitpilot_state.db)
```

---

## Quick Start

1. **Create & activate virtual environment, install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\pip.exe install -r requirements.txt
   ```

2. **Configure environment (`.env`):**
   ```powershell
   copy .env.example .env
   ```
   Add `GEMINI_API_KEY` (and optionally `GROQ_API_KEY`, `GITHUB_TOKEN`, `GITPILOT_FALLBACK_MODELS`). Or leave `.env` minimal and click **Connect Account** in the Web UI.

3. **Run the Web UI:**
   ```powershell
   .\.venv\Scripts\python.exe -m gitpilot.app
   ```
   Open **http://127.0.0.1:8000**.

4. **Run the CLI:**
   ```powershell
   .\.venv\Scripts\python.exe -m gitpilot.cli
   ```

5. **Run Offline Unit Tests (0 API tokens):**
   ```powershell
   .\.venv\Scripts\python.exe -m unittest discover -s tests -v
   ```

---

## Roadmap Status

- [x] **Stage 1:** Foundation & Google ADK spike
- [x] **Stage 2:** Read-only local repo inspector & security sandbox
- [x] **Stage 3:** ADK agent, CLI, and FastAPI web UI
- [x] **Stage 4:** Safe local maintenance (feature branches, edits, tests, commits, SQLite log)
- [x] **Stage 5:** Remote GitHub integration (issues, PRs, feature-branch push, PR creation) + multi-agent routing, model hopping, live SSE logs, and BYOK UI
