# AGENTS.md

## Scope of This File
- **General rules only:** Do not add implementation details, architecture summaries, or file-by-file notes here. Code should be self-describing, so that context can be recovered on demand by reading it.

## Communication & Code Style
- **No fluff/churn comments:** NEVER write code comments explaining WHY you edited code, what changed in this turn, or obvious implementation details (e.g., NO `# Updated for feature X` or `# Added timeout parameter`). Only comment code if the core logic itself is non-obvious to an experienced developer reading it for the first time.
- **Python conventions:**
  - Use **`uv`** for all Python environment management, package installation, and execution.
  - Python 3.11+. Type hints are mandatory on function signatures; write clean docstrings only where necessary. Follow the existing formatting (Black/Ruff/PEP8).

## No AI Attribution
- NEVER add AI attribution anywhere: no `Co-authored-by` lines for AI tools, no "Generated with" lines, in commit messages, PR descriptions, code, or docs.

## Testing
- **Scoped testing by default:** For minor edits, run only the affected tests rather than the full suite. Widen the run when the change touches shared code.
- **Output control:** Keep command flags concise and quiet where possible (`pytest -q --tb=short`, `ruff check --quiet`).

## Agent Queue
- If you were started by the agent queue (`scripts/agent-queue.sh`), read and follow
  `scripts/agent-queue.md` before doing anything else.
