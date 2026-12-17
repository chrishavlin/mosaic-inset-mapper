# agent-queue settings for this project, sourced by bash.

REQUIRED_CMDS=(uv)
SETUP_CMD="uv sync --locked"
TEST_CMD="uv run --locked pytest -q --tb=short && uv run --locked ruff check --quiet && uv run --locked ruff format --check --quiet && uv build --quiet"

# Added to the tools every agent gets (file tools, and git without push or branch changes).
EXTRA_ALLOWED_TOOLS=(
  "Bash(uv run *)" "Bash(uv sync*)" "Bash(uv add *)" "Bash(uv remove *)"
  "Bash(uv lock*)" "Bash(uv build*)"
)

# Directories the agent's file tools may not read: absolute, or relative to the main checkout.
DENY_PATHS=(out)

# Environment variables to hide from setup, the agent and the test gate.
UNSET_ENV=()
