# Keeps the PRs from `gh pr list --json author,isCrossRepository,...` that may serve as a
# dependency's branch: opened by an allowed author, from a branch of this repository.
include "allowlist";
map(select(allowed_author and .isCrossRepository == false))
