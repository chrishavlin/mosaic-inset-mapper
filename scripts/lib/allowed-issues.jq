# Splits `gh issue list --json number,author,...` output into {allowed, skipped} by author.
include "allowlist";
{allowed: map(select(allowed_author)), skipped: map(select(allowed_author | not))}
