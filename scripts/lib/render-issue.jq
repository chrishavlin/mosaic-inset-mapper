# Renders `gh issue view --json number,title,body,comments` output as the agent's spec.
# Returns {markdown, omitted}; `omitted` counts the comments dropped by the allowlist.
include "allowlist";
(.comments | map(select(allowed_author))) as $kept
| {
    markdown: (
      "# #\(.number): \(.title)\n\n\(.body)\n"
      + ($kept | map("\n---\n**\(.author.login)** commented:\n\n\(.body)\n") | join(""))
    ),
    omitted: ((.comments | length) - ($kept | length))
  }
