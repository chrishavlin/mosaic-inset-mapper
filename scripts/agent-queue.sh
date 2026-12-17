#!/usr/bin/env bash
# Work through open GitHub issues labelled "agents: ready", one at a time, each in its own
# worktree with a headless Claude. Issues whose body has a "Depends on #N" line are stacked:
# the branch and PR are based on the dependency's open PR instead of main.
#
# Claude only edits and commits. This script does every outward-facing step itself
# (labels, issue comments, push, PR), and the Claude process runs with push and gh disabled.
# The rules the agent follows are in scripts/agent-queue.md.
#
# Only issues, comments and PRs by ALLOWED_AUTHORS are used. That does not sandbox the agent:
# `uv run` can execute arbitrary code. Review every PR before merging.
#
# Linux only.
#
# Ready issues run by priority, then issue number. Priority comes from the labels
# "agents: priority high" and "agents: priority low" (neither: medium; both: high). An issue
# also inherits the highest priority of any ready issue that depends on it, directly or through
# a chain, so dependencies run first. Dependencies still take precedence over priority.
#
# Usage: scripts/agent-queue.sh [--dry-run] [--limit N] [--issue N]
#   --dry-run   print the queue and the base each issue would get, change nothing
#   --limit N   stop after N issues
#   --issue N   only consider issue N (it still needs the "agents: ready" label)
#
# Environment: BASE_BRANCH (main), MODEL (sonnet), AGENT_TIMEOUT (45m, per issue),
#   MAX_BUDGET_USD (unset: no cap; API-price estimate of the run's tokens, not a charge),
#   DRAFT_PRS (0), TEST_CMD (run from the worktree root; empty skips the test gate),
#   DENY_PATHS (colon-separated absolute directories the agent's file tools may not read,
#   e.g. real images; out/ of the main checkout is always denied)
set -euo pipefail

# Deliberately not configurable through the environment.
ALLOWED_AUTHORS=(chrishavlin)

LABEL_READY="agents: ready"
LABEL_WIP="agents: in progress"
LABEL_REVIEW="agents: ready for review"
LABEL_FAILED="agents: failed"
LABEL_BLOCKED="agents: blocked"
LABEL_PRIO_HIGH="agents: priority high"
LABEL_PRIO_LOW="agents: priority low"

BASE_BRANCH="${BASE_BRANCH:-main}"
MODEL="${MODEL:-sonnet}"
AGENT_TIMEOUT="${AGENT_TIMEOUT:-45m}"
MAX_BUDGET_USD="${MAX_BUDGET_USD:-}"
DRAFT_PRS="${DRAFT_PRS:-0}"
TEST_CMD="${TEST_CMD-uv run --locked pytest -q --tb=short && uv run --locked ruff check --quiet && uv run --locked ruff format --check --quiet && uv build --quiet}"
DENY_PATHS="${DENY_PATHS:-}"
BRANCH_PREFIX="agents"
CLAUDE_SETTINGS='{"attribution": {"commit": "", "pr": ""}}'

ALLOWED_TOOLS=(
  Read Edit Write Glob Grep TodoWrite
  "Bash(uv run *)" "Bash(uv sync*)" "Bash(uv add *)" "Bash(uv remove *)"
  "Bash(uv lock*)" "Bash(uv build*)"
  "Bash(git status *)" "Bash(git diff *)" "Bash(git log *)" "Bash(git show *)"
  "Bash(git add *)" "Bash(git commit *)" "Bash(git rm *)" "Bash(git mv *)"
  "Bash(ls *)" "Bash(wc *)" "Bash(mkdir *)" "Bash(cd *)"
)
DISALLOWED_TOOLS=(
  "Bash(git push *)" "Bash(git remote *)" "Bash(git fetch *)" "Bash(git pull *)"
  "Bash(git checkout *)" "Bash(git switch *)" "Bash(git branch *)" "Bash(git worktree *)"
  "Bash(git rebase *)" "Bash(git reset *)" "Bash(git stash *)" "Bash(git config *)"
  "Bash(gh *)" "Bash(curl *)" "Bash(wget *)"
  WebFetch WebSearch Agent EnterWorktree ExitWorktree
)

DRY_RUN=0
LIMIT=0
ONLY=""
while (($#)); do
  case $1 in
    --dry-run) DRY_RUN=1 ;;
    --limit) LIMIT=$2; shift ;;
    --issue) ONLY=$2; shift ;;
    -h | --help) sed -n '2,29p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LIB_DIR="$SCRIPT_DIR/lib"
AGENTS_MD="$SCRIPT_DIR/../AGENTS.md"
MAIN_ROOT=$(cd "$(git -C "$SCRIPT_DIR" rev-parse --path-format=absolute --git-common-dir)/.." && pwd)
WT_ROOT="$MAIN_ROOT/.claude/worktrees"
RUN_DIR="$MAIN_ROOT/.agent-runs"

declare -A MADE=()        # issue -> "pr_number branch" created during this run
declare -A BRANCH_BASE=() # branch -> base, for branches created during this run
declare -A SEEN=()
declare -A PRIO_NOTE=()    # issue -> "high, from #N" for the dry-run output
declare -A READY_LABELS=() # issue -> its labels, one per line
CURRENT=""
BASE=""
STACK_NOTE=""
BLOCK_REASON=""
OPEN_PRS="[]"

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die() { log "error: $*"; exit 1; }

# Read deny rules also cover Grep and Glob. "//" marks an absolute path in permission rules.
DISALLOWED_TOOLS+=("Read(/$MAIN_ROOT/out/**)")
IFS=: read -ra _deny <<<"$DENY_PATHS"
for _d in "${_deny[@]}"; do
  [[ -n $_d ]] && DISALLOWED_TOOLS+=("Read(/${_d%/}/**)")
done

for cmd in git gh jq claude flock uv timeout; do
  command -v "$cmd" >/dev/null || die "$cmd not found"
done
[[ -f $AGENTS_MD ]] || die "AGENTS.md not found at $AGENTS_MD"

ALLOWED_JSON=$(jq -cn '$ARGS.positional' --args "${ALLOWED_AUTHORS[@]}")

# Runs filter lib/$1 on stdin with the author allowlist.
allow_jq() { jq -L "$LIB_DIR" --argjson allowed "$ALLOWED_JSON" -f "$LIB_DIR/$1"; }

slugify() {
  tr '[:upper:]' '[:lower:]' <<<"$1" |
    sed -E 's/^[^:]{1,40}: *//; s/[^a-z0-9]+/-/g; s/^-+|-+$//g' |
    cut -c1-40 | sed -E 's/-+$//'
}

issue_deps() {
  gh issue view "$1" --json body -q .body |
    grep -iE '^[[:space:]]*depends on' | grep -oE '#[0-9]+' | tr -d '#' | sort -un || true
}

issue_labels() { gh issue view "$1" --json labels -q '.labels[].name'; }

# Adds label $2 to issue $1 and removes whichever of the remaining labels it carries.
relabel() {
  local n=$1 add=$2 cur l
  shift 2
  local -a args=(--add-label "$add")
  cur=$(issue_labels "$n") || { log "could not read labels of #$n"; return 1; }
  for l in "$@"; do
    grep -qxF "$l" <<<"$cur" && args+=(--remove-label "$l")
  done
  gh issue edit "$n" "${args[@]}" >/dev/null || { log "could not relabel #$n"; return 1; }
}

# Explains why open dependency $1 has no PR, based on its agent label.
dep_wait_reason() {
  local labels
  labels=$(issue_labels "$1" 2>/dev/null || true)
  if grep -qxF "$LABEL_FAILED" <<<"$labels"; then
    echo "blocked by failed #$1"
  elif grep -qxF "$LABEL_BLOCKED" <<<"$labels"; then
    echo "waiting on #$1, which is itself blocked"
  elif grep -qxF "$LABEL_WIP" <<<"$labels"; then
    echo "waiting on #$1, which an agent is working on"
  elif grep -qxF "$LABEL_READY" <<<"$labels"; then
    echo "waiting on #$1, which is queued"
  else
    echo "waiting on #$1, which is open with no PR and not queued for an agent"
  fi
}

refresh_prs() {
  OPEN_PRS=$(gh pr list --state open --limit 200 \
    --json number,headRefName,closingIssuesReferences,author,isCrossRepository |
    allow_jq allowed-prs.jq)
}

# Prints "pr_number branch" for an open PR that implements issue $1, if any.
pr_for_issue() {
  if [[ -n ${MADE[$1]:-} ]]; then
    echo "${MADE[$1]}"
    return
  fi
  jq -r --arg pre "$BRANCH_PREFIX/$1-" --argjson n "$1" '
    [.[] | select((.headRefName | startswith($pre))
                  or any(.closingIssuesReferences[]?; .number == $n))]
    | first | select(.) | "\(.number) \(.headRefName)"' <<<"$OPEN_PRS"
}

# True when branch $1 is contained in branch $2.
is_ancestor() {
  local q=$1 cur=$2
  [[ $q == "$cur" ]] && return 0
  while [[ -n ${BRANCH_BASE[$cur]:-} ]]; do
    cur=${BRANCH_BASE[$cur]}
    [[ $q == "$cur" ]] && return 0
  done
  git -C "$MAIN_ROOT" merge-base --is-ancestor "origin/$q" "origin/$2" 2>/dev/null
}

# Sets BASE and STACK_NOTE for issue $1, or BLOCK_REASON and returns 1.
resolve_base() {
  local n=$1 d pr p q ok i
  local -a parents=() parent_prs=() parent_issues=()
  BASE=$BASE_BRANCH
  STACK_NOTE=""
  BLOCK_REASON=""
  for d in $(issue_deps "$n"); do
    [[ $(gh issue view "$d" --json state -q .state) == CLOSED ]] && continue
    pr=$(pr_for_issue "$d")
    if [[ -z $pr ]]; then
      BLOCK_REASON=$(dep_wait_reason "$d")
      return 1
    fi
    parent_prs+=("${pr%% *}")
    parents+=("${pr#* }")
    parent_issues+=("$d")
  done
  ((${#parents[@]})) || return 0
  for i in "${!parents[@]}"; do
    p=${parents[$i]}
    ok=1
    for q in "${parents[@]}"; do
      is_ancestor "$q" "$p" || { ok=0; break; }
    done
    if ((ok)); then
      BASE=$p
      STACK_NOTE="Stacked on #${parent_prs[$i]} (issue #${parent_issues[$i]}, branch \`$p\`)."
      return 0
    fi
  done
  BLOCK_REASON="unmerged dependencies on separate branches (${parents[*]}); merge one or stack them first"
  return 1
}

comment() { gh issue comment "$1" --body-file - >/dev/null || log "could not comment on #$1"; }

fail_issue() {
  local n=$1 reason=$2 wt=${3:-} branch=${4:-} run_log=${5:-} body
  log "#$n failed: $reason"
  relabel "$n" "$LABEL_FAILED" "$LABEL_READY" "$LABEL_WIP" "$LABEL_BLOCKED" || true
  body="**Agent run failed:** $reason"$'\n'
  if [[ -n $wt && -s $wt/.agent/handoff.md ]]; then
    body+=$'\n'"$(cat "$wt/.agent/handoff.md")"$'\n'
  elif [[ -n $run_log && -s $run_log ]]; then
    body+=$'\n<details><summary>Last agent message</summary>\n\n'
    body+="$(jq -r '.result // empty' "$run_log" 2>/dev/null | tail -c 3000)"
    body+=$'\n</details>\n'
  fi
  if [[ -n $wt && -d $wt ]]; then
    body+=$'\nThe worktree is kept for inspection: `'"$wt"$'`\n\nTo retry from scratch:\n```\n'
    body+="git worktree remove --force $wt && git branch -D $branch"$'\n'
    body+="gh issue edit $n --remove-label \"$LABEL_FAILED\" --add-label \"$LABEL_READY\""$'\n```'
  fi
  jq -Rr --argjson matching false -f "$LIB_DIR/ai-attribution.jq" <<<"$body" | comment "$n"
  return 1
}

process_issue() {
  local n=$1 title slug branch wt stamp run_log test_log status rc cost body pr_url pr_num issue_json omitted ai_lines
  title=$(gh issue view "$n" --json title -q .title) || { log "cannot read #$n"; return 1; }
  slug=$(slugify "$title")
  branch="$BRANCH_PREFIX/$n-${slug:-issue}"
  wt="$WT_ROOT/agents-issue-$n"

  if ((DRY_RUN)); then
    log "#$n [${PRIO_NOTE[$n]:-medium}] $title"
    log "    branch $branch <- $BASE${STACK_NOTE:+  ($STACK_NOTE)}"
    MADE[$n]="? $branch"
    BRANCH_BASE[$branch]=$BASE
    return 0
  fi

  CURRENT=$n
  if git -C "$MAIN_ROOT" show-ref --quiet "refs/heads/$branch" ||
    git -C "$MAIN_ROOT" show-ref --quiet "refs/remotes/origin/$branch" || [[ -e $wt ]]; then
    fail_issue "$n" "branch \`$branch\` or worktree \`$wt\` already exists" "$wt" "$branch"
    return 1
  fi

  log "#$n $title: $branch <- $BASE (model $MODEL)"
  relabel "$n" "$LABEL_WIP" "$LABEL_READY" "$LABEL_BLOCKED" || return 1
  comment "$n" <<EOF
**Picked up by the agent queue.**

- Branch: \`$branch\`, based on \`$BASE\`
- Worktree: \`$wt\`
${STACK_NOTE:+- $STACK_NOTE}
EOF

  git -C "$MAIN_ROOT" worktree add --quiet -b "$branch" "$wt" "origin/$BASE" ||
    { fail_issue "$n" "git worktree add failed"; return 1; }
  (cd "$wt" && uv sync --locked) >"$RUN_DIR/issue-$n-uv-sync.log" 2>&1 ||
    { fail_issue "$n" "uv sync failed (log: \`$RUN_DIR/issue-$n-uv-sync.log\`)" "$wt" "$branch"; return 1; }
  mkdir -p "$wt/.agent"
  issue_json=$(gh issue view "$n" --json number,title,body,comments | allow_jq render-issue.jq) ||
    { fail_issue "$n" "could not read the issue" "$wt" "$branch"; return 1; }
  jq -r .markdown <<<"$issue_json" >"$wt/.agent/issue.md"
  omitted=$(jq -r .omitted <<<"$issue_json")
  ((omitted == 0)) || log "#$n left out $omitted comment(s) by authors not on the allowlist"

  stamp=$(date +%Y%m%d-%H%M%S)
  run_log="$RUN_DIR/issue-$n-$stamp.json"
  test_log="$RUN_DIR/issue-$n-$stamp.tests.log"

  local prompt="You are running under scripts/agent-queue.sh: read scripts/agent-queue.md first and follow it.
Implement GitHub issue #$n: $title
Branch: $branch, based on $BASE. ${STACK_NOTE}
The spec is in .agent/issue.md. Finish by committing, writing .agent/handoff.md, and writing done or blocked to .agent/status."

  local -a budget=()
  [[ -n $MAX_BUDGET_USD ]] && budget=(--max-budget-usd "$MAX_BUDGET_USD")
  rc=0
  (
    cd "$wt"
    export GH_TOKEN=disabled-by-agent-queue
    export GIT_CONFIG_COUNT=2
    export GIT_CONFIG_KEY_0="url.no-push-from-agent://disabled/.pushInsteadOf" GIT_CONFIG_VALUE_0="git@github.com:"
    export GIT_CONFIG_KEY_1="url.no-push-from-agent://disabled/.pushInsteadOf" GIT_CONFIG_VALUE_1="https://github.com/"
    timeout --foreground --kill-after=30s "$AGENT_TIMEOUT" claude -p "$prompt" \
      --model "$MODEL" \
      --permission-mode acceptEdits \
      --append-system-prompt "$(cat "$AGENTS_MD")" \
      "${budget[@]}" \
      --settings "$CLAUDE_SETTINGS" \
      --strict-mcp-config \
      --output-format json \
      --allowedTools "${ALLOWED_TOOLS[@]}" \
      --disallowedTools "${DISALLOWED_TOOLS[@]}"
  ) >"$run_log" 2>"$run_log.stderr" || rc=$?
  cost=$(jq -r '.total_cost_usd // "?"' "$run_log" 2>/dev/null || echo "?")
  log "#$n claude exited $rc (cost \$$cost)"
  if ((rc == 124 || rc == 137)); then
    fail_issue "$n" "timed out after $AGENT_TIMEOUT" "$wt" "$branch" "$run_log"
    return 1
  fi

  status=$(tr -d '[:space:]' <"$wt/.agent/status" 2>/dev/null || echo missing)
  [[ $status == "done" ]] ||
    { fail_issue "$n" "agent status is \`$status\` (claude exit $rc)" "$wt" "$branch" "$run_log"; return 1; }
  [[ -s $wt/.agent/handoff.md ]] ||
    { fail_issue "$n" "no handoff file" "$wt" "$branch" "$run_log"; return 1; }
  [[ -z $(git -C "$wt" status --porcelain) ]] ||
    { fail_issue "$n" "worktree has uncommitted changes" "$wt" "$branch" "$run_log"; return 1; }
  (($(git -C "$wt" rev-list --count "origin/$BASE..HEAD") > 0)) ||
    { fail_issue "$n" "no commits on the branch" "$wt" "$branch" "$run_log"; return 1; }
  ai_lines=$({ git -C "$wt" log --format=%B "origin/$BASE..HEAD" && cat "$wt/.agent/handoff.md"; } |
    jq -Rr --argjson matching true -f "$LIB_DIR/ai-attribution.jq") ||
    { fail_issue "$n" "could not check for AI attribution" "$wt" "$branch" "$run_log"; return 1; }
  if [[ -n $ai_lines ]]; then
    log "#$n AI attribution found: $ai_lines"
    fail_issue "$n" "AI attribution in a commit message or the handoff" "$wt" "$branch" "$run_log"
    return 1
  fi
  if [[ -n $TEST_CMD ]]; then
    (cd "$wt" && bash -c "$TEST_CMD") >"$test_log" 2>&1 ||
      { fail_issue "$n" "test gate failed (\`$TEST_CMD\`, log: \`$test_log\`)" "$wt" "$branch" "$run_log"; return 1; }
  fi

  git -C "$wt" push --quiet -u origin "$branch" ||
    { fail_issue "$n" "git push failed" "$wt" "$branch" "$run_log"; return 1; }

  body="$(cat "$wt/.agent/handoff.md")"$'\n\n'"Closes #$n"
  [[ -n $STACK_NOTE ]] && body+=$'\n\n'"$STACK_NOTE Review and merge that PR first; GitHub retargets this one to \`$BASE_BRANCH\` when its base branch is deleted on merge."
  local -a draft=()
  ((DRAFT_PRS)) && draft=(--draft)
  pr_url=$(gh pr create --base "$BASE" --head "$branch" --title "$title (#$n)" \
    --body-file - "${draft[@]}" <<<"$body") ||
    { fail_issue "$n" "gh pr create failed (branch is pushed)" "$wt" "$branch" "$run_log"; return 1; }
  pr_num=${pr_url##*/}
  MADE[$n]="$pr_num $branch"
  BRANCH_BASE[$branch]=$BASE

  relabel "$n" "$LABEL_REVIEW" "$LABEL_WIP" || true
  comment "$n" <<EOF
**Ready for review:** $pr_url (base \`$BASE\`, agent cost \$$cost)

$(cat "$wt/.agent/handoff.md")

### Handoff
Review locally in the agent's worktree:
\`\`\`
cd $wt
git log --oneline origin/$BASE..HEAD
\`\`\`
or from any checkout:
\`\`\`
git fetch origin && git switch $branch
\`\`\`
${STACK_NOTE:+$STACK_NOTE Merge that first.}
EOF
  log "#$n ready for review: $pr_url"
  CURRENT=""
}

# Labels a skipped issue "agents: blocked" and explains why, once: while the label stays on,
# later runs skip it quietly. It keeps "agents: ready", so it is picked up once unblocked.
mark_blocked() {
  local n=$1 reason=$2
  grep -qxF "$LABEL_BLOCKED" <<<"${READY_LABELS[$n]:-}" && return 0
  relabel "$n" "$LABEL_BLOCKED" || return 0
  comment "$n" <<EOF
**Skipped by the agent queue:** $reason.

This issue keeps \`$LABEL_READY\` and is picked up automatically on a later run once its
dependencies have an open PR or are merged.
EOF
}

on_interrupt() {
  trap - INT TERM
  if [[ -n $CURRENT ]]; then
    fail_issue "$CURRENT" "interrupted by the operator" "$WT_ROOT/agents-issue-$CURRENT" \
      "$(git -C "$WT_ROOT/agents-issue-$CURRENT" branch --show-current 2>/dev/null)" || true
  fi
  exit 130
}

if ((!DRY_RUN)); then
  mkdir -p "$RUN_DIR"
  exec 9>"$RUN_DIR/lock"
  flock -n 9 || die "another agent-queue run holds $RUN_DIR/lock"
  exclude="$MAIN_ROOT/.git/info/exclude"
  for pat in ".agent/" ".agent-runs/" ".claude/worktrees/"; do
    grep -qxF "$pat" "$exclude" 2>/dev/null || echo "$pat" >>"$exclude"
  done
  gh label create "$LABEL_READY" --color 0E8A16 \
    --description "Queued for the agent queue (scripts/agent-queue.sh)" >/dev/null 2>&1 || true
  gh label create "$LABEL_WIP" --color 1D76DB \
    --description "An agent is working on this" >/dev/null 2>&1 || true
  gh label create "$LABEL_REVIEW" --color 5319E7 \
    --description "Agent opened a PR; needs human review" >/dev/null 2>&1 || true
  gh label create "$LABEL_FAILED" --color B60205 \
    --description "Agent run failed; see the issue comments" >/dev/null 2>&1 || true
  gh label create "$LABEL_BLOCKED" --color FBCA04 \
    --description "Queued for an agent but waiting on a dependency" >/dev/null 2>&1 || true
  gh label create "$LABEL_PRIO_HIGH" --color D93F0B \
    --description "Agent queue runs this first (and what it depends on)" >/dev/null 2>&1 || true
  gh label create "$LABEL_PRIO_LOW" --color C5DEF5 \
    --description "Agent queue runs this after other ready issues" >/dev/null 2>&1 || true
  trap on_interrupt INT TERM
fi

processed=0
while :; do
  git -C "$MAIN_ROOT" fetch --quiet --prune origin
  refresh_prs
  ready_json=$(gh issue list --state open --label "$LABEL_READY" --limit 100 \
    --json number,title,labels,body,author | allow_jq allowed-issues.jq)
  while IFS=$'\t' read -r num login; do
    [[ -n ${SEEN["author-$num"]:-} ]] && continue
    SEEN["author-$num"]=1
    log "#$num skipped: author ${login:-unknown} is not on the allowlist"
  done < <(jq -r '.skipped[] | [.number, .author.login? // ""] | @tsv' <<<"$ready_json")
  ready_json=$(jq -c .allowed <<<"$ready_json")
  ready=()
  PRIO_NOTE=()
  while IFS=$'\t' read -r num prio from _; do
    ready+=("$num")
    PRIO_NOTE[$num]="$prio${from:+, from #$from}"
  done < <(jq -r -f "$LIB_DIR/queue-order.jq" <<<"$ready_json")
  READY_LABELS=()
  while IFS=$'\t' read -r num labels; do
    READY_LABELS[$num]=${labels//,/$'\n'}
  done < <(jq -r '.[] | "\(.number)\t\([.labels[].name] | join(","))"' <<<"$ready_json")

  picked=""
  for n in "${ready[@]}"; do
    [[ -n $ONLY && $n != "$ONLY" ]] && continue
    [[ -n ${SEEN[$n]:-} ]] && continue
    if resolve_base "$n"; then
      picked=$n
      break
    fi
    if [[ -z ${SEEN["blocked-$n"]:-} ]]; then
      log "#$n skipped: $BLOCK_REASON"
      ((DRY_RUN)) || mark_blocked "$n" "$BLOCK_REASON"
    fi
    SEEN["blocked-$n"]=1
  done
  [[ -n $picked ]] || break

  SEEN[$picked]=1
  process_issue "$picked" || true
  CURRENT=""
  processed=$((processed + 1))
  ((LIMIT && processed >= LIMIT)) && break
done

log "done: $processed issue(s) processed"
