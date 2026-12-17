# Orders `gh issue list --json number,title,labels,body` output for scripts/agent-queue.sh.
# Prints one tab-separated row per issue, in run order: number, priority, source, title.
# `source` is the issue whose priority was inherited, or empty.
#
# Priority: "agents: priority high" > none (medium) > "agents: priority low".
# An issue also takes the highest priority of any listed issue that depends on it, directly
# or through a chain. Ties run by issue number. Dependencies on issues not in the input are ignored.
def rank: {"low": 1, "medium": 2, "high": 3}[.];
def own($i):
  [$i.labels[].name] as $l
  | if ($l | index("agents: priority high")) then "high"
    elif ($l | index("agents: priority low")) then "low"
    else "medium" end;
def deps($i):
  [($i.body // "") | split("\n")[] | select(test("^\\s*depends on"; "i")) | scan("#[0-9]+") | ltrimstr("#") | tonumber]
  | unique;

. as $issues
| ($issues | map(.number)) as $nums
| ($issues | map({key: (.number | tostring), value: deps(.)}) | from_entries) as $deps
| ($issues | map({key: (.number | tostring), value: {prio: own(.), from: null}}) | from_entries) as $init
# One pass per issue is enough for any chain; the fixed count also terminates on cycles.
| reduce range(0; $issues | length) as $_ ($init;
    reduce $nums[] as $i (.;
      .[$i | tostring] as $cur
      | reduce ($deps[$i | tostring][] | select(. != $i and $init[tostring] != null)) as $d (.;
          if ($cur.prio | rank) > (.[$d | tostring].prio | rank)
          then .[$d | tostring] = {prio: $cur.prio, from: ($cur.from // $i)}
          else . end)))
| . as $eff
| $issues
| sort_by([-($eff[.number | tostring].prio | rank), .number])[]
| [.number, $eff[.number | tostring].prio, ($eff[.number | tostring].from // ""), .title]
| @tsv
