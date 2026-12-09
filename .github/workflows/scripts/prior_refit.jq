# The misses a refit fixed and the misses it added, as the Markdown lists of the refit pull request. One miss is one
# pool of one slice, and it is the same miss in both runs when its golden file, space, pool and recorded arm agree.
# Inputs: --slurpfile shipped and --slurpfile refit, `prior_gate.py` over the two gate runs' JUnit files.
def key: [.file, .space, .pool, .golden];
def line: "- `\(.file)` \(.space) slice \(.slice): `\(.pool)` \(.found) -> \(.golden)";
def listed($title; $items):
  "### \($title) (\($items | length))\n\n"
  + ([$items[:200][] | line] | join("\n"))
  + (if ($items | length) > 200 then "\n- and \(($items | length) - 200) more in the run's `prior-gate` artifact" else "" end)
  + "\n";
($shipped[0].misses | map(key)) as $before
| ($refit[0].misses | map(key)) as $after
| listed("Fixed by the refit"; [$shipped[0].misses[] | select(key as $k | $after | any(.[]; . == $k) | not)]),
  listed("Added by the refit"; [$refit[0].misses[] | select(key as $k | $before | any(.[]; . == $k) | not)])
