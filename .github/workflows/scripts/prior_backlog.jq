# The body of the prior reproduction gate's backlog issue: the misses the standing weights leave, the candidate groups
# under their target on those goldens, and the pools whose walk raises. Inputs: --slurpfile gate (`prior_gate.py` over
# the standing weights' gate run), --slurpfile short (`emmy candidates build --json` over the goldens with misses),
# --arg run (the run's URL) and --arg weights (which weights stand).
def name: split("/") | last;
def section($items; line):
  $items
  | group_by(.file | name)
  | map(
      "<details><summary>\(.[0].file | name): \(length)</summary>\n\n"
      + ([.[:100][] | line] | join("\n"))
      + (if length > 100 then "\n- and \(length - 100) more in the run's `prior-gate` artifact" else "" end)
      + "\n\n</details>\n"
    )
  | join("\n");
"The prior reproduction gate's backlog after \($run), with \($weights). The nightly refresh rewrites this body on every "
+ "run; the full records are the run's `prior-gate` artifact. The `refresh-prior` skill works it.\n\n"
+ "### Misses (\($gate[0].misses | length))\n\n"
+ "Pools the priors do not reproduce. They need more measurements on the golden's card.\n\n"
+ section($gate[0].misses; "- \(.space) slice \(.slice): `\(.pool)` \(.found) -> \(.golden)")
+ "\n### Candidate groups under their target (\($short[0] | length))\n\n"
+ "The groups of the goldens above that hold fewer measured schedules than their target (`emmy candidates build`).\n\n"
+ section($short[0]; "- `\(.row)` (`\(.kernel)`): \(.held) of \(.target)")
+ "\n### Pools that raise in the walk (\($gate[0].errors | length))\n\n"
+ "Compiler bugs, not prior misses: the gate leaves them out of its rate.\n\n"
+ section($gate[0].errors; "- \(.space) slice \(.slice): `\(.pool)` \(.error)")
