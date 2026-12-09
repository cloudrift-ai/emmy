# The body of the prior reproduction gate's backlog issue: the misses the standing weights leave and the pools whose
# walk raises. Inputs: --slurpfile gate (`prior_gate.py` over the standing weights' gate run), --arg run (the run's URL)
# and --arg weights (which weights stand).
def section($items; line):
  $items
  | group_by(.file)
  | map(
      "<details><summary>\(.[0].file): \(length)</summary>\n\n"
      + ([.[:100][] | line] | join("\n"))
      + (if length > 100 then "\n- and \(length - 100) more in the run's `prior-gate` artifact" else "" end)
      + "\n\n</details>\n"
    )
  | join("\n");
"The prior reproduction gate's backlog after \($run), with \($weights). The prior gate workflow rewrites this body on "
+ "every run; the full records are the run's `prior-gate` artifact. The `refresh-prior` skill works it.\n\n"
+ "### Misses (\($gate[0].misses | length))\n\n"
+ "Pools the priors do not reproduce. They need more measurements on the golden's card: `emmy candidates build "
+ "GOLDEN --json PATH` lists the golden's candidate groups under their target.\n\n"
+ section($gate[0].misses; "- \(.space) slice \(.slice): `\(.pool)` \(.found) -> \(.golden)")
+ "\n### Pools that raise in the walk (\($gate[0].errors | length))\n\n"
+ "Compiler bugs, not prior misses: the gate leaves them out of its rate.\n\n"
+ section($gate[0].errors; "- \(.space) slice \(.slice): `\(.pool)` \(.error)")
