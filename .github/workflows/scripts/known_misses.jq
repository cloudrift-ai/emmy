# The known misses of the weights a gate run judged, as tests/compiler/pipeline/search/prior/known_misses.json holds
# them: every slice that missed a pool, per golden file and space, and every proxy pool that did not reproduce.
# Inputs: --slurpfile gate and --slurpfile proxy, `prior_gate.py` over the gate's and the proxy's JUnit files.
{
  gate: (
    $gate[0].misses
    | group_by(.file)
    | map({key: .[0].file, value: (group_by(.space) | map({key: .[0].space, value: (map(.slice) | unique)}) | from_entries)})
    | from_entries
  ),
  proxy: ($proxy[0].misses | map(.pool) | unique)
}
