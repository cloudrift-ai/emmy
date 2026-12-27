import NormalForm.Core.Box
import NormalForm.Core.Examples
import NormalForm.Core.Named
import NormalForm.Core.Nest
import NormalForm.Core.OneSize
import NormalForm.Core.Partition
import NormalForm.Core.Parts
import NormalForm.Core.Reader
import NormalForm.Core.Sizes
import NormalForm.Core.Ties
import NormalForm.Core.Values

/-!
# The small theory

A candidate, beside the old files. `NormalForm.lean` does not import it, so it is built by its own name:
`lake build --wfail NormalForm.Core`. The build fails where a theorem of these files rests on anything but the three
axioms of Lean's own logic.
-/

open Lean in
run_cmd
  let env ← getEnv
  for (file, content) in env.header.moduleNames.zip env.header.moduleData do
    if (`NormalForm.Core).isPrefixOf file then
      for name in content.constNames do
        for used in ← collectAxioms name do
          unless [``propext, ``Classical.choice, ``Quot.sound].contains used do throwError "{name} rests on {used}"
