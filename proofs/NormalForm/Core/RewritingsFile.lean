import Lean.Util.CollectAxioms
import NormalForm.Core.RewritingsJson

/-!
# `proofs/rewritings.json` is what Lean writes

The build fails here where it is not. In `proofs/`, this writes it again:

```bash
echo 'import NormalForm.Core.RewritingsJson
#eval IO.print NormalForm.Core.Rounding.Rewritings.file' | lake env lean --stdin > rewritings.json
```
-/
namespace NormalForm.Core.Rounding.Rewritings
open Lean Elab Command

-- Every operation of a row is one of `ops.json`, and every operation that has a text there has a row here.
#guard rewritings.all fun w => w.ops.all fun s => Ops.table.any (·.name = s)
#guard Ops.table.all fun o => o.op.kind ≠ .text || texts.any (·.ops.contains o.name)
-- Where a rewriting is between two expressions, the laws have it or it is one of the relaxed theory. No number of roundings is missing.
#guard pairs.map (·.theory) = [.strict, .strict, .strict, .strict, .relaxed, .relaxed, .relaxed]
#guard !file.contains '?' ∧ pairs.all fun w => match w.bound with | .units n _ _ => n < 9 | _ => false

-- A row that is proved names a proof, and it rests on no axiom but those of Lean.
run_cmd for w in rewritings do
  if let .proved theorems := w.mark then
    if theorems.isEmpty then throwError "a proved row names no theorem: {w.left}"
    for name in theorems do
      for used in ← liftCoreM (collectAxioms name) do
        unless [``propext, ``Classical.choice, ``Quot.sound].contains used do throwError "{name} rests on {used}"

run_cmd unless file = include_str "../../rewritings.json" do
  throwError "proofs/rewritings.json is not the table: write it again, as the top of this file says"

end NormalForm.Core.Rounding.Rewritings
