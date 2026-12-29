import NormalForm.Core.Text
import NormalForm.Core.WalkChoicesExamples

/-!
# Pairs of kernels with a choice, as a file

`proofs/choices.json` has the pairs of `Core/HashTestsExamples` on the arm that no run takes. This file writes it, in the grammar of the
compiler. The file says the type of each load.
-/
namespace NormalForm.Core.Ops.File
open Hash Text

/-- The loads by their buffer, with their types. -/
def loads : List (String × String) :=
  [("x", "i32"), ("y", "i32"), ("z", "f32"), ("a", "f32"), ("b", "f32"), ("c", "f32"), ("m", "bool"), ("h", "f16")]
/-- With `whole` a literal is a whole number. The one call is the rounding to a narrower type. -/
def saidExpr {α : Type} (whole : Bool) : (α → Said) → Expr α → Said :=
  ofExpr (if whole then fun q => (toString q, if q < 0 then 7 else 9) else literal) fun
    | .other 16, s => ("(f16)" ++ bound 8 s, 7)
    | _, _ => ("?", 9)
def saidGated (whole : Bool) : Gated → Said
  | .plain t => saidExpr whole (fun l => ((loads.map Prod.fst).getD l.buffer "?", 9)) t
  | .apply e parts => saidExpr whole (fun i => saidGated whole (parts i)) e
  -- `Gated.when`: a number as a test
  | .choose true .equal s (.plain (.lit 0)) b a =>
    (bound 1 (saidGated true s) ++ " ? " ++ bound 1 (saidGated whole a) ++ " : " ++ bound 1 (saidGated whole b), 0)
  | .choose w is s t a b =>
    let sign := match is with | .less => "<" | .most => "<=" | .equal => "=="
    (bound 4 (saidGated w s) ++ " " ++ sign ++ " " ++ bound 5 (saidGated w t) ++ " ? " ++ bound 1 (saidGated whole a) ++ " : " ++
      bound 1 (saidGated whole b), 0)

/-- **The file.** A kernel is the list of what its cells store. -/
def choices : String :=
  let kernel (K : List Gated) := array (K.map fun t => str (saidGated false t).1)
  let pair (why : String) (K L : List Gated) := object [("why", str why), ("kernels", array [kernel K, kernel L])]
  "{\n" ++ ",\n".intercalate [
    "  \"loads\": " ++ object (loads.map fun (name, type) => (name, str type)),
    lines "two_kernels" ((joinedBySet ++ joinedOtherwise).map fun (why, K, L) => pair why K L),
    lines "one_key" (oneAtOnce.map fun (why, s, t) => pair why [s] [t]),
    lines "one_when_written" (oneWritten.map fun (why, s, t) => pair why [s] [t]),
    lines "one_and_told_apart" (leftApart.map fun (why, s, t) => pair why [s] [t])] ++ "\n}\n"
-- The only `?` are those of the choices.
#guard !choices.contains "\"?" ∧ !choices.contains "(?"

end NormalForm.Core.Ops.File
