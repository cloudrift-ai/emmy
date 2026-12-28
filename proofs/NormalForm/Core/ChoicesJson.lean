import NormalForm.Core.OpsJson
import NormalForm.Core.WalkChoicesExamples

/-!
# Pairs of kernels with a choice, as a file

`proofs/choices.json` has the pairs of `Core/HashTestsExamples` on the arm that no run takes. This file writes it, in the grammar of the
compiler, and `Core/OpsFile` holds the two together. `x` and `y` are loads that hold whole numbers, and `a`, `b`, `c` and `z` loads of floats.
-/
namespace NormalForm.Core.Ops.File
open Hash

/-- With `whole` a literal is a whole number. -/
def saidExpr {α : Type} (whole : Bool) (f : α → Said) : Expr α → Said
  | .lit q => if whole then (toString q, if q < 0 then 7 else 9) else literal q
  | .leaf v => f v
  | .add s t => between "+" 5 (saidExpr whole f s) (saidExpr whole f t)
  | .mul s t => between "*" 6 (saidExpr whole f s) (saidExpr whole f t)
  | .sub s t => between "-" 5 (saidExpr whole f s) (saidExpr whole f t)
  | .max s t => callOf "maximum" [saidExpr whole f s, saidExpr whole f t]
  | _ => ("?", 9)
def saidGated (whole : Bool) : Gated → Said
  | .plain t => saidExpr whole (fun l => (["x", "y", "z", "a", "b", "c"].getD l.buffer "?", 9)) t
  | .apply e parts => saidExpr whole (fun i => saidGated whole (parts i)) e
  | .choose w is s t a b =>
    let sign := match is with | .less => "<" | .most => "<=" | .equal => "=="
    (bound 4 (saidGated w s) ++ " " ++ sign ++ " " ++ bound 5 (saidGated w t) ++ " ? " ++ bound 1 (saidGated whole a) ++ " : " ++
      bound 1 (saidGated whole b), 0)

/-- **The file.** A kernel is the list of what its cells store. -/
def choices : String :=
  let kernel (K : List Gated) := array (K.map fun t => str (saidGated false t).1)
  let pair (why : String) (K L : List Gated) := object [("why", str why), ("kernels", array [kernel K, kernel L])]
  "{\n" ++ ",\n".intercalate [
    lines "two_kernels" ((joinedBySet ++ joinedOtherwise).map fun (why, K, L) => pair why K L),
    lines "one_key" (oneAtOnce.map fun (why, s, t) => pair why [s] [t]),
    lines "one_when_written" (oneWritten.map fun (why, s, t) => pair why [s] [t]),
    lines "one_and_told_apart" (leftApart.map fun (why, s, t) => pair why [s] [t])] ++ "\n}\n"

end NormalForm.Core.Ops.File
