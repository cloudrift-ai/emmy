import NormalForm.Core.NamesExamples
import NormalForm.Core.NestedShare

/-!
# Kernels with shared loops

As text a loop is a line with its body below it, a statement is a line, and `<-` folds one more operand into what is there.
A name is `N` with the number of its buffer, and a reduction that has no other name is `s` with its own.
-/

namespace NormalForm.Core.Examples

open NormalForm.Examples Stmt

/-! ### As text -/

def showRat (q : ℚ) : String := if q.den = 1 then toString q.num else s!"{q.num}/{q.den}"

mutual
/-- An expression on one line. -/
def showBody (name : Buffer → String) : {n : ℕ} → Body n → String
  | _, .cell b place => name b ++ (if place = [] ∨ (name b).startsWith "s" then "" else s!"[{", ".intercalate (place.map textClamp)}]")
  | _, .apply h groups =>
    let parts := showGroups name groups
    match h with
    | .sum cs c =>
      let terms := (cs.zip parts).map fun (q, t) => if q = 1 then t else s!"{showRat q} * {t}"
      let terms := terms ++ if c = 0 ∧ terms ≠ [] then [] else [showRat c]
      if terms.length = 1 then terms.headD "" else s!"({" + ".intercalate terms})"
    | .product => " * ".intercalate parts
    | .divide => " / ".intercalate parts
    | .maximum => s!"maximum({", ".intercalate parts})"
    | .call f => s!"{((reprStr f).splitOn ".").getLastD ""}({", ".intercalate parts})"
def showGroups (name : Buffer → String) : {n : ℕ} → Groups n → List String
  | _, .none => []
  | _, .more l rest => showLoops name l :: showGroups name rest
def showLoops (name : Buffer → String) : {n : ℕ} → Loops n → String
  | _, .one b => showBody name b
  | _, .loop c l => s!"{showLoops name l}^{textClamp c}"
end

/-- The first line of each loop. -/
def showEnds : {n : ℕ} → Ends n → List String
  | 0, _ => []
  | n + 1, (outer, s, t) => showEnds outer ++ [s!"for {loop n} in {textClamp s}..{textClamp t}:"]

/-- The lines of a statement, or of a loop: its first line is that of any nest in it. -/
def showLines (nests : List Stored) (name : Buffer → String) (d : ℕ) : NormalForm.Body (Key × ℕ) ℕ → List String
  | .done => []
  | .store a rest => (nests[a]?.map fun N =>
      let cell := showBody name (.cell N.buffer (((loopIndices N.loops).drop N.extra).map (↑)) : Body N.loops)
      let what := showBody name N.whole.2.2
      "".pushn ' ' (2 * d) ++ match N.body.fold? with
        | some (h, _) => s!"{cell} <- {match h with | .sum .. => "add" | .product => "multiply" | _ => "maximum"}({cell}, {what})"
        | none => s!"{cell} = {what}").toList ++ showLines nests name d rest
  | .loop _ inside rest =>
    let head := (inside.nests.head?.bind (nests[·.2]?)).bind fun N => (showEnds N.whole.2.1)[d]?
    ("".pushn ' ' (2 * d) ++ head.getD "?") :: showLines nests name (d + 1) inside ++ showLines nests name d rest

/-- A form as text. The buffers in `inputs` have their names, `named` those of the form with names. -/
def linesOf (J : Joined) (inputs : List String) (named : ℕ) : List String :=
  showLines J.all (fun b => inputs.getD b (if b < inputs.length + named then s!"N{b}" else s!"s{b}")) 0 J.body

/-- The form with shared loops, or none where the nests stay apart. -/
def shared (K : Kernel) : Option (List String) := do
  let T := NormalForm.table K
  match ← (joined [plain, boxed]).read T with
  | .inl J => some (linesOf J ["A", "B", "O"] (naming [plain, boxed] T).named.length)
  | .inr _ => none

/-- `O[i, j] = B[j] * (sum over k <= i of A[i, k])`. Row 0 has a sum of one operand, and is a trip like the others. -/
def rows := kernel [3, 3] [2] [3, 2] [.loop 0 3 none [.loop 1 2 none [.loop 2 3 (some (a 0 + 1)) [load 0 0 [a 0, a 2],
  accum 1 .add (v 0) [2]], load 2 1 [a 1], write 2 [a 0, a 1] (v 1 * v 2)]]]
#guard shared rows = some ["for i in 0..3:", "  for j in 0..1+i:", "    N3[i] <- add(N3[i], A[i, j])", "  for j in 0..2:",
  "    O[i, j] = N3[i] * B[j]"]

/-- The same with `O[0, j] = B[j]`. That is no sum of one operand, so row 0 stays apart. -/
def otherRow := kernel [3, 3] [2] [3, 2] [.loop 0 2 none [load 0 1 [a 0], write 2 [0, a 0] (v 0)], .loop 1 2 none [.loop 2 2 none [
  .loop 3 3 (some (a 1 + 2)) [load 1 0 [a 1 + 1, a 3], accum 2 .add (v 1) [3]], load 3 1 [a 2], write 2 [a 1 + 1, a 2] (v 2 * v 3)]]]
#guard shared otherRow = some ["for i in 1..3:", "  for j in 0..1+i:", "    N3[i] <- add(N3[i], A[i, j])", "  for j in 0..2:",
  "    O[i, j] = N3[i] * B[j]", "for i in 0..1:", "  for j in 0..2:", "    O[i, j] = B[j]"]

/-- `O[i, 0] = P i + A[i]`, `O[i, 1] = P (3 - i) + B[i]` and `O[i, 2] = A[i] + B[i]`, where `P` is the product. The second loads
later trips, so it is behind the loop of `P`. The third loads none and could share with either: it is as early as it may. -/
def mirrored := kernel [4] [4] [4, 3] [.loop 0 4 none [load 0 0 [a 0], load 1 1 [a 0], load 2 0 [3 - a 0], load 3 1 [3 - a 0],
  write 2 [a 0, 0] (v 0 * v 1 + v 0), write 2 [a 0, 1] (v 2 * v 3 + v 1), write 2 [a 0, 2] (v 0 + v 1)]]
#guard shared mirrored = some ["for i in 0..4:", "  N3[i] = A[i] * B[i]", "  for j in 2..3:", "    O[i, j] = (A[i] + B[i])",
  "  for j in 0..1:", "    O[i, j] = (A[i] + N3[i])", "for i in 0..4:", "  for j in 1..2:", "    O[i, j] = (B[i] + N3[3+-1i])"]

/-- `O[i, j] = E i j / (sum over k of E i k)`, where `E` is `exp A`. The sum shares the loop of the store of `E`. -/
def share := kernel [3, 2] [] [3, 2] [.loop 0 3 none [.loop 1 2 none [load 0 0 [a 0, a 1], accum 1 .add (.call .exp (v 0)) [1]],
  .loop 2 2 none [load 2 0 [a 0, a 2], write 2 [a 0, a 2] (.div (.call .exp (v 2)) (v 1))]]]
#guard shared share = some ["for i in 0..3:", "  for j in 0..2:", "    N4[i, j] = exp(A[i, j])", "    N3[i] <- add(N3[i], N4[i, j])",
  "  for j in 0..2:", "    O[i, j] = N4[i, j] / N3[i]"]

/-- `O[i, j] = E * E + E` with `E = exp (A[j, i] * B[j])`. **Where the order of a name does badly:** it is that of `A`, and the
store of `O` has the other. -/
def turned := kernel [2, 3] [2] [3, 2] [.loop 0 3 none [.loop 1 2 none [load 0 0 [a 1, a 0], load 1 1 [a 1],
  assign 2 (.call .exp (v 0 * v 1)), write 2 [a 0, a 1] (v 2 * v 2 + v 2)]]]
#guard shared turned = some ["for i in 0..2:", "  for j in 0..3:", "    N3[i, j] = exp(A[i, j] * B[i])", "for i in 0..3:",
  "  for j in 0..2:", "    O[i, j] = (N3[j, i]^2 + N3[j, i])"]

/-- `O[i] = A[i] * .. * A[3]` for `i < 2`, and `O[i] = A[i]` from 2 on. The nest of the products is right at `O[3]` too, and not
at `O[2]`. The cell stays: it leaves its nest only with all the others. -/
def ends := kernel [5] [] [5] [load 0 0 [0], load 1 0 [1], load 2 0 [2], load 3 0 [3], write 2 [0] (v 0 * v 1 * v 2 * v 3),
  write 2 [1] (v 1 * v 2 * v 3), .loop 0 3 none [load 4 0 [a 0 + 2], write 2 [a 0 + 2] (v 4)]]
#guard shared ends = some ["for i in 2..5:", "  O[i] = A[i]", "for i in 0..2:", "  for j in 0..4+-1i:", "    s4 <- multiply(s4, A[i+j])",
  "  O[i] = s4"]

#guard ∀ K ∈ [ends, rows, otherRow, mirrored, share, turned], K.WellFormed

end NormalForm.Core.Examples
