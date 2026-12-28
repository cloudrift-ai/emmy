import NormalForm.Core.NestedFold
import NormalForm.Core.ShareExamples

/-!
# Kernels with a state

`O[-1]` is a seed, and no cell of the kernel. A buffer that no kernel stores is `N` with its number. A state whose first step is
not at cell 0 is moved there, and the first line says so.
-/

namespace NormalForm.Core.Examples

open NormalForm.Examples Stmt

/-- The form with states, where a value is loaded from a stored cell. -/
def states (K : Kernel) : Option (List String) := do
  match ← (folded [plain, boxed]).read (NormalForm.table K) with
  | .inr _ => none
  | .inl D =>
    let name (b : Buffer) : String := ["A", "B", "O"].getD b s!"N{b}"
    some <| (D.moved.filter (·.2.any (· ≠ 0))).map (fun m => s!"{name m.1} from {m.2}") ++ match D.form with
      | .inl J => linesOf J ["A", "B", "O"] 99
      | .inr F => (F.names ++ F.cells).map (textStored ["A", "B", "O"])

/-- `s = B[0]`, and then `s = step t s A[t]` for `t < 4`. After step `t`, the cells `stored t` hold `s`. -/
def steps (step : ℕ → Expr Name → Expr Name → Expr Name) (size : ℕ) (stored : ℕ → List Index) : Kernel := kernel [4] [1] [size] <|
  load 0 1 [0] :: (List.range 4).flatMap fun t => [load (2 * t + 1) 0 [.lit t], assign (2 * t + 2) (step t (v (2 * t)) (v (2 * t + 1)))] ++
    (stored t).map fun i => write 2 [i] (v (2 * t + 2))

/-- Every state is stored. -/
def each (step : ℕ → Expr Name → Expr Name → Expr Name) := steps step 4 fun t => [.lit t]
/-- Only the last one is. -/
def last (step : Expr Name → Expr Name → Expr Name) := steps (fun _ => step) 1 fun t => if t = 3 then [0] else []

def expStep (s x : Expr Name) : Expr Name := .call .exp (s + x)
def twoStages (s x : Expr Name) : Expr Name := .call .exp (.call .sin (s + x) * x)

#guard ∀ K ∈ [each fun _ => expStep, last twoStages, running, copied], K.WellFormed

-- The seed is one cell before the first step.
#guard states (each fun _ => expStep) = some ["for i in -1..0:", "  O[i] = B[0]", "for i in 0..4:", "  O[i] = exp((A[i] + O[-1+i]))"]
-- A running sum: the earlier cell is a part of the sum.
#guard states running = some ["for i in -1..0:", "  O[i] = 0", "for i in 0..3:", "  O[i] = (O[-1+i] + A[i] * B[i])"]
-- A step with a gate.
#guard states (each fun _ s x => x * s + x) =
  some ["for i in -1..0:", "  O[i] = B[0]", "for i in 0..4:", "  O[i] = (A[i] + A[i] * O[-1+i])"]
-- A value that the step reads twice is computed once in each trip.
#guard states (each fun _ s x => expStep s x * expStep s x + expStep s x) = some ["for i in -1..0:", "  O[i] = B[0]",
  "for i in 0..4:", "  N3[i] = exp((A[i] + O[-1+i]))", "  O[i] = (N3[i] + N3[i]^2)"]
-- A step that is another one from trip 2 on: two loops over one buffer.
#guard states (each fun t s x => if t < 2 then expStep s x else .call .sin (s * x)) = some ["O from [1]",
  "for i in -1..0:", "  O[i] = exp((A[0] + B[0]))", "for i in 0..1:", "  O[i] = exp((A[1] + O[-1]))",
  "for i in 1..3:", "  O[i] = sin(A[1+i] * O[-1+i])"]
-- No cell holds the states, so they get a buffer. A step of two stages is cut where the seed is a leaf.
#guard states (last twoStages) = some ["for i in -1..0:", "  N3[i] = B[0]", "for i in 0..4:",
  "  N3[i] = exp(A[i] * sin((A[i] + N3[-1+i])))", "for i in 0..1:", "  O[i] = N3[3]"]
-- A stored cell is the name of its value: here the second output is a part of the first.
#guard states copied = some ["O from [0, 1]", "for i in 0..3:", "  for j in -1..0:", "    O[i, j] = A[i] * B[i]",
  "  for j in 0..1:", "    O[i, j] = (A[i] + O[i, -1])"]
-- Refused: a literal factor is spread over the sum, so no earlier cell is there.
#guard states (each fun _ s x => .lit (1 / 2) * s + x) = none

end NormalForm.Core.Examples
