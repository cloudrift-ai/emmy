import NormalForm.Core.NestedFold
import NormalForm.Core.ShareExamples

/-!
# Kernels with a state

A cell is written with the place that it has in its buffer, and every loop that starts below 0 is counted from 0. A buffer that
no kernel stores is `N` with its number. Its cell 0 is the seed. A kernel that stores step `i` in `O[i]` has no cell for the
seed. There the seed is written `O[seed 0]`, and `O[1 before i]` is the cell before `O[i]`, or the seed where there is none.
-/

namespace NormalForm.Core.Examples

open NormalForm.Examples Stmt

/-- The sizes of the buffers of the kernel, which stores every cell of an output. -/
def _root_.NormalForm.Core.Folded.sizes (D : Folded) (b : Buffer) : List ℤ :=
  let places := ((D.table.map Prod.fst).filter fun c => c.buffer = b ∧ c ∉ D.seeds).map (·.place)
  (List.range ((places.map List.length).headD 0)).map fun i => (places.map (·.getD i 0)).foldl max 0 + 1

/-- The form with states, where a value is loaded from a stored cell. -/
def states (K : Kernel) : Option (List String) := do
  match ← (folded [plain, boxed]).read (NormalForm.table K) with
  | .inr _ => none
  | .inl D =>
    let lines (nests : List Stored) := showLines nests (showCell ["A", "B", "O"] 99 D.moved D.seeds D.sizes) D.sizes 0
    some <| match D.form with
      | .inl J => lines J.all J.body
      | .inr F => (F.names ++ F.cells).flatMap fun N => lines [N] (Joined.insert 0 (N.whole.2.1.keys.map (·, 0)) .done)

/-- `s = B[0]`, and then `s = step t s A[t]` for `t < 4`. After step `t`, the cells `stored t` hold `s`. The cells `first`
hold the seed. -/
def steps (step : ℕ → Expr Name → Expr Name → Expr Name) (size : ℕ) (stored : ℕ → List Index) (first : List Index := []) : Kernel :=
  let trip (t : ℕ) := [load (2 * t + 1) 0 [.lit t], assign (2 * t + 2) (step t (v (2 * t)) (v (2 * t + 1)))]
  kernel [4] [1] [size] <| load 0 1 [0] :: first.map (fun i => write 2 [i] (v 0)) ++
    (List.range 4).flatMap fun t => trip t ++ (stored t).map fun i => write 2 [i] (v (2 * t + 2))

/-- Every state is stored. -/
def each (step : ℕ → Expr Name → Expr Name → Expr Name) := steps step 4 fun t => [.lit t]
/-- Only the last one is. -/
def last (step : Expr Name → Expr Name → Expr Name) := steps (fun _ => step) 1 fun t => if t = 3 then [0] else []

def expStep (s x : Expr Name) : Expr Name := .call .exp (s + x)
def twoStages (s x : Expr Name) : Expr Name := .call .exp (.call .sin (s + x) * x)

/-- The seed is stored too, ahead of the states. -/
def withSeed (step : Expr Name → Expr Name → Expr Name) := steps (fun _ => step) 5 (fun t => [.lit (t + 1)]) [0]

#guard ∀ K ∈ [each fun _ => expStep, withSeed expStep, last twoStages, running, copied], K.WellFormed

-- The buffer has a cell for the seed.
#guard states (withSeed expStep) = some ["for i in 0..1:", "  O[i] = B[0]", "for i in 0..4:", "  O[1+i] = exp((A[i] + O[i]))"]
-- It has none, and the first step loads the seed.
#guard states (each fun _ => expStep) = some ["for i in 0..1:", "  O[seed i] = B[0]",
  "for i in 0..4:", "  O[i] = exp((A[i] + O[1 before i]))"]
-- A running sum: the earlier cell is a part of the sum.
#guard states running = some ["for i in 0..1:", "  O[seed i] = 0", "for i in 0..3:", "  O[i] = (O[1 before i] + A[i] * B[i])"]
-- A step with a gate.
#guard states (each fun _ s x => x * s + x) =
  some ["for i in 0..1:", "  O[seed i] = B[0]", "for i in 0..4:", "  O[i] = (A[i] + A[i] * O[1 before i])"]
-- A value that the step reads twice is computed once in each trip.
#guard states (each fun _ s x => expStep s x * expStep s x + expStep s x) = some ["for i in 0..1:", "  O[seed i] = B[0]",
  "for i in 0..4:", "  N3[i] = exp((A[i] + O[1 before i]))", "  O[i] = (N3[i] + N3[i]^2)"]
-- A step that is another one from trip 2 on: two loops over one buffer.
#guard states (each fun t s x => if t < 2 then expStep s x else .call .sin (s * x)) = some [
  "for i in 0..1:", "  O[i] = exp((A[0] + B[0]))", "for i in 0..1:", "  O[1+i] = exp((A[1] + O[0]))",
  "for i in 1..3:", "  O[1+i] = sin(A[1+i] * O[i])"]
-- No cell holds the states, so they get a buffer. A step of two stages is cut where the seed is a leaf.
#guard states (last twoStages) = some ["for i in 0..1:", "  N3[i] = B[0]", "for i in 0..4:",
  "  N3[1+i] = exp(A[i] * sin((A[i] + N3[i])))", "for i in 0..1:", "  O[i] = N3[4]"]
-- A stored cell is the name of its value: here the second output is a part of the first.
#guard states copied = some ["for i in 0..3:", "  for j in 0..1:", "    O[i, j] = A[i] * B[i]",
  "  for j in 0..1:", "    O[i, 1+j] = (A[i] + O[i, 0])"]
-- The states run down, so the seed is past the last cell. Loops run up, and the two nests stand apart.
#guard states (steps (fun _ => expStep) 4 fun t => [.lit (3 - t)]) =
  some ["for i in 0..1:", "  O[seed i] = B[0]", "for i in 0..4:", "  O[i] = exp((A[3+-1i] + O[1 after i]))"]
-- Refused: a literal factor is spread over the sum, so no earlier cell is there.
#guard states (each fun _ s x => .lit (1 / 2) * s + x) = none

end NormalForm.Core.Examples
