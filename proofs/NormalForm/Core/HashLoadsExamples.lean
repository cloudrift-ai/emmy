import NormalForm.Core.HashLoads
import NormalForm.Core.HashNestsExamples

/-!
# Kernels that load a buffer they store

`X` is buffer 0. A buffer that is stored and loaded stands under the inputs and under the outputs.
-/

namespace NormalForm.Core.Hash

/-- The cells that the term of `c` leads to along loads, wherever the stores stand. -/
def reach (T : Linked) (c : Cell) : List Cell :=
  let next c := (T.filter (·.1 = c)).flatMap fun e => (T.map Prod.fst).filter fun d => came d ∈ leaves e.2 ∨ back d ∈ leaves e.2
  (fun l => (l ++ l.flatMap next).dedup)^[T.length] (next c)
/-- The cells on a cycle. -/
def cyclic (T : Linked) (c : Cell) : Bool := c ∈ reach T c
/-- Those and the cells that lead to a cycle: `Endless`, computed. -/
def endless (T : Linked) (c : Cell) : Bool := cyclic T c || (reach T c).any (cyclic T)
def cleaned (K : Kernel) : Linked := ((marks K).getD []).map fun e => (e.1, Statement.term (spell e.2))
/-- The table of a kernel under the rule, or with other cells read in order. -/
def tab (K : Kernel) (C : Linked → Cell → Bool := endless) : List (Cell × Tree) := written (C (cleaned K)) ((marks K).getD [])
/-- Which stored cells the rule reads in order, or which are on a cycle. -/
def readInOrder (K : Kernel) (C : Linked → Cell → Bool := endless) : List Cell := let T := cleaned K; (T.map Prod.fst).filter (C T)
/-- `Ahead`, as a test. -/
def ahead (T : Linked) : Bool := let l := T.map Prod.fst
  T.all fun e => (leaves e.2).all fun k => (k.buffer : ℕ) % 2 = 0 ∨ ⟨((k.buffer : ℕ) / 2 : ℕ), k.place⟩ ∈ l.take (l.idxOf e.1)

/-- **The state** `S[t + 1] = exp(S[t] + X[t])` with its seed `S[0] = P[0]`, up or down: the first 4 trips of 512. -/
def state (turned : Bool) : Kernel := kernel [(0, [512]), (1, [1]), (2, [513])] [(2, [513])] do
  loop 1 fun i => do emit (.write 2 [i] (← load 1 [i]))
  loop 512 (range := some (.lit 4)) fun t => do
    let t := if turned then .sub 3 t else t
    emit (.write 2 [.add t 1] (.call .exp ((← load 2 [t]) + (← load 0 [t]))))
/-- The same with the value passed on, trip after trip. -/
def passed : Kernel := kernel [(0, [512]), (1, [1])] [(2, [513])] do
  let seed ← load 1 [0]; emit (.write 2 [0] seed)
  discard <| (List.range 4).foldlM (init := seed) fun s t => do
    let v ← give (.assign · (.call .exp (s + (← load 0 [.lit t])))); emit (.write 2 [.lit (t + 1)] v); return v
#guard tab (state false) = NormalForm.table passed ∧ tab (state true) = NormalForm.table passed ∧ readInOrder (state true) = []

/-- **A reader nest** `O[i] = 2 * T[i]`, behind the nest that stores `T[i] = exp(X[i])` or ahead of it. -/
def reader (ahead : Bool) : Kernel := kernel [(0, [4]), (1, [4])] [(1, [4]), (2, [4])] do
  let store := loop 4 fun i => do emit (.write 1 [i] (.call .exp (← load 0 [i])))
  let read := loop 4 fun i => do emit (.write 2 [i] (2 * (← load 1 [i])))
  if ahead then do read; store else do store; read
#guard tab (reader false) = tab (reader true) ∧ (tab (reader true)).length = 8 ∧ readInOrder (reader true) = []

/-- `B[i] = B[i] + X[i]`, up or down, and the same into another buffer. -/
def update (turned : Bool) : Kernel := kernel [(0, [4]), (1, [4])] [(1, [4])] do loop 4 fun i => do
  let i := if turned then .sub 3 i else i; emit (.write 1 [i] ((← load 1 [i]) + (← load 0 [i])))
#guard tab (update false) = tab (update true) ∧ readInOrder (update false) = (List.range 4).map fun i => ⟨1, [i]⟩

/-- `B[3 - i] = B[0] + X[3 - i]`, and turned round. -/
def first (turned : Bool) : Kernel := kernel [(0, [4]), (1, [4])] [(1, [4])] do loop 4 fun i => do
  let i := if turned then i else .sub 3 i; emit (.write 1 [i] ((← load 1 [0]) + (← load 0 [i])))
/-- The number of a sum of loads, where `X` is 1, 8, 15, 22 and all else is 1000. -/
def number : Term → ℚ
  | .lit q => q
  | .leaf c => if c.buffer = 0 then 1 + 7 * (c.place.headD 0 : ℤ) else 1000
  | .add x y => number x + number y
  | .mul x y => number x * number y
  | _ => 0
def numbersOf (T : List (Cell × Tree)) : List ℚ := T.map fun e => number (Statement.term e.2)
#guard numbersOf (tab (first false)) = [1001, 1008, 1015, 1022] ∧ numbersOf (tab (first true)) = [1001, 1009, 1016, 1023]

/-- `B[0] = B[1] + X[0]`, and then `B[1] = B[0] + X[1]`: the old `B[1]` and the new `B[0]`. -/
def two' : Kernel := kernel [(0, [4]), (1, [2])] [(1, [2])] do
  emit (.write 1 [0] ((← load 1 [1]) + (← load 0 [0]))); emit (.write 1 [1] ((← load 1 [0]) + (← load 0 [1])))
#guard numbersOf (tab two') = [1001, 1009]

/-- **A value loaded back or passed on.** `E[0] = A[0]; A[0] = C[0] + X[0]; C[0] = 2 * A[0]`, and the same with the value of `A[0]` in `C[0]`.
The rule gives them one table. With only the cells on a cycle read in order they have two. -/
def handed (pass : Bool) : Kernel := kernel [(0, [4]), (1, [1]), (2, [1])] [(1, [1]), (2, [1]), (3, [1])] do
  emit (.write 3 [0] (← load 1 [0])); let v ← give (.assign · ((← load 2 [0]) + (← load 0 [0]))); emit (.write 1 [0] v)
  emit (.write 2 [0] (2 * (← if pass then pure v else load 1 [0])))
#guard tab (handed false) = tab (handed true) ∧ readInOrder (handed false) = readInOrder (handed true) ∧ tab (handed false) cyclic ≠ tab (handed true) cyclic

/-- **Not covered: loads that cancel only after a value is passed on.** `A[0] = C[0] + X[0]; E[0] = A[0]; C[0] = A[0] - E[0]`, and the same with
`A[0]` for `E[0]`. -/
def cancels (pass : Bool) : Kernel := kernel [(0, [4]), (1, [1]), (2, [1]), (3, [1])] [(1, [1]), (2, [1]), (3, [1])] do
  emit (.write 1 [0] ((← load 2 [0]) + (← load 0 [0]))); emit (.write 3 [0] (← load 1 [0]))
  emit (.write 2 [0] ((← load 1 [0]) + (.neg (← load (if pass then 1 else 3) [0]))))
#guard tab (cancels false) ≠ tab (cancels true) ∧ (readInOrder (cancels false)).length = 3 ∧ readInOrder (cancels true) = []

#guard [state false, state true, reader true, update true, first false, first true, two', handed false, handed true, cancels false, cancels true].all fun K =>
  cleaned K ≠ [] ∧ ahead (cleaned K)

/-- **A cycle at the first step:** `s[t, i] = sum over k of X[i, k] * s[max(t - 1, 0), k]`. The steps after it run up or down, and the cells of
the first step up or down. With `read`, a nest `O[i] = s[3, i]` stands behind the state or ahead of it. -/
def rows (steps cells : Bool) (read : Option Bool := none) : Kernel :=
    kernel [(0, [2, 2]), (1, [4, 2])] ((1, [4, 2]) :: if read.isSome then [(2, [2])] else []) do
  let row (t i : Index) := do emit (.write 1 [t, i] (← reduce .add 2 fun k => do return (← load 0 [i, k]) * (← load 1 [.max (.sub t 1) 0, k])))
  let last := loop 2 fun i => do emit (.write 2 [i] (← load 1 [3, i]))
  if read = some true then last
  loop 2 fun i => row 0 (if cells then .sub 1 i else i)
  loop 3 fun t => loop 2 fun i => row (if steps then .sub 3 t else .add t 1) i
  if read = some false then last
-- Two cells are on the cycle, and all 8 are read in order.
#guard readInOrder (rows false false) cyclic = [⟨1, [0, 0]⟩, ⟨1, [0, 1]⟩] ∧ (readInOrder (rows false false)).length = 8
-- **Where each load stands behind its store the wide rule changes no value.**
#guard tab (rows false false) = tab (rows false false) cyclic ∧ tab (rows false false (some false)) = tab (rows false false (some false)) cyclic
-- **The cost.** The steps turned round, or the last step read ahead of the state, are other kernels. Read by value they are the same.
#guard tab (rows false false) ≠ tab (rows true false) ∧ tab (rows false false) cyclic = tab (rows true false) cyclic
#guard tab (rows false false (some false)) ≠ tab (rows false false (some true)) ∧
  tab (rows false false (some false)) cyclic = tab (rows false false (some true)) cyclic
#guard tab (rows false false) ≠ tab (rows false true)

/-! ### A few trips -/

/-- `few` of a table: the first two trips of a loop, and the last two where its range is a number. -/
def fewOf (T : List (Cell × Tree)) : ℚ := shrunk model 2 marked
  (fun c v => (mix 600 ((c.buffer : ℚ) :: c.place.map Int.cast ++ list v) : ℚ)) [plain, boxed, clamps] T
/-- The table in which a load of a stored cell stays a load, with a value that belongs to the buffer and the cell. -/
def asLoads (K : Kernel) : List (Cell × Tree) := inOrder (link (fun _ => false) (cleaned K))

/-- `S[t + 1] = exp(S[t] + X[t])` over 8 steps, and `O[0] = S[8]`, loaded back or passed on. -/
def lastOf (pass : Bool) : Kernel := kernel [(0, [8]), (1, [1]), (2, [9])] [(2, [9]), (3, [1])] do
  let seed ← load 1 [0]; emit (.write 2 [0] seed)
  let s ← (List.range 8).foldlM (init := seed) fun s t => do
    let v ← give (.assign · (.call .exp (s + (← load 0 [.lit t])))); emit (.write 2 [.lit (t + 1)] v); return v
  emit (.write 3 [0] (← if pass then pure s else load 2 [8]))
-- **A stored value on demand keeps one fingerprint for both, and a value for the load does not.** But all 10
-- cells are computations of their own, with no loop over them, so every step runs.
#guard fewOf (tab (lastOf false)) = fewOf (tab (lastOf true)) ∧ fewOf (asLoads (lastOf false)) ≠ fewOf (asLoads (lastOf true)) ∧
  (parts (tab (lastOf false))).length = 10
/-- `P[i] = exp(X[i])` over 12 cells and `O[0] = sum of P[i]`, loaded back or computed again. Here a loop is there, and few trips run. -/
def total (pass : Bool) : Kernel := kernel [(0, [12]), (1, [12])] [(1, [12]), (2, [1])] do
  loop 12 fun i => do emit (.write 1 [i] (.call .exp (← load 0 [i])))
  loop 1 fun o => do emit (.write 2 [o] (← reduce .add 12 fun i => if pass then return .call .exp (← load 0 [i]) else load 1 [i]))
#guard tab (total false) = tab (total true) ∧ (parts (tab (total false))).length = 2 ∧
  fewOf (asLoads (total false)) ≠ fewOf (asLoads (total true))

end NormalForm.Core.Hash
