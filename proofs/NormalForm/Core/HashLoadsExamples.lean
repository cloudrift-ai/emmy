import NormalForm.Core.HashLoads
import NormalForm.Core.HashExamples

/-!
# Four kernels that load a buffer they store, in both readings

`X` is buffer 0. A buffer that is stored and loaded stands under the inputs and under the outputs.
-/

namespace NormalForm.Core.Hash

/-- The cells that depend on no cell that depends on itself, after so many rounds. -/
def settled (T : Linked) : ℕ → List Cell
  | 0 => []
  | n + 1 => let l := settled T n
    (T.filter fun e => (leaves e.2).all fun c => (T.map Prod.fst).all fun d => c ≠ back d || d ∈ l).map Prod.fst
/-- The fingerprint of a table with links. None where a cell depends on itself. -/
def sign (T : Option Linked) : Option ℚ := T.bind fun T => let n := T.length
  if (settled T n).length ≠ n then none else
    some (T.map fun e => (mix 600 ((e.1.buffer : ℚ) :: e.1.place.map Int.cast ++ list (model.solve T n e.1)) : ℚ)).sum
inductive Answer | one | two | none deriving DecidableEq
/-- What two kernels are by value and in order: one computation, two, or not both in the theory. -/
def readings (K L : Kernel) : Answer × Answer :=
  let say (f : Kernel → Option Linked) := match sign (f K), sign (f L) with | some a, some b => if a = b then Answer.one else .two | _, _ => .none
  (say byValue, say inOrderOf)

/-- **1. The state** `S[t + 1] = exp(S[t] + X[t])` with its seed `S[0] = P[0]`: the first 4 trips of 512, with the trip `t` or `3 - t`. -/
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
#guard readings (state false) passed = (.one, .one)
-- Turned round, in order each trip reads what came in. By value the direction says nothing.
#guard readings (state false) (state true) = (.one, .two)

/-- **2. A reader nest** `O[i] = 2 * T[i]`, behind the nest that stores `T[i] = exp(X[i])` or ahead of it. -/
def reader (ahead : Bool) : Kernel := kernel [(0, [4]), (1, [4])] [(1, [4]), (2, [4])] do
  let store := loop 4 fun i => do emit (.write 1 [i] (.call .exp (← load 0 [i])))
  let read := loop 4 fun i => do emit (.write 2 [i] (2 * (← load 1 [i])))
  if ahead then do read; store else do store; read
#guard readings (reader false) (reader true) = (.one, .two)

/-- **3.** `B[3 - i] = B[0] + X[3 - i]`, and turned round. By value `B[0]` depends on itself. -/
def first (turned : Bool) : Kernel := kernel [(0, [4]), (1, [4])] [(1, [4])] do loop 4 fun i => do
  let i := if turned then i else .sub 3 i; emit (.write 1 [i] ((← load 1 [0]) + (← load 0 [i])))
#guard readings (first false) (first true) = (.none, .two)

/-- **4. An update in place** `B[i] = B[i] + X[i]`, and turned round. In order each trip reads what came in, from either end. -/
def update (turned : Bool) : Kernel := kernel [(0, [4]), (1, [4])] [(1, [4])] do loop 4 fun i => do
  let i := if turned then .sub 3 i else i; emit (.write 1 [i] ((← load 1 [i]) + (← load 0 [i])))
#guard readings (update false) (update true) = (.none, .one)

-- **Where every store is ahead of the loads of its cell, the two readings are one table.** They differ where a load is ahead.
#guard [state false, passed, reader false, state true, reader true].map (fun K => decide (byValue K = inOrderOf K)) =
  [true, true, true, false, false]

end NormalForm.Core.Hash
