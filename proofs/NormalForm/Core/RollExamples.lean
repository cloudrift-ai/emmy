import NormalForm.Core.RepeatsExamples
import NormalForm.Core.Roll

/-!
# Copies that roll, and copies that do not

`X` is buffer 0, `P` holds the seed, and the state is `S`, buffer 2. A rolled body is run by writing its loads out.
-/

namespace NormalForm.Core.Roll
open Hash Walk

def told (T : Linked) : List (Cell × Tree) := Hash.written (fun _ => false) T

/-! ### Copies as statements -/

/-- `O[at_ i] = f i X[at_ i]` for `i` below `n`, each a statement. -/
def out (n : ℕ) (f : ℕ → Expr Name → Expr Name) (at_ : ℕ → ℕ := id) : Kernel := kernel [(0, [16])] [(3, [16])] do
  for i in List.range n do emit (.write 3 [.lit (at_ i)] (f i (← load 0 [.lit (at_ i)])))
/-- The loop over `n` copies from `start`, with `cells` copies in each trip. -/
def expLoop (start n : ℕ) (cells : List ℤ := [0]) (stride : ℤ := 1) : Linked :=
  loop cells (fun t x => walked ⟨3, [start + x]⟩ [stride] t) (fun t (c : Cell) => walked c [stride] t)
    (fun x => .call .exp (.leaf (came ⟨0, [start + x]⟩))) (List.range n)
def sinAt (i : ℤ) : Linked := [(⟨3, [i]⟩, .call .sin (.leaf (came ⟨0, [i]⟩)))]
def but (k : ℕ) (i : ℕ) (x : Expr Name) : Expr Name := .call (if i = k then .sin else .exp) x
-- **They roll.** So does a grid of 2 by 3, whose inner loop is in the step of the outer one.
#guard told (expLoop 0 6) = NormalForm.table (out 6 (but 9)) ∧ told (expLoop 0 2 [0, 1, 2] 3) = NormalForm.table (out 6 (but 9))
-- **An end that differs** is no part of the loop. **One in the middle** leaves two loops.
#guard told (expLoop 1 4 ++ sinAt 0) = NormalForm.table (out 5 (but 0)) ∧ told (expLoop 0 5) ≠ NormalForm.table (out 5 (but 2))
#guard told (expLoop 0 2 ++ sinAt 2 ++ expLoop 3 2) = NormalForm.table (out 5 (but 2))
-- **Two strides:** the copies are at 0, 1 and 3.
#guard told (expLoop 0 3) ≠ NormalForm.table (out 3 (but 9) fun i => i + i / 2)
-- **A test on a loaded value** in one copy: the four are one computation where it holds, and not in the other run.
#guard [true, false].map (fun t => decide (told (expLoop 0 4) = NormalForm.table (out 4 (but (if t then 9 else 2))))) = [true, false]

/-! ### Copies as operands -/

/-- `O[0] = exp((A[0] + ... + A[7]) / 8)`, as a loop or written out. -/
def mean (rolled : Bool) : Kernel := kernel [(0, [8])] [(3, [1])] do
  let sum ← if rolled then reduce .add 8 fun i => load 0 [i] else (List.range 8).foldlM (fun v k => return v + (← load 0 [.lit k])) 0
  emit (.write 3 [0] (.call .exp (.lit (1 / 8) * sum)))
/-- The sum of each as it is written: one operand for each trip of a loop, or eight. -/
def asWritten (rolled : Bool) : Node := .apply .sum 0 <| if rolled then
    [.many 1 (.count 0 { sum := (8 : ℤ) }) (.many 1 .here (.cell 0 (.place 1 [{ sum := ((0 : ℤ), (1 : ℤ)) }])))]
  else (List.range 8).map fun k => .many 1 .here (.cell 0 (.place 0 [{ sum := (k : ℤ) }]))
-- One table, and as they are written the walk refuses the pair.
#guard NormalForm.table (mean true) = NormalForm.table (mean false) ∧ matchings every (asWritten true) (asWritten false) = []
/-- The copies among operands that load `A[i]` for the `i` of `l`: where they start, the stride, and how many. -/
def walks (l : List ℤ) : List (ℤ × ℤ × ℕ) := l.flatMap fun a => (l.filter (a < ·)).map fun b =>
  (a, b - a, ((List.range (l.length + 1)).takeWhile fun k : ℕ => a + k * (b - a) ∈ l).length)
/-- The fingerprint of the copies: that of the sum of what they load. -/
def markOf (r : ℤ × ℤ × ℕ) : ℤ := mix 700 (list (model.hash (((List.range r.2.2).map fun k : ℕ => Expr.leaf ⟨0, [r.1 + k * r.2.1]⟩).foldr .add (.lit 0))))
def pickedOf (l : List ℤ) : Option (ℤ × ℤ × ℕ) := pick (fun _ => 0) (·.2.2) markOf (fun r => [r.1, r.2.1]) (walks l)
-- **The smallest step:** one loop of eight, and not of four, in whatever order the operands stand.
#guard pickedOf [3, 1, 0, 2, 7, 5, 6, 4] = some (0, 1, 8) ∧ (0, 2, 4) ∈ walks [0, 1, 2, 3, 4, 5, 6, 7]
-- **Two loops that overlap:** `A[0], A[1], A[2]`, or `A[0], A[2], A[4]`. Both have three copies, so the fingerprint says which is taken. It
-- is one of the two, in whatever order the operands stand. Where both have one fingerprint, what is written says it.
#guard [(0, 1, 3), (0, 2, 3)].all (· ∈ walks [0, 1, 2, 4]) ∧ pickedOf [0, 1, 2, 4] ∈ [some (0, 1, 3), some (0, 2, 3)] ∧
  pickedOf [4, 1, 0, 2] = pickedOf [0, 1, 2, 4]
#guard [[0, 1, 2, 4], [4, 1, 0, 2]].all fun l => pick (fun _ => 0) (·.2.2) (fun _ => 0) (fun r => [r.1, r.2.1]) (walks l) = some (0, 1, 3)
-- **The smallest start is not put first here.** Beside a copy at 0 the eight from 2 to 9 would be two loops over every second one.
#guard pickedOf [0, 2, 3, 4, 5, 6, 7, 8, 9] = some (2, 1, 8) ∧ (0, 2, 5) ∈ walks [0, 2, 3, 4, 5, 6, 7, 8, 9]

/-! ### Copies in a chain -/

/-- The state after `t` steps, at `x`. -/
def S (t : ℕ) (x : List ℤ) : Cell := ⟨2, t :: x⟩
def X (i : ℤ) (stride : ℤ := 1) : Expr (Arg (List ℤ)) := .leaf (.walk (came ⟨0, [i]⟩) [stride])
def s (x : List ℤ := []) : Expr (Arg (List ℤ)) := .leaf (.state x)
def P : Term := .leaf (came ⟨1, [0]⟩)
/-- A rolled body with one cell of state, and what it computes. -/
def roll (step : Expr (Arg (List ℤ))) (n : ℕ) (seed : Term := P) : Linked := rows S [[]] (fun _ => seed) (fun _ => step) (List.range n)
/-- The chain as written: `S[0] = P[0]`, and each step takes the result of the one before by its name. It loads `X[at_ t]`. -/
def chain (n : ℕ) (f : ℕ → Expr Name → Expr Name → Expr Name) (at_ : ℕ → ℕ := id) (read : Option ℕ := none) : Kernel :=
    kernel [(0, [16]), (1, [1])] [(2, [n + 1]), (3, [1])] do
  let seed ← load 1 [0]; emit (.write 2 [0] seed)
  discard <| (List.range n).foldlM (init := seed) fun v t => do
    let v ← give (.assign · (f t v (← load 0 [.lit (at_ t)]))); emit (.write 2 [.lit (t + 1)] v)
    if read = some (t + 1) then emit (.write 3 [0] (2 * v))
    return v
def expStep (_ : ℕ) (v x : Expr Name) : Expr Name := .call .exp (v + x)
def expRoll : Expr (Arg (List ℤ)) := .call .exp (.add s (X 0))

-- **It rolls,** at every size from 1.
#guard [1, 2, 5].all fun n => told (roll expRoll n) = NormalForm.table (chain n expStep)
-- **One step differs:** the third is a sine. The first two roll, and the four do not.
def odd (t : ℕ) (v x : Expr Name) : Expr Name := if t = 2 then .call .sin (v + x) else expStep t v x
#guard told (roll expRoll 4) ≠ NormalForm.table (chain 4 odd) ∧ told (roll expRoll 2) = NormalForm.table (chain 2 odd)
-- **Two strides:** the steps load `X[0]`, `X[1]` and `X[3]`. With one stride of 2 it rolls.
#guard told (roll expRoll 3) ≠ NormalForm.table (chain 3 expStep fun t => t + t / 2)
#guard told (roll (.call .exp (.add s (X 0 2))) 3) = NormalForm.table (chain 3 expStep (2 * ·))
-- **A result that something else reads,** here `O[0] = 2 * s` after step 2 of 4: a load of its cell.
#guard told (roll expRoll 4 ++ [(⟨3, [0]⟩, .mul (.lit 2) (.leaf (back (S 2 []))))]) = NormalForm.table (chain 4 expStep id (some 2))
/-- Two steps whose loads are arguments: `exp(a + b)` with `a, b` in the buffers 0 and 1, and `f(a + b)` with them in 2 and 3. -/
def called (f : Function) : List Walk.Names :=
  let K := kernel ((List.range 4).map (·, [1])) [(4, [1]), (5, [1])] do
    emit (.write 4 [0] (.call .exp ((← load 0 [0]) + (← load 1 [0])))); emit (.write 5 [0] (.call f ((← load 2 [0]) + (← load 3 [0]))))
  let b := bodies K; matchings every b[0]! b[1]!
-- **The walk gives the arguments,** in two ways where the step has a symmetry. The state is matched with the result before in one of them.
#guard called .exp = [[(0, 2), (1, 3)], [(0, 3), (1, 2)]] ∧ called .sin = []

/-! ### Prefix sums -/

/-- `S[i] = start + X[0] + ... + X[i - 1]` for `i` up to `n`, each from the start. -/
def prefixes (n : ℕ) (op : Expr Name → Expr Name → Expr Name) (start : ℚ) : Kernel := kernel [(0, [16])] [(2, [n + 1])] do
  for i in List.range (n + 1) do
    emit (.write 2 [.lit i] (← (List.range i).foldlM (fun v k => return op v (← load 0 [.lit k])) (.lit start)))
#guard [1, 4].all fun n => told (roll (.add s (X 0)) n (.lit 0)) = NormalForm.table (prefixes n .add 0) ∧
  told (roll (.mul s (X 0)) n (.lit 1)) = NormalForm.table (prefixes n .mul 1) ∧
  told (roll (.max s (X 0)) n (.lit maximumStart)) = NormalForm.table (prefixes n .max maximumStart)
-- **A multiple** at each step, `s = s / 2 + x`, is a state. In the table it is spread over the sum, and `φ` of `collected` is `v ↦ v / 2`.
#guard told (roll (.add (.mul (.lit (1 / 2)) s) (X 0)) 4 (.lit 0)) = NormalForm.table (prefixes 4 (fun v x => .lit (1 / 2) * v + x) 0)
-- Only a literal is spread. With a loaded factor, here `X[8 + t]`, the value of step 1 stands inside that of step 2.
#guard [.lit (1 / 2), X 8].map (fun q => match told (roll (.add (.mul q s) (X 0)) 2) with
  | [_, one, two] => decide (one.2 ∈ NormalForm.Core.places two.2)
  | _ => false) = [false, true]

/-! ### One step at a time, or two -/

-- **Two at a time** give every second value of the same chain.
#guard (told (roll (several 2 (fun _ => expRoll) 2 []) 2)).map (·.2) =
  ((told (roll expRoll 4)).filter fun e => (e.1.place.headD 0) % 2 = 0).map (·.2)

/-- The chains among calls, the innermost first. Each call has a function and the index that it loads. A chain is where it starts, how long
its step is, and how many steps it has. -/
def runs (w : List (Char × ℤ)) : List (ℕ × ℕ × ℕ) := (List.range w.length).flatMap fun i => (List.range w.length).filterMap fun p =>
  let block k := (w.drop (i + k * (p + 1))).take (p + 1)
  let trip (k : ℕ) := List.zipWith (fun (a b : Char × ℤ) => (a.1, a.2 + (k : ℤ) * (b.2 - a.2))) (block 0) (block 1)
  let n := ((List.range w.length).takeWhile fun k => block k = trip k ∧ (block k).length = p + 1).length
  if 2 ≤ n then some (i, p + 1, n) else none
/-- The fingerprint of a chain: that of the calls in it, one after the other. -/
def markIn (w : List (Char × ℤ)) (r : ℕ × ℕ × ℕ) : ℤ := mix 700 (((w.drop r.1).take (r.2.1 * r.2.2)).flatMap fun c => [(c.1.toNat : ℚ), (c.2 : ℚ)])
/-- The whole chain rolled from the seed forward: the length of each step, and how many there are. A call alone is one step. -/
def cut : ℕ → List (Char × ℤ) → List (ℕ × ℕ)
  | 0, _ => []
  | fuel + 1, w => match pick (·.1) (·.2.2) (markIn w) (fun r => [r.1, r.2.1]) (runs w) with
    | some (i, p, n) => List.replicate i (1, 1) ++ (p, n) :: cut fuel (w.drop (i + p * n))
    | none => List.replicate w.length (1, 1)
def cutWord (w : String) : List (ℕ × ℕ) := cut w.length (w.toList.map (·, 0))
def cutLoads (l : List ℤ) : List (ℕ × ℕ) := cut l.length (l.map ('f', ·))
-- **One at a time** is picked over two and four, and the seed settles `g (f g)^3`.
#guard cutWord "aaaaaaaa" = [(1, 8)] ∧ (0, 2, 4) ∈ runs ("aaaaaaaa".toList.map (·, 0)) ∧ cutWord "gfgfgfg" = [(2, 3), (1, 1)]
-- **From the seed forward:** `(a b)^3 b^4` is three steps `a b` and four `b`, though five `b` stand there. It is not always the
-- fewest pieces: `b^4 (b a)^3` gives five `b`, two steps `a b`, and an `a`.
#guard cutWord "abababbbbb" = [(2, 3), (1, 4)] ∧ (5, 1, 5) ∈ runs ("abababbbbb".toList.map (·, 0))
#guard cutWord "bbbbbababa" = [(1, 5), (2, 2), (1, 1)]
-- **A longer step can have the smaller seed.** Then the chain of single steps is inside it.
#guard cutWord "baaabaaa" = [(4, 2)]
-- **A tie:** from its first call `a a b a a b` has two steps `a`, and two steps `a a b`. The fingerprint says which, and not the shorter step.
#guard [(0, 1, 2), (0, 3, 2)].all (· ∈ runs ("aabaab".toList.map (·, 0))) ∧ cutWord "aabaab" = [(3, 2)]
-- **Two calls of one function always have a stride.** So a call ahead of eight takes the first of them with it.
#guard cutLoads [0, 1, 2, 3, 4, 5, 6, 7] = [(1, 8)] ∧ cutLoads [5, 0, 1, 2, 3, 4, 5, 6, 7] = [(1, 2), (1, 7)]

/-! ### A few steps -/

/-- The short fingerprint of a rolled body with one cell of state. -/
def shortOf (step : Expr (Arg (List ℤ))) (n : ℕ) (seed : Term := P) : ℚ :=
  short model 2 (fun n v => word 810 (n :: list v)) (fun c v => (mix 600 ((c.buffer : ℚ) :: c.place.map Int.cast ++ list v) : ℚ))
    (fun c => word 820 ((c.buffer : ℚ) :: c.place.map Int.cast)) S [[]] (fun _ => seed) (fun _ => step) n
-- The text of the step is free, up to the laws. One step more, and another seed, are seen.
#guard shortOf expRoll 100 = shortOf (.call .exp (.add (X 0) s)) 100 ∧ shortOf expRoll 100 ≠ shortOf expRoll 101
#guard shortOf expRoll 100 ≠ shortOf expRoll 100 (.lit 0)
-- **A multiple at each step** is cut like any other state: `s / 2 + x`, and `(2 * x + s) / 2`.
#guard shortOf (.add (.mul (.lit (1 / 2)) s) (X 0)) 100 = shortOf (.mul (.lit (1 / 2)) (.add (.mul (.lit 2) (X 0)) s)) 100
-- **One table, two forms:** from the seed 0 a product is 0 at every step, whatever it loads.
#guard told (roll (.mul s (X 0)) 5 (.lit 0)) = told (roll (.mul s (X 3)) 5 (.lit 0)) ∧
  shortOf (.mul s (X 0)) 5 (.lit 0) ≠ shortOf (.mul s (X 3)) 5 (.lit 0)
/-- Two cells of state, the second twice the first at every step. The second reads itself, or the first. -/
def twice (own : Bool) : Linked := rows S [[0], [1]] (fun x => if x = [0] then P else .mul (.lit 2) P)
  (fun x => if x = [0] then .add (s [0]) (X 0) else .add (if own then s [1] else .mul (.lit 2) (s [0])) (.mul (.lit 2) (X 0))) (List.range 4)
#guard told (twice true) = told (twice false) ∧ twice true ≠ twice false
-- **A miss:** `s + (X[t] - X[0]) * (X[t] - X[1]) * (X[t] - X[4]) * (X[t] - X[5])` is `s` at the 4 steps that are kept of 6.
def hidden : Expr (Arg (List ℤ)) := .add s ([0, 1, 4, 5].foldl (fun v i => .mul v (.sub (X 0) (X i 0))) (.lit 1))
#guard shortOf hidden 6 = shortOf s 6 ∧ told (roll hidden 6) ≠ told (roll s 6)

end NormalForm.Core.Roll
