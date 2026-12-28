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
  loop (fun _ => cells) (fun t x => walked ⟨3, [start + x]⟩ [stride] t) (fun t (c : Cell) => walked c [stride] t)
    (fun _ x => .call .exp (.leaf (came ⟨0, [start + x]⟩))) (List.range n)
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
def pickedOf (l : List ℤ) : Option (ℤ × ℤ × ℕ) := pick (fun _ => 0) (·.2.2) (fun r => [r.1, r.2.1]) (walks l)
-- **The smallest step:** one loop of eight, and not of four, in whatever order the operands stand.
#guard pickedOf [3, 1, 0, 2, 7, 5, 6, 4] = some (0, 1, 8) ∧ (0, 2, 4) ∈ walks [0, 1, 2, 3, 4, 5, 6, 7]
-- **Two loops that overlap:** `A[0], A[1], A[2]`, or `A[0], A[2], A[4]`. Both have three copies from 0, and the smaller stride is taken.
#guard pickedOf [0, 1, 2, 4] = some (0, 1, 3) ∧ (0, 2, 3) ∈ walks [0, 1, 2, 4]
-- **The smallest start is not put first here.** Beside a copy at 0 the eight from 2 to 9 would be two loops over every second one.
#guard pickedOf [0, 2, 3, 4, 5, 6, 7, 8, 9] = some (2, 1, 8) ∧ (0, 2, 5) ∈ walks [0, 2, 3, 4, 5, 6, 7, 8, 9]

/-! ### Copies in a chain -/

/-- The state after `t` steps, at `x`. -/
def S (t : ℕ) (x : List ℤ) : Cell := ⟨2, t :: x⟩
def X (i : ℤ) (stride : ℤ := 1) : Expr (Arg (List ℤ)) := .leaf (.walk (came ⟨0, [i]⟩) [stride])
def s (x : List ℤ := []) : Expr (Arg (List ℤ)) := .leaf (.state x)
def P : Term := .leaf (came ⟨1, [0]⟩)
/-- A rolled body with one cell of state, whose step can depend on the trip, or is the same at each. -/
def rollAt (step : ℕ → Expr (Arg (List ℤ))) (n : ℕ) (seed : Term := P) : Linked :=
  rows S (fun _ => [[]]) (fun _ => seed) (fun t _ => step t) (List.range n)
def roll (step : Expr (Arg (List ℤ))) (n : ℕ) (seed : Term := P) := rollAt (fun _ => step) n seed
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

/-! ### A trip in other places than an index -/

/-- `O[t, x] = exp(X[x])` for `x` below `t + 2`, and `P[t]` the exponential of the sum of these, each `t` written out. -/
def triangle : Kernel := kernel [(0, [16])] [(2, [3]), (3, [3, 4])] do
  for t in List.range 3 do
    Hash.loop (t + 2) fun x => do emit (.write 3 [.lit t, x] (.call .exp (← load 0 [x])))
    emit (.write 2 [.lit t] (.call .exp (← reduce .add (t + 2) fun x => load 0 [x])))
/-- One loop over `t`, with `t + 2` trips in the loop inside. -/
def triangleLoop (extent : ℕ → ℕ) : Linked :=
  let X (x : ℕ) : Term := .leaf (came ⟨0, [(x : ℤ)]⟩)
  loop (fun t => none :: (List.range (extent t)).map some) (fun t x => x.elim ⟨2, [t]⟩ fun x => ⟨3, [t, x]⟩) (fun _ => id)
    (fun t x => .call .exp (x.elim ((List.range (extent t)).foldl (fun v x => .add v (X x)) (.lit 0)) X)) (List.range 3)
-- **An extent that grows** with the trip is one loop.
#guard told (triangleLoop (· + 2)) = NormalForm.table triangle ∧ told (triangleLoop fun _ => 2) ≠ NormalForm.table triangle
/-- `S[t + 1, x] = x <= t ? exp(S[t, x] + X[t]) : S[t, x] / 2` for 4 cells `x`, from 1. Each of the `n` steps is written out, and names its trip. -/
def tested (n : ℕ) : Kernel := kernel [(0, [16])] [(2, [n + 1, 4])] do Hash.loop 4 fun x => do
  emit (.write 2 [0, x] 1)
  discard <| (List.range n).foldlM (init := 1) fun v t => do
    let v ← give (.choose · x (.lit t) (.call .exp (v + (← load 0 [.lit t]))) (.lit (1 / 2) * v))
    emit (.write 2 [.lit (t + 1), x] v); return v
/-- One step, with the test `x <= last t`. -/
def testedRoll (n : ℕ) (last : ℕ → ℤ) : Linked := rows S (fun _ => [[0], [1], [2], [3]]) (fun _ => .lit 1) (fun t x =>
  if x.headD 0 ≤ last t then .call .exp (.add (s x) (X 0)) else .mul (.lit (1 / 2)) (s x)) (List.range n)
-- **A test on the trip** in a chain. With the test of the first step at every step it is another table. The last two of five steps
-- have no test left, since it holds for every cell. They are still trips.
#guard [3, 5].all fun n => told (testedRoll n (↑·)) = NormalForm.table (tested n) ∧ told (testedRoll n fun _ => 0) ≠ NormalForm.table (tested n)
/-- The sum of `A[x]` for `x` below `extent`, as it is written. -/
def grown (extent : ℤ) : Node := .apply .sum 0 [.many 1 (.count 0 { sum := extent })
  (.many 1 .here (.cell 0 (.place 1 [{ sum := ((0 : ℤ), (1 : ℤ)) }])))]
-- **The walk is asked with the trip put in.** It refuses the copy at trip 1 against the first copy, and takes it against the body there.
#guard let body (t : ℤ) := grown (t + 2); matchings every (body 0) (grown 3) = [] ∧ matchings every (body 1) (grown 3) = [[(0, 0)]]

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
#guard (told (roll (several 2 (fun _ _ => expRoll) 0 2 []) 2)).map (·.2) =
  ((told (roll expRoll 4)).filter fun e => (e.1.place.headD 0) % 2 = 0).map (·.2)

/-- The chains among calls, the innermost first. Each call has a function and the index that it loads. A chain is where it starts, how long
its step is, and how many steps it has. -/
def runs (w : List (Char × ℤ)) : List (ℕ × ℕ × ℕ) := (List.range w.length).flatMap fun i => (List.range w.length).filterMap fun p =>
  let block k := (w.drop (i + k * (p + 1))).take (p + 1)
  let trip (k : ℕ) := List.zipWith (fun (a b : Char × ℤ) => (a.1, a.2 + (k : ℤ) * (b.2 - a.2))) (block 0) (block 1)
  let n := ((List.range w.length).takeWhile fun k => block k = trip k ∧ (block k).length = p + 1).length
  if 2 ≤ n then some (i, p + 1, n) else none
/-- The whole chain rolled from the seed forward: the length of each step, and how many there are. A call alone is one step. -/
def cut : ℕ → List (Char × ℤ) → List (ℕ × ℕ)
  | 0, _ => []
  | fuel + 1, w => match pick (·.1) (·.2.2) (fun r => [r.1, r.2.1]) (runs w) with
    | some (i, p, n) => List.replicate i (1, 1) ++ (p, n) :: cut fuel (w.drop (i + p * n))
    | none => List.replicate w.length (1, 1)
def cutWord (w : String) : List (ℕ × ℕ) := cut w.length (w.toList.map (·, 0))
-- **One at a time** is picked over two and four, and the seed settles `g (f g)^3`.
#guard cutWord "aaaaaaaa" = [(1, 8)] ∧ (0, 2, 4) ∈ runs ("aaaaaaaa".toList.map (·, 0)) ∧ cutWord "gfgfgfg" = [(2, 3), (1, 1)]
-- **From the seed forward:** `(a b)^3 b^4` is three steps `a b` and four `b`, though five `b` stand there. It is not always the
-- fewest pieces: `b^4 (b a)^3` gives five `b`, two steps `a b`, and an `a`.
#guard cutWord "abababbbbb" = [(2, 3), (1, 4)] ∧ (5, 1, 5) ∈ runs ("abababbbbb".toList.map (·, 0))
#guard cutWord "bbbbbababa" = [(1, 5), (2, 2), (1, 1)]
-- **A longer step can have the smaller seed.** Then the chain of single steps is inside it.
#guard cutWord "baaabaaa" = [(4, 2)]
-- **At a tie the shorter step:** from its first call `a a b a a b` has two steps `a`, and two steps `a a b`.
#guard [(0, 1, 2), (0, 3, 2)].all (· ∈ runs ("aabaab".toList.map (·, 0))) ∧ (cutWord "aabaab").head? = some (1, 2)
/-! ### Where a chain is cut -/

/-- Copies that differ in one whole number. Those from `i` on are one loop where the number moves by one stride. -/
def moves (l : List ℤ) (i k : ℕ) : Bool := (List.range k).all fun t => l.getD (i + t) 0 = l.getD i 0 + t * (l.getD (i + 1) 0 - l.getD i 0)
/-- The pieces of the pick. -/
def pieces (l : List ℤ) : Option (List ℕ) := picked (moves l) 0 l.length
-- **The fewest loops of the fewest pieces:** a copy with a loop of 3 trips ahead of eight with 4. Two copies always have a stride, so loops of
-- two and seven are a cover too. The pick writes the first copy out. The same for a load of `X[5]` ahead of `X[0]` to `X[7]`.
#guard pieces [3, 4, 4, 4, 4, 4, 4, 4, 4] = some [1, 8] ∧ [2, 7] ∈ covers (moves [3, 4, 4, 4, 4, 4, 4, 4, 4]) 0 9
#guard pieces [5, 0, 1, 2, 3, 4, 5, 6, 7] = some [1, 8]
-- **Two copies are one loop,** as in `tanh(tanh(x))`. Nothing moves there. One loop is one piece, and two copies written out are two.
#guard pieces [0, 0] = some [2] ∧ pieces [0, 0, 0, 0] = some [4]
-- **Then the smaller seed, and more steps from it:** 3, 4 and 5 ahead of six with 5. Loops of two and seven have as many pieces and loops.
#guard pieces [3, 4, 5, 5, 5, 5, 5, 5, 5] = some [3, 6] ∧ [2, 7] ∈ covers (moves [3, 4, 5, 5, 5, 5, 5, 5, 5]) 0 9
-- **Fewer pieces come ahead of fewer loops:** two loops of two, and not one loop with a copy on each side.
#guard pieces [3, 4, 6, 9] = some [2, 2] ∧ [1, 2, 1] ∈ covers (moves [3, 4, 6, 9]) 0 4
-- **A step is one copy here.** With a step of four copies the first eight of these nine are two trips, `3 4 4 4` and `4 4 4 4`. That is one
-- loop from the seed 0 and one copy, so it would win over the loop of eight. And a part of such a loop is no loop.
#guard (0, 4, 2) ∈ runs ([3, 4, 4, 4, 4, 4, 4, 4, 4].map ('f', ·))

/-! ### A few steps -/

/-- The short fingerprint of such a body. -/
def shortAt (step : ℕ → Expr (Arg (List ℤ))) (n : ℕ) (seed : Term := P) : ℚ :=
  short model 2 (fun n v => word 810 (n :: list v)) (fun c v => (mix 600 ((c.buffer : ℚ) :: c.place.map Int.cast ++ list v) : ℚ))
    (fun c => word 820 ((c.buffer : ℚ) :: c.place.map Int.cast)) S (fun _ => [[]]) (fun _ => seed) (fun t _ => step t) n
def shortOf (step : Expr (Arg (List ℤ))) (n : ℕ) (seed : Term := P) := shortAt (fun _ => step) n seed
-- The text of the step is free, up to the laws. One step more, and another seed, are seen.
#guard shortOf expRoll 100 = shortOf (.call .exp (.add (X 0) s)) 100 ∧ shortOf expRoll 100 ≠ shortOf expRoll 101
#guard shortOf expRoll 100 ≠ shortOf expRoll 100 (.lit 0)
-- **A multiple at each step** is cut like any other state: `s / 2 + x`, and `(2 * x + s) / 2`.
#guard shortOf (.add (.mul (.lit (1 / 2)) s) (X 0)) 100 = shortOf (.mul (.lit (1 / 2)) (.add (.mul (.lit 2) (X 0)) s)) 100
-- **One table, two forms:** from the seed 0 a product is 0 at every step, whatever it loads.
#guard told (roll (.mul s (X 0)) 5 (.lit 0)) = told (roll (.mul s (X 3)) 5 (.lit 0)) ∧
  shortOf (.mul s (X 0)) 5 (.lit 0) ≠ shortOf (.mul s (X 3)) 5 (.lit 0)
/-- Two cells of state, the second twice the first at every step. The second reads itself, or the first. -/
def twice (own : Bool) : Linked := rows S (fun _ => [[0], [1]]) (fun x => if x = [0] then P else .mul (.lit 2) P)
  (fun _ x => if x = [0] then .add (s [0]) (X 0) else .add (if own then s [1] else .mul (.lit 2) (s [0])) (.mul (.lit 2) (X 0))) (List.range 4)
#guard told (twice true) = told (twice false) ∧ twice true ≠ twice false
-- **A miss:** `s + (X[t] - X[0]) * (X[t] - X[1]) * (X[t] - X[4]) * (X[t] - X[5])` is `s` at the 4 steps that are kept of 6.
def hidden : Expr (Arg (List ℤ)) := .add s ([0, 1, 4, 5].foldl (fun v i => .mul v (.sub (X 0) (X i 0))) (.lit 1))
#guard shortOf hidden 6 = shortOf s 6 ∧ told (roll hidden 6) ≠ told (roll s 6)
-- **A test on a trip that is not kept** is such a miss as well: step 3 of 6 is a sine.
def sineAt (k t : ℕ) : Expr (Arg (List ℤ)) := .call (if t = k then .sin else .exp) (.add s (X 0))
#guard shortAt (sineAt 3) 6 = shortOf expRoll 6 ∧ shortAt (sineAt 1) 6 ≠ shortOf expRoll 6 ∧ told (rollAt (sineAt 3) 6) ≠ told (roll expRoll 6)

end NormalForm.Core.Roll
