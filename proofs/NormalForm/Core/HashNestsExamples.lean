import NormalForm.Core.HashExamples
import NormalForm.Core.HashNests
import NormalForm.Core.NestedExamples

/-!
# Fingerprints of a few cells and a few trips

In the model with numbers. Two trips are kept at each end of a loop of a sum, or two at its start where its range is no number. Of a
store the cells at the corners are kept.
-/

namespace NormalForm.Core.Hash
open NormalForm.Core.Examples (crossing gaps)

def clamps : Way := { plain with range := 3, index := 3 }
/-- A range is mixed into the value. -/
def marked (r : List (List ℤ)) (v : Word) : Word := word 800 (r.flatMap (fun l => (l.length : ℚ) :: l.map Int.cast) ++ list v)
/-- The first two and the last two values along each coordinate. What is stored is a box in these examples, and there these are the cells
at the corners (`Corners.kept_main`). -/
def ofBox (all : List (List ℤ)) (p : List ℤ) : Bool := p.zipIdx.all fun (a, k) =>
  let on := all.map (·.getD k 0); a < on.foldl min a + 2 || on.foldl max a < a + 2
def boxOf (T : List (Cell × Tree)) (c : Cell) : Bool := ofBox ((T.filter (·.1.buffer = c.buffer)).map (·.1.place)) c.place
def few (K : Kernel) (mark := marked) (trips := 2) : ℚ := shrunk (model) trips mark
  (fun c v => (mix 600 ((c.buffer : ℚ) :: c.place.map Int.cast ++ list v) : ℚ)) [plain, boxed, clamps] (if trips = 2 then boxOf else fun _ _ => true) (NormalForm.table K)
/-- No range in the hash. -/
def bare (_ : List (List ℤ)) (v : Word) : Word := v
def isRead (K : Kernel) : Bool := (nested [plain, boxed, clamps]).read (NormalForm.table K) |>.isSome

/-- `O[0]` from `X`, `Y` and `Z` with 48 cells each. -/
def long (m : M (Expr Name)) : Kernel :=
  kernel [(0, [48]), (1, [48]), (2, [48])] [(3, [1])] do loop 1 fun i => do emit (.write 3 [i] (← m))

/-- `sum over i in 0..8 of X[i]`: up, down, 4 by 2, and in two halves. `cut` is done to every range as it is written. -/
def spellings (cut : ℕ → ℕ) : List Kernel :=
  let sum n f := reduce .add (cut n) f
  [long (sum 8 fun i => load 0 [i]), long (sum 8 fun i => load 0 [.sub 7 i]),
    long (sum 4 fun i => sum 2 fun j => load 0 [.add (.mul 2 i) j]),
    long do return (← sum 4 fun i => load 0 [i]) + (← sum 4 fun i => load 0 [.add i 4])]
-- **Shrunk as they are written they are four sums, and by their nest one.**
#guard ((spellings (min 2)).map (fp ·)).dedup.length = 4 ∧ ((spellings id).map (fp ·)).dedup.length = 1
#guard ((spellings id).map (few ·)).dedup.length = 1 ∧ (spellings id).all isRead

-- **A range is told by its text:** one trip more in a loop, or in each row of a triangle. 40 and 41 stand for 4,095 and 4,096, for which
-- the reader takes too long in Lean.
def range (n : ℕ) : Kernel := long (reduce .add n fun i => load 0 [i])
#guard few (range 40) ≠ few (range 41)
def triangle (k : ℕ) : Kernel := kernel [(0, [12])] [(1, [6])] do
  loop 6 fun i => do emit (.write 1 [i] (← reduce .add 12 (fun j => load 0 [j]) (some (.add i (.lit k)))))
#guard few (triangle 5) ≠ few (triangle 6) ∧ few (triangle 5) bare = few (triangle 6) bare

-- **A miss.** `sum over i in 0..12 of X[i] * Y[max(0, min(i - k, 3))]` for `k` of 4 and 5 differs at the trips 5 to 7 alone.
def middle (k : ℕ) : Kernel := long (reduce .add 12 fun i => do
  return (← load 0 [i]) * (← load 1 [.max 0 (.min (.sub i (.lit k)) 3)]))
#guard few (middle 4) = few (middle 5) ∧ fp (middle 4) ≠ fp (middle 5) ∧ isRead (middle 4) ∧ isRead (middle 5)

-- With every cell and every trip kept and no range in the hash it is the fingerprint of the whole kernel.
#guard [range 40, triangle 5, middle 4].all fun K => few K bare 48 = fp K

-- **No nest is read:** the loads change places half way, or the cells have a gap. All cells run, and two spellings are one.
def refused (down : Bool) : Kernel := kernel [(0, [4])] [(1, [4]), (2, [4])] do loop 4 fun a => do
  let i := if down then .sub 3 a else a
  emit (.write 1 [i] ((← load 0 [i]) + (← load 0 [.sub 3 i]))); emit (.write 2 [i] (← load 0 [i]))
#guard few (refused false) = few (refused true) ∧ !isRead (refused false)
#guard few crossing = fp crossing ∧ few (gaps 7 3 2) ≠ few (gaps 7 3 1) ∧ !isRead (gaps 7 3 2)

-- **An operand that reads nothing of its trip** is a multiple in a sum, and in a product a loop whose range is in the hash.
def constant (op : Reduction) (n : ℕ) : Kernel := long (do let x ← load 0 [0]; reduce op n fun _ => return x)
def power (n : ℕ) : Kernel := long (do let x ← load 0 [0]; (List.range n).foldlM (fun y _ => return y * x) x)
#guard few (constant .add 40) ≠ few (constant .add 41) ∧ few (constant .add 40) bare ≠ few (constant .add 41) bare
#guard few (power 8) ≠ few (power 9) ∧ few (power 8) bare = few (power 9) bare
#guard few (constant .maximum 40) = few (constant .maximum 41)

/-- **A named size** is a loop variable around everything: the ranges `0..N` and `0..max(N, 3)`. -/
def named (low : Option (Sum 1)) : Loops 1 :=
  .loop { low, sum := ((0 : ℤ), (1 : ℤ)) } (.one (.cell 0 [{ sum := (((0 : ℤ), 0), 1) }]))
def big : Sum 1 := ((3 : ℤ), (0 : ℤ))
-- At any size from 3 on the trips are the same, so only the text tells the two apart.
#guard looped (model) 2 marked (.sum [1] 0) (named none) ((), 9) ≠ looped (model) 2 marked (.sum [1] 0) (named (some big)) ((), 9)
#guard looped (model) 2 bare (.sum [1] 0) (named none) ((), 9) = looped (model) 2 bare (.sum [1] 0) (named (some big)) ((), 9)
/-- No value of the size is chosen: from `few` on, the trips that are kept are the same. -/
example (few N M : ℕ) (h : few ≤ N) (h' : few ≤ M) : keep few false N = keep few false M := by
  have (m : ℕ) (h : few ≤ m) : keep few false m = List.range few := by
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
    simp only [keep, Bool.false_and, Bool.or_false, List.range_add, List.filter_append]
    rw [List.filter_eq_self.2 (by simp), List.filter_eq_nil_iff.2 (by simp), List.append_nil]
  rw [this N h, this M h']

end NormalForm.Core.Hash
