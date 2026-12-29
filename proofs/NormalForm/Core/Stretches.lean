import NormalForm.Core.HashCorners
import NormalForm.Core.HashExamples
import NormalForm.Core.TestSets

/-!
# The trips that are kept of a loop with tests

A *stretch* is a longest run of trips on which every test answers one way. `key` keeps the trips at the ends of each stretch, and
`refused` says where it may not. `stretches_tell` is why the ends are enough for one index. `Core/StretchesJson` has pairs of kernels
that try the method.
-/
namespace NormalForm.Core.Stretches
open Hash

/-! ### The ends of each stretch tell an index -/

section
open Finset Corners
attribute [-instance] List.LE' List.instLinearOrder
variable {n : ℕ}

/-- The indices that are one whole-number sum. -/
def sums (n : ℕ) : Set ((Fin n → ℤ) → ℤ) := {f | ∃ v a, ∀ p, f p = v ⬝ᵥ p + a}
/-- **Each stretch by itself.** Two indices that are one sum on each stretch `S i`, and agree at the corners of every stretch, agree at every
trip. A clamp, a quotient and a remainder count as tests, so that an index is one sum on a stretch. This is `pieces_tell`: the stretches are
the pieces, and `corners_tell` tells the sums on each. -/
theorem stretches_tell {ι : Type} (S : ι → Finset (Fin n → ℤ)) :
    Tells (⋃ i, (corners (S i) : Set (Fin n → ℤ))) (⋃ i, (S i : Set (Fin n → ℤ))) {f | ∀ i, ∃ g ∈ sums n, Set.EqOn f g (S i)} :=
  pieces_tell (fun i => by
    rintro f ⟨v, a, hf⟩ g ⟨w, b, hg⟩ same p hp
    rw [hf, hg]
    exact corners_tell (fun c hc => by rw [← hf, ← hg]; exact same hc) p hp) fun _ => corners_sub

/-- The trips `s..t` of one loop. -/
def trips (s t : ℤ) : Finset (Fin 1 → ℤ) := (Ico s t).image fun a _ => a
/-- **Taken together the stretches lose their inner ends.** The corners of `s..m` and `m..t` as one set are trips at the ends of `s..t`. So
`corners_of_parts` does not give the sample of a loop with tests. -/
theorem inner_ends_lost {s m t : ℤ} (hs : s ≤ m) (ht : m ≤ t) : ∀ c ∈ corners (trips s m ∪ trips m t), c 0 = s ∨ c 0 = t - 1 := fun c hc => by
  rw [trips, trips, ← image_union, Ico_union_Ico_eq_Ico hs ht] at hc
  obtain ⟨mem, w, least⟩ := mem_corners.1 hc
  obtain ⟨a, ha, rfl⟩ := mem_image.1 mem
  have ha := mem_Ico.1 ha
  by_contra no
  have no : a ≠ s ∧ a ≠ t - 1 := not_or.1 no
  have step (d : ℤ) (hd : d = 1 ∨ d = -1) := least (fun _ => a + d) (mem_image.2 ⟨a + d, mem_Ico.2 (by omega), rfl⟩)
    fun e => by have : a + d = a := congrFun e 0; omega
  have up := step 1 (.inl rfl); have down := step (-1) (.inr rfl)
  simp only [dotProduct, univ_unique, sum_singleton] at up down
  linarith
end

/-! ### Kernels of one or two loops -/

/-- A whole number, from the trip `a` of a loop and the trip `b` of a loop inside it. -/
inductive Num
  | a | b | lit (z : ℤ) | add (x y : Num) | sub (x y : Num) | mul (x y : Num) | min (x y : Num) | max (x y : Num) | over (x : Num) (k : ℕ) | rest (x : Num) (k : ℕ)
deriving DecidableEq
instance (n : ℕ) : OfNat Num n := ⟨.lit n⟩
instance : Add Num := ⟨.add⟩
instance : Sub Num := ⟨.sub⟩
instance : Mul Num := ⟨.mul⟩
/-- What a trip computes. A test is `x < y`, or `x == y`. A `call` is `X[place]`, written as a call of a subroutine that loads it. -/
inductive Body
  | load (buffer : ℕ) (place : List Num) | call (place : Num) | number (x : Num) | lit (q : ℚ) | add (x y : Body) | mul (x y : Body) | choose (equal : Bool) (x y : Num) (yes no : Body)
deriving DecidableEq
instance : Add Body := ⟨.add⟩
instance : Mul Body := ⟨.mul⟩
/-- Loops one after the other, each with a loop of `inner` trips in it where that is not 1, which starts at `low`. All add to one cell, or each
trip stores at `out`. -/
structure Loop where (start stop : ℤ) (body : Body) (inner : ℕ := 1) (low : Num := 0)
deriving DecidableEq
structure Written where (loops : List Loop) (out : List Num := [])
deriving DecidableEq

abbrev Trip := ℤ × ℤ
def Num.at (t : Trip) : Num → ℤ
  | .a => t.1 | .b => t.2 | .lit z => z | .add x y => x.at t + y.at t | .sub x y => x.at t - y.at t | .mul x y => x.at t * y.at t
  | .min x y => Min.min (x.at t) (y.at t) | .max x y => Max.max (x.at t) (y.at t) | .over x k => x.at t / k | .rest x k => x.at t % k
/-- The side a clamp takes, and the number of a quotient. On trips where these stay as they are, `x` is a sum of the trips. -/
def Num.bends (t : Trip) : Num → List ℤ
  | .add x y | .sub x y | .mul x y => x.bends t ++ y.bends t
  | .min x y | .max x y => (if x.at t ≤ y.at t then 1 else 0) :: (x.bends t ++ y.bends t)
  | .over x k | .rest x k => x.at t / k :: x.bends t
  | _ => []
/-- The trips of the loop inside. -/
def Loop.inside (l : Loop) (a : ℤ) : List ℤ := (List.range l.inner).map (l.low.at (a, 0) + ·)
def Num.reads (inside : Bool) : Num → Bool
  | .a => !inside | .b => inside | .lit _ => false
  | .add x y | .sub x y | .mul x y | .min x y | .max x y => x.reads inside || y.reads inside
  | .over x _ | .rest x _ => x.reads inside

/-! ### A run on the trips that are kept -/

/-- What a sample does. All but the last are in the method, and `ends` has none: the first two and the last two trips of a loop. -/
structure Rule where
  /-- A stretch ends where a comparison changes its answer, and where a clamp or a quotient turns. -/
  (tests bends : Bool := true)
  /-- A stretch has its own count of trips, and each kept trip its place, counted from both ends. -/
  (counts places : Bool := true)
  /-- A stretch of so many trips is run whole. -/
  (whole : ℕ := 8)
  /-- Two trips are in one stretch only where the tests answer alike all along the loop inside. Without it a test on two loops is refused. -/
  (rows : Bool := false)
  /-- Each summand is folded by itself, and its literal factor stands ahead of the fold. -/
  (summands : Bool := true)
  /-- The number of kept trips is chosen from the summand (`Body.need`), and is in the key. Without it, it is 4. -/
  (chosen : Bool := true)
/-- The first two and the last two trips of every loop. -/
def ends : Rule := ⟨false, false, false, false, 4, false, false, false⟩
def everyTrip : Rule := { whole := 1000 }

def Body.holds (t : Trip) (equal : Bool) (x y : Num) : Bool := if equal then x.at t = y.at t else x.at t < y.at t
/-- The answers of the tests of a trip, `outside` of the loop inside only of those that do not read it. A test in an arm that is not taken is not run. -/
def Body.answers (r : Rule) (outside : Bool) (t : Trip) : Body → List ℤ
  | .load _ p => if r.bends then (p.filter fun x => !(outside && x.reads true)).flatMap (·.bends t) else []
  | .call x | .number x => if r.bends then x.bends t else []
  | .lit _ => []
  | .add x y | .mul x y => x.answers r outside t ++ y.answers r outside t
  | .choose e x y p q => (if r.tests && !(outside && (x.reads true || y.reads true)) then [if holds t e x y then 1 else 0] else []) ++ if holds t e x y then p.answers r outside t else q.answers r outside t
def Body.value (t : Trip) : Body → Word
  | .load b p => (model).load ⟨b, p.map (·.at t)⟩
  | .call x => (model).load ⟨0, [x.at t]⟩
  | .number x => (x.at t : ℚ) • 1
  | .lit q => q • 1
  | .add x y => x.value t + y.value t
  | .mul x y => (model).times (x.value t) (y.value t)
  | .choose e x y p q => if holds t e x y then p.value t else q.value t

def stretches (r : Rule) (answers : ℤ → List ℤ) (start stop : ℤ) : List (List ℤ) :=
  ((List.range (stop - start).toNat).map (start + ·)).splitBy fun s t => !(r.tests || r.bends) || answers s = answers t

/-- The summands of a value, each with its literal factor. -/
def Body.summands : Body → List (ℚ × Body)
  | .add x y => x.summands ++ y.summands
  | .mul (.lit q) x => x.summands.map fun (p, y) => (q * p, y)
  | .lit q => [(q, .lit 1)]
  | x => [(1, x)]
/-- They add up to the value at every trip. So a sum over the trips is one sum for each of them, times its factor. -/
theorem Body.summands_add (t : Trip) : ∀ x : Body, (x.summands.map fun p => p.1 • p.2.value t).sum = x.value t := by
  intro x
  fun_induction Body.summands x with
  | case1 x y hx hy => simp [Body.value, hx, hy]
  | case2 q x hx =>
    have one : (model).one = (1 : Word) := rfl
    have out (l : List (ℚ × Body)) : ((l.map fun p => (q * p.1, p.2)).map fun p => p.1 • p.2.value t).sum = q • (l.map fun p => p.1 • p.2.value t).sum := by
      induction l with | nil => simp | cons p l ih => simp only [List.map_cons, List.sum_cons, ih, smul_add, mul_smul]
    rw [out, hx, Body.value, Body.value, ← one, (model).times_scale, (model).times_one]
  | case3 q => simp [Body.value]
  | case4 x => simp

/-- The loads of a trip, each its buffer and its step from the trip `t` to the trip `u`. A call is counted each time it is made. -/
def Body.loads (t u : Trip) : Body → List (ℕ × List ℤ)
  | .load k p => [(k, p.map fun x => x.at u - x.at t)]
  | .call x => [(0, [x.at u - x.at t])]
  | .number _ | .lit _ => []
  | .add x y | .mul x y | .choose _ _ _ x y => x.loads t u ++ y.loads t u
/-- The degree of a whole number in the trip, on a stretch. A quotient is one number there. -/
def Num.degree : Num → ℕ
  | .a | .b => 1 | .lit _ | .over .. => 0
  | .add x y | .sub x y | .min x y | .max x y => Max.max x.degree y.degree | .mul x y => x.degree + y.degree | .rest x _ => x.degree
def Body.degree : Body → ℕ
  | .number x => x.degree | .load .. | .call _ | .lit _ => 0
  | .add x y | .choose _ _ _ x y => Max.max x.degree y.degree | .mul x y => x.degree + y.degree
/-- **How many trips a summand asks for** (`Core/KeptTrips`): one more than its loads of one buffer and the degree of its number. The loads
are counted `times` over, by the stretches of a loop inside. One that runs whole is written out, so it has its loads once for each of its
trips. One that keeps some of its trips can be turned, so it has them twice. Each stretch counts, since two of one length can change places
from one trip of the outer loop to the next. Where all loads of each buffer move by one step, one load counts for all. That has to hold on every
stretch that is not run whole, of either loop: `steps` has the first two trips of each, and those of the loop inside at every stretch of the outer loop, since an arm
can be taken in one of them alone. No product reads both loops
(`Num.crossed`), so a step along one loop is the same at each trip of the other. -/
def Body.need (times : ℕ) (steps : List (Trip × Trip)) (x : Body) : ℕ :=
  let of (l : List (ℕ × List ℤ)) k := (l.filter (·.1 = k)).map (·.2)
  let one := steps.all fun (t, u) => let l := x.loads t u; l.all fun (k, _) => (of l k).dedup.length ≤ 1
  let loads := x.loads (0, 0) (0, 0)
  let most := (loads.map fun (k, _) => (of loads k).length).foldl Max.max 0
  Max.max 4 ((if one then Min.min most 1 else most * times) + x.degree + 1)

/-- The first and the last trips of a stretch, `n` in all. -/
def Rule.keep (r : Rule) (l : List ℤ) (n : ℕ := 4) : List ℤ :=
  if l.length ≤ Max.max r.whole n then l else l.take ((n + 1) / 2) ++ l.drop (l.length - n / 2)
def marked (count : ℕ) (v : Word) : Word := word 800 (count :: list v)
/-- A fold over the kept trips. With places, each trip is hashed with its place from the first trip, and again with its place from the last,
and the two sums are marked apart. So a trip can only stand for the same trip, or the stretch is turned. Marks are added, so the order of
the stretches is not read. Each trip is computed in a task of its own: no trip waits for another, and the value is the same. -/
def fold (r : Rule) (parts : List (List ℤ)) (value : ℤ → Word) (n : ℕ := 4) : Word :=
  let marked count (v : Word) := if r.chosen then marked count (word 802 (n :: list v)) else marked count v
  let of (l : List ℤ) : Word :=
    let kept := ((r.keep l n).map fun a => Task.spawn fun _ => value a).map Task.get
    let placed (l : List Word) := (l.zipIdx.map fun (v, k) => word 801 (k :: list v)).sum
    let sums := if r.places then [placed kept, placed kept.reverse] else [kept.sum]
    if l.length ≤ r.whole then kept.sum else if r.counts then (sums.map (marked l.length)).sum else (sums.map (marked 0)).sum
  let total := (parts.map of).sum
  if r.counts || parts.all (·.length ≤ r.whole) then total else marked (parts.map List.length).sum total
/-- **The key of a kernel.** A cell that is stored is mixed with its place, and needs no count. -/
def key (r : Rule) (K : Written) : Word := (K.loops.map fun l =>
  let outer (x : Body) := stretches r (fun a => if r.rows then (l.inside a).flatMap fun b => x.answers r false (a, b) else x.answers r true (a, 0)) l.start l.stop
  let inner (x : Body) a := stretches r (fun b => x.answers r false (a, b)) (l.low.at (a, 0)) (l.low.at (a, 0) + l.inner)
  let long (parts : List (List ℤ)) := (parts.filter (r.whole < ·.length)).map (·.headD 0)
  let steps (x : Body) := (long (outer x)).map (fun a => ((a, 0), (a + 1, 0))) ++
    (outer x).flatMap fun p => let a := p.headD 0; (long (inner x a)).map fun b => ((a, b), (a, b + 1))
  let times (x : Body) := ((outer x).map fun p => ((inner x (p.headD 0)).map fun q => if q.length ≤ r.whole then q.length else 2).sum).foldl Max.max 1
  let summed (x : Body) : Word :=
    let n := if r.chosen then x.need (times x) (steps x) else 4
    fold r (outer x) (n := n) fun a =>
      if l.inner ≤ r.whole then ((l.inside a).map fun b => x.value (a, b)).sum else fold r (inner x a) (n := n) fun b => x.value (a, b)
  if K.out.isEmpty then ((if r.summands then l.body.summands else [(1, l.body)]).map fun (q, x) => q • summed x).sum
  else
    let n := if r.chosen then l.body.need 1 (steps l.body) else 4
    ((outer l.body).flatMap (r.keep · n)).flatMap (fun a => (inner l.body a).flatMap fun p => (r.keep p n).map fun b =>
    word 600 (K.out.map (fun x => (x.at (a, b) : ℚ)) ++ list (l.body.value (a, b)))) |>.sum).sum

/-- A test or a product in an index reads both loops, so the index is no sum of the two. -/
def Num.crossed : Num → Bool
  | .a | .b | .lit _ => false
  | .add x y | .sub x y => x.crossed || y.crossed
  | .mul x y => x.crossed || y.crossed || (x.reads false && y.reads true) || (x.reads true && y.reads false)
  | .min x y | .max x y => x.crossed || y.crossed || (x.reads false || y.reads false) && (x.reads true || y.reads true)
  | .over x _ | .rest x _ => x.crossed || x.reads false && x.reads true
def Num.isTest : Num → Bool
  | .a | .b | .lit _ => false | .add x y | .sub x y | .mul x y => x.isTest || y.isTest | _ => true
/-- A test reads the loop inside. Where the range of that loop moves with the outer one, it slides past the cut. -/
def Body.testsInside : Body → Bool
  | .load _ p => p.any fun x => x.isTest && x.reads true
  | .call x | .number x => x.isTest && x.reads true
  | .lit _ => false
  | .add x y | .mul x y => x.testsInside || y.testsInside
  | .choose _ x y p q => x.reads true || y.reads true || p.testsInside || q.testsInside
/-- **Where the method says no:** a test reads two loops or a product in an index does, a test reads a loop inside whose range moves, or the trip is a number in a value that is no product,
as `(a * X[0] + X[a]) * X[1]`, or in one that has a loop inside. (Every index here is a sum on a stretch.) -/
def Body.crossed : Body → Bool
  | .load _ p => p.any (·.crossed)
  | .call x | .number x => x.crossed
  | .lit _ => false
  | .add x y | .mul x y => x.crossed || y.crossed
  | .choose _ x y p q => (Num.min x y).crossed || p.crossed || q.crossed
def Body.isProduct : Body → Bool
  | .add .. => false | .mul x y => x.isProduct && y.isProduct | .choose _ _ _ x y => x.isProduct && y.isProduct | _ => true
def Written.refused (K : Written) : Bool := K.loops.any fun l =>
  l.body.crossed || l.low.reads false && l.body.testsInside || l.body.summands.any fun (_, x) => x.degree ≠ 0 && !(x.isProduct && l.inner = 1 && K.out.isEmpty)

end NormalForm.Core.Stretches
