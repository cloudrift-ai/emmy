import NormalForm.Core.HashCorners
import NormalForm.Core.HashExamples
import NormalForm.Core.OpsJson

/-!
# The trips that are kept of a loop with tests, on pairs of kernels

A *stretch* is a longest run of trips on which every test answers one way. `key` keeps the trips at the ends of each stretch, and
`refused` says where it may not. The pairs are written to `proofs/stretches.json` as bodies of the compiler, and `Core/OpsFile` holds the
two together. Every row is computed here.
-/
namespace NormalForm.Core.Stretches
open Hash Ops.File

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

/-- What a sample does. All but the last are in the method, and `today` has none: the first two and the last two trips of a loop. -/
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
def today : Rule := ⟨false, false, false, false, 4, false, false, false⟩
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
the stretches is not read. -/
def fold (r : Rule) (parts : List (List ℤ)) (value : ℤ → Word) (n : ℕ := 4) : Word :=
  let marked count (v : Word) := if r.chosen then marked count (word 802 (n :: list v)) else marked count v
  let of (l : List ℤ) : Word :=
    let kept := (r.keep l n).map value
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

/-! ### The pairs -/

abbrev Pair := String × Written × Written
def X (p : List Num) : Body := .load 0 p
def Y (p : List Num) : Body := .load 1 p
def less (x y : Num) (p q : Body) : Body := .choose false x y p q
def folded (n : ℕ) (e : Body) (inner := 1) : Written := ⟨[⟨0, n, e, inner, 0⟩], []⟩
def stored (n : ℕ) (e : Body) (out : List Num := [.a]) (inner := 1) : Written := ⟨[⟨0, n, e, inner, 0⟩], out⟩
open Num

/-- A branch that is taken in the middle alone, as in the rotary kernels. -/
def middle (at_ : Num) : Body := less at_ 18 (X [at_]) (less at_ 72 (Y [at_]) (X [at_]))
def clamp (k : ℕ) : Body := X [.max 0 (.min (a - .lit k) 3)]
def strides (n : ℕ) : Pair := (s!"a term of one summand in place of a term of the other, {n} trips",
  folded n (X [.lit (n - 2) * a] + X [.lit (n - 2) * a + 1]), folded n (X [a] + X [a + .lit ((n - 2) ^ 2)]))
/-- The trips of a sum have no order, so the first of one kernel can stand for the last of the other. -/
def swapped (n : ℕ) : Pair := let c : Num := .lit (n ^ 2 - 3 * n + 3); let m : Num := .lit (n - 2)
  (s!"two loads in a product, with the trips paired in another way, {n} trips", folded n (X [a] * X [c - a]), folded n (X [m * a] * X [c - m * a]))
/-- `strides`, with each load a call of one subroutine. A count that visits a subroutine once sees one load. -/
def called : Pair := ("two loads by two calls of one subroutine, 12 trips", folded 12 (.call (10 * a) + .call (10 * a + 1)), folded 12 (.call a + .call (a + 100)))
/-- A product of loads of `X`, each its place at the first trip, and how far it goes down from trip to trip. -/
def product (l : List (ℕ × ℕ)) (trip : Num := a) : Body :=
  let load (l : ℕ × ℕ) := X [.lit l.1 - .lit l.2 * trip]
  (l.drop 1).foldl (fun x l => x * load l) (load (l.headD (0, 0)))
def six : List (ℕ × ℕ) := [(100, 0), (101, 10), (150, 8), (148, 15), (197, 13), (198, 23)]
def six' : List (ℕ × ℕ) := [(100, 9), (101, 1), (150, 17), (148, 6), (197, 22), (198, 14)]
def still (n : ℕ) : Pair := let l q := Body.lit (1 / 4) * X [.lit q]
  (s!"a value that stands still, {n} trips", folded n (X [a]), folded n (l 0 + l 1 + l (n - 2) + l (n - 1)))
/-- Two kernels, and two keys. -/
def apart : List Pair := [
  ("a branch in the middle alone", folded 80 (middle a), folded 80 (X [a])),
  ("where two values that do not read the trip change places", folded 80 (less a 18 (X [0]) (Y [0])), folded 80 (less a 20 (X [0]) (Y [0]))),
  ("where two values that read the trip change places", folded 80 (less a 18 (X [a]) (Y [a])), folded 80 (less a 20 (X [a]) (Y [a]))),
  ("a clamp in an index", folded 12 (clamp 4), folded 12 (clamp 5)),
  ("a remainder in an index", folded 80 (X [.rest a 7]), folded 80 (X [.rest a 11])),
  ("a quotient in an index", folded 80 (X [.over a 40]), folded 80 (X [.over a 41])),
  strides 8, strides 12, still 8, still 12,
  ("a product whose factors change places, 5 trips", folded 5 (X [a] * X [13 - a]), folded 5 (X [3 * a] * X [13 - 3 * a])),
  swapped 12, swapped 80, called,
  ("a branch in the middle alone, in a store", stored 80 (middle a), stored 80 (X [a]))]
def window (k : ℕ) : Body := less b (a - .lit k) (X [a, b]) (Y [a, b])
/-- One load, `X[p(c) + away - q(c) * a]`, where `c` goes from 0 to 7. With 8 trips inside it is `b`, with 80 it is `b / 10`, and `away` keeps the
ten trips of each apart. So the step from trip to trip of `a` depends on the loop inside. Over 9 trips the two kernels load the same cells
at `a` = 0, 1, 7 and 8 alone. -/
def slid (inner : ℕ) (c away : Num) : Written :=
  let far : Num := .over c 7; let some_ : Num := .over (c + 6) 7
  folded 9 (X [100 + away + some_ * ((1 - far) * (8 + (.rest (c + 5) 3 - 1) * (7 - 6 * .over (.rest (c + 5) 6) 3)) + far * 16) -
    (2 * some_ + 2 * far) * a]) inner
def slid' (inner : ℕ) (c away : Num) : Written :=
  folded 9 (X [100 + away + .rest c 2 + 7 * .over (.rest c 4) 2 + 8 * .over c 4 - (1 + 2 * .over c 4) * a]) inner
/-- The loop inside runs over `a..a + n`, and has a cut at 40 or at 50. -/
def sliding (why : String) (n : ℕ) : Pair := let of k := ⟨[⟨0, 80, less b k (X [b]) (Y [b]), n, a⟩], []⟩
  (why, of 40, of 50)
/-- A product of two loads of each buffer, `X[e * t + away] * X[a + 1 - e * t + away]`, where `e` is 0 or 1 and each buffer has its own `t`. At
the trip `t - 1` of `a` the two loads change places with `e`, so that trip does not show the `e` of this buffer. The digits of `c` give the
`e` of all buffers but the last, and that makes their sum even, or `odd`. So the two kernels are alike at each trip `t - 1`, and at no other. -/
def digits (inner : ℕ) (c away : Num) (ts : List ℕ) (odd : ℕ) : Written :=
  let e := (List.range (ts.length - 1)).map fun j => Num.rest (if j = 0 then c else .over c (2 ^ j)) 2
  let last := Num.rest ((e.drop 1).foldl (· + ·) (e.headD 0) + .lit odd) 2
  let of := fun ((e, t), k) => let at_ : Num := match t with | 1 => e | t => e * .lit t
    Body.load k [at_ + away] * .load k [a + 1 - at_ + away]
  let all := ((e ++ [last]).zip ts).zipIdx.map of
  folded 9 ((all.drop 1).foldl (· * ·) (all.headD (.lit 1))) inner
/-- Two kernels, and the method says no to one of them at least. -/
def saidNo : List Pair := [
  ("a test on two loops", folded 80 (window 30) 8, folded 80 (window 35) 8),
  ("a test on two loops that holds in the middle alone", folded 80 (.choose true b (2 * a - 80) (Y [a, b]) (X [a, b])) 8, folded 80 (X [a, b]) 8),
  ("a test on two loops, in a store", stored 80 (window 30) [a, b] 8, stored 80 (window 35) [a, b] 8),
  ("a product of two loops in an index, 9 by 80 trips", slid 80 (.over b 10) (1000 * .rest b 10), slid' 80 (.over b 10) (1000 * .rest b 10)),
  ("a product of two loops in an index, 9 by 8 trips", slid 8 b 0, slid' 8 b 0),
  ("a product of two loops in an index, 12 by 12 trips", folded 12 (X [11 * a + (111 - 2 * a) * b]) 12, folded 12 (X [110 * a + (111 - 20 * a) * b]) 12),
  sliding "a range that slides past a cut" 20, sliding "a short range that slides past a cut" 4]
/-- Two kernels, and two keys because the number of kept trips is chosen. A method that keeps four trips has to say no to one of them. -/
def counted : List Pair := [
  ("the trip as a number, 8 trips", folded 8 (.number (a * a) * X [0]), folded 8 (.number (5 * a + 4) * X [0])),
  ("the trip as a number, 12 trips", folded 12 (.number (a * a) * X [0]), folded 12 (.number (9 * a + 6) * X [0])),
  ("the trip as a number that is nothing at the kept trips", folded 12 (.number (a * (a - 1) * (a - 10) * (a - 11)) * X [0] + X [a]), folded 12 (X [a])),
  ("six loads in a product, 9 trips", folded 9 (product six), folded 9 (product six')),
  ("six loads in a product that stand still for 10 trips and move for 9", folded 19 (product six (.max 0 (a - 10))), folded 19 (product six' (.max 0 (a - 10)))),
  ("six loads in a product that move with the loop inside, 9 by 9 trips", folded 9 (product six b) 9, folded 9 (product six' b) 9),
  ("six loads in a product, in an arm that is taken from trip 10 on, that move from trip 10 of the loop inside on",
    folded 19 (less a 10 (Y [0]) (product six (.max 0 (b - 10)))) 19, folded 19 (less a 10 (Y [0]) (product six' (.max 0 (b - 10)))) 19),
  ("three loads and two, in a loop of 8 trips inside, 9 trips",
    folded 9 (less b 1 (X [100]) (less b 7 (X [108 + (.rest (b - 1) 3 - 1) * (7 - 6 * .over (b - 1) 3) - 2 * a]) (X [116 - 4 * a]))) 8,
    folded 9 (less b 4 (X [100 + .rest b 2 + 7 * .over b 2 - a]) (X [108 + .rest b 2 + 7 * .over (b - 4) 2 - 3 * a])) 8),
  ("two loads of each of four buffers, in a loop of 8 trips inside", digits 8 b 0 [1, 2, 8, 9] 0, digits 8 b 0 [1, 2, 8, 9] 1),
  ("two loads of each of five buffers, in a loop of 16 stretches inside",
    digits 144 (.over b 9) (100 * .rest b 9) [1, 2, 3, 8, 9] 0, digits 144 (.over b 9) (100 * .rest b 9) [1, 2, 3, 8, 9] 1)]
/-- The place of a load in a matrix product over 12 by 12 trips, with the loop of the third index at the trip 3: `A[a, b] * B[b, 3]`. -/
def A := X
def B := Y
def D (p : List Num) : Body := .load 2 p
/-- **A sampled loop inside a sampled loop,** where all loads of a buffer move by one step (`Core/SampledLoops`): two kernels that are nearly one. -/
def nested : List Pair :=
  let of x := folded 12 x 12
  let near (why : String) (x : Body) (y : Body := A [a, b] * B [b, 3]) : Pair := ("a matrix product, and " ++ why, of y, of x)
  [near "one with a factor turned over" (A [3, a] * B [b, a]) (A [3, a] * B [a, b]),
  near "one with a factor shifted" (A [a, b + 1] * B [b, 3]),
  near "one with the other factor turned over" (A [b, a] * B [b, 3]),
  near "one with a factor backwards" (A [a, 11 - b] * B [b, 3]),
  near "one with a factor that stands still" (A [a, 3] * B [b, 3]),
  ("two products, with a shift in one factor or in the other", of (A [a, b] * B [b, 3] + A [a, b + 1] * B [b, 3]), of (A [a, b] * B [b, 3] + A [a, b] * B [b + 1, 3])),
  ("two products, with two shifts in one of them or one in each", of (A [a, b] * B [b, 3] + A [a, b + 1] * B [b + 1, 3]),
    of (A [a, b + 1] * B [b, 3] + A [a, b] * B [b + 1, 3])),
  ("two products, shifted by 0 and 2 or both by 1", of (A [a, b] * B [b, 3] + A [a, b + 2] * B [b, 3]), of (A [a, b + 1] * B [b, 3] + A [a, b + 1] * B [b, 3]))] ++
  [[3, a], [a, b], [b, 3], [a, 4]].map (fun p => ("a product of three, the last at another place", of (A [a, b] * B [b, 3] * D [a, 3]), of (A [a, b] * B [b, 3] * D p))) ++
  [("a load at the sum of both loops, and at another sum", of (X [a + b]), of (X [a + 2 * b]))]
/-- One kernel, and one key. -/
def together : List Pair := [
  ("a loop turned", folded 80 (X [a]), folded 80 (X [79 - a])),
  ("a loop with a test, turned", folded 80 (less a 18 (X [a]) (Y [a])), folded 80 (less a 62 (Y [79 - a]) (X [79 - a]))),
  ("a store with a test, turned", stored 80 (middle a), stored 80 (middle (79 - a)) [79 - a]),
  ("a loop with a test, and two loops", folded 80 (less a 18 (X [a]) (Y [a])), ⟨[⟨0, 18, X [a], 1, 0⟩, ⟨18, 80, Y [a], 1, 0⟩], []⟩),
  ("two buffers, one of them turned", folded 80 (X [a] + Y [a]), folded 80 (X [a] + Y [79 - a])),
  ("two loads in one loop, and in two", folded 80 (X [a] + X [a + 1]), ⟨[⟨0, 80, X [a], 1, 0⟩, ⟨0, 80, X [a + 1], 1, 0⟩], []⟩),
  ("a literal factor in a loop, and the loop twice", folded 80 (.lit 2 * X [a]), ⟨[⟨0, 80, X [a], 1, 0⟩, ⟨0, 80, X [a], 1, 0⟩], []⟩),
  ("a matrix product, with the loop inside turned", folded 12 (A [a, b] * B [b, 3]) 12, folded 12 (A [a, 11 - b] * B [11 - b, 3]) 12),
  ("a matrix product, with the outer loop turned", folded 12 (A [a, b] * B [b, 3]) 12, folded 12 (A [11 - a, b] * B [b, 3]) 12),
  ("a load at the sum of both loops, with the loop inside turned", folded 12 (X [a + b]) 12, folded 12 (X [a - b + 11]) 12)]
/-- One kernel, and two keys: a match that is lost, and allowed. -/
def lost : List Pair := [("a test that changes nothing", folded 80 (less a 18 (X [a]) (X [a])), folded 80 (X [a]))]

def joins (r : Rule) (p : Pair) : Bool := key r p.2.1 = key r p.2.2
-- What each pair is, from every trip, and what the method makes of it.
#guard (apart ++ nested ++ saidNo ++ counted).all fun p => !joins everyTrip p
#guard (together ++ lost).all (joins everyTrip)
#guard (apart ++ nested ++ counted).all fun p => !joins {} p
#guard together.all (joins {}) ∧ lost.all fun p => !joins {} p
#guard saidNo.all (fun p => p.2.1.refused || p.2.2.refused) ∧ (apart ++ nested ++ counted ++ together ++ lost).all fun p => !(p.2.1.refused || p.2.2.refused)
-- **The first two and the last two trips of every loop join each of the thirty-three pairs of two kernels but five.** Those have a loop inside
-- that needs all of its trips to be alike at four trips of the outer loop.
#guard ((apart ++ saidNo ++ counted).filter (!joins today ·)).map (·.1) = ((saidNo.drop 3).take 2 ++ counted.drop 7).map (·.1)
#guard (apart ++ saidNo ++ counted).length = 33
-- It has one key for a loop and the same loop turned, and two for a loop that is cut at its test or in its summands.
#guard (together ++ lost).map (joins today) = [true, true, true, false, true, false, false, true, true, true, true]
-- **Where all loads move by one step** the places are not what tells the pairs, and today's trips tell them too.
#guard nested.all fun p => !joins today p && !joins { places := false } p
-- **No part can be left out:** without it a pair is joined. A short stretch that runs whole is another matter: with the places the pairs are
-- told apart with 4 for `whole` too, and without them they are not.
#guard [{ tests := false }, { bends := false }, { counts := false }, ({ places := false } : Rule)].all fun r => apart.any (joins r)
#guard (apart.all fun p => !joins { whole := 4 } p) ∧ (apart.filter (joins { places := false })).length < (apart.filter (joins { places := false, whole := 4 })).length
-- **Four trips are too few** for the number of a trip and for six loads, where a stretch is long. In the three pairs after those the loads do
-- not move at the first trips, so the steps are read on every stretch of both loops. In the last three the loop inside has more loads than the
-- body shows.
#guard counted.map (joins { chosen := false }) = [false, false, false, true, true, true, true, true, true, true] ∧
  (counted.take 4).map (joins { chosen := false, summands := false }) = [false, false, true, true]
-- A short loop inside is written out: two loads that move by two steps, in a loop of 8 trips, are 16. By one step they count as one.
#guard [X [a] * X [2 * a], X [a, b] * X [a, 0]].map (Body.need 8 [((0, 0), (1, 0))]) = [17, 4]
-- **Without a fold for each summand** the three matches that split a loop by its summands are lost.
#guard together.map (joins { summands := false }) = [true, true, true, true, false, false, false, true, true, true]
-- **Why it says no.** Without that a test on two loops joins two kernels, and so do a product of two loops and a range that slides past a cut.
#guard saidNo.map (joins {}) = [true, true, true, true, true, false, true, true]
-- With the tests run all along the loop inside, those on two loops and the ranges that slide are told apart. That it is so for all is argued.
#guard (saidNo.take 3 ++ saidNo.drop 6 ++ apart ++ counted.take 9).all (fun p => !joins { rows := true } p) ∧ together.all (joins { rows := true })

/-! ### The file -/

def Num.said (a : String) : Num → Said
  | .a => (a, 9) | .b => ("b", 9) | .lit z => (toString z, 9)
  | .add x y => between "+" 5 (x.said a) (y.said a) | .sub x y => between "-" 5 (x.said a) (y.said a) | .mul x y => between "*" 6 (x.said a) (y.said a)
  | .min x y => callOf "min" [x.said a, y.said a] | .max x y => callOf "max" [x.said a, y.said a]
  | .over x k => between "/" 6 (x.said a) (toString k, 9) | .rest x k => between "%" 6 (x.said a) (toString k, 9)
def cell (a : String) (buffer : String) (p : List Num) : String := buffer ++ "[" ++ ", ".intercalate (p.map (·.said a |>.1)) ++ "]"
/-- The statements of a value, and what it is read as. `n` names are taken. -/
def Body.code (a : String) (n : ℕ) : Body → List String × Said
  | .load k p => ([s!"{a}{n} = load " ++ cell a (["X", "Y", "Z", "V", "W"].getD k "?") p], (s!"{a}{n}", 9))
  | .call x => ([s!"{a}{n} = call g[X](" ++ (x.said a).1 ++ ")"], (s!"{a}{n}", 9))
  | .number x => ([], x.said a)
  | .lit q => ([], literal q)
  | .add x y => two "+" 5 (x.code a n) (y.code a)
  | .mul x y => two "*" 6 (x.code a n) (y.code a)
  | .choose e x y p q =>
    let (s, v) := p.code a n; let (t, w) := q.code a (n + s.length)
    (s ++ t ++ [s!"{a}{n + s.length + t.length} = select:", s!"  {v.1} when " ++ (between (if e then "==" else "<") 4 (x.said a) (y.said a)).1, s!"  {w.1} when true"],
      (s!"{a}{n + s.length + t.length}", 9))
where two (sign : String) (at_ : ℕ) (x : List String × Said) (y : ℕ → List String × Said) : List String × Said :=
  let (s, v) := x; let (t, w) := y (n + s.length)
  (s ++ t ++ [s!"{a}{n + s.length + t.length} = " ++ (between sign at_ v w).1], (s!"{a}{n + s.length + t.length}", 9))
def Body.calls : Body → Bool
  | .call _ => true | .add x y | .mul x y | .choose _ _ _ x y => x.calls || y.calls | _ => false
def Written.code (K : Written) : String :=
  let loop (k : ℕ) (l : Loop) : List String :=
    let a := ["a", "c"].getD k "?"
    let (s, v) := l.body.code a 0
    let b := l.inner ≠ 1
    let low := (l.low.said a).1
    let pad := if b then "    " else "  "
    [s!"for {a} in {l.start}..{l.stop}" ++ (if k = 0 then ":" else " seed=false:")] ++ (if b then [s!"  for b in {low}..{if low = "0" then "" else low ++ " + "}{l.inner}:"] else []) ++ s.map (pad ++ ·) ++
      if !K.out.isEmpty then [pad ++ cell a "O" K.out ++ " = " ++ v.1]
      else if b then [s!"    t <- add(t, {v.1}) over b", s!"  s <- add(s, t) over {a}"] else [s!"  s <- add(s, {v.1}) over {a}"]
  let sub := if K.loops.any (·.body.calls) then ["sub g(i in 0..1000) -> x:", "  x = load X[i]"] else []
  "\n".intercalate (sub ++ (K.loops.zipIdx.flatMap fun (l, k) => loop k l) ++ if K.out.isEmpty then ["O[0] = s", ""] else [""])
/-- How the file has to be used. Every body in it is small enough to run whole, and then no trip is left out. -/
def replay : String := "Take each key over the kept trips and cells, as for a kernel too large to run whole. These kernels are small, so a key taken the ordinary way runs every trip and tests nothing of the sample."
/-- **The file.** A pair is its two bodies. -/
def file : String :=
  let group (name : String) (l : List Pair) := lines name (l.map fun (why, K, L) => object [("why", str why), ("kernels", array [str K.code, str L.code])])
  "{\n" ++ ",\n".intercalate [s!"  \"replay\": {str replay}", group "two_keys" (apart ++ nested), group "two_keys_or_refused" (saidNo ++ counted), group "one_key" together, group "one_kernel_two_keys" lost] ++ "\n}\n"
#guard !file.contains '?'

end NormalForm.Core.Stretches
