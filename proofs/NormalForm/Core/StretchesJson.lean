import NormalForm.Core.HashExamples
import NormalForm.Core.Text

/-!
# Pairs of kernels for a loop with tests

The pairs are written to `proofs/stretches.json` as bodies of the compiler. Every row is computed here from every trip, by `key`. Most of the
pairs were made to be joined by a key that runs only some trips of a long loop. `freeKey` reads each loop once, with its trip free.
-/
namespace NormalForm.Core.Stretches
open Hash Text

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
/-- The trips of the loop inside. -/
def Loop.inside (l : Loop) (a : ℤ) : List ℤ := (List.range l.inner).map (l.low.at (a, 0) + ·)
def Num.reads (inside : Bool) : Num → Bool
  | .a => !inside | .b => inside | .lit _ => false
  | .add x y | .sub x y | .mul x y | .min x y | .max x y => x.reads inside || y.reads inside
  | .over x _ | .rest x _ => x.reads inside

def Body.holds (t : Trip) (equal : Bool) (x y : Num) : Bool := if equal then x.at t = y.at t else x.at t < y.at t
def Body.value (t : Trip) : Body → Word
  | .load b p => (model).load ⟨b, p.map (·.at t)⟩
  | .call x => (model).load ⟨0, [x.at t]⟩
  | .number x => (x.at t : ℚ) • 1
  | .lit q => q • 1
  | .add x y => x.value t + y.value t
  | .mul x y => (model).times (x.value t) (y.value t)
  | .choose e x y p q => if holds t e x y then p.value t else q.value t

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

/-- What a kernel computes, from every trip. A cell that is stored is mixed with its place. -/
def key (K : Written) : Word := (K.loops.map fun l =>
  let trip a := ((l.inside a).map fun b =>
    if K.out.isEmpty then l.body.value (a, b) else word 600 (K.out.map (fun x => (x.at (a, b) : ℚ)) ++ list (l.body.value (a, b)))).sum
  (((List.range (l.stop - l.start).toNat).map fun k : ℕ => Task.spawn fun _ => trip (l.start + (k : ℤ))).map Task.get).sum).sum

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
/-- Two kernels, and a key may refuse one of them: a test or a product in an index reads two loops, or a range moves. -/
def saidNo : List Pair := [
  ("a test on two loops", folded 80 (window 30) 8, folded 80 (window 35) 8),
  ("a test on two loops that holds in the middle alone", folded 80 (.choose true b (2 * a - 80) (Y [a, b]) (X [a, b])) 8, folded 80 (X [a, b]) 8),
  ("a test on two loops, in a store", stored 80 (window 30) [a, b] 8, stored 80 (window 35) [a, b] 8),
  ("a product of two loops in an index, 9 by 80 trips", slid 80 (.over b 10) (1000 * .rest b 10), slid' 80 (.over b 10) (1000 * .rest b 10)),
  ("a product of two loops in an index, 9 by 8 trips", slid 8 b 0, slid' 8 b 0),
  ("a product of two loops in an index, 12 by 12 trips", folded 12 (X [11 * a + (111 - 2 * a) * b]) 12, folded 12 (X [110 * a + (111 - 20 * a) * b]) 12),
  sliding "a range that slides past a cut" 20, sliding "a short range that slides past a cut" 4]
/-- Two kernels, and a key may refuse one of them: a few trips at the ends of each loop are alike. -/
def counted : List Pair := [
  ("the trip as a number, 8 trips", folded 8 (.number (a * a) * X [0]), folded 8 (.number (5 * a + 4) * X [0])),
  ("the trip as a number, 12 trips", folded 12 (.number (a * a) * X [0]), folded 12 (.number (9 * a + 6) * X [0])),
  ("the trip as a number that is nothing at the first two and the last two trips", folded 12 (.number (a * (a - 1) * (a - 10) * (a - 11)) * X [0] + X [a]), folded 12 (X [a])),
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
/-- **A loop inside a loop,** where all loads of a buffer move by one step: two kernels that are nearly one. -/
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
  ("a store with a test, turned", stored 80 (middle a), stored 80 (middle (79 - a)) [79 - a]),
  ("two loads in one loop, and in two", folded 80 (X [a] + X [a + 1]), ⟨[⟨0, 80, X [a], 1, 0⟩, ⟨0, 80, X [a + 1], 1, 0⟩], []⟩),
  ("a literal factor in a loop, and the loop twice", folded 80 (.lit 2 * X [a]), ⟨[⟨0, 80, X [a], 1, 0⟩, ⟨0, 80, X [a], 1, 0⟩], []⟩)]
/-- One kernel, and a key may give two: a match that is lost, and never a wrong one. With every trip free a key does not see that a loop is turned or
cut at its test. The steps that bring the loops to one form ahead of it find that. The last one has one key there. -/
def lost : List Pair := [
  ("a loop turned", folded 80 (X [a]), folded 80 (X [79 - a])),
  ("a loop with a test, turned", folded 80 (less a 18 (X [a]) (Y [a])), folded 80 (less a 62 (Y [79 - a]) (X [79 - a]))),
  ("a loop with a test, and two loops", folded 80 (less a 18 (X [a]) (Y [a])), ⟨[⟨0, 18, X [a], 1, 0⟩, ⟨18, 80, Y [a], 1, 0⟩], []⟩),
  ("two buffers, one of them turned", folded 80 (X [a] + Y [a]), folded 80 (X [a] + Y [79 - a])),
  ("a matrix product, with the loop inside turned", folded 12 (A [a, b] * B [b, 3]) 12, folded 12 (A [a, 11 - b] * B [11 - b, 3]) 12),
  ("a matrix product, with the outer loop turned", folded 12 (A [a, b] * B [b, 3]) 12, folded 12 (A [11 - a, b] * B [b, 3]) 12),
  ("a load at the sum of both loops, with the loop inside turned", folded 12 (X [a + b]) 12, folded 12 (X [a - b + 11]) 12),
  ("a test that changes nothing", folded 80 (less a 18 (X [a]) (X [a])), folded 80 (X [a]))]

def joins (p : Pair) : Bool := key p.2.1 = key p.2.2
-- What each pair is, from every trip.
#guard (apart ++ nested ++ saidNo ++ counted).all fun p => !joins p
#guard (together ++ lost).all joins

/-! ### The key with every trip free

`Core/FreeTrips` for the kernels of the file, with loops of up to 8 trips run whole. A free trip is a random number. -/

/-- An index at a trip, where `free` says which of the two trips are free. What is no sum of free trips is a number made of its operands. -/
def Num.free (free : Bool × Bool) (t : Trip) (x : Num) : ℤ :=
  if !(free.1 && x.reads false || free.2 && x.reads true) then x.at t else match x with
  | .add x y => x.free free t + y.free free t | .sub x y => x.free free t - y.free free t | .mul x y => x.free free t * y.free free t
  | .min x y => mix 901 [x.free free t, y.free free t] | .max x y => mix 902 [x.free free t, y.free free t]
  | .over x k => mix 903 [x.free free t, k] | .rest x k => let y := x.free free t; y - k * mix 903 [y, k]
  | x => x.at t
def Body.free (free : Bool × Bool) (t : Trip) : Body → Word
  | .load k p => (model).load ⟨k, p.map (·.free free t)⟩
  | .call x => (model).load ⟨0, [x.free free t]⟩
  | .number x => if (x.reads false && free.1) || (x.reads true && free.2) then word 904 [x.free free t] else (x.at t : ℚ) • 1
  | .lit q => q • 1
  | .add x y => x.free free t + y.free free t
  | .mul x y => (model).times (x.free free t) (y.free free t)
  | .choose e x y p q =>
    let test := Num.sub y x
    if !(free.1 && test.reads false || free.2 && test.reads true) then if holds t e x y then p.free free t else q.free free t else
      let (v, w) := (p.free free t, q.free free t)
      if v = w then v else word 905 ((if e then 1 else 0) :: (test.free free t : ℚ) :: list v ++ list w)
/-- A loop of `n` trips from `low` on, whose number is `number`. A loop that moves the coordinate `out` takes the number of the coordinate, and leaves
its first and its last cell. Where `low` reads a free trip, as `moves` says, a trip is no plain number in a loop that runs whole either. -/
def freeLoop (n : ℕ) (low : ℤ) (moves : Bool) (number : ℕ) (out : Option (ℤ → ℤ)) (value : Bool → ℤ → Word) : Word :=
  if n ≤ 8 then ((List.range n).map fun k : ℕ => value moves (low + k)).sum else match out with
  | none => word 906 (n :: number :: list (value true (low + mix 907 [number])))
  | some f =>
    let (one, two) := (f low, f (low + n - 1))
    word 908 (min one two :: max one two :: number :: list (value true ((f 1 - f 0) * (mix 909 [number] - f 0))))
def freeKey (K : Written) : Word := (K.loops.map fun l =>
  let along inside := (K.out.find? (·.reads inside)).map fun x k => x.at (if inside then (0, k) else (k, 0))
  let run (value : Bool × Bool → Trip → Word) := freeLoop (l.stop - l.start).toNat l.start false 1 (along false) fun f a =>
    freeLoop l.inner (l.low.free (f, false) (a, 0)) (f && l.low.reads false) 0 (along true) fun g b => value (f, g) (a, b)
  if K.out.isEmpty then (l.body.summands.map fun (q, x) => q • run x.free).sum
  else run fun f t => word 600 (K.out.map (fun x => (x.free f t : ℚ)) ++ list (l.body.free f t))).sum
-- It tells every pair of two kernels, and refuses none. Of the matches it loses the seven that ask for a loop to be turned or cut.
#guard (apart ++ nested ++ saidNo ++ counted).all fun p => freeKey p.2.1 ≠ freeKey p.2.2
#guard (together ++ lost).map (fun p => decide (freeKey p.2.1 = freeKey p.2.2)) = List.replicate 3 true ++ List.replicate 7 false ++ [true]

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
def replay : String := "Take each key with every trip free, as for a kernel too large to run whole. These kernels are small, so a key that runs every trip does not test that."
/-- **The file.** A pair is its two bodies. -/
def file : String :=
  let group (name : String) (l : List Pair) := lines name (l.map fun (why, K, L) => object [("why", str why), ("kernels", array [str K.code, str L.code])])
  "{\n" ++ ",\n".intercalate [s!"  \"replay\": {str replay}", group "two_keys" (apart ++ nested), group "two_keys_or_refused" (saidNo ++ counted), group "one_key" together, group "one_kernel_two_keys" lost] ++ "\n}\n"
#guard !file.contains '?'

end NormalForm.Core.Stretches
