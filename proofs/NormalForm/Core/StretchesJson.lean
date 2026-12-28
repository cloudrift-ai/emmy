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
instance (n : ℕ) : OfNat Num n := ⟨.lit n⟩
instance : Add Num := ⟨.add⟩
instance : Sub Num := ⟨.sub⟩
instance : Mul Num := ⟨.mul⟩
/-- What a trip computes. A test is `x < y`, or `x == y`. A `call` is `X[place]`, written as a call of a subroutine that loads it. -/
inductive Body
  | load (buffer : ℕ) (place : List Num) | call (place : Num) | number (x : Num) | lit (q : ℚ) | add (x y : Body) | mul (x y : Body) | choose (equal : Bool) (x y : Num) (yes no : Body)
instance : Add Body := ⟨.add⟩
instance : Mul Body := ⟨.mul⟩
/-- Loops one after the other, each with a loop of `inner` trips in it where that is not 1, which starts at `low`. All add to one cell, or each
trip stores at `out`. -/
structure Loop where (start stop : ℤ) (body : Body) (inner : ℕ := 1) (low : Num := 0)
structure Written where (loops : List Loop) (out : List Num := [])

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
def today : Rule := ⟨false, false, false, false, 4, false⟩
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
def Rule.keep (r : Rule) (l : List ℤ) : List ℤ := if l.length ≤ r.whole then l else l.take 2 ++ l.drop (l.length - 2)
def marked (count : ℕ) (v : Word) : Word := word 800 (count :: list v)
/-- A fold over the kept trips. With places, each trip is hashed with its place from the first trip, and again with its place from the last,
and the two sums are marked apart. So a trip can only stand for the same trip, or the stretch is turned. Marks are added, so the order of
the stretches is not read. -/
def fold (r : Rule) (parts : List (List ℤ)) (value : ℤ → Word) : Word :=
  let of (l : List ℤ) : Word :=
    let kept := (r.keep l).map value
    let placed (l : List Word) := (l.zipIdx.map fun (v, k) => word 801 (k :: list v)).sum
    let sums := if r.places then [placed kept, placed kept.reverse] else [kept.sum]
    if l.length ≤ r.whole then kept.sum else if r.counts then (sums.map (marked l.length)).sum else (sums.map (marked 0)).sum
  let total := (parts.map of).sum
  if r.counts || parts.all (·.length ≤ r.whole) then total else marked (parts.map List.length).sum total
/-- **The key of a kernel.** A cell that is stored is mixed with its place, and needs no count. -/
def key (r : Rule) (K : Written) : Word := (K.loops.map fun l =>
  let outer := stretches r (fun a => if r.rows then (l.inside a).flatMap fun b => l.body.answers r false (a, b) else l.body.answers r true (a, 0)) l.start l.stop
  let inner a := stretches r (fun b => l.body.answers r false (a, b)) (l.low.at (a, 0)) (l.low.at (a, 0) + l.inner)
  if K.out.isEmpty then fold r outer fun a => if l.inner ≤ r.whole then ((l.inside a).map fun b => l.body.value (a, b)).sum else fold r (inner a) fun b => l.body.value (a, b)
  else (outer.flatMap r.keep).flatMap (fun a => (inner a).flatMap fun p => (r.keep p).map fun b =>
    word 600 (K.out.map (fun x => (x.at (a, b) : ℚ)) ++ list (l.body.value (a, b)))) |>.sum).sum

/-- The loads of a trip, each its buffer and its step to the next trip of the outer loop. A call is counted each time it is made. -/
def Body.loads : Body → List (ℕ × List ℤ)
  | .load k p => [(k, p.map fun x => x.at (1, 0) - x.at (0, 0))]
  | .call x => [(0, [x.at (1, 0) - x.at (0, 0)])]
  | .number _ | .lit _ => []
  | .add x y | .mul x y | .choose _ _ _ x y => x.loads ++ y.loads
/-- The loads of a trip, with a loop inside that runs whole written out: once for each of its trips. One that keeps some of its trips can be
turned, and has its loads twice. The step of a load is the same at each of them, since no product reads both loops (`Num.crossed`). -/
def Loop.loads (l : Loop) : List (ℕ × List ℤ) := (List.replicate (if l.inner ≤ 8 then l.inner else 2) l.body.loads).flatten
/-- More than three loads of one buffer, and those that move do so by different steps. -/
def scattered (loads : List (ℕ × List ℤ)) : Bool := loads.any fun (k, _) =>
  let steps := (loads.filter (·.1 = k)).map (·.2)
  3 < steps.length && 1 < (steps.filter (·.any (· ≠ 0))).dedup.length
/-- The numbers of a loop read both loops at once: a test does, or a product. -/
def Num.crossed : Num → Bool
  | .a | .b | .lit _ => false
  | .add x y | .sub x y => x.crossed || y.crossed
  | .mul x y => x.crossed || y.crossed || (x.reads false && y.reads true) || (x.reads true && y.reads false)
  | .min x y | .max x y => x.crossed || y.crossed || (x.reads false || y.reads false) && (x.reads true || y.reads true)
  | .over x _ | .rest x _ => x.crossed || x.reads false && x.reads true
def Num.isTest : Num → Bool
  | .a | .b | .lit _ => false | .add x y | .sub x y | .mul x y => x.isTest || y.isTest | _ => true
/-- **Where the method says no** by the body: a test or a product of an index reads two loops, the trip is a number in the value, or a test
reads a loop inside whose range moves with the outer loop (`slides`). -/
def Body.refused (slides : Bool) : Body → Bool
  | .load _ p => p.any num
  | .call x => num x
  | .number x => x.reads false || x.reads true
  | .lit _ => false
  | .add x y | .mul x y => x.refused slides || y.refused slides
  | .choose _ x y p q => (Num.min x y).crossed || slides && (x.reads true || y.reads true) || p.refused slides || q.refused slides
where num (x : Num) : Bool := x.crossed || slides && x.isTest && x.reads true
/-- **Where it says no.** It also does so where a loop loads one buffer more than three times at places that move by different steps. (Every
index here is a sum on a stretch.) -/
def Written.refused (K : Written) : Bool := K.loops.any fun l => l.body.refused (l.low.reads false) || scattered l.loads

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
def product (l : List (ℕ × ℕ)) : Body :=
  let load (l : ℕ × ℕ) := X [.lit l.1 - .lit l.2 * a]
  (l.drop 1).foldl (fun x l => x * load l) (load (l.headD (0, 0)))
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
/-- The loop inside runs over `a..a + n`, and has a cut at 40 or at 50. -/
def slid (why : String) (n : ℕ) (e : Num → Body) : Pair := (why, ⟨[⟨0, 80, e 40, n, a⟩], []⟩, ⟨[⟨0, 80, e 50, n, a⟩], []⟩)
/-- Two kernels, and the method says no to one of them at least. -/
def saidNo : List Pair := [
  ("a test on two loops", folded 80 (window 30) 8, folded 80 (window 35) 8),
  ("a test on two loops that holds in the middle alone", folded 80 (.choose true b (2 * a - 80) (Y [a, b]) (X [a, b])) 8, folded 80 (X [a, b]) 8),
  ("a test on two loops, in a store", stored 80 (window 30) [a, b] 8, stored 80 (window 35) [a, b] 8),
  ("the trip as a number, 8 trips", folded 8 (.number (a * a) * X [0]), folded 8 (.number (5 * a + 4) * X [0])),
  ("the trip as a number, 12 trips", folded 12 (.number (a * a) * X [0]), folded 12 (.number (9 * a + 6) * X [0])),
  ("the trip as a number that is nothing at the kept trips", folded 12 (.number (a * (a - 1) * (a - 10) * (a - 11)) * X [0] + X [a]), folded 12 (X [a])),
  ("six loads in a product, 9 trips", folded 9 (product [(100, 0), (101, 10), (150, 8), (148, 15), (197, 13), (198, 23)]),
    folded 9 (product [(100, 9), (101, 1), (150, 17), (148, 6), (197, 22), (198, 14)])),
  slid "a range that slides past a cut" 20 (fun k => less b k (X [b]) (Y [b])),
  slid "a short range that slides past a cut" 4 (fun k => less b k (X [b]) (Y [b])),
  ("three loads and two, in a loop of 8 trips inside, 9 trips",
    folded 9 (less b 1 (X [100]) (less b 7 (X [108 + (.rest (b - 1) 3 - 1) * (7 - 6 * .over (b - 1) 3) - 2 * a]) (X [116 - 4 * a]))) 8,
    folded 9 (less b 4 (X [100 + .rest b 2 + 7 * .over b 2 - a]) (X [108 + .rest b 2 + 7 * .over (b - 4) 2 - 3 * a])) 8),
  ("a product of two loops in an index", folded 12 (X [11 * a + (111 - 2 * a) * b]) 12, folded 12 (X [110 * a + (111 - 20 * a) * b]) 12)]
/-- One kernel, and one key. -/
def together : List Pair := [
  ("a loop turned", folded 80 (X [a]), folded 80 (X [79 - a])),
  ("a loop with a test, turned", folded 80 (less a 18 (X [a]) (Y [a])), folded 80 (less a 62 (Y [79 - a]) (X [79 - a]))),
  ("a store with a test, turned", stored 80 (middle a), stored 80 (middle (79 - a)) [79 - a]),
  ("a loop with a test, and two loops", folded 80 (less a 18 (X [a]) (Y [a])), ⟨[⟨0, 18, X [a], 1, 0⟩, ⟨18, 80, Y [a], 1, 0⟩], []⟩)]
/-- One kernel, and two keys: a match that is lost, and allowed. -/
def lost : List Pair := [("a test that changes nothing", folded 80 (less a 18 (X [a]) (X [a])), folded 80 (X [a])),
  ("two buffers, one of them turned", folded 80 (X [a] + Y [a]), folded 80 (X [a] + Y [79 - a]))]

def joins (r : Rule) (p : Pair) : Bool := key r p.2.1 = key r p.2.2
-- What each pair is, from every trip, and what the method makes of it.
#guard (apart ++ saidNo).all fun p => !joins everyTrip p
#guard (together ++ lost).all (joins everyTrip)
#guard apart.all fun p => !joins {} p
#guard together.all (joins {}) ∧ lost.all fun p => !joins {} p
#guard saidNo.all (fun p => p.2.1.refused || p.2.2.refused) ∧ (apart ++ together ++ lost).all fun p => !(p.2.1.refused || p.2.2.refused)
-- **The first two and the last two trips of every loop join twenty-five of the twenty-six pairs of two kernels.** The one left has a loop of
-- 8 trips inside, and is joined as soon as that runs whole.
#guard ((apart ++ saidNo).filter fun p => !joins today p).map (·.1) = ["three loads and two, in a loop of 8 trips inside, 9 trips"] ∧ (apart ++ saidNo).length = 26
-- It has one key for a loop and the same loop turned, and two for a loop that is cut at its test.
#guard (together ++ lost).map (joins today) = [true, true, true, false, true, true]
-- **No part can be left out:** without it a pair is joined. A short stretch that runs whole is another matter: with the places the pairs are
-- told apart with 4 for `whole` too, and without them they are not.
#guard [{ tests := false }, { bends := false }, { counts := false }, ({ places := false } : Rule)].all fun r => apart.any (joins r)
#guard (apart.all fun p => !joins { whole := 4 } p) ∧ (apart.filter (joins { places := false })).length < (apart.filter (joins { places := false, whole := 4 })).length
-- **Why it says no.** Without that a test on two loops joins two kernels, and so do the number of a trip and six loads where a stretch is long,
-- a range that slides past a cut, and the loads of a short loop inside. The places tell the product of two loops.
#guard saidNo.map (joins {}) = [true, true, true, false, false, true, true, true, true, true, false]
-- **A short loop inside is no one load.** The loads as they are written are three and two, and with those trips written out they are too many.
#guard (saidNo.drop 9 |>.take 1).all fun p => [p.2.1, p.2.2].all fun K => K.loops.all fun l => !scattered l.body.loads && scattered l.loads
-- With the tests run all along the loop inside, those on two loops and the ranges that slide are told apart. That it is so for all is argued.
#guard saidNo.map (joins { rows := true }) = [false, false, false, false, false, true, true, false, false, true, false] ∧ apart.all (fun p => !joins { rows := true } p) ∧ together.all (joins { rows := true })

/-! ### The file -/

def Num.said (a : String) : Num → Said
  | .a => (a, 9) | .b => ("b", 9) | .lit z => (toString z, 9)
  | .add x y => between "+" 5 (x.said a) (y.said a) | .sub x y => between "-" 5 (x.said a) (y.said a) | .mul x y => between "*" 6 (x.said a) (y.said a)
  | .min x y => callOf "min" [x.said a, y.said a] | .max x y => callOf "max" [x.said a, y.said a]
  | .over x k => between "/" 6 (x.said a) (toString k, 9) | .rest x k => between "%" 6 (x.said a) (toString k, 9)
def cell (a : String) (buffer : String) (p : List Num) : String := buffer ++ "[" ++ ", ".intercalate (p.map (·.said a |>.1)) ++ "]"
/-- The statements of a value, and what it is read as. `n` names are taken. -/
def Body.code (a : String) (n : ℕ) : Body → List String × Said
  | .load k p => ([s!"{a}{n} = load " ++ cell a (["X", "Y"].getD k "?") p], (s!"{a}{n}", 9))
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
    let pad := if b then "    " else "  "
    [s!"for {a} in {l.start}..{l.stop}" ++ (if k = 0 then ":" else " seed=false:")] ++ (if b then [s!"  for b in {(l.low.said a).1}..{if l.low.reads false then (l.low.said a).1 ++ " + " else ""}{l.inner}:"] else []) ++ s.map (pad ++ ·) ++
      if !K.out.isEmpty then [pad ++ cell a "O" K.out ++ " = " ++ v.1]
      else if b then [s!"    t <- add(t, {v.1}) over b", s!"  s <- add(s, t) over {a}"] else [s!"  s <- add(s, {v.1}) over {a}"]
  let sub := if K.loops.any (·.body.calls) then ["sub g(i in 0..1000) -> x:", "  x = load X[i]"] else []
  "\n".intercalate (sub ++ (K.loops.zipIdx.flatMap fun (l, k) => loop k l) ++ if K.out.isEmpty then ["O[0] = s", ""] else [""])
/-- **The file.** A pair is its two bodies. -/
def file : String :=
  let group (name : String) (l : List Pair) := lines name (l.map fun (why, K, L) => object [("why", str why), ("kernels", array [str K.code, str L.code])])
  "{\n" ++ ",\n".intercalate [group "two_keys" apart, group "two_keys_or_refused" saidNo, group "one_key" together, group "one_kernel_two_keys" lost] ++ "\n}\n"
#guard !file.contains '?'

end NormalForm.Core.Stretches
