import NormalForm.Core.FreeKey
import NormalForm.Core.HashInputsExamples
import NormalForm.Core.HashLoadsExamples
import NormalForm.Core.HashTyped
import NormalForm.Core.SizeRuns
import NormalForm.Core.Text
import NormalForm.Examples.Notation

/-!
# Pairs of kernels that are one, or two

A program that gives kernels a key is held to `proofs/one_or_two.loop`: each pair in it has one key or two. The pairs are the rows of
the tables "A test for the program" in `ARCHITECTURE.md`, those under "Ruled out" there, pairs that try named sizes, and two for free trips. This
file has them as data, answers each where a definition of the proofs can, and writes them in the text of the compiler.
-/
namespace NormalForm.Core.OneOrTwo
open Hash Text

/-- Where an answer comes from. -/
inductive How
  /-- The definitions of the proofs give it, for the kernels that are printed. -/ | computed
  /-- The same, for a model of the pair. The text stands beside it and is written by hand. -/ | modelled
  /-- It is a theorem on the expressions that are printed. -/ | proved
  /-- It is a theorem on a pair of the same shape, with a wide and a narrow type (`Typed.kept_apart`,
  `Typed.narrow_apart`). -/ | shape
  deriving DecidableEq

structure Pair where
  why : String
  one : Bool
  how : How
  left : List String
  right : List String
  /-- The answer that was computed is the one that is stated. -/ holds : Bool
  /-- Some run of `Core/SizeRuns` tells the two apart, or they are one, or they have no size to try. -/ told : Bool := true
  /-- One kernel, and a key may give two or refuse it. -/ lost : Bool := false

/-! ### The text of a kernel -/

def sizeN : Index := .axis 100
def sizeM : Index := .axis 101
/-- A loaded whole number in an index. -/
def loadedI : Index := .axis 102
def sizeK : Index := .axis 103
/-- What the marks above stand for in a text. As an extent the mark is the number itself: a loop that stores has no range. -/
def marks : List (ℕ × String) := [(100, "N"), (101, "M"), (102, "i"), (103, "K")]
def ofIndex : Index → Said
  | .lit n => (toString n, if n < 0 then 7 else 9)
  | .axis a => ((marks.lookup a).getD s!"a{a}", 9)
  | .add i j => between "+" 5 (ofIndex i) (ofIndex j)
  | .sub i j => between "-" 5 (ofIndex i) (ofIndex j)
  | .mul n i => between "*" 6 (toString n, 9) (ofIndex i)
  | .div i n => between "//" 6 (ofIndex i) (toString n, 9)
  | .mod i n => between "%" 6 (ofIndex i) (toString n, 9)
  | .min i j => callOf "minimum" [ofIndex i, ofIndex j]
  | .max i j => callOf "maximum" [ofIndex i, ofIndex j]
/-- The lines of statements. A store takes a name, so what it stores gets one. -/
def ofStmts (buffers : List String) : List Stmt → List String :=
  let at_ (b : Buffer) (i : List Index) := s!"{buffers.getD b "?"}[{", ".intercalate (i.map fun i => (ofIndex i).1)}]"
  let call : Function → Said → Said | .exp, x => callOf "exp" [x] | _, _ => ("?", 9)
  let e (x : Expr Name) := (ofExpr literal call (fun v => (s!"v{v}", 9)) x).1
  let rec go : List Stmt → List String
    | [] => []
    | .loop a n range body :: l => s!"for a{a} in 0..{(range.map fun i => (ofIndex i).1).getD ((marks.lookup n).getD (toString n))}:" ::
        (go body).map ("  " ++ ·) ++ go l
    | .load v b i :: l => s!"f32 v{v} = load {at_ b i}" :: go l
    | .assign v x :: l => s!"f32 v{v} = {e x}" :: go l
    | .choose .. :: l => "?" :: go l
    | .accum v op x over :: l =>
      let name := match op with | .add => "add" | .maximum => "maximum"
      let loops := ", ".intercalate (over.map (s!"a{·}"))
      s!"v{v} <- {name}(v{v}, {e x}) over {loops}" :: go l
    | .write b i (.leaf v) :: l => s!"{at_ b i} = v{v}" :: go l
    | .write b i x :: l => s!"f32 w = {e x}" :: s!"{at_ b i} = w" :: go l
  go
def ofKernel (K : Kernel) (buffers : List String := ["X", "O"]) : List String := ofStmts buffers K.body

/-! ### Named sizes, and whole numbers that are loaded -/

/-- A kernel at two sizes `N` and `M`, each as an index and as an extent. The text has their names. -/
abbrev Sized := Index × ℕ → Index × ℕ → Kernel
def Sized.at (K : Sized) (n m : ℕ) : Kernel := K (.lit n, n) (.lit m, m)
def Sized.text (K : Sized) : List String := ofKernel (K (sizeN, 100) (sizeM, 101))
def someSizes : List (ℕ × ℕ) := [(1, 2), (2, 1), (3, 5), (5, 3), (7, 8), (8, 7)]
/-- One at each of the sizes, or two at some. -/
def sized (why : String) (one : Bool) (K L : Sized) : Pair where
  why; one; how := .computed; left := K.text; right := L.text
  holds := if one then someSizes.all fun (n, m) => same (K.at n m) (L.at n m) else (someSizes.any fun (n, m) => apart (K.at n m) (L.at n m)) &&
    someSizes.any fun (n, m) => apart (K.at n m) (L.at m n)

/-- `O[i] = X[e]` for `i` in `0..N`. -/
def along (e : Index → Index → Index) : Sized := fun (N, n) _ => kernel [(0, [n])] [(1, [n])] do
  loop n fun i => do emit (.write 1 [i] (← load 0 [e i N]))
/-- `O[0]` is the sum of `X[0]` over a range. -/
def ranged (e : Index → Index → Index) : Sized := fun (N, _) (M, _) => kernel [(0, [1])] [(1, [1])] do
  emit (.write 1 [0] (← reduce .add 64 (fun _ => load 0 [0]) (some (e N M))))
/-- `sum of X[0] over 0..N`, and `exp` of the same over `0..M`. Neither size is an extent of a buffer. -/
def bothSizes : Sized := fun (N, _) (M, _) => kernel [(0, [1])] [(1, [1])] do
  let a ← reduce .add 64 (fun _ => load 0 [0]) (some N); let b ← reduce .add 64 (fun _ => load 0 [0]) (some M)
  emit (.write 1 [0] (a + .call .exp b))
/-- `O[0] = X[e]`, where `e` has a loaded whole number in it. -/
def through (why : String) (one : Bool) (shape : List ℕ) (e f : Index → List Index) : Pair :=
  let K (e : Index → List Index) (i : Index) := kernel [(0, shape)] [(1, [1])] do emit (.write 1 [0] (← load 0 (e i)))
  let text e := "i32 i = load I[0]" :: ofKernel (K e loadedI)
  { why, one, how := .computed, left := text e, right := text f
    holds := let l := (List.range 64).map fun (n : ℕ) => same (K e (.lit n)) (K f (.lit n)); if one then l.all id else !l.all id }

def sizes : List Pair := [
  sized "An index that is text" true (along fun i N => .sub (.sub N 1) i) fun (N, n) _ => kernel [(0, [n])] [(1, [n])] do
    loop n fun i => do emit (.write 1 [.sub (.sub N 1) i] (← load 0 [i])),
  sized "A clamp that starts near the end of the loop" false (along fun i N => .min i (.sub N 3)) (along fun i _ => i),
  sized "Small sizes alone" false (along fun i _ => .min i 5) (along fun i _ => i),
  sized "Large sizes alone" false (ranged fun N _ => .min N 3) (ranged fun _ _ => 3),
  sized "Multiples of 4 alone" false (ranged fun N _ => .mul 4 (.div N 4)) (ranged fun N _ => N),
  sized "Primes alone: all of them are odd" false (ranged fun N _ => .add (.mod N 2) 1) (ranged fun _ _ => 2),
  sized "Primes alone: all of them are odd" false (ranged fun N _ => .mul 2 (.div (.add N 1) 2)) (ranged fun N _ => .add N 1),
  sized "One order of the two sizes in all runs" false (ranged fun N M => .min M N) (ranged fun _ M => M),
  -- A size has no name, so the numbers of the two change places with their names.
  { sized "A number that a size gets by its name, or by a buffer alone" true bothSizes (fun N M => bothSizes M N) with
    holds := let L : Sized := fun N M => bothSizes M N
      let run (K : Sized) := (fp (K.at 5 3), fp (K.at 3 5)); run L = (run bothSizes).swap ∧ (run L).1 ≠ (run L).2 },
  through "A quotient as a fresh value" true [1, 64] (fun i => [.mod i 1, .div i 1]) fun i => [0, i],
  -- A quotient of a loaded number is a symbol of its operands to a key.
  { through "A quotient that belongs to its divisor" true [64] (fun i => [.div (.div i 4) 8]) fun i => [.div i 32] with lost := true }]

/-! ### The list of sizes, on pairs

Each of these reads up to three sizes and gives one number: the place of a load, or 1 where a test holds and 0 where it fails. So the answer is
computed from the indices that are printed. **No list of sizes decides:** 12 of these pairs are two kernels that agree in every run of
`Core/SizeRuns`. A size that is kept free tells them (`free_kernel` in `Core/FreeKernel`), so each has to get two keys. -/

/-- `N` first, and a third size is 7. All sizes up to 130, `M` equal, five times as large or running down, and a few far away. -/
def manySizes : List (ℕ × ℕ) :=
  (List.range 130).flatMap (fun n => [(n + 1, n + 1), (n + 1, 5 * (n + 1)), (n + 1, 130 - n)]) ++ [(8192, 1), (30000000, 1)]
abbrev AtSizes := List (ℕ × ℤ) → Option ℤ
/-- Some run tells the two apart. One size takes the first number of a run, two take the first two and three the first three. The order
of the labels is not known, so each order has to have such a run. -/
def told (x y : AtSizes) : Bool :=
  let reads (l : List ℕ) := let s := l.map (·, (1 : ℤ)); (x s).isSome && (y s).isSome
  let marks := ([[100], [100, 101], [100, 101, 103]].find? reads).getD []
  (List.range marks.length).permutations.all fun order => Sizes.runs.any fun (_, r) =>
    let s : List (ℕ × ℤ) := marks.zip (order.map fun i => (r.getD i 0 : ℤ)); x s ≠ y s
/-- The key where each size is a free name, as a trip is. A test, a clamp and a quotient are then symbols of their operands. -/
def sizeFree (x : FreeTrips.Body Index) : List ℚ :=
  Hash.list (x.hash (↑) ([100, 101, 103].map fun a => (a, FreeTrips.trip (a + 1000))))
/-- Two kernels stay two whatever the sizes of the second are called, for each of its readings `ys`. -/
def renamedApart (x : AtSizes) (ys : List AtSizes) : Bool :=
  ys.all fun y => [100, 101, 103].permutations.all fun names => manySizes.any fun (n, m) =>
    let run (names : List ℕ) : List (ℕ × ℤ) := names.zip [(n : ℤ), m, 7]; x (run [100, 101, 103]) ≠ y (run names)
/-- The readings `ys` of the second kernel have its buffers renamed. -/
def onSizes (why : String) (one : Bool) (x y : AtSizes) (free free2 : FreeTrips.Body Index) (left right : List String)
    (ys : List AtSizes := [y]) : Pair where
  why; one; how := .computed; left; right; told := one || told x y; lost := one && sizeFree free ≠ sizeFree free2
  holds :=
    let l := manySizes.map fun (n, m) => let s : List (ℕ × ℤ) := [(100, n), (101, m), (103, 7)]; (x s, y s)
    l.all (fun v => v.1.isSome && v.2.isSome) && (one = l.all fun v => v.1 = v.2) && (one || sizeFree free ≠ sizeFree free2 && renamedApart x ys)
/-- `O[0] = X[e]`, where `e` reads the sizes alone. -/
def placed (why : String) (one : Bool) (e f : Index) : Pair :=
  let text (e : Index) := [s!"f32 v = load X[{(ofIndex e).1}]", "O[0] = v"]
  onSizes why one (Index.eval · e) (Index.eval · f) (.load 0 [e]) (.load 0 [f]) (text e) (text f)
/-- `O[0]` is `a` where the test holds, and else `b`, or `a + b`. With the arm `b` the opposite test and the arms changed over are one
kernel with the first, and `M <= N` is the opposite of `M < N` once the two sizes are renamed. -/
def asked (why : String) (t u : Compare × Index × Index) (sum := false) : Pair :=
  let sign : Compare → String | .less => "<" | .most => "<=" | .equal => "=="
  let text (t : Compare × Index × Index) := ["f32 a = load A[0]", "f32 b = load B[0]",
    s!"f32 v = {(ofIndex t.2.1).1} {sign t.1} {(ofIndex t.2.2).1} ? a : {if sum then "a + b" else "b"}", "O[0] = v"]
  let value (a b : ℤ) (t : Compare × Index × Index) : AtSizes := fun s => do
    let (i, j) := (← t.2.1.eval s, ← t.2.2.eval s); some (if t.1.on i j then a else if sum then a + b else b)
  let (a, b) : FreeTrips.Body Index × FreeTrips.Body Index := (.load 0 [0], if sum then .add (.load 0 [0]) (.load 1 [0]) else .load 1 [0])
  let body : Compare × Index × Index → FreeTrips.Body Index
    | (.less, i, j) => .choose (.sub j i) a b
    | (.most, i, j) => .choose (.sub (.add j 1) i) a b
    | (.equal, i, j) => .choose (.sub (.add j 1) i) (.choose (.sub (.add i 1) j) a b) b
  onSizes why false (value 1 10 t) (value 1 10 u) (body t) (body u) (text t) (text u) [value 1 10 u, value 10 1 u]

def listed : List Pair :=
  let (N, M) := (sizeN, sizeM); let never : Compare × Index × Index := (.less, N, .lit 0)
  let up (k : ℤ) (n : ℕ) : Index := .div (.add N (.lit k)) n
  let two (k l : ℤ) : Index := .sub (.min N (.lit k)) (.min N (.lit l))
  [ asked "Two sizes that are never equal" (.equal, M, N) never,
    asked "Two sizes that are never equal" (.equal, M, N) (.equal, M, .add N (.lit 100)),
    asked "Two sizes that are never equal" (.less, M, N) (.most, M, N) (sum := true),
    asked "No size in the middle" (.less, N, .lit 100) (.less, N, .lit 50),
    placed "No size in the middle" false (two 100 50) (two 90 40),
    -- `N % 3 = 1` and `N % 4 = 1`, each as 1 or 0. The other two sizes are there so that `N` can be the third.
    placed "Two remainders that go together at every prime of one place" false (.add (.mod (.mod N 3) 2) (.add M (.mul 2 sizeK)))
      (.add (.mod (.mod (.mod N 4) 3) 2) (.add M (.mul 2 sizeK))),
    asked "A test between two sizes of the list" (.less, N, .lit 100) (.less, N, .lit 90),
    asked "A test between two sizes of the list" (.equal, N, .lit 100) never,
    asked "A test between two sizes of the list" (.less, M, .mul 5 N) (.less, M, .mul 6 N),
    placed "A clamp between two sizes of the list" false (.min (.mul 4 N) (.lit 100))
      (.min (.min (.mul 4 N) (.add N (.lit 60))) (.lit 100)),
    placed "A clamp above the list" false (.min N (.lit 20000000)) N,
    placed "A remainder in the middle" false (up 7 16) (up 8 16),
    placed "A remainder in the middle" false (.div (.mod N 16) 4) (.mul 3 (.div (.mod N 16) 8)),
    asked "A remainder in the middle" (.equal, .mod N 16, .lit 7) never,
    asked "A remainder in the middle" (.equal, .mod N 16, .lit 0) (.equal, .mod N 32, .lit 0),
    placed "A divisor that does not divide 430080" false (up 8 9) (.add (.div N 9) (.lit 1)),
    placed "A divisor that does not divide 430080" false (up 8191 8192) (.add (.div N 8192) (.lit 1)),
    asked "A divisor that does not divide 430080" (.equal, .mod N 9, .lit 0) never,
    placed "Sizes that are compared by their text" true (.mul 2 N) (.add N N),
    placed "Sizes that are compared by their text" true (.div (.div N 32) 2) (.div N 64),
    placed "Sizes that are compared by their text" true (.add (.min M N) (.max M N)) (.add M N),
    placed "Sizes that are compared by their text" true (.min (.mul 2 N) (.lit 100)) (.min (.min (.mul 2 N) (.add N (.lit 95))) (.lit 100))]
-- The pairs above that the runs tell apart: the first six of those that are two. With the sizes free all 18 have two keys (`holds`). Of the
-- four that are one, a sum has one key, and a quotient or a clamp in another spelling has two.
#guard (listed.filter (!·.one)).map (·.told) = List.replicate 6 true ++ List.replicate 12 false ∧
  (listed.filter (·.one)).map (·.lost) = [false, true, true, true]

/-- A test that a loop over `0..N` can bring out both ways, and that no run of `Core/SizeRuns` does. A key may not settle it, since the end of the
loop is not known. *The quotient* is for a key that takes the greatest number of 64 bits for an end it does not know: that number divided by
`2 ^ 32` is less than `2 ^ 31`, and a test on a sum alone never shows it. -/
def farTests : List Pair :=
  let i : Index := .axis 0
  [("A test of a trip against a number that no size of the list reaches", "i < 13000000", i, 13000000, 13000000),
    ("A test of a trip against a number past 2^44", "i < 20000000000000", i, 20000000000000, 20000000000000),
    ("A test of a quotient, where the end of the loop is not known", "i // 4294967296 < 2147483648", .div i (2 ^ 32), 2 ^ 31, 2 ^ 63)].map
  fun (why, test, of, (most : ℤ), (n : ℤ)) =>
  let text (v : String) := ["for i in 0..N:", "  f32 x = load X[i]", "  f32 y = load Y[i]", s!"  f32 v = {v}", "  O[i] = v"]
  let before : Index := .sub (.lit most) of; let x : FreeTrips.Body Index := .load 0 [i]
  let key (v : FreeTrips.Body Index) := Hash.list (v.hash (↑) [(0, FreeTrips.trip 100)])
  { why, one := false, how := .modelled, told := false, left := text s!"{test} ? x : y", right := text "copy(x)"
    -- the test holds up to the trip `n - 1`, and not at the trip `n`
    holds := ([0, 1].all fun b => key (.choose before x (.load 1 [i])) ≠ key (.load b [i])) ∧ before.eval [(0, n - 1)] = some 1 ∧ before.eval [(0, n)] = some 0 }

/-! ### Tests on loaded values

Five pairs of the table are left out. Each is one computation, and a key that has both arms of a choice in it tells the two apart: always
for a row that cannot be, `x + 1 < y + 2` for `x < y + 1`, and a comparison of whole numbers for its opposite. For two stores under
opposite tests and for a test as a value, until choices are written in one form. -/

def chosen (test yes no : String) (loads : List String) : List String := loads ++ [s!"f32 v = {test} ? {yes} : {no}", "O[0] = v"]
def whole (l : List String) : List String := l.map fun v => s!"i32 {v} = load {v.capitalize}[0]"
def float (l : List String) : List String := l.map fun v => s!"f32 {v} = load {v.capitalize}[0]"
def _root_.NormalForm.Core.Hash.Gated.renamed (g : Buffer → Buffer) : Gated → Gated
  | .plain t => .plain (map (fun c => ⟨g c.buffer, c.place⟩) t)
  | .apply e parts => .apply e fun i => (parts i).renamed g
  | .choose w is x y a b => .choose w is (x.renamed g) (y.renamed g) (a.renamed g) (b.renamed g)
def _root_.NormalForm.Core.Hash.Gated.reads : Gated → List Buffer
  | .plain t => (leaves t).map (·.buffer)
  | .apply _ parts => (List.ofFn fun i => (parts i).reads).flatten
  | .choose _ _ x y a b => x.reads ++ y.reads ++ a.reads ++ b.reads
/-- Two kernels, whatever the buffers of the second are called. -/
def two (s t : Gated) : Bool := let l := (s.reads ++ t.reads).dedup
  l.permutations.all fun g => !agree s (t.renamed fun b => ((l.zip g).lookup b).getD b)

/-- "And" and "or" of a truth value `c` and a loaded `x`: each asks whether `x` is other than 0. That is the truth value `t`, and with it a
product is right (`flag_says`). With `x` itself in the product it is another kernel. -/
def flags : List Pair :=
  let t : Gated := .choose false .equal x 0 0 1
  let loads := "bool c = load C[0]" :: float ["x", "y"]
  let read (test : String) := loads ++ [s!"bool t = {test}", "f32 v = where(t, y, 0.0)", "O[0] = v"]
  let times (v : String) := loads ++ ["f32 p = x * y", s!"f32 v = {v}", "O[0] = v"]
  [{ why := "An and with a loaded value, or a product with it", one := false, how := .modelled
     left := read "c && x", right := times "where(c, p, 0.0)"
     holds := let both := c.when (t.when y 0) 0; agree both (c.when (t * y) 0) ∧ two both (c.when (x * y) 0) },
   { why := "An or with a loaded value, or a product with it", one := false, how := .modelled
     left := read "c || x", right := times "where(c, y, p)"
     holds := let either := c.when y (t.when y 0); agree either (c.when y (t * y)) ∧ two either (c.when y (x * y)) }]
def tests : List Pair := flags ++ [
  { why := "Float tests answered with numbers", one := false, how := .modelled
    left := chosen "x * (y + z) < c" "a" "b" (float ["x", "y", "z", "c", "a", "b"])
    right := chosen "x * y + x * z < c" "a" "b" (float ["x", "y", "z", "c", "a", "b"])
    holds := two (.choose false .less (x * (y + z)) c a b) (.choose false .less (x * y + x * z) c a b) },
  { why := "A float test turned around: a NaN fails both", one := false, how := .modelled
    left := chosen "x < y" "a" "b" (float ["x", "y", "a", "b"]), right := chosen "y <= x" "b" "a" (float ["x", "y", "a", "b"])
    holds := two (.choose false .less x y a b) (.choose false .most y x b a) },
  { why := "Too few runs, or numbers from too far", one := false, how := .modelled
    left := chosen "x == 3" "a" "b" (whole ["x"] ++ float ["a", "b"]), right := float ["b"] ++ ["O[0] = b"]
    holds := two (.choose true .equal x 3 a b) b },
  { why := "A cell that is not stored counted as 0", one := false, how := .modelled
    left := whole ["x"] ++ ["if 0 < x:", "  f32 a = load A[0]", "  O[0] = a"]
    right := chosen "0 < x" "a" "0.0" (whole ["x"] ++ float ["a"])
    holds := two (held c [(m, a)]) (.choose true .less 0 x a 0) },
  { why := "A sum of bytes that does not wrap", one := false, how := .modelled
    left := ["u8 i = load I[0]", "u8 j = load J[0]", "u8 s = i + j", "f32 v = load X[s // 2]", "O[0] = v"]
    right := ["u8 i = load I[0]", "u8 j = load J[0]", "i32 s = i + j", "f32 v = load X[s // 2]", "O[0] = v"]
    holds := let half (s : Index) := (Index.div s 2).eval [(0, 200), (1, 100)]; half (.mod (.add (.axis 0) (.axis 1)) 256) ≠
      half (.add (.axis 0) (.axis 1)) }]

/-! ### Types -/

section Types
open Typed (Sig Base Facts)

inductive Width | f16 | bf16 | f32 | i16 | i32
  deriving DecidableEq
def Width.name : Width → String
  | .f16 => "f16" | .bf16 => "bf16" | .f32 => "f32" | .i16 => "i16" | .i32 => "i32"
/-- Types with a maximum and conversions. Which has every number of which is as in the table of "With types". There is no `f64`:
the compiler computes nothing at that type, so two kernels that only an operation at `f64` tells apart are one to it. -/
def widths : Sig := {
  Ty := Width, Op := Empty, Lit _ := ℚ, Pick _ := Unit, pick _ := max, Place := nofun, takes := nofun, gives := nofun
  infinite := nofun
  Way := Unit, float t := t ∈ [.f16, .bf16, .f32], same _ _ := True, cast _ _ _ := none, value := nofun
  holds s r := s = r ∨ (s, r) ∈ [(.f32, .f16), (.f32, .bf16), (.f32, .i16), (.i32, .i16)] }
abbrev Of (t : Width) := Typed.Expr widths ℕ t
def input (t : Width) (n : ℕ) : Of t := .leaf (S := widths) (t := t) n
def num {t : Width} (q : ℚ) : Of t := .lit (S := widths) (t := t) q
def into {s : Width} (t : Width) (x : Of s) : Of t := .conv (S := widths) () t x
def minus {t : Width} (x : Of t) : Of t := .mul (num (-1)) x
def larger {t : Width} (x y : Of t) : Of t := .pick (S := widths) (t := t) () x y

/-- The lines ahead of a value, how many names they take, and its text. A conversion and an operation at a type get a name each. -/
def ofTyped : {t : Width} → Of t → ℕ → List String × ℕ × String
  | _, .lit q, k => ([], k, (literal q).1)
  | _, .leaf n, k => ([], k, ["x", "y", "z"].getD n "?")
  | t, .add x y, k => two t k (ofTyped x) (ofTyped y) fun x y => s!"{x} + {y}"
  | t, .mul x y, k => two t k (ofTyped x) (ofTyped y) fun x y => if x = "-1.0" then s!"-{y}" else s!"{x} * {y}"
  | t, .pick _ x y, k => two t k (ofTyped x) (ofTyped y) fun x y => s!"maximum({x}, {y})"
  | _, .app f _, _ => nomatch f
  | t, .conv _ _ x, k => let (l, k, x) := ofTyped x k; (l ++ [s!"{t.name} v{k} = copy({x})"], k + 1, s!"v{k}")
where two (t : Width) (k : ℕ) (x y : ℕ → List String × ℕ × String) (f : String → String → String) :
    List String × ℕ × String :=
  let (l, k, x) := x k; let (m, k, y) := y k; (l ++ m ++ [s!"{t.name} v{k} = {f x y}"], k + 1, s!"v{k}")
/-- A kernel that stores the value. Its inputs have the type `s`, each from a buffer of its own. -/
def ofValue (s : Width) (inputs : ℕ) {t : Width} (e : Of t) : List String :=
  let (l, _, v) := ofTyped e 0
  ((["x", "y", "z"].take inputs).map fun x => s!"{s.name} {x} = load {x.capitalize}[0]") ++ l ++ [s!"O[0] = {v}"]

abbrev Alike {t : Width} (x y : Of t) : Prop := Typed.Same (S := widths) (α := ℕ) (Base ⊔ Facts) t x y
/-- A pair that is one, with its proof. -/
def proved (why : String) (s : Width) (inputs : ℕ) {t : Width} (x y : Of t) (_ : Alike x y) : Pair :=
  { why, one := true, how := .proved, left := ofValue s inputs x, right := ofValue s inputs y, holds := true }
def apartBy (how : How) (why : String) (s : Width) (inputs : ℕ) {t : Width} (x y : Of t) : Pair :=
  { why, one := false, how, left := ofValue s inputs x, right := ofValue s inputs y, holds := true }

/-- A pair of `Typed.narrow_apart`, with the lines behind its three inputs. An operand is not converted in a line of its own here. -/
def stored (why : String) (s : Width) (left right : List String) : Pair :=
  let kernel (l : List String) := ofValue s 3 (input s 0) |>.take 3 |> (· ++ l ++ [s!"O[0] = v{l.length - 1}"])
  { why, one := false, how := .shape, left := kernel left, right := kernel right, holds := true }

theorem law {t : Width} {x y : Of t} (h : Base (S := widths) t x y) : Alike x y := .law (.inl h)
theorem fact {t : Width} {x y : Of t} (h : Facts (S := widths) t x y) : Alike x y := .law (.inr h)
/-- Wider and back is nothing. -/
theorem wider {s t : Width} (x : Of s) (h : widths.holds t s) : Alike (into s (into t x)) x :=
  .trans (fact (.through () () s x h)) (fact (.own () x))
theorem none_left {t : Width} : Alike (num ((1 : ℚ) + (-1 : ℚ)) : Of t) (num 0) := by
  rw [show num ((1 : ℚ) + (-1 : ℚ)) = (num 0 : Of t) from congrArg num (by norm_num)]; exact .refl _
theorem finite {S : Sig} (c : S.Way) {s} (t : S.Ty) (n : ℕ) : (Typed.Expr.conv c t (.leaf n : Typed.Expr S ℕ s)).Finite := by
  simp only [Typed.Expr.Finite]
/-- What is taken away again is nothing. -/
theorem taken {t : Width} (x y : Of t) (h : y.Finite) : Alike (.add (.add x y) (minus y)) x :=
  .trans (law (.add_assoc ..)) <| .trans (.add (.refl x) <| .trans (.add (.symm (law (.one_mul y))) (.refl _)) <|
    .trans (law (.like (S := widths) (t := t) (1 : ℚ) (-1 : ℚ) h)) <|
      .trans (.mul none_left (.refl _)) (law (.zero_mul h))) (law (.add_zero x))
/-- Literals are added exactly. -/
theorem literals {t : Width} (x : Of t) {p q r : ℚ} (h : p + q = r) : Alike (.add (.add x (num p)) (num q)) (.add x (num r)) :=
  .trans (law (.add_assoc ..)) (.add (.refl x) (h ▸ law (.add_lit (S := widths) (t := t) p q)))

/-- A whole number that is not negative, rounded to `digits` binary digits: to the nearest, and from the middle to the even one. An `f32`
has 24, an `f16` 11 and a `bf16` 8. -/
def nearest (digits n : ℕ) : ℕ :=
  let unit := 2 ^ (n.size - digits); let (q, r) := (n / unit, n % unit)
  unit * if unit < 2 * r ∨ 2 * r = unit ∧ q % 2 = 1 then q + 1 else q
#guard [(24, 2 ^ 24 + 1), (24, 2 ^ 24 + 3), (11, 4113), (8, 4113), (8, 4112)].map (fun (d, n) => nearest d n) =
  [2 ^ 24, 2 ^ 24 + 4, 4112, 4128, 4096]

-- A key need not know when a conversion is exact, so three of these may get two keys. Those that are two stay two under any names: a pair
-- has one buffer, or a renaming only turns a sum or a product round, or the theorem has every order of the names.
def types : List Pair := [
  proved "No table of what a value came from" .f16 1
    (into .f16 (into .f32 (input .f16 0))) (input .f16 0) (wider _ (by simp [widths])),
  { proved "A mark that the operation sets" .f16 2
      (into .f16 (.add (.add (into .f32 (input .f16 0)) (into .f32 (input .f16 1))) (minus (into .f32 (input .f16 1)))))
      (input .f16 0) (.trans (.conv _ _ (taken _ _ (finite (S := widths) _ _ _))) (wider _ (by simp [widths]))) with lost := true },
  apartBy .shape "A rounding that is dropped" .f32 1 (into .f32 (into .f16 (input .f32 0))) (input .f32 0),
  apartBy .shape "An operation without its type" .f16 2 (into .f32 (.add (input .f16 0) (input .f16 1)))
    (.add (into .f32 (input .f16 0)) (into .f32 (input .f16 1))),
  { apartBy .modelled "An operation without its type, and an f32 that rounds nothing" .i32 2
      (into .f32 (.add (input .i32 0) (input .i32 1))) (.add (into .f32 (input .i32 0)) (into .f32 (input .i32 1))) with
    holds := let r := nearest 24; let (i, j) := (2 ^ 24 + 1, 1); r (i + j) ≠ r (r i + r j) },
  apartBy .shape "An f32 that rounds nothing in a conversion, a table of types that is too kind, or a run on small numbers" .i32 1
    (into .i32 (into .f32 (input .i32 0))) (input .i32 0),
  { proved "The same at i16, which f32 has" .i16 1 (into .i16 (into .f32 (input .i16 0))) (input .i16 0) (wider _ (by simp [widths])) with
    lost := true },
  proved "A rounding behind each factor" .f16 3 (.mul (.mul (input .f16 0) (input .f16 1)) (input .f16 2))
    (.mul (input .f16 0) (.mul (input .f16 1) (input .f16 2)))
    (law (.mul_assoc ..)),
  stored "A product at f16, or one at f32 that is rounded at its end" .f16 ["f16 v0 = x * y", "f16 v1 = v0 * z"]
    ["f32 v0 = x * y", "f32 v1 = v0 * z", "f16 v2 = copy(v1)"],
  stored "A sum at f16, or one at f32 that is rounded at its end" .f16 ["f16 v0 = x + y", "f16 v1 = v0 + z"]
    ["f32 v0 = x + y", "f32 v1 = v0 + z", "f16 v2 = copy(v1)"],
  stored "A rounding behind each factor at bf16, where nothing is computed" .bf16 ["bf16 v0 = x * y", "bf16 v1 = v0 * z", "f32 v2 = v1 + x"]
    ["bf16 v0 = y * z", "bf16 v1 = x * v0", "f32 v2 = v1 + x"],
  { proved "A minus or a maximum that is rounded" .f16 2 (into .f16 (larger (into .f32 (input .f16 0)) (minus (into .f32 (input .f16 1)))))
      (larger (input .f16 0) (minus (input .f16 1)))
      (.trans (.conv _ _ (.trans (.pick _ (.refl _)
        (.symm (fact (.sign (S := widths) (r := .f16) (t := .f32) () _ (by simp [widths]) (by simp [widths]) (by simp [widths])))))
        (.symm (fact (.pick (S := widths) (r := .f16) (t := .f32) () () () _ _ (by simp [widths]) trivial))))) (wider _ (by simp [widths]))) with
    lost := true },
  { apartBy .modelled "Two roundings made one" .f32 1 (into .bf16 (into .f16 (input .f32 0))) (into .bf16 (input .f32 0)) with
    holds := nearest 8 (nearest 11 4113) ≠ nearest 8 4113 },
  proved "Literals that are rounded" .f32 1 (.add (.add (input .f32 0) (num (1 + 1 / 2 ^ 24 : ℚ))) (num (1 / 2 ^ 24 : ℚ)))
    (.add (input .f32 0) (num (1 + 1 / 2 ^ 23 : ℚ)))
    (literals _ (by norm_num)),
  { why := "A quotient in a value that is cut to a whole number", one := false, how := .modelled
    left := ["for i in 0..8:", "  f32 v = i / 3", "  O[i] = v"], right := ["for i in 0..8:", "  f32 v = i // 3", "  O[i] = v"]
    holds := let i := Index.axis 0; let key (x : FreeTrips.Body Index) := FreeTrips.Put.hash (↑) ⟨[(0, 8)], 1, [i], x⟩
      key (.div (.number i) (.lit 3)) ≠ key (.number (.div i 3)) ∧ (List.range 8).any fun n => (n / 3 : ℚ) ≠ (n / 3 : ℕ) }]

end Types

/-! ### What was ruled out -/

/-- `O[0]` from the first cell of `X`. -/
def ofX (f : Expr Name → Expr Name) : Kernel := kernel [(0, [1])] [(1, [1])] do emit (.write 1 [0] (f (← load 0 [0])))
def ruledOut : List Pair :=
  let ofLoad why (f g : Expr Name → Expr Name) : Pair :=
    { why, one := true, how := .computed, left := ofKernel (ofX f), right := ofKernel (ofX g), holds := same (ofX f) (ofX g) }
  [{ why := "Only the cells on a cycle read in the written order. A cell is loaded ahead of its store, so it may be refused"
     one := true, how := .computed
     lost := true
     left := ofKernel (handed false) ["X", "A", "C", "E"], right := ofKernel (handed true) ["X", "A", "C", "E"]
     holds := tab (handed false) = tab (handed true) },
   ofLoad "The label of a buffer from the text around its loads" (fun x => x + 2 * x) (fun x => 3 * x),
   ofLoad "The label of a buffer from a derivative" (fun x => .max (.max x x) x) fun x => .max x (.max x x)]

/-! ### Loops that are read once, with free trips -/

/-- Two kernels each. A program that runs these loops whole tests nothing of the rule for free trips (`Core/FreeTrips`). -/
def freeTrips : List Pair :=
  let of (why : String) (shapes : List (List ℕ)) (m l : M (Expr Name)) : Pair :=
    let K (m : M (Expr Name)) := kernel (shapes.zipIdx.map fun (s, b) => (b, s)) [(2, [1])] do emit (.write 2 [0] (← m))
    { why, one := false, how := .computed
      holds := (List.range shapes.length).permutations.all fun g => apart (renameKernel (fun b => g.getD b b) (K m)) (K l)
      left := ofKernel (K m) ["X", "Y", "O"], right := ofKernel (K l) ["X", "Y", "O"] }
  let half (x : Expr Name) : Expr Name := .lit (1 / 2) * x
  let three (i : Index → Index → Index) := reduce .add 12 fun a => reduce .add 9 fun b => reduce .add 10 fun c => load 0 [i a b, c]
  [of "A loop inside that takes the number of the loop around it, whose trip comes in through a value" [[12], [12]]
      (reduce .add 12 fun a => do let x ← load 0 [a]; reduce .add 12 fun b => do return x * (← load 1 [b]))
      (reduce .add 12 fun a => do
        let x ← load 0 [a]; let y ← load 1 [a]; let z ← load 1 [.sub 11 a]
        reduce .add 12 fun _ => return half (x * y) + half (x * z)),
   of "A fold whose key does not say which number its loop took" [[12, 10]] (three fun a _ => a) (three fun _ b => b)]

/-! ### Buffers that tie -/

/-- Two kernels each, under every renaming of the buffers they load. A label that two of these share joins them (`Core/FreeKernel`). -/
def ties : List Pair :=
  let of (why : String) (m l : M (Expr Name)) : Pair :=
    let K (m : M (Expr Name)) := kernel ((List.range 4).map (·, [2])) [(4, [1])] do emit (.write 4 [0] (← m))
    { why, one := false, how := .computed
      holds := (List.range 4).permutations.all fun g => apart (renameKernel (fun b => g.getD b b) (K m)) (K l)
      left := ofKernel (K m) ["P", "Q", "B", "C", "O"], right := ofKernel (K l) ["P", "Q", "B", "C", "O"] }
  let hidden (u : ℕ) : M (Expr Name) := do
    let p ← load 0 [0]; let q ← load 1 [0]; let b ← load 2 [0]; let c ← load u [1]
    return (p - q) * (p - q) * (b * c)
  let crossed (u v : ℕ) : M (Expr Name) := do
    let p ← load 0 [0]; let q ← load 1 [0]; let x ← load u [1]; let y ← load v [1]
    return p * x + q * y
  [of "Two buffers that do not move the key while two others have one label" (hidden 3) (hidden 2),
   of "Two buffers that change places in both kernels" (crossed 0 1) (crossed 1 0)]

/-! ### The file -/

def pairs : List Pair := sizes ++ listed ++ farTests ++ tests ++ types ++ ruledOut ++ freeTrips ++ ties
-- Every answer that Lean can give is the one that is stated, and every kernel has a text.
#guard pairs.all fun p => p.holds ∧ (p.left ++ p.right).all fun l => !(l.replace " ? " "").contains '?'
-- How many answers have which ground.
#guard [How.computed, .modelled, .proved, .shape].map (fun h => (pairs.filter (·.how = h)).length) = [40, 13, 6, 6]

def How.text : How → String
  | .computed => "Computed in Lean." | .modelled => "Computed in Lean, for a model that stands beside this text."
  | .proved => "Proved in Lean." | .shape => "Proved in Lean for a pair of this shape, with a wide and a narrow type."
def file : String := "\n".intercalate (
  ["# Pairs of kernels: `same` is one kernel in another spelling and has one key, `apart` is another kernel and has another.",
   "# A kernel is meant up to the names of its buffers and of its sizes: no renaming takes one of two that are `apart` to the other.",
   "# A kernel that is `apart` may be refused too: that joins nothing.",
   "# `same or two keys` is one kernel, and a key may give two or refuse it: a match is lost, and nothing is joined.",
   "# `apart` holds for a kernel with named sizes even where no run of sizes.json tells the two apart. One key there was no fault while a",
   "# comparison came behind the key. Now nothing does, and one key runs one kernel for the other. So a run may compute with the number of",
   "# a size, and it may not settle a test, a clamp or a quotient by it, unless that comes out one way at every size.",
   "# Lean writes this file and never a person: see proofs/NormalForm/Core/OneOrTwo.lean.",
   "# The type of a line is that of its value. A float operation is computed at f16 where all its operands and its value are f16, and at",
   "# f32 everywhere else. Then it is converted to the type of the line. An operation on whole numbers alone is computed at their common",
   "# type, or at the type of the line where that is a wider whole type. Nothing is computed at f64 or bf16."] ++
  pairs.flatMap fun p => ["", s!"# {p.why}. {p.how.text}", "# kernel"] ++ p.left ++
    [if p.lost then "# same or two keys" else if p.one then "# same" else "# apart"] ++ p.right) ++ "\n"

end NormalForm.Core.OneOrTwo
