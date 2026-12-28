import NormalForm.Core.HashInputsExamples
import NormalForm.Core.HashLoadsExamples
import NormalForm.Core.HashTyped
import NormalForm.Core.OpsJson

/-!
# Pairs of kernels that are one, or two

A program that gives kernels a key is held to `proofs/one_or_two.loop`: each pair in it has one key or two. The pairs are the rows of
the tables "A test for the program" in `ARCHITECTURE.md` and those under "Ruled out" there. This file has them as data, answers each
where a definition of the proofs can, and writes them in the text of the compiler. `Core/OneOrTwoFile` holds the two together.
-/
namespace NormalForm.Core.OneOrTwo
open Hash Ops.File

/-- Where an answer comes from. -/
inductive How
  /-- The definitions of the proofs give it, for the kernels that are printed. -/ | computed
  /-- The same, for a model of the pair. The text stands beside it and is written by hand. -/ | modelled
  /-- It is a theorem on the expressions that are printed. -/ | proved
  /-- It is a theorem on a pair of the same shape, with a wide and a narrow type (`Typed.kept_apart`). -/ | shape
  /-- Nothing here checks it. -/ | stated
  deriving DecidableEq

structure Pair where
  why : String
  one : Bool
  how : How
  left : List String
  right : List String
  /-- The answer that was computed is the one that is stated. -/ holds : Bool

/-! ### The text of a kernel -/

def sizeN : Index := .axis 100
def sizeM : Index := .axis 101
/-- A loaded whole number in an index. -/
def loadedI : Index := .axis 102
/-- What the marks above stand for in a text. As an extent the mark is the number itself: a loop that stores has no range. -/
def marks : List (ℕ × String) := [(100, "N"), (101, "M"), (102, "i")]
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
def ofExpr {α : Type} (f : α → String) : Expr α → Said
  | .lit q => literal q
  | .leaf a => (f a, 9)
  | .add x y => between "+" 5 (ofExpr f x) (ofExpr f y)
  | .sub x y => between "-" 5 (ofExpr f x) (ofExpr f y)
  | .neg x => minusOf (ofExpr f x)
  | .mul x y => between "*" 6 (ofExpr f x) (ofExpr f y)
  | .max x y => callOf "maximum" [ofExpr f x, ofExpr f y]
  | .div x y => between "/" 6 (ofExpr f x) (ofExpr f y)
  | .call .exp x => callOf "exp" [ofExpr f x]
  | .call _ _ => ("?", 9)
/-- The lines of statements. A store takes a name, so what it stores gets one. -/
def ofStmts (buffers : List String) : List Stmt → List String :=
  let at_ (b : Buffer) (i : List Index) := s!"{buffers.getD b "?"}[{", ".intercalate (i.map fun i => (ofIndex i).1)}]"
  let e (x : Expr Name) := (ofExpr (fun v => s!"v{v}") x).1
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
  holds := if one then someSizes.all fun (n, m) => same (K.at n m) (L.at n m) else someSizes.any fun (n, m) => apart (K.at n m) (L.at n m)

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
  sized "The last trips left out" false (along fun i N => .min i (.sub N 3)) (along fun i _ => i),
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
  through "A quotient that belongs to its divisor" true [64] (fun i => [.div (.div i 4) 8]) fun i => [.div i 32]]

/-! ### Tests on loaded values

Three pairs of the table are left out. They are one computation, and the second hash of a choice tells them apart: a row that cannot
be, `x + 1 < y + 2` for `x < y + 1`, and a comparison of whole numbers for its opposite. -/

def chosen (test yes no : String) (loads : List String) : List String := loads ++ [s!"f32 v = {test} ? {yes} : {no}", "O[0] = v"]
def whole (l : List String) : List String := l.map fun v => s!"i32 {v} = load {v.capitalize}[0]"
def float (l : List String) : List String := l.map fun v => s!"f32 {v} = load {v.capitalize}[0]"
def tests : List Pair := [
  { why := "Float tests answered with numbers", one := false, how := .modelled
    left := chosen "x * (y + z) < c" "a" "b" (float ["x", "y", "z", "c", "a", "b"])
    right := chosen "x * y + x * z < c" "a" "b" (float ["x", "y", "z", "c", "a", "b"])
    holds := !agree (.choose false .less (x * (y + z)) c a b) (.choose false .less (x * y + x * z) c a b) },
  { why := "A float test turned around: a NaN fails both", one := false, how := .modelled
    left := chosen "x < y" "a" "b" (float ["x", "y", "a", "b"]), right := chosen "y <= x" "b" "a" (float ["x", "y", "a", "b"])
    holds := !agree (.choose false .less x y a b) (.choose false .most y x b a) },
  { why := "Too few runs, or numbers from too far", one := false, how := .modelled
    left := chosen "x == 3" "a" "b" (whole ["x"] ++ float ["a", "b"]), right := float ["b"] ++ ["O[0] = b"]
    holds := !agree (.choose true .equal x 3 a b) b },
  { why := "A cell that is not stored counted as 0", one := false, how := .modelled
    left := whole ["x"] ++ ["if 0 < x:", "  f32 a = load A[0]", "  O[0] = a"]
    right := chosen "0 < x" "a" "0.0" (whole ["x"] ++ float ["a"])
    holds := !agree (held c [(m, a)]) (.choose true .less 0 x a 0) },
  { why := "Order of stores, or the opposite of a flag. Choices are written in one form ahead of the key", one := true, how := .modelled
    left := whole ["x"] ++ ["m = 0 < x", "n = logical_not(m)", "if m:", "  f32 a = load A[0]", "  O[0] = a",
      "if n:", "  f32 b = load B[0]", "  O[0] = b"]
    right := chosen "0 < x" "a" "b" (whole ["x"] ++ float ["a", "b"])
    holds := [[(m, a), (1 - m, b)], [(1 - m, b), (m, a)]].all fun l => agree (held c l) (.choose true .less 0 x a b) },
  { why := "A comparison that is hashed. Choices are written in one form ahead of the key", one := true, how := .modelled
    left := whole ["x"] ++ float ["a"] ++ ["m = 0 < x", "f32 v = m * a", "O[0] = v"]
    right := chosen "0 < x" "a" "0.0" (whole ["x"] ++ float ["a"])
    holds := agree (m * a) (.choose true .less 0 x a 0) },
  { why := "A sum of bytes that does not wrap", one := false, how := .modelled
    left := ["u8 i = load I[0]", "u8 j = load J[0]", "u8 s = i + j", "f32 v = load X[s // 2]", "O[0] = v"]
    right := ["u8 i = load I[0]", "u8 j = load J[0]", "i32 s = i + j", "f32 v = load X[s // 2]", "O[0] = v"]
    holds := let half (s : Index) := (Index.div s 2).eval [(0, 200), (1, 100)]; half (.mod (.add (.axis 0) (.axis 1)) 256) ≠
      half (.add (.axis 0) (.axis 1)) }]

/-! ### Types -/

section Types
open Typed (Sig Base Facts)

inductive Width | f16 | f32 | f64 | i16 | i32
  deriving DecidableEq
def Width.name : Width → String
  | .f16 => "f16" | .f32 => "f32" | .f64 => "f64" | .i16 => "i16" | .i32 => "i32"
/-- Types with a maximum and conversions. Which has every number of which is as in the table of "With types". -/
def widths : Sig := {
  Ty := Width, Op := Empty, Lit _ := ℚ, Pick _ := Unit, pick _ := max, Place := nofun, takes := nofun, gives := nofun
  infinite := nofun
  Way := Unit, float t := t ∈ [.f16, .f32, .f64], same _ _ := True, cast _ _ _ := none, value := nofun
  holds s r := s = r ∨ (s, r) ∈ [(.f32, .f16), (.f32, .i16), (.f64, .f16), (.f64, .f32), (.f64, .i16), (.f64, .i32), (.i32, .i16)] }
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

def types : List Pair := [
  proved "No table of what a value came from" .f16 1
    (into .f16 (into .f32 (input .f16 0))) (input .f16 0) (wider _ (by simp [widths])),
  proved "A mark that the operation sets" .f16 2
    (into .f16 (.add (.add (into .f32 (input .f16 0)) (into .f32 (input .f16 1))) (minus (into .f32 (input .f16 1)))))
    (input .f16 0) (.trans (.conv _ _ (taken _ _ (finite (S := widths) _ _ _))) (wider _ (by simp [widths]))),
  apartBy .shape "A rounding that is dropped" .f32 1 (into .f32 (into .f16 (input .f32 0))) (input .f32 0),
  apartBy .shape "An operation without its type" .f16 2 (into .f32 (.add (input .f16 0) (input .f16 1)))
    (.add (into .f32 (input .f16 0)) (into .f32 (input .f16 1))),
  apartBy .shape "An operation without its type" .f32 2 (into .f64 (.add (input .f32 0) (input .f32 1)))
    (.add (into .f64 (input .f32 0)) (into .f64 (input .f32 1))),
  apartBy .shape "An f32 that rounds nothing in a conversion" .f64 1 (into .f64 (into .f32 (input .f64 0))) (input .f64 0),
  apartBy .shape "A table of types that is too kind, or a run on small numbers" .i32 1
    (into .i32 (into .f32 (input .i32 0))) (input .i32 0),
  proved "The same at i16, which f32 has" .i16 1 (into .i16 (into .f32 (input .i16 0))) (input .i16 0) (wider _ (by simp [widths])),
  proved "A rounding behind each factor" .f16 3 (.mul (.mul (input .f16 0) (input .f16 1)) (input .f16 2))
    (.mul (input .f16 0) (.mul (input .f16 1) (input .f16 2)))
    (law (.mul_assoc ..)),
  proved "A minus or a maximum that is rounded" .f16 2 (into .f16 (larger (into .f32 (input .f16 0)) (minus (into .f32 (input .f16 1)))))
    (larger (input .f16 0) (minus (input .f16 1)))
    (.trans (.conv _ _ (.trans (.pick _ (.refl _)
      (.symm (fact (.sign (S := widths) (r := .f16) (t := .f32) () _ (by simp [widths]) (by simp [widths]) (by simp [widths])))))
      (.symm (fact (.pick (S := widths) (r := .f16) (t := .f32) () () () _ _ (by simp [widths]) trivial))))) (wider _ (by simp [widths]))),
  apartBy .stated "Two roundings made one" .f64 1 (into .f16 (into .f32 (input .f64 0))) (into .f16 (input .f64 0)),
  proved "Literals that are rounded" .f32 1 (.add (.add (input .f32 0) (num (1 + 1 / 2 ^ 24 : ℚ))) (num (1 / 2 ^ 24 : ℚ)))
    (.add (input .f32 0) (num (1 + 1 / 2 ^ 23 : ℚ)))
    (literals _ (by norm_num))]

end Types

/-! ### What was ruled out -/

/-- `O[0]` from the first cell of `X`. -/
def ofX (f : Expr Name → Expr Name) : Kernel := kernel [(0, [1])] [(1, [1])] do emit (.write 1 [0] (f (← load 0 [0])))
def ruledOut : List Pair :=
  let ofLoad why (f g : Expr Name → Expr Name) : Pair :=
    { why, one := true, how := .computed, left := ofKernel (ofX f), right := ofKernel (ofX g), holds := same (ofX f) (ofX g) }
  [{ why := "Only the cells on a cycle read in the written order", one := true, how := .computed
     left := ofKernel (handed false) ["X", "A", "C", "E"], right := ofKernel (handed true) ["X", "A", "C", "E"]
     holds := tab (handed false) = tab (handed true) },
   ofLoad "The label of a buffer from the text around its loads" (fun x => x + 2 * x) (fun x => 3 * x),
   ofLoad "The label of a buffer from a derivative" (fun x => .max (.max x x) x) fun x => .max x (.max x x)]

/-! ### The file -/

def pairs : List Pair := sizes ++ tests ++ types ++ ruledOut
-- Every answer that Lean can give is the one that is stated, and every kernel has a text.
#guard pairs.all fun p => p.holds ∧ (p.left ++ p.right).all fun l => !(l.replace " ? " "").contains '?'
-- How many answers have which ground.
#guard [How.computed, .modelled, .proved, .shape, .stated].map (fun h => (pairs.filter (·.how = h)).length) = [14, 7, 6, 5, 1]

def How.text : How → String
  | .computed => "Computed in Lean." | .modelled => "Computed in Lean, for a model that stands beside this text."
  | .proved => "Proved in Lean." | .shape => "Proved in Lean for a pair of this shape, with a wide and a narrow type."
  | .stated => "Stated. Lean does not check it."
def file : String := "\n".intercalate (
  ["# Pairs of kernels: `same` is one kernel in another spelling and has one key, `apart` is another kernel and has another.",
   "# Lean writes this file and never a person: see proofs/NormalForm/Core/OneOrTwo.lean."] ++
  pairs.flatMap fun p => ["", s!"# {p.why}. {p.how.text}", "# kernel"] ++ p.left ++
    [if p.one then "# same" else "# apart"] ++ p.right) ++ "\n"

end NormalForm.Core.OneOrTwo
