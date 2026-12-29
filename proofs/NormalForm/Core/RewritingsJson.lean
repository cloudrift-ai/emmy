import Lean.Util.CollectAxioms
import NormalForm.Core.OpsJson
import NormalForm.Core.RoundingRelaxedExamples

/-!
# The table of rewritings as a file

`proofs/rewritings.json` has one row for each rewriting: what it costs in the strict theory and in the relaxed one, what that rests on,
and what the compiler does today. This file writes it. Three things are computed and not
typed in: the units of a rewriting between two expressions, whether the laws have it, and the numbers for a matrix product. A row
is proved only if it names a theorem, and the build looks each one up. What the compiler does was read in it, or seen in what it
prints, and no proof here says so.
-/
namespace NormalForm.Core.Rounding.Rewritings
open Text
open Ops.File (spoken)
open StrictExamples (r q)

/-- What a rewriting costs, to first order. A unit is `2 ^ -bits`, half a unit in the last place of 1. It is taken `of` the size of the
terms, which is the expression with every minus made a plus, or of the result. -/
inductive Bound
  | nothing
  | units (n bits : ℕ) (of : String)
  | says (s : String)
  | unknown

/-- The theory that takes a rewriting in. The relaxed one takes in all that the strict one does. -/
inductive Theory
  | strict | relaxed | neither
  deriving DecidableEq

/-- What the compiler does today: always, with FAST_MATH only, or not. -/
inductive Today
  | always | fast | no
  deriving DecidableEq

/-- What a bound rests on. `measured` is a number and no reason, and `unknown` needs the card. -/
inductive Mark
  | proved (theorems : List Lean.Name) | argued | measured | unknown

structure Rewriting where
  left : String
  right : String
  /-- The operations it is about, by their names in `ops.json`. -/
  ops : List String := []
  theory : Theory
  bound : Bound
  mark : Mark
  today : Today
  /-- What it asks of the operands, beyond a value that fits its type. -/
  needs : String := ""
  /-- What was measured, or who decided. -/
  note : String := ""

def terms := "the size of the terms"
def result := "the result"

/-! ### Rewritings between two expressions: the units, the texts and the theory are computed -/

abbrev E := StrictExamples.E
def a : E := .leaf ⟨0, []⟩
def b : E := .leaf ⟨1, []⟩
def c : E := .leaf ⟨2, []⟩

/-- The number of roundings on the deepest path, for an expression with roundings at `f32` alone. -/
def roundings (e : E) : ℕ := ((List.range 9).find? (StrictExamples.units · = e.growth)).getD 99
def text (e : E) : String := (spoken (Ops.back e.erase)).1

/-- The laws have the strict ones, and the others have one exact value by algebra. -/
def between (s t : E) (of : String) (today : Today) (note : String := "") : Rewriting where
  left := text s
  right := text t
  theory := if spell s.erase = spell t.erase then .strict else .relaxed
  bound := .units (roundings s + roundings t) 24 of
  mark := .proved [if spell s.erase = spell t.erase then ``laws_cost else ``Rounded.rewriting]
  today := today
  note := note

def pairs : List Rewriting := [
  between (r (.sub (r (.add a b)) b)) a terms .always,
  between (r (.add (r (.mul (.lit 3) b)) (r (.mul (.lit 3) c)))) (r (.mul (.lit 3) (r (.add b c)))) terms .always,
  between (r (.mul (r (.mul a (q (1 / 10)))) (.lit 10))) a result .always,
  { between (r (.add (r (.mul a b)) c)) (r (.add (.mul a b) c)) terms .always "drawn: 2 units" with
    right := "fma(a, b, c)", ops := ["fma"], needs := "f32" },
  between (r (.div a (.lit 3))) (r (.mul a (q (1 / 3)))) result .fast "drawn: 2 units",
  between (r (.mul a (r (.div (.lit 1) b)))) (r (.div a b)) result .no "drawn: 2 units",
  between (r (.mul a (r (.add b c)))) (r (.add (r (.mul a b)) (r (.mul a c)))) terms .no "drawn: 3.2 units"]

/-! ### An operation as its text -/

/-- The conditions are those of `ops.json`. -/
def texts : List Rewriting :=
  let row (ops : List String) (why : String) : Rewriting :=
    { left := "the operation", right := "its text in ops.json", ops, theory := .strict, bound := .nothing, mark := .argued, today := .always,
      needs := "what ops.json asks for", note := why }
  [row ["subtract", "sub", "negative", "minimum", "fmin", "abs", "absolute", "fabs", "relu", "positive", "pad", "copy", "greater",
      "greater_equal", "not_equal", "logical_and", "logical_or", "ceil"] "a sign, a maximum and a choice do not round",
   row ["square", "pow", "reciprocal"] "one rounding on each side, of the same number",
   row ["sigmoid", "sigmoid_fast", "silu", "softplus", "gelu", "gelu_tanh"] "the compiler computes the text",
   row ["floor_divide", "trunc_divide", "remainder", "mod", "fmod", "bitwise_not", "left_shift", "right_shift", "bitwise_and"]
     "whole numbers do not round"]

/-! ### The other rows -/

def free (left right : String) (mark : Mark) (today : Today := .no) (needs : String := "") : Rewriting :=
  { left, right, theory := .strict, bound := .nothing, mark, today, needs }
def number := "the operands are numbers: a card's maximum gives the other operand where one is not"

def strict : List Rewriting := [
  free "a / 4" "a * 0.25" (.proved [``div_eq_mul_one_div]) .always,
  free "-a / b" "-(a / b)" (.proved [``Precision.Nearest.neg_div]) .always,
  { left := "a sum", right := "the sum grouped another way", ops := ["add", "sum"], theory := .strict,
    bound := .says "for each side its depth in units, of the size of the terms", mark := .proved [``Grouping.groupings_cost], today := .always,
    note := "4,096 terms in a chain: 2.4e-4 for one side" },
  { left := "sum(a * b) at f16, each product rounded at f16", right := "the same with exact products, as a tensor core has them",
    ops := ["multiply", "sum"], theory := .strict, bound := .units 1 11 terms, mark := .proved [``Grouping.groupings_cost], today := .always,
    needs := "no product outgrows f16", note := "beside the sums themselves. Two schedules of one kernel; a product that is declared f32 makes it exact. Drawn: 0.025% of the greatest output" },
  { left := "a softmax in two passes", right := "the softmax in one pass", ops := ["exp", "maximum"], theory := .strict,
    bound := .says "the sum of the weights: d * (e + 2) + n units of the result, for a depth d, n scores and an exp that is off by e units",
    mark := .proved [``Softmax.streamed_near, ``Softmax.weights_near], today := .always,
    needs := "no weight is below the smallest normal number, so no score is masked", note := "drawn: 2.8e-6 for 4,096 scores, and 2.7e-6 in two passes" },
  { left := "a variance in two passes", right := "the variance in one pass", theory := .strict, bound := .unknown, mark := .measured, today := .always,
    note := "drawn: as good as two passes, and 2.6 times their error where the mean is 100 times the spread" },
  { left := "rsqrt(a)", right := "the approximate instruction of the card", ops := ["rsqrt"], theory := .strict, bound := .unknown, mark := .unknown,
    today := .always, note := "the bound is not stated anywhere" },
  { left := "an f16 operation", right := "the operation at f32, rounded once to f16", theory := .strict, bound := .units 1 11 result,
    mark := .argued, today := .always, note := "beside the error at f32" },
  { left := "a sum", right := "the sum of a tensor core, which cuts and does not round", ops := ["sum"], theory := .strict,
    bound := .says "that of the sum, with a unit of 2^-23", mark := .argued, today := .always },
  { left := "a factor or a divisor in each term of a sum", right := "the factor or the divisor once, behind the sum",
    ops := ["multiply", "divide", "sum"], theory := .strict,
    bound := .says "for each side its depth and 1 unit, beside the other roundings of a term, of the size of the terms",
    mark := .proved [``Grouping.factor_cost], today := .always,
    needs := "it is one number for all terms, a divisor is not 0, and the sum without it fits its type",
    note := "always means with FAST_MATH off too, in two places: where a softmax or a variance is then taken in one pass, and for " ++
      "the scale of a stored weight that is decoded. Any other sum keeps its factor. The laws have it only for a literal multiple. " ++
      "Drawn for 4,096 terms in a chain, of the size of the terms: 1.1e-6 for attention and 4.2e-6 for a variance, with a bound of " ++
      "4.9e-4. Both sides are about as near to the exact sum" },
  free "max(a, b) * 2" "max(a * 2, b * 2)" (.proved [``Precision.Nearest.scale_max]) .no "the literal is not below 0",
  free "max(a, b) + c" "max(a + c, b + c)" (.proved [``Precision.Nearest.shift_max]),
  free "max(a, min(a, b))" "a" (.proved [``max_eq_left]) .no number,
  free "max(low, min(a, high))" "min(max(low, a), high)" (.proved [``max_min_distrib_left]) .no number,
  free "a - min(a, 0)" "relu(a)" (.proved [``Precision.Nearest.relu]) .no number,
  free "abs(a * a)" "a * a" (.proved [``abs_mul_self]),
  free "abs(abs(a))" "abs(a)" (.proved [``abs_abs]),
  free "square(abs(a))" "square(a)" (.proved [``abs_mul_abs_self]),
  free "floor(floor(a))" "floor(a)" (.proved [``Int.floor_intCast]),
  free "a - b < 0" "a < b" (.proved [``Precision.Nearest.less]) .no "small numbers are not flushed to nought",
  free "a // 2 // 2" "a // 4" .argued .no "whole numbers: at a float type the compiler has no code for it",
  free "(a ^ b) ^ c" "a ^ (b ^ c)" .argued,
  free "!a && !b" "!(a || b)" .argued .no "truth values",
  free "1 - (b < a)" "a <= b" .argued .no number,
  { free "sin(-a)" "-sin(a)" .unknown with bound := .says "nothing if the computed sin is odd, or twice its error", ops := ["sin"] }]

def fast (left right : String) (ops : List String) (bound : Bound) (mark : Mark) (note : String := "") (needs : String := "") : Rewriting :=
  { left, right, ops, theory := .relaxed, bound, mark, today := .fast, note, needs }
/-- A function in a fast form. The numbers are those of the repo's card test, against the exact function. -/
def form (name : String) (bound : Bound) : Rewriting :=
  fast (name.dropEnd 5).toString name [name] bound .measured "against the exact function, from the repo's card test. Add the error of the plain form to compare the two"

def relaxed : List Rewriting := [
  fast "a matrix product" "its operands at bf16" ["multiply", "sum"] (.units 2 8 terms) (.proved [``operands_cost]) "F32_AS_BF16_MMA, beside the sum itself",
  fast "a matrix product" "its operands at tf32" ["multiply", "sum"] (.units 2 11 terms) (.proved [``operands_cost]) "TF32_MMA, beside the sum itself",
  fast "a matrix product, on average over the signs of its weights" "its operands at bf16" ["multiply", "sum"]
    (.units 2 8 "the root mean square of the output") (.proved [``average_cost]) "a finite sum over all signs, and it says nothing of one row. Drawn: 2.4e-3"
    "the sum itself is exact, and no operand is below the smallest normal number",
  fast "a matrix product" "its sums at f16, in chunks of c" ["multiply", "sum"] (.says "c units of 2^-11, of the size of the terms")
    (.proved [``chunks_cost]) "F16_MMA_F32_ACC" "the size of a chunk stays below 65,504",
  fast "a matrix product at fp8" "the fp8 instruction" ["multiply", "sum"] .unknown .measured
    "FP8_MMA: how the instruction adds is not known. The repo's card test: about 0.03% of the greatest output",
  form "divide_fast" (.units 4 24 result), form "reciprocal_fast" (.units 2 24 result), form "sqrt_fast" (.units 2 24 result),
  form "exp_fast" (.says "4 + 2.4 * abs(x) units of the result"),
  form "log_fast" (.says "2^-21.4 for x from 0.5 to 2, and 6 units of the result elsewhere"),
  form "sin_fast" (.says "2^-21.4 for x within pi"), form "cos_fast" (.says "2^-21.2 for x within pi"),
  form "tanh_fast" (.units 1 11 result),
  { form "pow_fast" (.says "4 + 3.5 * abs(y) units of the result, for x from 0.5 to 2") with mark := .argued, note := "against the exact function" },
  fast "sigmoid(x)" "sigmoid_fast(x)" ["sigmoid", "sigmoid_fast"] (.says "twice the error of exp_fast and 3 units, of the result")
    (.proved [``sigmoid_cost]) "against the exact function",
  fast "x / y" "x * reciprocal_fast(y)" ["divide", "reciprocal_fast"] (.says "the error of the reciprocal and 1 unit, of the result")
    (.proved [``reciprocal_cost]) "against the exact quotient",
  fast "an fp8 encode of x / 41" "the encode of x * (1 / 41)" ["to_f8e4m3"] (.says "a code may flip, and each is within 2^-4 of the exact value") .argued,
  fast "a result below 2^-126" "0" [] (.says "2^-126, and none of the result") (.proved [``Precision.flush]) "FLUSH_TO_ZERO",
  { fast "the scores of a softmax" "scores that are off by at most t" ["exp"] (.says "exp(2 * t) - 1 of each weight") (.proved [``weight_moved])
      "what an error above costs behind a softmax" with },
  { fast "x * sigmoid(x)" "silu(x)" ["sigmoid", "silu"] (.units 3 24 result) .argued "drawn: 2 units" with today := .no },
  { fast "pow(x, 3)" "x * x * x" ["pow"] (.units 10 24 result) .argued "the power function has 4 units in the repo's card test" with today := .no },
  { fast "1 / sqrt(a)" "rsqrt(a)" ["sqrt", "rsqrt"] .unknown .unknown "3 units and the error of rsqrt" with today := .no },
  { fast "fma(a, b, c) at f16" "a * b + c at f16" ["fma"] (.units 3 11 terms) .argued with today := .no },
  { fast "sigmoid and silu of an f16 value" "their texts at f16" ["sigmoid", "silu"] (.units 6 11 result) .argued "all f16 numbers: 2.4 and 2.9 units"
      "x is above -11" with today := .no }]

/-- In neither theory. -/
def outside (left right example_ : String) (ops : List String) (today : Today) (note : String := "") : Rewriting :=
  { left, right, ops, theory := .neither, bound := .unknown, mark := .measured, today, note := example_ ++ note }
def accepted := ". Accepted by the owner on 2026-12-28, with no bound: \"Keep rewriting under floor, it's fine as is\""
def neither : List Rewriting := [
  outside "floor(x / 41.0)" "floor(x * (1 / 41.0))" "1 and 0 at x = 41" ["floor"] .fast accepted,
  outside "floor((x + 1e8) - 1e8)" "floor(x)" "0 and 1 at x = 1.5" ["floor"] .always accepted,
  outside "a ranking of computed scores" "the ranking of rewritten scores"
    "In a router that takes 8 of 256 experts, sums at f16 in chunks of 64, with FAST_MATH, change 4 of 300 rows, and sums at f32 none" ["less"] .always
    (". It occurs in 7 of 34 golden files, and only there" ++ accepted),
  outside "floor(a + 1)" "floor(a) + 1" "2 and 1 at a = 1 - 2^-24" ["floor"] .no,
  outside "exp(a) * exp(b)" "exp(a + b)" "not a number, for a softmax of the scores 100 and 99 without its maximum" ["exp"] .no,
  outside "sigmoid(-a)" "1 - sigmoid(a)" "2e-9 and 0 at a = 20" ["sigmoid"] .no,
  outside "expm1(a)" "exp(a) - 1" "9e-10 and 0 at a = 2^-30" ["expm1", "exp"] .no]

def rewritings : List Rewriting := texts ++ pairs ++ strict ++ relaxed ++ neither

/-! ### A matrix product of width 4,096 -/

/-- Rounded up to `k` digits behind the point. -/
def up (k : ℕ) (x : ℚ) : ℚ := ⌈x * 10 ^ k⌉ / 10 ^ k
/-- The size of the terms over the greatest output, the most that was drawn. It is measured and not proved. -/
def ratio : ℚ := 93 / 10
def product (name : String) (growth drawn : ℚ) : String := object [("what", str name), ("proved_of_the_terms", decimal (up 5 (growth - 1))),
  ("times_the_measured_ratio", decimal (up 4 ((growth - 1) * ratio))), ("drawn_of_the_greatest_output", decimal drawn)]
def products : List String := [
  product "operands at tf32" ((1 + f16.unit) ^ 2 * (1 + f32.unit) ^ 4095) (3 / 10000),
  product "operands at bf16" ((1 + bf16.unit) ^ 2 * (1 + f32.unit) ^ 4095) (23 / 10000),
  product "sums at f16, in chunks of 64" ((1 + f16.unit) ^ 63 * (1 + f32.unit) ^ 63) (13 / 10000)]

/-! ### The file -/

def Bound.json : Bound → String
  | .nothing => object [("units", "0")]
  | .units n bits of => object [("units", toString n), ("unit", str s!"2^-{bits}"), ("of", str of)]
  | .says s => object [("says", str s)]
  | .unknown => object [("says", str "not stated")]

/-- The name of a theorem, short where it is one of this theory. -/
def named (n : Lean.Name) : String := (n.toString.replace "NormalForm.Core.Rounding." "")
def Mark.json : Mark → List (String × String)
  | .proved l => [("mark", str "proved"), ("by", array (l.map (str <| named ·)))]
  | .argued => [("mark", str "argued")] | .measured => [("mark", str "measured")] | .unknown => [("mark", str "open")]

def row (w : Rewriting) : String := object <|
  [("left", str w.left), ("right", str w.right), ("ops", array (w.ops.map str)),
    ("strict", if w.theory = .strict then w.bound.json else "null"), ("relaxed", if w.theory = .neither then "null" else w.bound.json)] ++ w.mark.json ++
  [("compiler_today", str (match w.today with | .always => "always" | .fast => "with FAST_MATH" | .no => "no"))] ++
  (if w.needs = "" then [] else [("needs", str w.needs)]) ++ if w.note = "" then [] else [("note", str w.note)]

/-- **The file.** -/
def file : String := "{\n" ++ ",\n".intercalate [
  lines "rewritings" (rewritings.map row),
  "  " ++ str "terms_over_greatest_output_measured" ++ ": " ++ decimal ratio,
  lines "matrix_product_4096" products] ++ "\n}\n"

-- Every operation of a row is one of `ops.json`, and every operation that has a text there has a row here.
#guard rewritings.all fun w => w.ops.all fun s => Ops.table.any (·.name = s)
#guard Ops.table.all fun o => o.op.kind ≠ .text || texts.any (·.ops.contains o.name)
-- Where a rewriting is between two expressions, the laws have it or it is one of the relaxed theory. No number of roundings is missing.
#guard pairs.map (·.theory) = [.strict, .strict, .strict, .strict, .relaxed, .relaxed, .relaxed]
#guard !file.contains '?' ∧ pairs.all fun w => match w.bound with | .units n _ _ => n < 9 | _ => false

-- A row that is proved names a proof, and it rests on no axiom but those of Lean.
open Lean Elab Command in
run_cmd for w in rewritings do
  if let .proved theorems := w.mark then
    if theorems.isEmpty then throwError "a proved row names no theorem: {w.left}"
    for name in theorems do
      for used in ← liftCoreM (collectAxioms name) do
        unless [``propext, ``Classical.choice, ``Quot.sound].contains used do throwError "{name} rests on {used}"

end NormalForm.Core.Rounding.Rewritings
