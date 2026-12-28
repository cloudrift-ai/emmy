import NormalForm.Terms

/-!
# More operations, each read as an expression of the core

The core knows a sum, a product, a maximum and a quotient, and functions with no law. Every other operation is a row of a
table here. A row says what the operation is *read as*: an expression of the core over its operands. An extended
expression is *expanded* by putting that in for each operation, and it means what its expansion means.

An operation with no law is *opaque*. It is read as a function that nothing is known of. With several operands it is that
function of their maximum, each operand under the mark of its place. A maximum has no order, so the marks keep the places
apart, and two operands under one mark are a pair with no order.
-/
namespace NormalForm.Core.Ops
open Statement

/-! ### The table -/

/-- What an operation is read as: an expression over its operands, `0`, `1` and `2`, and over the literal it holds, `3`. -/
abbrev Reading := Expr ℕ

/-- The operations. Those with a number hold a literal, and the last three are opaque, by the number of a function. -/
inductive Op
  | add | sub | neg | mul | max | div | call (f : Function)
  | same | min | abs | relu | square | power (n : ℕ) | halfPower | minusHalfPower | reciprocal | fma
  | sigmoid | sigmoidFast | silu | softplus | gelu | geluTanh
  | floorDivide | truncDivide | remainder | fmod | ceil
  | logicalAnd | logicalOr | notEqual | greater | greaterEqual
  | bitwiseNot | shiftLeft (n : ℕ) | shiftRight (n : ℕ) | lowBits (n : ℕ)
  | ordered (name : ℕ) | unordered (name : ℕ) | three (name : ℕ)
  deriving DecidableEq, Repr

/-- The functions with no law that the core does not name. The number of one is its place here. The first three mark the
place of an operand. -/
def names : List String := ["first", "second", "third",
  "log", "floor", "trunc", "erf", "tanh", "sqrt", "tan", "sinh", "cosh", "arctan", "arcsin", "arccos", "exp2", "expm1",
  "log2", "log10", "log1p", "rint", "sign", "bitwise_count",
  "exp_fast", "log_fast", "sin_fast", "cos_fast", "tanh_fast", "sqrt_fast", "reciprocal_fast",
  "from_f8e4m3", "from_f8e5m2", "from_f4e2m1", "to_f8e4m3", "to_f8e5m2", "to_f4e2m1",
  "less", "less_equal", "divide_fast", "divide_rn_f32", "pow", "pow_fast", "left_shift", "right_shift",
  "equal", "bitwise_and", "bitwise_or", "bitwise_xor", "where"]
def number (name : String) : ℕ := names.idxOf name

section
variable {α : Type}
def named (name : ℕ) (a : Expr α) : Expr α := .call (.other name) a
def minus (a : Expr α) : Expr α := .mul (.lit (-1)) a
def least (a b : Expr α) : Expr α := minus (.max (minus a) (minus b))
/-- An opaque operation of two operands, and one whose operands have no order: both have one mark. -/
def pair (name : ℕ) (a b : Expr α) : Expr α := named name (.max (named 0 a) (named 1 b))
def either (name : ℕ) (a b : Expr α) : Expr α := named name (.max (named 0 a) (named 0 b))
def triple (name : ℕ) (a b c : Expr α) : Expr α := named name (.max (.max (named 0 a) (named 1 b)) (named 2 c))
/-- `k` times `a` as a factor. -/
def product (a : Expr α) : ℕ → Expr α
  | 0 => .lit 1 | 1 => a | k + 2 => .mul (product a (k + 1)) a
end

/-- **What each operation is read as.** -/
def Op.read : Op → Reading :=
  let x := .leaf 0; let y := .leaf 1; let z := .leaf 2; let n := .leaf 3
  let f (name : String) := named (number name)
  fun
  | add => .add x y | mul => .mul x y | max => .max x y | div => .div x y | call f => .call f x
  | sub => .add x (minus y) | neg => minus x | same => x | fma => .add (.mul x y) z
  | min | logicalAnd => least x y | logicalOr => .max x y
  | abs => .max x (minus x) | relu => .max (.lit 0) x
  | square => .mul x x | power k => product x k | halfPower => f "sqrt" x | minusHalfPower => .call .rsqrt x
  | reciprocal => .div (.lit 1) x
  | sigmoid => .div (.lit 1) (.add (.lit 1) (.call .exp (minus x)))
  | sigmoidFast => f "reciprocal_fast" (.add (.lit 1) (f "exp_fast" (minus x)))
  | silu => .div x (.add (.lit 1) (.call .exp (minus x)))
  | softplus => .add (.max x (.lit 0)) (f "log" (.add (.lit 1) (.call .exp (minus (.max x (minus x))))))
  | gelu => .mul (.mul x (.lit (1 / 2))) (.add (.lit 1) (f "erf" (.mul x (.lit (282842712474619 / 400000000000000)))))
  | geluTanh => .mul (.mul x (.lit (1 / 2))) (.add (.lit 1) (f "tanh"
      (.mul (.add x (.mul (product x 3) (.lit (8943 / 200000)))) (.lit (3989422804014327 / 5000000000000000)))))
  | floorDivide => f "floor" (.div x y) | truncDivide => f "trunc" (.div x y)
  | remainder => .add x (minus (.mul y (f "floor" (.div x y)))) | fmod => .add x (minus (.mul y (f "trunc" (.div x y))))
  | ceil => minus (f "floor" (minus x))
  | notEqual => .add (.lit 1) (minus (either (number "equal") x y))
  | greater => pair (number "less") y x | greaterEqual => pair (number "less_equal") y x
  | bitwiseNot => .add (minus x) (.lit (-1))
  | shiftLeft _ => .mul n x | shiftRight _ => f "floor" (.div x n) | lowBits _ => .add x (minus (.mul n (f "floor" (.div x n))))
  | ordered k => pair k x y | unordered k => either k x y | three k => triple k x y z

/-- The literal an operation holds: a shift by `k` and the lowest `k` bits hold `2 ^ k`. -/
def Op.held : Op → ℚ
  | shiftLeft k | shiftRight k | lowBits k => 2 ^ k
  | _ => 0

/-- An operation of the core with laws, one with no law, or one with a definition. -/
inductive Kind
  | head | opaque | text
  deriving DecidableEq, Repr
def Op.kind : Op → Kind
  | add | mul | max | div => .head
  | call _ | ordered _ | unordered _ | three _ => .opaque
  | _ => .text

/-! The columns of the table. Each one that is claimed is proved below. `false` and `none` claim nothing. -/

def Op.commutative : Op → Bool
  | add | mul | max | min | logicalAnd | logicalOr | notEqual | unordered _ => true
  | _ => false
def Op.associative : Op → Bool
  | add | mul | max | min | logicalAnd | logicalOr => true
  | _ => false
def Op.idempotent : Op → Bool
  | max | min | logicalAnd | logicalOr => true
  | _ => false
def Op.neutral : Op → Option ℚ
  | add => some 0
  | mul => some 1
  | _ => none

/-- A row: an operation of the compiler by its name, and the operation it is here. -/
structure Row where
  name : String
  operands : ℕ
  op : Op
  /-- What must hold of the operands. Where it does not, or no one can tell, the operation is opaque. -/
  needs : String := ""
  /-- What the last operand is, where the row is for a literal there. `n` is the number it names. -/
  literal : String := ""

/-- **The table.** Who adds a row has two things to judge, since no proof here does. The text has to be the one the operation is
computed by, or take the same roundings: `silu(x)` is `x / (1 + exp(-x))` and not `x * sigmoid(x)`, which rounds once more. And
`needs` is a sentence: it has to be enough, as whole numbers are for a shift. A text that rounds more than once needs `f32` or
wider: at `f16` the compiler computes a `sigmoid` at `f32` and rounds once, and its text would round at each operation. A
condition stands with its reason, since `ops.json` has it for the compiler. -/
def table : List Row :=
  let whole := "whole numbers"; let other := "none of the above"
  let wide := "f32 or wider: the compiler computes an f16 one at f32 and rounds once, and the text rounds at each operation"
  let exact := whole ++ ", or " ++ wide
  let typed := "its type is stated: with none, x * x and pow(x, y) of f16 values are f32 in the compiler, and square(x) is f16"
  let each (names : List String) (operands : ℕ) (op : ℕ → Op) := names.map fun s => Row.mk s operands (op (number s)) "" ""
  [{ name := "add", operands := 2, op := .add }, { name := "sum", operands := 2, op := .add },
   { name := "multiply", operands := 2, op := .mul }, { name := "prod", operands := 2, op := .mul },
   { name := "maximum", operands := 2, op := .max }, { name := "amax", operands := 2, op := .max },
   { name := "divide", operands := 2, op := .div }, { name := "true_divide", operands := 2, op := .div },
   { name := "subtract", operands := 2, op := .sub }, { name := "sub", operands := 2, op := .sub },
   { name := "negative", operands := 1, op := .neg }, { name := "fma", operands := 3, op := .fma, needs := wide },
   { name := "square", operands := 1, op := .square, needs := typed },
   { name := "pow", operands := 2, op := .power 2, needs := typed, literal := "y is 2" },
   { name := "pow", operands := 2, op := .power 3, needs := typed, literal := "y is 3" },
   { name := "pow", operands := 2, op := .halfPower, needs := typed, literal := "y is 0.5" },
   { name := "pow", operands := 2, op := .minusHalfPower, needs := typed, literal := "y is -0.5" },
   { name := "pow", operands := 2, op := .ordered (number "pow"), literal := other },
   { name := "power", operands := 2, op := .ordered (number "pow"), literal := "as pow" },
   { name := "minimum", operands := 2, op := .min }, { name := "fmax", operands := 2, op := .max, needs := "no operand is nan" },
   { name := "fmin", operands := 2, op := .min, needs := "no operand is nan" },
   { name := "abs", operands := 1, op := .abs }, { name := "absolute", operands := 1, op := .abs }, { name := "fabs", operands := 1, op := .abs },
   { name := "relu", operands := 1, op := .relu }, { name := "reciprocal", operands := 1, op := .reciprocal },
   { name := "sigmoid", operands := 1, op := .sigmoid, needs := wide }, { name := "sigmoid_fast", operands := 1, op := .sigmoidFast, needs := wide },
   { name := "silu", operands := 1, op := .silu, needs := wide }, { name := "softplus", operands := 1, op := .softplus, needs := wide },
   { name := "gelu", operands := 1, op := .gelu, needs := wide }, { name := "gelu_tanh", operands := 1, op := .geluTanh, needs := wide },
   { name := "positive", operands := 1, op := .same }, { name := "pad", operands := 1, op := .same },
   { name := "copy", operands := 1, op := .same, needs := "the type stays" },
   { name := "greater", operands := 2, op := .greater }, { name := "greater_equal", operands := 2, op := .greaterEqual },
   { name := "not_equal", operands := 2, op := .notEqual },
   { name := "logical_and", operands := 2, op := .logicalAnd, needs := "truth values" },
   { name := "logical_or", operands := 2, op := .logicalOr, needs := "truth values" },
   { name := "floor_divide", operands := 2, op := .floorDivide, needs := exact }, { name := "trunc_divide", operands := 2, op := .truncDivide, needs := exact },
   { name := "remainder", operands := 2, op := .remainder, needs := exact }, { name := "mod", operands := 2, op := .remainder, needs := exact },
   { name := "fmod", operands := 2, op := .fmod, needs := whole }, { name := "ceil", operands := 1, op := .ceil },
   { name := "bitwise_not", operands := 1, op := .bitwiseNot, needs := "whole numbers with a sign" },
   { name := "left_shift", operands := 2, op := .shiftLeft 0, needs := whole, literal := "n is 2 to the y" },
   { name := "left_shift", operands := 2, op := .ordered (number "left_shift"), literal := other },
   { name := "right_shift", operands := 2, op := .shiftRight 0, needs := whole, literal := "n is 2 to the y" },
   { name := "right_shift", operands := 2, op := .ordered (number "right_shift"), literal := other },
   { name := "bitwise_and", operands := 2, op := .lowBits 0, needs := whole, literal := "n is y + 1, a power of two" },
   { name := "bitwise_and", operands := 2, op := .unordered (number "bitwise_and"), literal := other },
   { name := "exp", operands := 1, op := .call .exp }, { name := "rsqrt", operands := 1, op := .call .rsqrt },
   { name := "sin", operands := 1, op := .call .sin }, { name := "cos", operands := 1, op := .call .cos },
   { name := "round", operands := 1, op := .call (.other (number "rint")) }] ++
  each ["log", "floor", "trunc", "erf", "tanh", "sqrt", "tan", "sinh", "cosh", "arctan", "arcsin", "arccos", "exp2", "expm1",
    "log2", "log10", "log1p", "rint", "sign", "bitwise_count", "exp_fast", "log_fast", "sin_fast", "cos_fast", "tanh_fast",
    "sqrt_fast", "reciprocal_fast", "from_f8e4m3", "from_f8e5m2", "from_f4e2m1", "to_f8e4m3", "to_f8e5m2", "to_f4e2m1"] 1
    (.call <| .other ·) ++
  each ["less", "less_equal", "divide_fast", "divide_rn_f32", "pow_fast"] 2 .ordered ++
  each ["equal", "bitwise_or", "bitwise_xor"] 2 .unordered ++ each ["where"] 3 .three

/-! ### Extended expressions -/

/-- An expression with the operations of the table. -/
inductive Extended
  | lit (q : ℚ)
  | cell (c : Cell)
  | one (o : Op) (x : Extended)
  | two (o : Op) (x y : Extended)
  | three (o : Op) (x y z : Extended)
  deriving DecidableEq, Repr

/-- An expression with its leaves filled in: for a reading, its operands. -/
def fill {α : Type} (f : α → Term) : Expr α → Term
  | .lit q => .lit q
  | .leaf i => f i
  | .add a b => .add (fill f a) (fill f b)
  | .sub a b => .sub (fill f a) (fill f b)
  | .neg a => .neg (fill f a)
  | .mul a b => .mul (fill f a) (fill f b)
  | .max a b => .max (fill f a) (fill f b)
  | .div a b => .div (fill f a) (fill f b)
  | .call g a => .call g (fill f a)

/-- The operands of an operation, and then the literal it holds. -/
def operands {α : Type} (a b c d : α) : ℕ → α
  | 0 => a | 1 => b | 2 => c | _ => d

/-- **An extended expression in the core:** each operation is what it is read as. -/
def expand : Extended → Term
  | .lit q => .lit q
  | .cell c => .leaf c
  | .one o a => fill (operands (expand a) (.lit 0) (.lit 0) (.lit o.held)) o.read
  | .two o a b => fill (operands (expand a) (expand b) (.lit 0) (.lit o.held)) o.read
  | .three o a b c => fill (operands (expand a) (expand b) (expand c) (.lit o.held)) o.read

/-! ### Every operation is a head of the core, opaque, or has a definition -/

/-- A head is that operation of the core. -/
theorem heads {o : Op} (h : o.kind = .head) (a b : Extended) :
    expand (.two o a b) ∈ [.add (expand a) (expand b), .mul (expand a) (expand b), .max (expand a) (expand b), .div (expand a) (expand b)] := by
  cases o <;> cases h <;> simp [expand, Op.read, fill, operands]

/-- An opaque operation is a function with no more than its operands in it, each under a mark. -/
theorem opaques {o : Op} (h : o.kind = .opaque) : let x := .leaf 0; let y := .leaf 1; let z := .leaf 2
    (∃ f, o.read = .call f x) ∨ ∃ k, o.read ∈ [pair k x y, either k x y, triple k x y z] := by
  cases o <;> cases h
  · exact .inl ⟨_, rfl⟩
  all_goals exact .inr ⟨‹ℕ›, by simp [Op.read]⟩

/-! ### The columns are proved

A row that claims too much does not build. -/

theorem minus_minus (t : Term) : Equal (minus (minus t)) t :=
  .trans (.symm (.mul_assoc _ _ _)) (.trans (.mul (.mul_lit _ _) (.refl _)) (by norm_num; exact .one_mul _))

theorem commutes {o : Op} (h : o.commutative) (a b : Extended) : Equal (expand (.two o a b)) (expand (.two o b a)) := by
  cases o <;> cases h
  · exact .add_comm _ _
  · exact .mul_comm _ _
  · exact .max_comm _ _
  · exact .mul (.refl _) (.max_comm _ _)
  · exact .mul (.refl _) (.max_comm _ _)
  · exact .max_comm _ _
  · exact .add (.refl _) (.mul (.refl _) (.call _ (.max_comm _ _)))
  · exact .call _ (.max_comm _ _)

theorem associates {o : Op} (h : o.associative) (a b c : Extended) :
    Equal (expand (.two o (.two o a b) c)) (expand (.two o a (.two o b c))) := by
  have least (r s t : Term) : Equal (least (least r s) t) (least r (least s t)) :=
    .mul (.refl _) (.trans (.max (minus_minus _) (.refl _)) (.trans (.max_assoc _ _ _) (.max (.refl _) (.symm (minus_minus _)))))
  cases o <;> cases h
  · exact .add_assoc _ _ _
  · exact .mul_assoc _ _ _
  · exact .max_assoc _ _ _
  · exact least _ _ _
  · exact least _ _ _
  · exact .max_assoc _ _ _

theorem repeats {o : Op} (h : o.idempotent) (a : Extended) : Equal (expand (.two o a a)) (expand a) := by
  cases o <;> cases h
  · exact .max_self _
  · exact .trans (.mul (.refl _) (.max_self _)) (minus_minus _)
  · exact .trans (.mul (.refl _) (.max_self _)) (minus_minus _)
  · exact .max_self _

theorem drops {o : Op} {q : ℚ} (h : o.neutral = some q) (a : Extended) : Equal (expand (.two o a (.lit q))) (expand a) := by
  cases o <;> cases h
  · exact .add_zero _
  · exact .trans (.mul_comm _ _) (.one_mul _)

/-! ### An opaque operation has no other law

Two of them are equal only where they are one operation, of equal operands in their places. So the marks lose nothing, and
the maximum under them adds nothing. -/

theorem equal_iff (s t : Term) : Equal s t ↔ spell s = spell t := spell_iff s t

/-- The spelling of a function that nothing is known of. -/
def Under (k : ℕ) (t : Tree) : Tree := .once (.apply (.call (.other k)) [[t]])

theorem spell_named (k : ℕ) (a : Term) : spell (named k a) = Under k (spell a) := by
  have none : (spell a).literal?.bind (Function.value (.other k)) = none := by cases (spell a).literal? <;> rfl
  simp [named, spell, Tree.function, none, Under]

theorem under_inj {k l : ℕ} {s t : Tree} : Under k s = Under l t ↔ k = l ∧ s = t := by simp [Under, Tree.once]

theorem named_apart {k l : ℕ} {a b : Term} : Equal (named k a) (named l b) ↔ k = l ∧ Equal a b := by
  rw [equal_iff, spell_named, spell_named, under_inj, equal_iff]

/-- A maximum of marked operands, by what it holds. -/
def Holds (t : Term) (l : List Tree) : Prop :=
  (∀ u, u ∈ (spell t).asMaximum ↔ u ∈ l) ∧ ∀ u ∈ l, u.literal? = none

theorem holds_named (k : ℕ) (a : Term) : Holds (named k a) [Under k (spell a)] := by
  rw [Holds, spell_named]; exact ⟨fun _ => Iff.rfl, by simp [Under, Terms.literal?_once]⟩

theorem holds_max {s t : Term} {l m : List Tree} (hs : Holds s l) (ht : Holds t m) : Holds (.max s t) (l ++ m) := by
  have none : ∀ u ∈ l ++ m, u.literal? = none := fun u hu => (List.mem_append.1 hu).elim (hs.2 u) (ht.2 u)
  refine ⟨fun u => ?_, none⟩
  have mem (v) : v ∈ (spell s).asMaximum ++ (spell t).asMaximum ↔ v ∈ l ++ m := by simp [hs.1, ht.1]
  have ok : ∀ v ∈ (spell s).asMaximum ++ (spell t).asMaximum, Terms.InMaximum v := fun v hv =>
    (List.mem_append.1 hv).elim ((Terms.asMaximum_operands (Terms.spell_spelling s)).2 v) ((Terms.asMaximum_operands (Terms.spell_spelling t)).2 v)
  have no : Terms.literals ((spell s).asMaximum ++ (spell t).asMaximum) = [] :=
    List.filterMap_eq_nil_iff.2 fun v hv => none v ((mem v).1 hv)
  rw [spell, (Terms.asMaximum_maximum ok).mem_iff, Terms.topOperands, no, ← mem]
  simp only [List.max?_nil, Option.toList_none, List.map_nil, List.nil_append, List.mem_dedup, Terms.others, List.mem_filter]
  exact ⟨And.left, fun h => ⟨h, by simp [none u ((mem u).1 h)]⟩⟩

theorem holds_same {s t : Term} {l m : List Tree} (hs : Holds s l) (ht : Holds t m) (h : Equal s t) (u : Tree) : u ∈ l ↔ u ∈ m := by
  rw [← hs.1, ← ht.1, (equal_iff _ _).1 h]

theorem pair_apart {k l : ℕ} {a b c d : Term} : Equal (pair k a b) (pair l c d) ↔ k = l ∧ Equal a c ∧ Equal b d := by
  refine named_apart.trans (and_congr_right fun _ => ⟨fun h => ?_, fun ⟨p, q⟩ => .max (.call _ p) (.call _ q)⟩)
  have all (a b : Term) := holds_max (holds_named 0 a) (holds_named 1 b)
  have same := holds_same (all _ _) (all _ _) h
  have p := (same (Under 0 (spell a))).1 (by simp)
  have q := (same (Under 1 (spell b))).1 (by simp)
  simp only [equal_iff]; simp [under_inj] at p q; exact ⟨p, q⟩

theorem triple_apart {k l : ℕ} {a b c d e f : Term} :
    Equal (triple k a b c) (triple l d e f) ↔ k = l ∧ Equal a d ∧ Equal b e ∧ Equal c f := by
  refine named_apart.trans (and_congr_right fun _ => ⟨fun h => ?_, fun ⟨p, q, r⟩ => .max (.max (.call _ p) (.call _ q)) (.call _ r)⟩)
  have all (a b c : Term) := holds_max (holds_max (holds_named 0 a) (holds_named 1 b)) (holds_named 2 c)
  have same := holds_same (all _ _ _) (all _ _ _) h
  have p := (same (Under 0 (spell a))).1 (by simp)
  have q := (same (Under 1 (spell b))).1 (by simp)
  have r := (same (Under 2 (spell c))).1 (by simp)
  simp only [equal_iff]; simp [under_inj] at p q r; exact ⟨p, q, r⟩

theorem either_apart {k l : ℕ} {a b c d : Term} :
    Equal (either k a b) (either l c d) ↔ k = l ∧ (Equal a c ∧ Equal b d ∨ Equal a d ∧ Equal b c) := by
  refine named_apart.trans (and_congr_right fun _ => ⟨fun h => ?_, ?_⟩)
  · have all (a b : Term) := holds_max (holds_named 0 a) (holds_named 0 b)
    have same (t : Tree) : t = spell a ∨ t = spell b ↔ t = spell c ∨ t = spell d := by
      simpa [under_inj] using holds_same (all _ _) (all _ _) h (Under 0 t)
    have one := (same _).1 (.inl rfl); have two := (same _).1 (.inr rfl)
    have three := (same _).2 (.inl rfl); have four := (same _).2 (.inr rfl)
    simp only [equal_iff]; grind
  · rintro (⟨p, q⟩ | ⟨p, q⟩)
    · exact .max (.call _ p) (.call _ q)
    · exact .trans (.max (.call _ p) (.call _ q)) (.max_comm _ _)

theorem ordered_apart {k l : ℕ} {a b c d : Extended} : Equal (expand (.two (.ordered k) a b)) (expand (.two (.ordered l) c d)) ↔
    k = l ∧ Equal (expand a) (expand c) ∧ Equal (expand b) (expand d) := pair_apart

theorem three_apart {k l : ℕ} {a b c d e f : Extended} :
    Equal (expand (.three (.three k) a b c)) (expand (.three (.three l) d e f)) ↔
    k = l ∧ Equal (expand a) (expand d) ∧ Equal (expand b) (expand e) ∧ Equal (expand c) (expand f) := triple_apart

/-- Where the operands have no order, they are the same two in one of the two orders. -/
theorem unordered_apart {k l : ℕ} {a b c d : Extended} :
    Equal (expand (.two (.unordered k) a b)) (expand (.two (.unordered l) c d)) ↔
    k = l ∧ (Equal (expand a) (expand c) ∧ Equal (expand b) (expand d) ∨ Equal (expand a) (expand d) ∧ Equal (expand b) (expand c)) :=
  either_apart

end NormalForm.Core.Ops
