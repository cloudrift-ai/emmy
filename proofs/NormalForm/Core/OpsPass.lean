import NormalForm.Core.OpsLaws

/-!
# One result for equal expressions

A pass over extended expressions, in two steps. The first expands every operation and spells the result: this forgets how
the expression was written. The second writes the spelling back, with the operations that rules prefer.

A rule only proposes. Its text is taken where it has the spelling of the text it replaces, and that is checked each time.
So no rule needs a proof, and what is proved holds for every list of rules, in any order: equal expressions get one
result, the result has the value of what came in, and a second pass changes nothing. Equal is by the laws of the table.
-/
namespace NormalForm.Core.Ops
open Statement

/-- What a rule would write in place of an expression, the better first. It looks at the head and may be wrong. -/
abbrev Rule := Extended → List Extended

/-- The first proposal that is the same value, or the expression as it is. -/
def applied (rules : List Rule) (t : Extended) : Extended := ((rules.flatMap (· t)).find? (Same · t)).getD t

/-- The rules at each operation, its operands first. How often they are tried there decides how short the result is, and
nothing that is proved. -/
def written (rules : List Rule) : Extended → Extended
  | .lit q => .lit q
  | .cell c => .cell c
  | .one o a => (applied rules)^[6] (.one o (written rules a))
  | .two o a b => (applied rules)^[6] (.two o (written rules a) (written rules b))
  | .three o a b c => (applied rules)^[6] (.three o (written rules a) (written rules b) (written rules c))

/-- **The pass, with the rules given.** -/
def passBy (rules : List Rule) (t : Extended) : Extended := written rules (back (term (spell (expand t))))

/-! ### What is proved, for every list of rules -/

theorem applied_same (rules : List Rule) (t : Extended) : Same (applied rules t) t := by
  unfold applied
  match h : (rules.flatMap (· t)).find? (Same · t) with
  | none => rw [h]; exact .refl _
  | some u => rw [h]; simpa using List.find?_some h

theorem iterate_same {f : Extended → Extended} (h : ∀ t, Same (f t) t) (n : ℕ) : ∀ t, Same (f^[n] t) t := by
  induction n with
  | zero => exact .refl
  | succ n k => exact fun t => .trans (k (f t)) (h t)

theorem written_same (rules : List Rule) (t : Extended) : Same (written rules t) t := by
  have head := iterate_same (applied_same rules) 6
  induction t with
  | lit | cell => exact .refl _
  | one o _ h => exact .trans (head _) (.one o h)
  | two o _ _ h k => exact .trans (head _) (.two o h k)
  | three o _ _ _ h k l => exact .trans (head _) (.three o h k l)

/-- **The result has the value of what came in.** -/
theorem pass_same (rules : List Rule) (t : Extended) : Same (passBy rules t) t :=
  .trans (written_same _ _) (.trans (same_of_equal (spell_says _)) (.symm (same_back t)))

/-- **Two expressions have one result exactly where they are the same.** -/
theorem pass_iff (rules : List Rule) (s t : Extended) : passBy rules s = passBy rules t ↔ Same s t := by
  refine ⟨fun h => .trans (.symm (pass_same rules s)) (h ▸ pass_same rules t), fun h => ?_⟩
  rw [passBy, passBy, (same_iff s t).1 h]

/-- **A result is its own result.** -/
theorem pass_twice (rules : List Rule) (t : Extended) : passBy rules (passBy rules t) = passBy rules t :=
  (pass_iff rules _ _).2 (pass_same rules t)

/-! ### The rules -/

/-- The expression without its minus, where it has one in front. -/
def negated : Extended → Option Extended
  | .one .neg a => some a
  | .lit q => if q < 0 then some (.lit (-q)) else none
  | _ => none
/-- The same times `-1`, where that is no longer. -/
def opposite : Extended → Option Extended
  | .two .sub a b => some (.two .sub b a)
  | .two .max a b => do some (.two .min (← opposite a) (← opposite b))
  | .lit q => some (.lit (-q))
  | t => negated t
def divisor : Extended → List Extended
  | .two .floorDivide _ d | .two .truncDivide _ d => [d]
  | _ => []

/-- The rules, each by the text it reads and the one it writes. Those for a sum, for a multiple and for a remainder write what
the compiler writes. It has no rule for the others. None writes `square(x)`: where no type is stated, the compiler makes `x * x` of
`f16` values an `f32`, and knows it by that text. The two that write `//` and `%` are for whole numbers: at a float type no code is
made for these, so there a program leaves the two rules out (`passAt`). -/
def rules : List (String × Rule) := let whole := " for whole numbers"; [
  ("x + 0 is x", fun | .two .add (.lit _) a => [a] | _ => []),
  ("a literal stands last in a sum", fun
    | .two .add (.lit _) (.lit _) => []
    | .two .add (.lit q) a => [.two .add a (.lit q)]
    | .two .add (.two .add a (.lit q)) b => [.two .add (.two .add a b) (.lit q)]
    | .two .add (.two .sub a (.lit q)) b => [.two .sub (.two .add a b) (.lit q)]
    | _ => []),
  ("1 * x is x", fun | .two .mul (.lit _) a => [a] | _ => []),
  ("-q * x is -(q * x)", fun | .two .mul (.lit q) a => if q < 0 then [.one .neg a, .one .neg (.two .mul (.lit (-q)) a)] else [] | _ => []),
  ("a + -b is a - b", fun
    | .two .add a b => ((negated b).map (.two .sub a)).toList ++ ((negated a).map (.two .sub b)).toList
    | _ => []),
  ("-maximum(-a, -b) is minimum(a, b)", fun | .one .neg a => (opposite a).toList | _ => []),
  ("-floor(-x) is ceil(x)", fun
    | .one .neg (.one _ a) => ((opposite a).map (.one .ceil)).toList
    | .one .neg (.two .floorDivide a b) => ((opposite a).map fun a => .one .ceil (.two .div a b)).toList
    | _ => []),
  ("maximum(x, -x) is abs(x)", fun | .two .max a _ => [.one .abs ((negated a).getD a)] | _ => []),
  ("maximum(0, x) is relu(x)", fun | .two .max (.lit _) a => [.one .relu a] | _ => []),
  ("1 / (exp(-x) + 1) is sigmoid(x)", fun
    | .two .div _ (.two .add (.one _ a) _) => ((opposite a).map (.one .sigmoid)).toList | _ => []),
  ("reciprocal_fast(exp_fast(-x) + 1) is sigmoid_fast(x)", fun
    | .one _ (.two .add (.one _ a) _) => ((opposite a).map (.one .sigmoidFast)).toList | _ => []),
  ("1 / x is reciprocal(x)", fun | .two .div _ a => [.one .reciprocal a] | _ => []),
  ("floor(a / b) is a // b" ++ whole, fun
    | .one _ (.two .div a b) => [.two .floorDivide a b, .two .truncDivide a b]
    | .one _ (.two .mul (.lit q) a) => if 0 < q ∧ q < 1 then [.two .floorDivide a (.lit q⁻¹), .two .truncDivide a (.lit q⁻¹)] else []
    | _ => []),
  ("a - b * (a // b) is a % b" ++ whole, fun
    | .two .sub a (.two .mul b c) => (b :: c :: divisor b ++ divisor c).flatMap fun d => [.two .remainder a d, .two .fmod a d]
    | _ => []),
  ("an operation of several operands", fun
    | .one (.call (.other k)) (.two .max (.two .max (.one _ a) (.one _ b)) (.one _ c)) => [.three (.three k) a b c]
    | .one (.call (.other k)) (.two .max (.one _ a) (.one _ b)) => [.two (.ordered k) a b, .two (.unordered k) a b]
    | .one (.call (.other k)) (.one _ a) => [.two (.unordered k) a a]
    | _ => []),
  ("1 - (a == b) is a != b", fun | .two .sub _ (.two (.unordered _) a b) => [.two .notEqual a b] | _ => [])]

/-- **The pass.** -/
def pass : Extended → Extended := passBy (rules.map Prod.snd)
/-- The pass over loads that are whole numbers, or over others. -/
def passAt (whole : Bool) : Extended → Extended :=
  passBy ((rules.filter fun r => whole || !r.1.endsWith "for whole numbers").map Prod.snd)

end NormalForm.Core.Ops
