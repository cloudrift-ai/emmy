import NormalForm.Core.Ops

/-!
# The table of operations at work
-/
namespace NormalForm.Core.Ops.Examples

/-! ### The table is well made -/

/-- The functions of a reading. -/
def functions : Reading → List Function
  | .lit _ | .leaf _ => []
  | .neg a => functions a
  | .add a b | .sub a b | .mul a b | .max a b | .div a b => functions a ++ functions b
  | .call f a => f :: functions a
def leaves : Reading → List ℕ
  | .lit _ => []
  | .leaf i => [i]
  | .neg a | .call _ a => leaves a
  | .add a b | .sub a b | .mul a b | .max a b | .div a b => leaves a ++ leaves b

/-- The functions that are a row of their own. -/
def opaqueFunctions : List Function := table.filterMap fun r => match r.op with
  | .call f => some f
  | .ordered k | .unordered k | .three k => some (.other k)
  | _ => none

-- Every function in a text is a mark or an opaque row. So each row is a head, opaque, or a text over those.
#guard table.all fun r => (functions r.op.read).all fun f => [.other 0, .other 1, .other 2].contains f || opaqueFunctions.contains f
-- A name that is misspelled would get the number behind the last one, and two of them would be one function.
#guard names.Nodup && opaqueFunctions.all fun | .other k => 3 ≤ k && k < names.length | _ => true
-- A text reads only operands that the operation has, and the literal it holds.
#guard table.all fun r => (leaves r.op.read).all fun i => i < r.operands || i = 3 && r.op.held ≠ 0
-- An operation has one row, or one for each literal its last operand may be.
#guard (table.map fun r => (r.name, r.literal)).Nodup
-- How many rows there are of each kind.
#guard [Kind.head, .text, .opaque].map (fun k => (table.filter (·.op.kind = k)).length) = [9, 40, 52]

/-! ### Which are one value -/

def a : Extended := .cell ⟨0, []⟩
def b : Extended := .cell ⟨1, []⟩
def c : Extended := .cell ⟨2, []⟩
def l (q : ℚ) : Extended := .lit q
instance : HAdd Extended Extended Extended := ⟨.two .add⟩
instance : HSub Extended Extended Extended := ⟨.two .sub⟩
instance : HMul Extended Extended Extended := ⟨.two .mul⟩
instance : HDiv Extended Extended Extended := ⟨.two .div⟩
instance : Neg Extended := ⟨.one .neg⟩
def one (s t : Extended) : Bool := spell (expand s) = spell (expand t)

#guard one (.one .abs (a - b)) (.one .abs (b - a))
#guard one (.two .min (.two .min a b) c) (.two .min a (.two .min c b))
#guard one (.two .max a b) (-(.two .min (-a) (-b)))
#guard one (.one .square a * a) (.one (.power 3) a)
#guard one (.one .silu a) (a / (l 1 + .one (.call .exp) (-a)))
#guard one (.one (.lowBits 4) a) (.two .remainder a (l 16))
#guard one (.one .ceil (a / l 8)) (-(.two .floorDivide (-a) (l 8)))
#guard let equal := Extended.two (.unordered (number "equal")); one (equal a b) (equal b a) && one (.two .notEqual a b) (l 1 - equal b a)
#guard one (.two .greater a b) (.two (.ordered (number "less")) b a)

-- And which are two. The first pair rounds in different places, so the last digits differ. `==` is not associative.
#guard !one (.one .silu a) (a * .one .sigmoid a)
#guard !one (.two (.ordered (number "less")) a b) (.two (.ordered (number "less")) b a)
#guard let equal := Extended.two (.unordered (number "equal")); !one (equal (equal a b) c) (equal a (equal b c))
#guard !one (.one (.call (.other (number "sin_fast"))) a) (.one (.call .sin) a)

end NormalForm.Core.Ops.Examples
