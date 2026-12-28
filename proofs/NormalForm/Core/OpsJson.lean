import Lean.Data.Json
import NormalForm.Core.OpsCases

/-!
# The table of operations as a file

`proofs/ops.json` has the table, the names of the rules, and groups of texts with the results of the pass: those of
`Core/OpsPassExamples`, `Core/OpsCases` and `Core/OpsWalls`, and one for each row of the table. This file writes it, in the grammar of the compiler, and `Core/OpsFile` holds the two together.
-/
namespace NormalForm.Core.Ops.File
open Lean Examples

def nameAt (k : ℕ) : String := names.getD k "?"
/-- The first name that the table has for an operation. -/
def nameOf : Op → String
  | .call (.other k) | .ordered k | .unordered k | .three k => nameAt k
  | .shiftLeft _ => "left_shift" | .shiftRight _ => "right_shift" | .lowBits _ => "bitwise_and"
  | o => ((table.find? (·.op = o)).map Row.name).getD "?"

/-- A number as a decimal, or as a quotient where it has none. -/
def decimal (q : ℚ) : String :=
  match (List.range 40).find? fun k => (q * 10 ^ k).den = 1 with
  | some k =>
      let digits := toString (q.num.natAbs * 10 ^ k / q.den)
      let digits := String.ofList (List.replicate (k + 1 - digits.length) '0') ++ digits
      let whole := (digits.dropEnd k).toString
      (if q < 0 then "-" else "") ++ whole ++ "." ++ (if k = 0 then "0" else (digits.drop (digits.length - k)).toString)
  | none => s!"({q.num}.0 / {q.den}.0)"

/-- A text, and how tightly it binds: a sum at 5, a product at 6, a minus at 7, and 9 where nothing can split it. -/
abbrev Said := String × ℕ
def bound (least : ℕ) (s : Said) : String := if s.2 < least then "(" ++ s.1 ++ ")" else s.1
def between (sign : String) (at_ : ℕ) (a b : Said) : Said := (bound at_ a ++ " " ++ sign ++ " " ++ bound (at_ + 1) b, at_)
def minusOf (a : Said) : Said := ("-" ++ bound 8 a, 7)
def literal (q : ℚ) : Said := (decimal q, if q < 0 then 7 else 9)
/-- The operations that are written with a sign. -/
def signs : List (String × String × ℕ) := [("add", "+", 5), ("subtract", "-", 5), ("multiply", "*", 6), ("divide", "/", 6),
  ("floor_divide", "//", 6), ("remainder", "%", 6), ("left_shift", "<<", 4), ("right_shift", ">>", 4), ("bitwise_and", "&", 4),
  ("bitwise_or", "|", 4), ("bitwise_xor", "^", 4), ("less", "<", 4), ("greater", ">", 4), ("less_equal", "<=", 4),
  ("greater_equal", ">=", 4), ("equal", "==", 3), ("not_equal", "!=", 3), ("logical_and", "&&", 2), ("logical_or", "||", 1)]
def callOf (name : String) (l : List Said) : Said :=
  match signs.lookup name, l with
  | some (sign, at_), [a, b] => between sign at_ a b
  | _, _ => (name ++ "(" ++ ", ".intercalate (l.map Prod.fst) ++ ")", 9)

/-- What an operation is read as. A sum with a multiple by `-1` is a difference, and an opaque operation shows no mark. -/
def said : Reading → Said
  | .lit q => literal q
  | .leaf i => (["x", "y", "z", "n"].getD i "?", 9)
  | .add a (.mul (.lit q) b) => if q = -1 then between "-" 5 (said a) (said b) else between "+" 5 (said a) (between "*" 6 (literal q) (said b))
  | .add a (.lit q) => if q < 0 then between "-" 5 (said a) (literal (-q)) else between "+" 5 (said a) (literal q)
  | .add a b => between "+" 5 (said a) (said b)
  | .sub a b => between "-" 5 (said a) (said b)
  | .neg a => minusOf (said a)
  | .mul (.lit q) a => if q = -1 then minusOf (said a) else between "*" 6 (literal q) (said a)
  | .mul a b => between "*" 6 (said a) (said b)
  | .max a b => callOf "maximum" [said a, said b]
  | .div a b => between "/" 6 (said a) (said b)
  | .call (.other k) (.max (.max (.call (.other _) a) (.call (.other _) b)) (.call (.other _) c)) =>
      callOf (nameAt k) [said a, said b, said c]
  | .call (.other k) (.max (.call (.other _) a) (.call (.other _) b)) => callOf (nameAt k) [said a, said b]
  | .call f a => callOf (nameOf (.call f)) [said a]

/-- An extended expression. The literal that an operation holds is its last operand. -/
def spoken : Extended → Said
  | .lit q => literal q
  | .cell c => (["a", "b", "c"].getD c.buffer "?", 9)
  | .one .neg a => minusOf (spoken a)
  | .one o a => callOf (nameOf o) (spoken a :: last o)
  | .two o a b => callOf (nameOf o) [spoken a, spoken b]
  | .three o a b c => callOf (nameOf o) [spoken a, spoken b, spoken c]
where last : Op → List Said
  | .shiftLeft k | .shiftRight k => [(toString k, 9)]
  | .secondPower => [("2.0", 9)]
  | .lowBits k => [(toString (2 ^ k - 1), 9)]
  | .halfPower => [("0.5", 9)]
  | .minusHalfPower => [("-0.5", 7)]
  | _ => []

/-! ### The file -/

def str (s : String) : String := (Json.str s).compress
def object (fields : List (String × String)) : String := "{" ++ ", ".intercalate (fields.map fun (k, v) => str k ++ ": " ++ v) ++ "}"
def array (l : List String) : String := "[" ++ ", ".intercalate l ++ "]"
def lines (name : String) (l : List String) : String := "  " ++ str name ++ ": [\n" ++ ",\n".intercalate (l.map ("    " ++ ·)) ++ "\n  ]"

def Kind.name : Kind → String
  | .head => "head" | .opaque => "opaque" | .text => "text"
def row (r : Row) : String := object <|
  [("name", str r.name), ("operands", toString r.operands), ("kind", str (Kind.name r.op.kind)), ("text", str (said r.op.read).1),
    ("commutative", toString r.op.commutative), ("associative", toString r.op.associative),
    ("neutral", (r.op.neutral.map decimal).getD "null"), ("idempotent", toString r.op.idempotent)] ++
  (if r.literal = "" then [] else [("literal", str r.literal)]) ++ if r.needs = "" then [] else [("needs", str r.needs)]

/-! ### The cases -/

/-- The operations that are read as their text only for whole numbers. -/
def onlyWhole : Op → Bool
  | .floorDivide | .truncDivide | .remainder | .fmod | .bitwiseNot | .shiftLeft _ | .shiftRight _ | .lowBits _ => true
  | .unordered k => (nameAt k).startsWith "bitwise"
  | _ => false
def wholes : Extended → Bool
  | .lit _ | .cell _ => false
  | .one o a => onlyWhole o || wholes a
  | .two o a b => onlyWhole o || wholes a || wholes b
  | .three o a b c => onlyWhole o || wholes a || wholes b || wholes c
/-- The type of the loads of a case. -/
def loadsOf (ts : List Extended) : String := if ts.any wholes then "i32" else "f32"
/-- A literal among whole numbers is one. -/
def typed (loads : String) (s : Said) : String := if loads = "i32" then s.1.replace ".0" "" else s.1
/-- A text over loads of a type. Among whole numbers `floor(a / b)` is said as `a // b`: Lean reads `/` as a fraction. -/
def over (loads : String) (t : Extended) : String :=
  typed loads <| spoken <| if loads = "i32" then written ((rules.filter (·.1.startsWith "floor(a / b)")).map Prod.snd) t else t

def group (why loads : String) (texts : List String) (result : String) : String :=
  object [("why", str why), ("loads", str loads), ("texts", array (texts.dedup.map str)), ("result", str result)]
def alike (why : String) (ts : List Extended) : String :=
  let say := over (loadsOf ts); group why (loadsOf ts) (ts.map say) (say (passAt (ts.any wholes) (ts.headD a)))
def apart (why : String) (s t : Extended) (needs := "") : String :=
  let loads := loadsOf [s, t]; let say (ts : List Extended) := array (ts.map fun t => str (over loads t))
  let results := [s, t].map (passAt ([s, t].any wholes))
  object <| [("why", str why), ("loads", str loads), ("texts", say [s, t]), ("results", say results)] ++
    if needs = "" then [] else [("needs", str needs)]

/-- The operation of a row by the name of the row, and the text it is read as. An operation that stands for itself has none, and
neither has one that needs an operand that is not nan, which no type says. -/
def ofRow (r : Row) : Option String :=
  let o : Op := match r.op with | .shiftLeft _ => .shiftLeft 4 | .shiftRight _ => .shiftRight 4 | .lowBits _ => .lowBits 4 | o => o
  let held := spoken.last o
  let t : Extended := match r.operands - held.length with | 1 => .one o a | 2 => .two o a b | _ => .three o a b c
  let loads := if onlyWhole o then "i32" else if r.needs = "truth values" then "bool" else "f32"
  -- Lean reads an operation of several operands as one of their maximum.
  let kept := rules.filter (·.1 = "an operation of several operands")
  let text := written (kept.map Prod.snd) (back (expand t))
  if r.op.kind ≠ .text && r.name = nameOf r.op || r.needs = "no operand is nan" then none else
  some <| group s!"the row of {r.name}" loads
    [typed loads (callOf r.name (([a, b, c].take (r.operands - held.length)).map spoken ++ held)), over loads text]
    (over loads (passAt (onlyWhole o) t))

def same : List String :=
  together.map (fun (why, ts) => alike why ts) ++ table.filterMap ofRow ++
  (writes.filter fun (s, t) => s ≠ t).map (fun (s, t) => alike "what a rule writes" [s, t]) ++
  stored.map fun (s, t) => alike "a stored case of the compiler" [s, t]

/-- **The file.** -/
def file : String := "{\n" ++ ",\n".intercalate [
  lines "ops" (table.map row),
  lines "outside" [object [("name", str "bitcast"), ("why", str "it reads the bits of a value")]],
  lines "rules" (rules.map (str ·.1)),
  lines "one_result" same,
  lines "two_results" (walls.map fun w => apart w.why w.left w.right w.needs),
  lines "two_values" (differ.map fun (why, s, t) => apart why s t)] ++ "\n}\n"

end NormalForm.Core.Ops.File
