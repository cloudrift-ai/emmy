import Lean.Data.Json
import NormalForm.Core.OpsWalls

/-!
# The table of operations as a file

`proofs/ops.json` has the table, the names of the rules, and the groups of texts of `Core/OpsPassExamples` and
`Core/OpsWalls` with their results. This file writes it, in the grammar of the compiler, and `Core/OpsFile` holds the two together.
-/
namespace NormalForm.Core.Ops.File
open Lean Examples

def nameAt (k : ℕ) : String := names.getD k "?"
/-- The first name that the table has for an operation. -/
def nameOf : Op → String
  | .call (.other k) | .ordered k | .unordered k | .three k => nameAt k
  | .power _ => "pow" | .shiftLeft _ => "left_shift" | .shiftRight _ => "right_shift" | .lowBits _ => "bitwise_and"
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
  | .power k | .shiftLeft k | .shiftRight k => [(toString k, 9)]
  | .lowBits k => [(toString (2 ^ k - 1), 9)]
  | .halfPower => [("0.5", 9)]
  | .minusHalfPower => [("-0.5", 7)]
  | _ => []

/-! ### The file -/

def str (s : String) : String := (Json.str s).compress
def text (t : Extended) : String := str (spoken t).1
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
def group (why : String) (ts : List Extended) : String :=
  object [("why", str why), ("texts", array (ts.map text)), ("result", text (pass (ts.headD a)))]
def apart (why : String) (s t : Extended) (needs := "") : String := object <|
  [("why", str why), ("texts", array [text s, text t]), ("results", array [text (pass s), text (pass t)])] ++
  if needs = "" then [] else [("needs", str needs)]

/-- **The file.** -/
def file : String := "{\n" ++ ",\n".intercalate [
  lines "ops" (table.map row),
  lines "outside" [object [("name", str "bitcast"), ("why", str "it reads the bits of a value")]],
  lines "rules" (rules.map (str ·.1)),
  lines "one_result" (together.map fun (why, ts) => group why ts),
  lines "two_results" (walls.map fun w => apart w.why w.left w.right w.needs),
  lines "two_values" (differ.map fun (why, s, t) => apart why s t)] ++ "\n}\n"

end NormalForm.Core.Ops.File
