import Lean.Data.Json
import NormalForm.Opset

/-!
# Texts of the data files

How a number, an expression and a line of JSON are written. The files that write a data file of `proofs/` use this, and `Core/DataFiles`
holds each to what Lean writes.
-/
namespace NormalForm.Core.Text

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
/-- An expression, from the texts of its literals, of its calls and of its leaves. -/
def ofExpr {α : Type} (number : ℚ → Said) (call : Function → Said → Said) (f : α → Said) : Expr α → Said
  | .lit q => number q
  | .leaf a => f a
  | .add x y => between "+" 5 (ofExpr number call f x) (ofExpr number call f y)
  | .sub x y => between "-" 5 (ofExpr number call f x) (ofExpr number call f y)
  | .neg x => minusOf (ofExpr number call f x)
  | .mul x y => between "*" 6 (ofExpr number call f x) (ofExpr number call f y)
  | .max x y => callOf "maximum" [ofExpr number call f x, ofExpr number call f y]
  | .div x y => between "/" 6 (ofExpr number call f x) (ofExpr number call f y)
  | .call g x => call g (ofExpr number call f x)

/-! ### JSON -/

def str (s : String) : String := (Lean.Json.str s).compress
def object (fields : List (String × String)) : String := "{" ++ ", ".intercalate (fields.map fun (k, v) => str k ++ ": " ++ v) ++ "}"
def array (l : List String) : String := "[" ++ ", ".intercalate l ++ "]"
def lines (name : String) (l : List String) : String := "  " ++ str name ++ ": [\n" ++ ",\n".intercalate (l.map ("    " ++ ·)) ++ "\n  ]"

end NormalForm.Core.Text
