import Lean.Data.Json
import NormalForm.Meaning

/-!
# A program that prints the table of a kernel

It reads one kernel as JSON from standard input and prints one JSON record a line for each output cell, in the order of
`table`. The Python test `test_lean_agrees.py` writes the kernels and reads the tables.

The JSON is the data type itself, as Lean derives it. `.load 0 1 [.axis 0]` is
`{"load": {"value": 0, "buffer": 1, "index": [{"axis": {"a": 0}}]}}`. A rational number is its numerator and its
denominator. Names are numbers in a kernel, and a table holds none but those of the buffers.

A record holds the `cell` and its `term`, the entry of `table`. Where the term holds a maximum of one operand, the
record also holds `joined`: the term by the one law the proof leaves out, that such a maximum is its operand.
-/

open Lean

namespace NormalForm

instance : FromJson ℚ where
  fromJson? j := do
    let (numerator, denominator) : ℤ × ℕ ← fromJson? j
    if denominator = 0 then throw "a number has the denominator 0" else return mkRat numerator denominator

instance : ToJson ℚ := ⟨fun q => toJson (q.num, q.den)⟩

deriving instance FromJson for Index, Function, Expr, Reduction, Stmt, Kernel
deriving instance ToJson for Function, Cell, Head, Tree

/-- The term with every maximum of one operand taken as that operand. -/
def Expr.joined {α : Type} : Expr α → Expr α
  | lit q => lit q
  | leaf a => leaf a
  | add x y => add x.joined y.joined
  | sub x y => sub x.joined y.joined
  | neg x => neg x.joined
  | mul x y => mul x.joined y.joined
  | max x y => max x.joined y.joined
  | maxOne x => x.joined
  | div x y => div x.joined y.joined
  | call f x => call f x.joined

/-- The records of a kernel's table. -/
def records (K : Kernel) : List Json :=
  let joined := inOrder ((K.run.getD []).map fun (c, t) => (c, t.joined))
  ((table K).zip joined).map fun ((c, t), (_, u)) =>
    Json.mkObj ([("cell", toJson c), ("term", toJson t)] ++ if t = u then [] else [("joined", toJson u)])

end NormalForm

open NormalForm in
def main : IO UInt32 := do
  match Json.parse (← (← IO.getStdin).readToEnd) >>= fromJson? (α := Kernel) with
  | .error why =>
      IO.eprintln s!"the kernel cannot be read: {why}"
      return 1
  | .ok K =>
      if K.WellFormed then
        for record in records K do IO.println record.compress
        return 0
      else
        IO.eprintln "the kernel is not well formed"
        return 1
