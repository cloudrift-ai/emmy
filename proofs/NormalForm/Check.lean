import Lean.Data.Json
import NormalForm.Meaning

/-!
# A program that prints the table of a kernel

It reads one kernel as JSON from standard input and prints one JSON record a line for each output cell, in the order of
`table`. The Python test `test_lean_agrees.py` writes the kernels and reads the tables.

The JSON is the data type itself, as Lean derives it. `.load 0 1 [.axis 0]` is
`{"load": {"value": 0, "buffer": 1, "index": [{"axis": {"a": 0}}]}}`. A rational number is its numerator and its
denominator. Names are numbers in a kernel, and a table holds none but those of the buffers.

A record holds the `cell` and its `term`, the entry of `table`.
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

/-- The records of a kernel's table. -/
def records (K : Kernel) : List Json :=
  (table K).map fun (c, t) => Json.mkObj [("cell", toJson c), ("term", toJson t)]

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
