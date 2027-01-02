import NormalForm.Rebuild

/-!
# Kernels the definitions are checked on

Every `#guard` here runs when the project builds. Each example is a kernel, its table, its normal form, and another
kernel that computes the same thing and so has the same normal form.

Above each kernel stands its Loop IR. Below, loops and values are numbers, by their place in the text: `a n` is the
coordinate of loop `n`, and `v n` is value `n`. Buffers are numbered as the kernel lists them. In a normal form `trip n`
is the trip of the loop with `n` loops around it, so `trip 0` is that of the nest, and `trip n d` is that trip over `d`.

Above a normal form stands its loop. A nest is one loop, over the cells in the order of their places. `t % 4` there is
`t - 4 * (t / 4)`, which is how an integer spells it. An operation that takes one operand of a kind is written without
its loop, which takes one trip: that loop still counts among those around an integer.
-/

namespace NormalForm.Examples

def a (n : Name) : Index := .axis n
def v (n : Name) : Expr Name := .leaf n
instance (n : ℕ) : OfNat Index n := ⟨.lit n⟩
instance : Add Index := ⟨.add⟩
instance : Sub Index := ⟨.sub⟩
instance : HMul ℤ Index Index := ⟨.mul⟩
instance : Add (Expr Name) := ⟨.add⟩
instance : Sub (Expr Name) := ⟨.sub⟩
instance : Mul (Expr Name) := ⟨.mul⟩

/-- An input cell as a tree. -/
def cell (b : Buffer) (place : List ℤ) : Tree := .cell b place

/-- The trip of the loop with `n` loops around it, over `divisor`. -/
def trip (n : ℕ) (divisor : ℕ := 1) : Integer := .short ⟨0, [⟨n, divisor, 1⟩]⟩

instance (n : ℕ) : OfNat Integer n := ⟨.short ⟨n, []⟩⟩
instance : HMul ℤ Integer Integer where
  hMul
    | m, .short a => .short ⟨m * a.constant, a.parts.map fun p => { p with multiple := m * p.multiple }⟩
    | _, long => long
instance : Add Integer where
  add
    | .short a, .short b => .short ⟨a.constant + b.constant, a.parts ++ b.parts⟩
    | long, _ => long
instance : Sub Integer := ⟨fun i j => i + (-1 : ℤ) * j⟩

/-- An integer with no short spelling: a constant, and whole multiples of `x / d` for the position `x` of the trips around
it, each as `(d, multiple)`. -/
def long (constant : ℤ) (multiples : List (ℕ × ℤ)) : Integer := .long ⟨constant, multiples.map fun (d, m) => ⟨0, d, m⟩⟩

/-- An operand that is alone of its kind: a reduction of one trip. -/
def one (v : Value) : Integer × Value := (1, v)

/-- The sum that is `v` taken once, as every operand but those of a sum is. -/
def once (v : Value) : Value := .apply (.sum [1] 0) [one v]

def literal (q : ℚ) : Value := .apply (.sum [] q) []

end NormalForm.Examples
