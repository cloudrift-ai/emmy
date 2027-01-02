import NormalForm.Core.FreeKey
import NormalForm.Core.Leaves
import NormalForm.Core.Text
import NormalForm.Meaning

/-!
# Pairs of functions with their operands

A term is a function whose parameters are bound to operands, or a sum or a maximum of one over a loop. An operand is a term again. A
program that takes the key of such a term is held to `proofs/values.json`. Two terms are one value where they are equal by the laws of the
opset at every trip of the coordinates that no loop binds. A coordinate is itself in both terms. What a key says of a pair is computed
beside that, with every trip free.
-/
namespace NormalForm.Core.ValuePairs
open Hash Text

/-- What an expression reads: a parameter, or a buffer at coordinates, each with a number added. -/
inductive Leaf
  | param (name : String)
  | load (buffer : String) (place : List (String × ℤ))
  deriving DecidableEq
structure Loop where
  axis : String
  trips : ℕ
  most : Bool := false
/-- The parameters stand for the results of the operands, in order. -/
inductive Term
  | term (loop : Option Loop) (operands : List Term) (params : List String) (results : List (Expr Leaf))

/-- The buffers by their numbers. -/
def buffers : List String := ["X", "Y", "Z"]
/-- The results of a term where the coordinates are `x`, with every operand put in and every trip written out. -/
def Term.at : Term → (String → ℤ) → List (Expr Cell)
  | .term loop operands params results, x =>
    let one (x : String → ℤ) : List (Expr Cell) :=
      let given := params.zip (operands.flatMap (·.at x))
      results.map (fill fun
        | .param p => (given.lookup p).getD (.lit 0)
        | .load b place => .leaf ⟨buffers.idxOf b, place.map fun (c, n) => x c + n⟩)
    match loop with
    | none => one x
    | some l => match (List.range l.trips).map fun t : ℕ => one (Function.update x l.axis t) with
      | [] => []
      | v :: rest => rest.foldl (List.zipWith fun a b => if l.most then .max a b else .add a b) v
/-- The coordinates that no loop binds are these, and each has four trips. -/
def free : List String := ["i", "j"]
def around : List (String → ℤ) := (List.range 16).map fun n c => if c = "i" then (n / 4 : ℕ) else if c = "j" then (n % 4 : ℕ) else 0
/-- **One value,** result by result. -/
def one (s t : Term) : Bool := around.all fun x => (s.at x).map spell = (t.at x).map spell

/-- The results with every operand put in, as values of `Core/FreeTrips`. A coordinate has the number of its name for a name. -/
def axes : List String := ["i", "j", "k", "m"]
def Term.bodies : Term → List (FreeTrips.Body Index)
  | .term loop operands params results =>
    let given := params.zip (operands.flatMap (·.bodies))
    let one := results.map fun e => (FreeTrips.ofExpr (fun
      | .param p => given.lookup p
      | .load b place => some (.load (buffers.idxOf b) (place.map fun (c, n) => .add (.axis (axes.idxOf c)) (.lit n)))) e).getD (.lit 0)
    match loop with
    | none => one
    | some l => one.map fun x => .fold (if l.most then (.all .maximum) else (.all .add)) (.lit l.trips) (axes.idxOf l.axis) x
/-- **One key,** result by result. The two free coordinates have numbers of their own. -/
def oneKeyed (s t : Term) : Bool :=
  let key (s : Term) := s.bodies.map fun x => list (x.hash (↑) [(0, FreeTrips.trip 100), (1, FreeTrips.trip 101)])
  key s = key t

/-! ### The pairs -/

def p (name : String) : Expr Leaf := .leaf (.param name)
def x (b : String) (place : List String) : Expr Leaf := .leaf (.load b (place.map (·, 0)))
def exp (x : Expr Leaf) : Expr Leaf := .call .exp x
instance : Add (Expr Leaf) := ⟨.add⟩
instance : Sub (Expr Leaf) := ⟨.sub⟩
instance : Mul (Expr Leaf) := ⟨.mul⟩
/-- A function, a sum of one over `k`, a maximum of one. -/
def fn (operands : List Term) (params : List String) (results : List (Expr Leaf)) : Term := .term none operands params results
def sum (k : String) (operands : List Term) (params : List String) (result : Expr Leaf) (trips := 4) : Term :=
  .term (some ⟨k, trips, false⟩) operands params [result]
def most (k : String) (operands : List Term) (params : List String) (result : Expr Leaf) : Term :=
  .term (some ⟨k, 4, true⟩) operands params [result]
/-- A load as an operand. -/
def cell (b : String) (place : List String) : Term := fn [] [] [x b place]
def X := cell "X" ["i", "j"]  def Y := cell "Y" ["i", "j"]  def Z := cell "Z" ["i", "j"]
def a := p "a"  def b := p "b"  def c := p "c"

structure Pair where
  why : String
  left : Term
  right : Term
/-- One value, and one key. The first of these need a parameter to be read as its operand, and no law. -/
def oneKey : List Pair := [
  ⟨"Operands and parameters in another order", fn [X, Y] ["a", "b"] [a - b], fn [Y, X] ["a", "b"] [b - a]⟩,
  ⟨"Two parameters of one operand, or one parameter", fn [X, X] ["a", "b"] [a * exp b], fn [X] ["a"] [a * exp a]⟩,
  ⟨"Two parameters of one operand, exchanged", fn [X, X] ["a", "b"] [a - exp b], fn [X, X] ["a", "b"] [b - exp a]⟩,
  ⟨"A parameter that nothing reads", fn [X, Y, Z] ["a", "b", "c"] [a * b], fn [Y, X] ["a", "b"] [a * b]⟩,
  ⟨"A part of the function in an operand", fn [fn [X, Y] ["a", "b"] [a - b], Z] ["a", "b"] [exp a * b],
    fn [X, Y, Z] ["a", "b", "c"] [exp (a - b) * c]⟩,
  ⟨"A load in the function, or as an operand", fn [X] ["a"] [exp a], fn [] [] [exp (x "X" ["i", "j"])]⟩,
  ⟨"The loop has another name", sum "k" [cell "X" ["i", "k"], cell "Y" ["j", "k"]] ["a", "b"] (a * b),
    sum "m" [cell "Y" ["j", "m"], cell "X" ["i", "m"]] ["a", "b"] (a * b)⟩,
  ⟨"The loop of one is called as a coordinate around the other", sum "k" [cell "X" ["i", "k"]] ["a"] (exp a),
    sum "j" [cell "X" ["i", "j"]] ["a"] (exp a)⟩,
  ⟨"Two loops, one in the other, with their names exchanged",
    most "k" [sum "m" [cell "X" ["k", "m"]] ["a"] (exp a)] ["a"] (a * x "Y" ["i", "k"]),
    most "m" [sum "k" [cell "X" ["m", "k"]] ["a"] (exp a)] ["a"] (a * x "Y" ["i", "m"])⟩,
  ⟨"Two results", fn [X, Y] ["a", "b"] [a, exp b], fn [Y, X] ["a", "b"] [b, exp a]⟩,
  ⟨"The scores of one row", sum "k" [cell "X" ["i", "k"], most "k" [cell "X" ["i", "k"]] ["a"] a] ["a", "b"] (exp (a - b)),
    sum "m" [most "k" [cell "X" ["i", "k"]] ["a"] a, cell "X" ["i", "m"]] ["a", "b"] (exp (b - a))⟩,
  -- by the laws, at each trip of the loops as they stand
  ⟨"A sum of three in another order", fn [X, Y, Z] ["a", "b", "c"] [(a + b) + c], fn [X, Y, Z] ["a", "b", "c"] [(c + b) + a]⟩,
  ⟨"A product of three in another order", fn [X, Y, Z] ["a", "b", "c"] [(a * b) * c], fn [X, Y, Z] ["a", "b", "c"] [(c * b) * a]⟩,
  ⟨"A sum in an operand", fn [fn [X, Y] ["a", "b"] [a + b], Z] ["a", "b"] [a + b], fn [X, fn [Y, Z] ["a", "b"] [a + b]] ["a", "b"] [a + b]⟩,
  ⟨"A multiple: 1 + 2 is 3", fn [X] ["a"] [a + .lit 2 * a], fn [X] ["a"] [.lit 3 * a]⟩,
  ⟨"A quotient by a number whose reciprocal is exact", fn [X] ["a"] [.div a (.lit 4)], fn [X] ["a"] [.lit (1 / 4) * a]⟩,
  ⟨"An operand that a maximum has twice", fn [X, Y] ["a", "b"] [.max a (.max b a)], fn [X, Y] ["a", "b"] [.max b a]⟩,
  ⟨"The scores in another order, under a sum", sum "k" [cell "X" ["i", "k"], cell "Y" ["i", "k"], Z] ["a", "b", "c"] (exp ((a + b) - c)),
    sum "k" [cell "X" ["i", "k"], cell "Y" ["i", "k"], Z] ["a", "b", "c"] (exp ((b - c) + a))⟩]
/-- One value by a law on loops, and a key may give two. -/
def lost : List Pair := [
  ⟨"A literal multiple in each term of a sum, or behind it", sum "k" [cell "X" ["i", "k"]] ["a"] (.lit 2 * a),
    fn [sum "k" [cell "X" ["i", "k"]] ["a"] a] ["a"] [.lit 2 * a]⟩,
  ⟨"Two loops that change places", sum "k" [sum "m" [cell "X" ["k", "m"]] ["a"] (exp a)] ["a"] a,
    sum "k" [sum "m" [cell "X" ["m", "k"]] ["a"] (exp a)] ["a"] a⟩]
/-- Two values. One key puts one in the place of the other. -/
def two : List Pair := [
  ⟨"The same operands, and the function turned round", fn [X, Y] ["a", "b"] [a - b], fn [X, Y] ["a", "b"] [b - a]⟩,
  ⟨"The same function, and its operands exchanged", fn [X, Y] ["a", "b"] [a - b], fn [Y, X] ["a", "b"] [a - b]⟩,
  ⟨"The same function of another operand", fn [X, Y] ["a", "b"] [a * exp b], fn [X, X] ["a", "b"] [a * exp b]⟩,
  ⟨"Two results in the other order", fn [X, Y] ["a", "b"] [a, exp b], fn [X, Y] ["a", "b"] [exp b, a]⟩,
  ⟨"Another coordinate", sum "k" [] [] (x "X" ["i", "k"]), sum "k" [] [] (x "X" ["j", "k"])⟩,
  ⟨"A load transposed", fn [] [] [x "X" ["i", "j"]], fn [] [] [x "X" ["j", "i"]]⟩,
  ⟨"A row, or a column", sum "k" [cell "X" ["i", "k"]] ["a"] (exp a), sum "k" [cell "X" ["k", "i"]] ["a"] (exp a)⟩,
  ⟨"Two coordinates exchanged in a product", sum "k" [cell "X" ["i", "k"], cell "Y" ["j", "k"]] ["a", "b"] (a * b),
    sum "k" [cell "X" ["j", "k"], cell "Y" ["i", "k"]] ["a", "b"] (a * b)⟩,
  ⟨"The coordinate of the loop, or one around it", sum "j" [cell "X" ["j", "j"]] ["a"] (exp a),
    sum "k" [cell "X" ["j", "k"]] ["a"] (exp a)⟩,
  ⟨"A coordinate that a renaming of the loop would catch", sum "k" [cell "X" ["k", "j"]] ["a"] (exp a),
    sum "j" [cell "X" ["j", "j"]] ["a"] (exp a)⟩,
  ⟨"The coordinate of the inner loop, or of the outer one", most "k" [sum "m" [cell "X" ["k", "m"]] ["a"] (exp a)] ["a"] a,
    most "k" [sum "m" [cell "X" ["m", "m"]] ["a"] (exp a)] ["a"] a⟩,
  ⟨"Another number of trips", sum "k" [cell "X" ["i", "j"]] ["a"] (exp a) 3, sum "k" [cell "X" ["i", "j"]] ["a"] (exp a) 4⟩,
  ⟨"A sum, or a maximum", sum "k" [cell "X" ["i", "k"]] ["a"] a, most "k" [cell "X" ["i", "k"]] ["a"] a⟩,
  ⟨"The next cell", fn [] [] [.leaf (.load "X" [("i", 0)])], fn [] [] [.leaf (.load "X" [("i", 1)])]⟩,
  ⟨"The maximum of one row under the scores of another",
    sum "k" [cell "X" ["i", "k"], most "k" [cell "X" ["i", "k"]] ["a"] a] ["a", "b"] (exp (a - b)),
    sum "k" [cell "X" ["i", "k"], most "k" [cell "X" ["j", "k"]] ["a"] a] ["a", "b"] (exp (a - b))⟩,
  ⟨"The scores of two buffers", most "k" [cell "X" ["i", "k"]] ["a"] (a * .lit 2), most "k" [cell "Y" ["i", "k"]] ["a"] (a * .lit 2)⟩,
  ⟨"Scores that are sums, of two rows", most "k" [sum "m" [cell "X" ["i", "m"], cell "Y" ["m", "k"]] ["a", "b"] (a * b)] ["a"] a,
    most "k" [sum "m" [cell "X" ["j", "m"], cell "Y" ["m", "k"]] ["a", "b"] (a * b)] ["a"] a⟩,
  ⟨"The two factors of one product", sum "k" [cell "X" ["i", "k"], cell "Y" ["j", "k"]] ["a", "b"] (exp a + b),
    sum "k" [cell "X" ["j", "k"], cell "Y" ["i", "k"]] ["a", "b"] (exp a + b)⟩,
  -- no law of the opset, so a key keeps these apart too
  ⟨"A product with a sum, multiplied out", fn [X, Y, Z] ["a", "b", "c"] [a * (b + c)], fn [X, Y, Z] ["a", "b", "c"] [a * b + a * c]⟩,
  ⟨"A loaded factor in each term of a sum, or behind it", sum "k" [cell "X" ["i", "k"], Y] ["a", "b"] (a * b),
    fn [sum "k" [cell "X" ["i", "k"]] ["a"] a, Y] ["a", "b"] [a * b]⟩,
  ⟨"A quotient by a number whose reciprocal is rounded", fn [X] ["a"] [.div a (.lit 3)], fn [X] ["a"] [.lit (1 / 3) * a]⟩,
  ⟨"A minus in each operand of a maximum, or behind it", most "k" [cell "X" ["i", "k"]] ["a"] (.lit (-1) * a),
    fn [most "k" [cell "X" ["i", "k"]] ["a"] a] ["a"] [.lit (-1) * a]⟩]

-- **What Lean says of each pair is what its group says.**
#guard (oneKey ++ lost).all (fun q => one q.left q.right) ∧ two.all fun q => !one q.left q.right
-- **The key joins no two values.** It loses the matches of `lost`.
#guard oneKey.all (fun q => oneKeyed q.left q.right) ∧ (lost ++ two).all fun q => !oneKeyed q.left q.right

/-! ### The file -/

/-- The lines of a function: each load gets a name, and each result. -/
def body (results : List (Expr Leaf)) : List String × List String :=
  let loads := (results.flatMap leaves).dedup.filter fun | .param _ => false | _ => true
  let leaf : Leaf → Said | .param p => (p, 9) | l => (s!"l{loads.idxOf l}", 9)
  let at_ : String × ℤ → String | (c, 0) => c | (c, n) => s!"{c} + {n}"
  let value (e : Expr Leaf) : String := (ofExpr literal (fun _ x => callOf "exp" [x]) leaf e).1
  (loads.zipIdx.map (fun | (.load b place, n) => s!"f32 l{n} = load {b}[{", ".intercalate (place.map at_)}]" | _ => "?") ++
    results.zipIdx.map fun (e, n) => s!"r{n} = {value e}", results.zipIdx.map fun (_, n) => s!"r{n}")
def Term.text : Term → String
  | .term loop operands params results =>
    let (lines, names) := body results
    let list (l : List String) := array (l.map str)
    object ((loop.toList.flatMap fun l => [("axis", str l.axis), ("trips", toString l.trips),
        ("op", str (if l.most then "maximum" else "add"))]) ++
      [("operands", array (operands.map (·.text))), ("params", list params),
        ("body", str ("\n".intercalate lines ++ "\n")), ("results", list names)])
/-- How the file has to be used. -/
def replay : String := "Take the key of each term, with the name of each buffer in it. One key on `two_keys` is a fault. `one_key` has \
  to get one key. On `one_value_two_keys` two keys are no fault: the match is lost. The parameters of a body stand for the results of \
  its operands, in order. A term with an axis is the sum or the maximum of its result over that loop. The coordinates `i` and `j` are \
  free, have 4 trips, and are the same in both terms. Every buffer has the type f32. The loops are small, so take each key as for a loop \
  too long to run whole too: with every trip free."
def file : String :=
  let pair (q : Pair) := object [("why", str q.why), ("terms", array [q.left.text, q.right.text])]
  "{\n" ++ ",\n".intercalate [s!"  \"replay\": {str replay}", lines "one_key" (oneKey.map pair), lines "one_value_two_keys" (lost.map pair),
    lines "two_keys" (two.map pair)] ++ "\n}\n"

-- Every expression has a text.
#guard !file.contains '?'

end NormalForm.Core.ValuePairs
