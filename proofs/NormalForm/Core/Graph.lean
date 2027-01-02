import NormalForm.Core.HashTests
import NormalForm.Core.Nested

/-!
# A value as a graph

A value inside a kernel as nodes, each an operation with its operands, or a load. An operand can stand in loops. A choice is a node with the
two sides of its test and its two arms. `gives` is what a node says at a trip, in any model and with any answers to the tests.
-/

namespace NormalForm.Core.Graph
open Hash (Model)

/-! ### The graph -/

deriving instance DecidableEq for Clamp
/-- What stands beside an operation: nothing, the index of a load, or the range of a loop. -/
inductive Text
  | here
  | place (n : ℕ) (l : List (Clamp n))
  | count (n : ℕ) (c : Clamp n)
  deriving DecidableEq
abbrev Point := Σ n, Trip n
/-- The trips that a text adds to a trip of the loops around it. -/
def Text.trips : Text → Point → List Point
  | .count n c, ⟨m, x⟩ => if h : m = n then (List.range (c.at (h ▸ x)).toNat).map fun a : ℕ => ⟨n + 1, (h ▸ x : Trip n).more a⟩ else []
  | _, x => [x]
def Text.at : Text → Point → List ℤ
  | .place n l, ⟨m, x⟩ => if h : m = n then l.map (·.at (h ▸ x)) else []
  | _, _ => []

/-- `choose` has four operands: the two sides of its comparison, and its two arms. -/
inductive Op | sum | product | maximum | divide | call (f : Function) | choose (whole : Bool) (is : Hash.Compare)
  deriving DecidableEq
/-- Commutative and associative: the operands are one collection, with no order. -/
def Op.free : Op → Bool | .sum | .product | .maximum => true | _ => false

/-- A node holds its operands as a list. `many q r s` is `q` times `s` at each trip of `r`: like operands of one node. -/
inductive Node
  | cell (buffer : Buffer) (place : Text)
  | apply (op : Op) (constant : ℚ) (operands : List Node)
  | many (multiple : ℚ) (range : Text) (operand : Node)
/-- One operand and no loop. -/
def Node.single : Node → Bool | .many _ r s => r = .here && s.single | _ => true

/-! ### What a graph says -/

section
variable {V : Type} [AddCommGroup V] [Module ℚ V] (A : Model V) (ask : Bool → Hash.Compare → V → V → Bool) (trips : Text → Point → List Point)

/-- The maximum of values. -/
def joinAll : List V → V | [] => 0 | a :: l => l.foldl A.join a
/-- An operation on the values of its operands. A choice is nothing here: `take` answers it. -/
def combine (op : Op) (c : ℚ) (l : List (List V)) : V := match op with
  | .sum => l.flatten.sum + c • A.one
  | .product => l.flatten.foldl A.times A.one
  | .maximum => joinAll A l.flatten
  | .divide => if l.map List.length = [1, 1] then A.over ((l.map List.sum).getD 0 0) ((l.map List.sum).getD 1 0) else 0
  | .call f => if l.map List.length = [1] then A.call f ((l.map List.sum).getD 0 0) else 0
  | .choose .. => 0
/-- An operation, or one of the two arms. -/
def take (op : Op) (c : ℚ) (l : List (List V)) : V := match op, l.map List.sum with
  | .choose w is, [x, y, a, b] => if ask w is x y then a else b
  | _, _ => combine A op c l
/-- The values of an operand at a trip, one for each trip of its own loops, with each test answered where it is met. With fewer
`trips` it is a shrunk fingerprint. -/
def gives : Node → Point → List V
  | .cell b p, x => [A.load ⟨b, p.at x⟩]
  | .apply op c l, x => [take A ask op c (l.map (gives · x))]
  | .many q r s, x => (trips r x).flatMap fun y => (gives s y).map (q • ·)
/-- The value of a node that has one. -/
def val (s : Node) (x : Point) : V := (gives A ask trips s x).sum

private theorem times_perm {l m : List V} (h : l.Perm m) : l.foldl A.times A.one = m.foldl A.times A.one :=
  have : RightCommutative A.times := ⟨fun a b c => by rw [A.times_assoc, A.times_comm b, ← A.times_assoc]⟩
  h.foldl_eq _
theorem times_append (l m : List V) :
    (l ++ m).foldl A.times A.one = A.times (l.foldl A.times A.one) (m.foldl A.times A.one) := by
  rw [List.foldl_append]
  generalize l.foldl A.times A.one = a
  induction m using List.reverseRecOn with
  | nil => rw [List.foldl_nil, List.foldl_nil, A.times_comm, A.times_one]
  | append_singleton m b ih => simp only [List.foldl_append, List.foldl_cons, List.foldl_nil, ih, A.times_assoc]
theorem join_perm {l m : List V} (h : l.Perm m) : joinAll A l = joinAll A m := by
  have : RightCommutative A.join := ⟨fun a b c => by rw [A.join_assoc, A.join_comm b, ← A.join_assoc]⟩
  induction h with
  | nil => rfl
  | cons a h _ => exact h.foldl_eq _
  | swap a b l => simp only [joinAll, List.foldl_cons, A.join_comm]
  | trans _ _ h k => exact h.trans k

theorem combine_congr (op : Op) (c : ℚ) {l m : List (List V)} (h : List.Forall₂ List.Perm l m) :
    combine A op c l = combine A op c m := by
  have flat : l.flatten.Perm m.flatten := by
    induction h with
    | nil => rfl
    | cons h _ ih => simpa using h.append ih
  have size : l.map List.length = m.map List.length := by
    clear flat; induction h with
    | nil => rfl
    | cons h _ ih => simp [h.length_eq, ih]
  have sums : l.map List.sum = m.map List.sum := by
    clear flat size; induction h with
    | nil => rfl
    | cons h _ ih => simp [h.sum_eq, ih]
  cases op <;> simp only [combine, size, sums, flat.sum_eq, times_perm A flat]
  exact join_perm A flat
theorem combine_free {op : Op} (free : op.free) (c : ℚ) {l m : List (List V)} (h : l.Perm m) :
    combine A op c l = combine A op c m := by
  cases op <;> simp only [Op.free, Bool.false_eq_true] at free <;> simp only [combine, h.flatten.sum_eq, times_perm A h.flatten]
  exact join_perm A h.flatten

variable {A ask trips} in
theorem gives_one (here : ∀ x, trips .here x = [x]) : ∀ s : Node, s.single → ∀ x, gives A ask trips s x = [val A ask trips s x]
  | .cell .., _, _ | .apply .., _, _ => by simp [gives, val]
  | .many q r s, h, x => by
    simp only [Node.single, Bool.and_eq_true, decide_eq_true_eq] at h
    rw [val, gives, h.1, here, List.flatMap_singleton, gives_one here s h.2]; simp
theorem take_congr (op : Op) (c : ℚ) {l m : List (List V)} (h : List.Forall₂ List.Perm l m) :
    take A ask op c l = take A ask op c m := by
  have : l.map List.sum = m.map List.sum := by induction h with | nil => rfl | cons h _ ih => simp [h.sum_eq, ih]
  unfold take; rw [this, combine_congr A op c h]
end

/-! ### An operand and the others -/

def picks : List Node → List (Node × List Node)
  | [] => []
  | t :: l => (t, l) :: (picks l).map fun p => (p.1, t :: p.2)
theorem picks_perm : ∀ {l : List Node} {p}, p ∈ picks l → (p.1 :: p.2).Perm l
  | t :: l, p, h => by
    rcases List.mem_cons.1 h with rfl | h; · rfl
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 h
    exact (List.Perm.swap ..).trans ((picks_perm hq).cons t)
theorem picks_finds {t : Node} : ∀ {l l' : List Node}, (t :: l).Perm l' → ∃ rest, (t, rest) ∈ picks l' ∧ l.Perm rest := fun {l l'} h => by
  obtain ⟨a, b, rfl⟩ := List.append_of_mem (h.mem_iff.1 List.mem_cons_self)
  refine ⟨a ++ b, ?_, (h.trans List.perm_middle).cons_inv⟩
  clear h; induction a <;> simp_all [picks]

end NormalForm.Core.Graph
