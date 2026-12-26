import NormalForm.Normal

/-!
# What is proved

Every lemma of the proof and the two theorems, stated in full. A person reviews the two theorems at the end of this
file, with the definitions they stand on (`Opset`, `Meaning`, `Normal`).

## How the proofs are laid out

A statement here is a `def` of a proposition in the namespace `Statement`, and proves nothing. Its proof is the theorem
of the same name in the file of its step:

| File | Steps | Imports |
| --- | --- | --- |
| `Terms.lean` | 1 | this file |
| `Box.lean` | 2 | this file |
| `Roll.lean` | 3 to 5 | `Terms`, `Box` |
| `Main.lean` | 6 and the two theorems | `Roll` |

- A proof uses a lemma of an earlier step as the theorem in the file of that step. While that proof is open the theorem
  is a `sorry`, and the proof that uses it is checked all the same.
- A proof file adds what helper lemmas it needs, and changes no statement. A lemma that cannot be proved as it stands is
  a finding to report, with the kernel or the places that stop it.
- `sorry` stands only in those four files. Nothing here or in the definitions holds one.
-/

namespace NormalForm.Statement

/-! ### Step 1. A term has one spelling -/

/-- Two terms are equal by the laws exactly where their spellings are one tree. -/
def spell_iff : Prop := ∀ s t : Term, Equal s t ↔ spell s = spell t

/-- The spelling of a term is a tree that says that term. -/
def spell_says : Prop := ∀ t : Term, Equal ((spell t).termAt (spell t).ints) t

/-- A tree is its kind and its integers. -/
def tree_of_code : Prop := ∀ s t : Tree, s.kind = t.kind → s.ints = t.ints → s = t

/-! ### Step 2. A set of places has one smallest box

A box holds places in rows of one width. The plan's lemma takes any box. As stated there it is false: the places `0`,
`2` to `11` and `13` are a box of 4 by 3 and a box of 2 by 6 (`Examples`). It holds of the boxes whose loops walk the
places upwards, which is what the plan's proof idea uses. -/

/-- Every step of a box moves a row of the given width. -/
def Fits (b : Box) (width : ℕ) : Prop := ∀ l ∈ b, l.2.length = width

/-- The loops of a tight box walk its places upwards. -/
def places_ascend : Prop :=
  ∀ (b : Box) (base : List ℤ), Fits b base.length → b.Tight → (b.places base).Pairwise (· < ·)

/-- The box with the fewest loops is unique. -/
def box_unique : Prop :=
  ∀ (b c : Box) (r s : List ℤ), Fits b r.length → Fits c s.length → r.length = s.length → b.Tight → c.Tight →
    (b.places r).Perm (c.places s) → r = s ∧ b = c

/-- Rows fill a box exactly where they are the places of a tight one. -/
def fillsBox_iff : Prop :=
  ∀ (rows : List (List ℤ)) (width : ℕ), (∀ r ∈ rows, r.length = width) → 2 ≤ rows.length →
    (FillsBox rows ↔ ∃ (b : Box) (base : List ℤ), base.length = width ∧ Fits b width ∧ b.Tight ∧
      (b.places base).Perm rows)

/-- The trip of each loop at every place of a box, in the order of `places`. -/
def coordinates : Box → List (List ℕ)
  | [] => [[]]
  | (n, _) :: rest => (List.range n).flatMap fun k => (coordinates rest).map (k :: ·)

/-- The places that show all their integers: all of them, or all but those at the first trip of one loop, of three trips
or more. -/
def Shows (b : Box) (shown : ℕ → Prop) : Prop :=
  (∀ t, shown t) ∨ ∃ j, (∃ l ∈ b[j]?, 3 ≤ l.1) ∧ ∀ t, ∀ p ∈ (coordinates b)[t]?, p.getD j 0 ≠ 0 → shown t

/-- Part of the rows is enough. Two tight boxes agree on the first `cell` integers of every row, which walk upwards by
themselves, and on the rows that are shown. Then they are one box. Step 4 needs this: under a range the first row does
not show what it reads. -/
def box_unique_shown : Prop :=
  ∀ (b c : Box) (r s : List ℤ) (cell : ℕ) (shown : ℕ → Prop),
    Fits b r.length → Fits c s.length → r.length = s.length → b.Tight → c.Tight →
    ((b.places r).map (·.take cell)).Pairwise (· < ·) →
    (b.places r).map (·.take cell) = (c.places s).map (·.take cell) →
    (∀ t, shown t → (b.places r)[t]? = (c.places s)[t]?) → Shows b shown → Shows c shown → r = s ∧ b = c

/-! ### Step 3. The reductions are fixed -/

/-- The table is that of the kernel written out: each store gives one row for each trip, and each row its term. This
carries every later statement from trees back to `table`. -/
def table_written : Prop :=
  ∀ (K : Kernel) (w : Written), K.WellFormed → K.written = some w →
    table K = inOrder (w.nests.flatMap fun n => n.entries n.rows)

/-- The tree with other integers. -/
def withInts : Tree → List ℤ → Tree
  | .cell b _, ints => .cell b ints
  | .apply h operands, ints => .apply h (go operands ints)
  | .fold op loops body, ints =>
      .fold op ((ints.take loops.length).zip (loops.map Prod.snd)) (withInts body (ints.drop loops.length))
where
  go : List Tree → List ℤ → List Tree
    | [], _ => []
    | t :: rest, ints => withInts t (ints.take t.ints.length) :: go rest (ints.drop t.ints.length)

/-- An operation over operands with fixed integers is as conditions 1, 3 and 6 and `Regular` have it: in its one
spelling, over operands in order and of different kinds. -/
def SettledHead (h : Head) (operands : List Tree) : Prop :=
  h.spelled operands ∧
  (match h with
    | .sum coefficients _ => operands.length = coefficients.length
    | .divide => operands.length = 2
    | .call _ => operands.length = 1
    | _ => True) ∧
  (h.unordered → (operands.map Tree.code).Pairwise (· ≤ ·) ∧
    operands.Pairwise fun s t => h.kindOf s ≠ h.kindOf t ∨ (h = .product ∧ s = t))

/-- With the integers `ints`, every operation of a tree is settled, at every trip of the reductions around it, and every
reduction folds the fewest loops, each of two trips or more. A literal is settled. -/
def SettledAt : Tree → List ℤ → Prop
  | .cell _ place, ints => ints.length = place.length
  | .apply (.sum [] _) [], ints => ints = []
  | .apply h operands, ints => SettledHead h (withInts.go operands ints) ∧ go operands ints
  | .fold op loops body, ints =>
      let trips := ints.take loops.length
      let box : Box := (trips.zip loops).map fun (n, _, step) => (n.toNat, step)
      (Tree.fold op loops body).foldSpelled ∧ loops ≠ [] ∧ trips.length = loops.length ∧ Fits box body.ints.length ∧
        box.Tight ∧ ∀ place ∈ box.places (ints.drop loops.length), SettledAt body place
where
  go : List Tree → List ℤ → Prop
    | [], ints => ints = []
    | t :: rest, ints => SettledAt t (ints.take t.ints.length) ∧ go rest (ints.drop t.ints.length)

/-- The reductions of one cell are fixed: two settled trees that say equal terms are one tree. -/
def reductions_fixed : Prop :=
  ∀ s t : Tree, SettledAt s s.ints → SettledAt t t.ints → Equal (s.termAt s.ints) (t.termAt t.ints) → s = t

/-- The rows of a regular normal kernel at which every reduction takes two trips or more are settled. This is what the
conditions of a kernel say of one cell. -/
def rows_settled : Prop :=
  ∀ (K : Kernel) (w : Written), K.WellFormed → IsNormal K → K.written = some w → RegularWritten w →
    ∀ n ∈ w.nests, ∀ p ∈ points n.around, n.fullAt p → SettledAt n.value.tree (n.value.intsAt p)

/-! ### Step 4. A range is a reduction whose length changes -/

/-- What a store is, without the names of its loops. -/
def content (n : Nest) : Buffer × List ℕ × List Affine × Value := (n.buffer, n.around.map (·.extent), n.place, n.value)

/-- Two nests that store the same terms in the same cells are one, ranges included. -/
def nest_fixed : Prop :=
  ∀ (K L : Kernel) (w x : Written), K.WellFormed → L.WellFormed → IsNormal K → IsNormal L →
    K.written = some w → L.written = some x → RegularWritten w → RegularWritten x →
    ∀ n ∈ w.nests, ∀ m ∈ x.nests, inOrder (n.entries n.rows) = inOrder (m.entries m.rows) → content n = content m

/-! ### Step 5. The nests and their loops are fixed -/

/-- Two normal regular kernels with one table have the same nests. -/
def nests_fixed : Prop :=
  ∀ (K L : Kernel) (w x : Written), K.WellFormed → L.WellFormed → IsNormal K → IsNormal L →
    K.written = some w → L.written = some x → RegularWritten w → RegularWritten x → Equivalent K L →
    (w.nests.map content).Perm (x.nests.map content)

/-! ### Step 6. What is left carries no meaning -/

/-- Which reductions share a loop is fixed. Two ways to share the loops of the same reductions, each in an order where
no loop reads a later one, are the same up to order. -/
def sharing_fixed : Prop :=
  ∀ (w : Written) (l m : List Shared),
    let each (loops : List Shared) := loops.flatMap fun s => s.reductions.map fun v => (s.walk, v)
    let ordered (loops : List Shared) := loops.Pairwise fun s r =>
      ∀ v ∈ s.reductions, ∀ u ∈ r.reductions, u ∉ w.below v
    (∀ v, v ∉ w.below v) → (each l).Nodup → (each l).Perm (each m) →
    (∀ s ∈ l, s.reductions ≠ []) → (∀ s ∈ m, s.reductions ≠ []) →
    ordered l → ordered m → ReductionsShared w l → ReductionsShared w m →
    (l.map fun s => (s.walk, (s.reductions.mergeSort (· ≤ ·)))).Perm
      (m.map fun s => (s.walk, (s.reductions.mergeSort (· ≤ ·))))

/-- The order of a scope is fixed: of the orders of its statements in which each stands behind what it reads, one is in
the order of the keys. -/
def order_fixed : Prop :=
  ∀ (w : Written) (axes : List Name) (l m : List Stmt),
    let behind (s : List Stmt) := s.Pairwise fun a b => ∀ v ∈ a.reads, v ∉ b.values
    (∀ s ∈ l, ∀ v ∈ s.reads, v ∉ s.values) → (l.map (Stmt.key w axes)).Nodup → l.Perm m → behind l → behind m →
    InKeyOrder w axes l → InKeyOrder w axes m → l = m

/-- The nests fix the body: placement, sharing, order and names leave no choice. -/
def body_fixed : Prop :=
  ∀ (K L : Kernel) (w x : Written), K.WellFormed → L.WellFormed → IsNormal K → IsNormal L →
    K.written = some w → L.written = some x → (w.nests.map content).Perm (x.nests.map content) → K.body = L.body

/-- Existence, first part: every kernel has an equivalent one that can be written out. Running the kernel and storing
each cell by itself is one. -/
def written_exists : Prop :=
  ∀ K : Kernel, K.WellFormed → ∃ L, L.WellFormed ∧ Equivalent K L ∧ L.written.isSome

/-- Existence, second part: a kernel that can be written out has an equivalent one with its expressions spelled, its
reductions found and its nests found: conditions 1, 3 and 4. -/
def rolled_exists : Prop :=
  ∀ K : Kernel, K.WellFormed → K.written.isSome →
    ∃ L, L.WellFormed ∧ Equivalent K L ∧ ∃ w ∈ L.written, Spelled w ∧ Reduced w ∧ Nested L.inputs w

/-- Existence, last part: placement, sharing, order and names, conditions 2, 5 and 6, break none of the others. -/
def laid_out_exists : Prop :=
  ∀ K : Kernel, K.WellFormed → (∃ w ∈ K.written, Spelled w ∧ Reduced w ∧ Nested K.inputs w) →
    ∃ L, L.WellFormed ∧ Equivalent K L ∧ IsNormal L

/-! ### The two theorems -/

/-- **Uniqueness.** Two regular normal kernels that compute the same thing are the same kernel. -/
def uniqueness : Prop :=
  ∀ K L : Kernel, K.WellFormed → L.WellFormed → IsNormal K → IsNormal L → Regular K → Regular L →
    Equivalent K L → K = L

/-- **Existence.** Every kernel has a normal kernel that computes the same thing. -/
def existence : Prop :=
  ∀ K : Kernel, K.WellFormed → ∃ L : Kernel, L.WellFormed ∧ IsNormal L ∧ Equivalent K L

end NormalForm.Statement
