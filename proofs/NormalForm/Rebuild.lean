import NormalForm.Roll

/-!
# The normal form, computed

`Examples` runs the definitions. Whether a kernel is normal can be run, although an integer is long only where *no* short
spelling exists: solving finds the short one wherever there is one (`short_iff`). `rebuild` gives the normal form of a
well-formed kernel from its table. No statement rests on it: `Examples` checks with `NormalOf` that what it gives is a
normal form. It is the construction the existence proof makes.
-/

namespace NormalForm

open Statement (Full full_line full_within)

/-! ### Whether a kernel is normal -/

instance (points : List (List ℕ)) (a : Affine) : Decidable (a.Fits points) := inferInstanceAs (Decidable (_ ∧ _))

private def decInteger {n : ℕ} {points : List (List ℕ)} (full : Full n points) : (i : Integer) → Decidable (i.Fits points)
  | .short a => inferInstanceAs (Decidable (a.Fits points))
  | .long a =>
      let position := fun x => a.at_ [points.idxOf x]
      let b := Affine.solve points position
      have : Decidable (∃ b : Affine, b.Fits points ∧ ∀ x ∈ points, b.at_ x = position x) :=
        @decidable_of_iff _ (∀ x ∈ points, b.at_ x = position x) (short_iff full).symm inferInstance
      inferInstanceAs (Decidable (_ ∧ ¬ _))

private def decPlace {n : ℕ} {points : List (List ℕ)} (full : Full n points) (place : List Integer) :
    Decidable (∀ i ∈ place, i.Fits points) :=
  have := fun i => decInteger full i
  inferInstance

mutual

private def decFits : (v : Value) → {n : ℕ} → {points : List (List ℕ)} → Full n points → Decidable (v.Fits points)
  | .cell _ place, _, _, full => decPlace full place
  | .apply _ groups, _, _, full => decGroups groups full

private def decGroups : (l : List (Integer × Value)) → {n : ℕ} → {points : List (List ℕ)} → Full n points →
    Decidable (Value.Fits.ofGroups l points)
  | [], _, _, _ => isTrue trivial
  | (count, body) :: rest, n, points, full =>
      have := decInteger full count
      if h : count.Fits points ∧ ∀ x ∈ points, 0 < count.at_ points x then
        have := decFits body (NormalForm.full_within n points _ full (trips_pos h.2))
        have := decGroups rest full
        decidable_of_iff (body.Fits (within points (count.trips points)) ∧ Value.Fits.ofGroups rest points)
          ⟨fun r => ⟨h.1, h.2, r⟩, fun r => r.2.2⟩
      else isFalse fun r => h ⟨r.1, r.2.1⟩

end

instance (n : Nest) : Decidable n.Sound :=
  if h : 0 < n.trips ∧ n.entries.Pairwise fun d e => d.1.place < e.1.place then
    have := decPlace (NormalForm.full_line n.trips h.1) n.place
    have := decFits n.value (NormalForm.full_line n.trips h.1)
    decidable_of_iff ((∀ i ∈ n.place, i.Fits (line n.trips)) ∧ n.value.Fits (line n.trips)) ⟨fun r => ⟨h, r⟩, And.right⟩
  else isFalse fun r => h r.1

instance (F : NormalKernel) : Decidable (IsNormal F) :=
  decidable_of_iff
    (((F.nests.flatMap Nest.entries).map Prod.fst).Perm
        (F.outputs.flatMap fun (b, sizes) => (placesOf sizes).map (Cell.mk b)) ∧
      F.nests.Pairwise (fun n m => computationOf (n.entry 0) < computationOf (m.entry 0)) ∧
      (∀ n ∈ F.nests, n.Sound) ∧ ∀ n ∈ F.nests, ∀ t < n.trips, (n.entry t).2.isSum ∧ Spelled (n.entry t).2)
    ⟨fun ⟨cells, apart, sound, spelled⟩ => ⟨cells, apart, fun n hn => (sound n hn).1, spelled, fun n hn => (sound n hn).2⟩,
      fun h => ⟨h.cells, h.apart, fun _ hn => h.sound hn, h.spelled⟩⟩

instance (K : Kernel) (F : NormalKernel) : Decidable (NormalOf K F) := decidable_of_iff _ (normalOf_iff K F).symm

/-! ### The normal form of a kernel -/

/-- The spelling of a list of integers, one for each point. -/
def solveInteger (points : List (List ℕ)) (values : List ℤ) : Integer :=
  let a := Affine.solve points fun x => values.getD (points.idxOf x) 0
  if (points.zip values).all fun (x, value) => a.at_ x = value then .short a
  else .long (Affine.solve (line points.length) fun x => values.getD (x.headD 0) 0)

/-- The spellings of a list of places, one for each point. -/
def solvePlace (points : List (List ℕ)) (places : List (List ℤ)) : List Integer :=
  (places.headD []).mapIdx fun i _ => solveInteger points (places.map (·.getD i 0))

def Tree.place : Tree → List ℤ
  | cell _ place => place
  | apply .. => []

def Tree.groups : Tree → List (List Tree)
  | cell .. => []
  | apply _ groups => groups

instance : Inhabited Value := ⟨.cell 0 []⟩

/-- The expression of trees of one kind, one for each point. -/
partial def solveValue (points : List (List ℕ)) (trees : List Tree) : Value :=
  match trees.headD (.lit 0) with
  | .cell b _ => .cell b (solvePlace points (trees.map Tree.place))
  | .apply h groups => .apply h (groups.mapIdx fun i _ =>
      let operands := trees.map fun t => t.groups.getD i []
      let count := solveInteger points (operands.map fun g => (g.length : ℤ))
      (count, solveValue (within points (count.trips points)) operands.flatten))

/-- The normal form of a well-formed kernel. -/
def rebuild (K : Kernel) : NormalKernel where
  inputs := K.inputs
  outputs := K.outputs
  nests := (sortBy id ((table K).map computationOf).dedup).map fun c =>
    let entries := (table K).filter (computationOf · = c)
    let points := line entries.length
    ⟨(c.headD 0).toNat, entries.length, solvePlace points (entries.map (·.1.place)), solveValue points (entries.map (·.2))⟩

end NormalForm
