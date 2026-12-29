import NormalForm.Core.Hash
import NormalForm.Core.OpsPass
import NormalForm.Core.TwistRecipes

/-!
# Where a recipe matches

A recipe replaces a sum that reads the result of another loop. Its *pattern* is the summand, with holes. A summand matches where its
pass is the pass of the pattern with the holes filled, so it does not matter how it was written.

Three of the holes are known ahead: the score is what the first loop folds, the pivot is the cell with that loop's result, and the last
one is the sum of the weights or the number of items. Only the value that a weight is multiplied by has to be found.

**A leaf is a load with its cell.** Two loads are one leaf only where they read one cell (`one_cell`), so a match binds coordinates as
well as buffers: at a trip where `i` and `j` differ, `x[i, k]` and `x[j, k]` are two scores.
-/
namespace NormalForm.Core.Twist
open Statement Ops Rounding Terms Hash

/-- **The summand that a recipe replaces.** Its holes: `0` is the score, `1` the pivot and `2` the last number. -/
structure Pattern where
  text : Reading
  /-- Is the summand the text times a value, or the text alone? -/
  value : Bool

def weight : Reading := .call .exp (.sub (.leaf 0) (.leaf 1))
def distance : Reading := .sub (.leaf 0) (.div (.leaf 1) (.leaf 2))
/-- **The patterns of the two recipes:** softmax, attention and variance. The sum of the weights is the first one with the value 1. -/
def weights : Pattern := ⟨weight, true⟩
def shares : Pattern := ⟨.div weight (.leaf 2), true⟩
def squares : Pattern := ⟨.mul distance distance, false⟩

/-- The text with its holes filled. -/
def Pattern.filled (p : Pattern) (score pivot last : Extended) : Extended := write (operands score pivot last (.lit 0)) p.text

/-! ### The value beside a known factor -/

/-- What is left of a product when one factor is taken out. -/
def left (w t : Term) : Term :=
  if spell t = .lit 0 then .lit 0 else
  term ((ofFactors ((spell t).asProduct.2.erase (spell w))).scale (spell t).asProduct.1)
/-- The same, where that times the factor is the product. -/
def rest (w t : Term) : Option Term := if spell t = spell (.mul w (left w t)) then some (left w t) else none

theorem rest_right {w t u : Term} (h : rest w t = some u) : Equal t (.mul w u) := by
  unfold rest at h
  split at h
  · next e => rw [← Option.some.inj h]; exact (equal_iff _ _).2 e
  · cases h

/-- **It finds the value wherever there is one, and there is only one.** `w` has to be one factor, as an `exp` and a quotient are. -/
theorem rest_all {w t v : Term} (one : IsFactor (spell w)) (h : Equal t (.mul w v)) : ∃ u, rest w t = some u ∧ Equal u v := by
  obtain ⟨a, l, hl, e⟩ := exists_factors (spell_spelling v)
  have all : ∀ f ∈ spell w :: l, IsFactor f := List.forall_mem_cons.2 ⟨one, hl⟩
  have good := ofFactors_spelling all
  have product : spell t = (ofFactors (spell w :: l)).scale a := by
    have := mul_factors (l := [spell w]) (by simpa using one) hl 1 a
    rw [ofFactors, one_scale one.1, one_mul] at this
    rw [(equal_iff _ _).1 h, spell, e]; exact this
  suffices found : Equal (left w t) v from
    ⟨_, ite_eq_left ((equal_iff _ _).1 (h.trans (.mul (.refl _) found.symm))), found⟩
  rw [equal_iff, left]
  obtain ⟨no, lead, perm⟩ := asProduct_ofFactors all (by simp)
  by_cases ha : a = 0
  · rw [ha, zero_scale good] at product
    rw [ite_eq_left product, e, ha, zero_scale (ofFactors_spelling hl)]; rfl
  have some : spell t ≠ .lit 0 := fun z => by
    have := literal?_scale good no ha; rw [← product, z] at this; cases this
  have less := perm.erase (spell w)
  rw [List.erase_cons_head] at less
  rw [ite_eq_right some, product, asProduct_eq, leading_scale good no ha, scale_scale _ _ good, mul_inv_rev, mul_assoc,
    inv_mul_cancel₀ ha, mul_one, ofFactors_perm (fun f hf => hl f (less.mem_iff.1 hf)) less, lead, mul_one, ← e]
  exact (equal_iff _ _).1 (spell_says v)

/-! ### A value is known before the pivot -/

/-- The term with 0 for the cells that the one pass does not have yet: the pivot, and the sum of the weights. -/
def without (later : List Cell) : Term → Term := Hash.fill fun c => if c ∈ later then .lit 0 else .leaf c
/-- The term does not depend on them, by the laws. -/
def Free (later : List Cell) (t : Term) : Prop := Equal t (without later t)
instance (later : List Cell) (t : Term) : Decidable (Free later t) := decidable_of_iff _ (equal_iff _ _).symm

section
variable {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K] {F : Function → K → K} (agrees : Agrees F)
include agrees

/-- **Then its value does not wait for them.** -/
theorem free_value {later : List Cell} {t : Term} (free : Free later t) {v v' : Cell → K} (same : ∀ c ∉ later, v c = v' c) :
    value F v t = value F v' t := by
  have fills (v : Cell → K) : value F v (without later t) = value F (fun c => if c ∈ later then 0 else v c) t := by
    clear free
    induction t <;> simp_all [without, Hash.fill, value]; split <;> simp [value]
  rw [equal_value agrees v free, equal_value agrees v' free, fills, fills]
  congr 1; funext c; split <;> simp_all
end

/-- Equal terms stay equal without those cells. -/
theorem without_congr (later : List Cell) {s t : Term} (h : Equal s t) : Equal (without later s) (without later t) := by
  let A : Model Meaning := { symbols with load := fun c => symbols.hash (if c ∈ later then .lit 0 else .leaf c) }
  have self (t : Term) : A.hash t = symbols.hash (without later t) := by
    unfold Model.hash
    induction t <;> simp_all [without, Hash.fill, Model.eval, A]; rfl
  exact (symbols_exact _ _).1 (by rw [← self, ← self]; exact A.one_hash h)

theorem Free.congr {later : List Cell} {s t : Term} (h : Equal s t) (free : Free later s) : Free later t :=
  h.symm.trans (free.trans (without_congr later h))

/-! ### The matcher -/

/-- **The matcher:** the value of a summand that matches, or nothing. A text that takes no value has the value 1. -/
def Pattern.find (p : Pattern) (score pivot last : Extended) (later : List Cell) (t : Extended) : Option Extended :=
  let w := p.filled score pivot last
  if p.value then ((rest (expand w) (expand t)).filter (Free later ·)).map back else if pass t = pass w then some (.lit 1) else none

variable {p : Pattern} {score pivot last t v : Extended} {later : List Cell}

/-- **A match is right:** by the laws of the table, the summand is the pattern times the value, and the value waits for nothing. -/
theorem find_right (h : p.find score pivot last later t = some v) :
    Same t (.two .mul (p.filled score pivot last) v) ∧ Free later (expand v) := by
  simp only [Pattern.find] at h
  split at h
  · simp only [Option.map_eq_some_iff, Option.filter_eq_some_iff, decide_eq_true_eq] at h
    obtain ⟨u, ⟨found, free⟩, rfl⟩ := h
    exact ⟨(same_equal _ _).2 ((rest_right found).trans (.mul (.refl _) (expand_back u).symm)), free.congr (expand_back u).symm⟩
  · split at h
    · next e => rw [← Option.some.inj h]; exact ⟨.trans ((pass_iff _ _ _).1 e) (.symm (.drops _ rfl)), .refl _⟩
    · cases h

/-- **It finds every match with a value,** and the value is the only one. -/
theorem find_all (value : p.value) (one : IsFactor (spell (expand (p.filled score pivot last))))
    (h : Same t (.two .mul (p.filled score pivot last) v)) (free : Free later (expand v)) :
    ∃ u, p.find score pivot last later t = some u ∧ Same u v := by
  obtain ⟨u, found, same⟩ := rest_all one ((same_equal _ _).1 h)
  exact ⟨back u, by simp [Pattern.find, value, found, free.congr same.symm], (same_equal _ _).2 ((expand_back u).trans same)⟩

/-- **It finds every match of a text alone.** -/
theorem find_text (value : p.value = false) : p.find score pivot last later t = some (.lit 1) ↔ Same t (p.filled score pivot last) := by
  simp [Pattern.find, value, pass, pass_iff]

theorem find_same (value : p.value = false) (h : p.find score pivot last later t = some v) : Same t (p.filled score pivot last) := by
  by_contra no
  simp [Pattern.find, value, pass, pass_iff, no] at h

/-- Two loads are one leaf only where they read one cell. -/
theorem one_cell {c c' : Cell} : Same (.cell c) (.cell c') ↔ c = c' := by
  refine ⟨fun h => ?_, fun h => h ▸ .refl _⟩
  have := (same_iff _ _).1 h
  cases c; cases c'
  simpa [expand, spell, Tree.once] using this

/-! ### The weights are one factor, so nothing more is asked for the two recipes -/

theorem once_factor {t : Tree} (h : IsSpelling t.once) (no : ∀ groups, t ≠ .apply .product groups) : IsFactor t.once := by
  refine ⟨h, rfl, ?_⟩
  rw [asProduct_eq, leading_once h, inv_one, one_scale h, Tree.factors, once?_once]
  split
  · next e => exact absurd (Option.some.inj e) (no _)
  · rfl

theorem call_factor (f : Function) {x : Term} (h : (spell x).literal? = none) : IsFactor (spell (.call f x)) := by
  have e : spell (.call f x) = .once (.apply (.call f) [[spell x]]) := by simp [spell, Tree.function, h]
  rw [e]; exact once_factor (e ▸ spell_spelling _) (by simp)

theorem quotient_factor {x y : Term} (hx : (spell x).literal? = none) (hy : (spell y).literal? = none) : IsFactor (spell (.div x y)) := by
  have e : spell (.div x y) = .once (.apply .divide [[spell x], [spell y]]) := by
    have : spell x ≠ .lit 0 := fun z => by rw [z] at hx; cases hx
    simp [spell, Tree.divide, Tree.divisor?, this, hy]
  rw [e]; exact once_factor (e ▸ spell_spelling _) (by simp)

/-- A score that does not read the pivot is not a literal away from it. -/
theorem apart {g : Cell} {s : Term} (free : Free [g] s) : (spell (.add s (minus (.leaf g)))).literal? = none := by
  rw [Option.eq_none_iff_forall_ne_some]
  intro q h
  have e : Equal (.add s (minus (.leaf g))) (.lit q) := (equal_iff _ _).2 (eq_lit h)
  have s0 : Equal s (.lit q) := by
    have := without_congr [g] e
    refine free.trans (.trans (.symm ?_) this)
    refine .trans (.add (.refl _) (?_ : Equal _ (.lit 0))) (.add_zero _)
    simpa [without, Hash.fill, minus] using Equal.mul_lit (-1) 0
  have z : (Meaning.mk (.leaf g)) = 0 := by
    have k : Meaning.mk s + -Meaning.mk (.leaf g) = Meaning.mk s := Meaning.mk_eq.2 (e.trans s0.symm)
    simpa using k
  have := (equal_iff _ _).1 (Meaning.mk_eq.1 z)
  cases this

/-- **So the matcher finds every softmax and every attention.** It is asked that the score does not read the maximum. -/
theorem weights_factor {g : Cell} (free : Free [g] (expand score)) (last : Extended) :
    IsFactor (spell (expand (weights.filled score (.cell g) last))) := call_factor .exp (apart free)
theorem shares_factor {g : Cell} (free : Free [g] (expand score)) (d : Cell) :
    IsFactor (spell (expand (shares.filled score (.cell g) (.cell d)))) := quotient_factor (weights_factor free (.cell d)).2.1 rfl

/-! ### A kernel that matches has the values of the one pass

`t i` is the summand of the second loop at the trip `i`, `score i` is what the first loop folds there, and `load` has the values of all
cells, those of the pivot and of the last number among them. -/

section
variable {K ι : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K] {F : Function → K → K} (agrees : Agrees F) (load : Cell → K)

/-- The value of an expression. -/
def number (F : Function → K → K) (load : Cell → K) (t : Extended) : K := value F load (expand t)

include agrees in
theorem number_same {s t : Extended} (h : Same s t) : number F load s = number F load t :=
  equal_value agrees load ((same_equal _ _).1 h)

include agrees in
theorem number_write (f : ℕ → Extended) (p : Reading) : number F load (write f p) = value F (fun i => number F load (f i)) p := by
  rw [number, equal_value agrees load (expand_write f p)]
  induction p <;> simp_all [Hash.fill, value, number]

variable (law : Exponential (F .exp)) (low : K) {score v t : ι → Extended} {g d : Cell} {later : List Cell} {l : List ι}
  (o : Grouping (Option ι)) (perm : (items o).Perm l)
include agrees perm

/-- **Softmax.** -/
theorem softmax_found (starts : none ∈ o.leaves) {last : Extended} (pivot : load g = top low (number F load ∘ score) l)
    (found : ∀ i ∈ l, weights.find (score i) (.cell g) last later (t i) = some (v i)) :
    let r := softmax law low (number F load ∘ score) (number F load ∘ v)
    fold r.combine r.inject o = (load g, (l.map fun i => number F load (t i)).sum) := by
  intro r
  rw [softmax_inject, softmax_right law low _ _ o starts perm, ← pivot, weighted]
  congr 2
  refine List.map_congr_left fun i hi => ?_
  rw [number_same agrees load (find_right (found i hi)).1]
  change _ = number F load _ * number F load _
  rw [Pattern.filled, number_write agrees load, ← pivot]
  rfl

/-- **Attention.** One quotient by the sum of the weights stands behind the loop. -/
theorem attention_found (starts : none ∈ o.leaves) (pivot : load g = top low (number F load ∘ score) l)
    (last : load d = (l.map fun i => F .exp (number F load (score i) - load g)).sum)
    (found : ∀ i ∈ l, shares.find (score i) (.cell g) (.cell d) later (t i) = some (v i)) :
    let r := softmax law low (number F load ∘ score) fun i => ((1 : K), number F load (v i))
    let state := fold r.combine r.inject o
    state.1 = load g ∧ state.2.1 = load d ∧ state.2.2 / state.2.1 = (l.map fun i => number F load (t i)).sum := by
  intro r state
  have all := attention_right law low (number F load ∘ score) (fun i => number F load (v i)) o starts perm
  simp only [← pivot, Function.comp_apply, ← last, ← softmax_inject law] at all
  change state.1 = _ ∧ state.2.1 = _ ∧ _ • state.2.2 = _ at all
  refine ⟨all.1, all.2.1, ?_⟩
  rw [div_eq_inv_mul, all.2.1]
  refine all.2.2.trans (congrArg List.sum (List.map_congr_left fun i hi => ?_))
  rw [number_same agrees load (find_right (found i hi)).1]
  change _ = number F load _ * number F load _
  rw [Pattern.filled, number_write agrees load]
  rfl

/-- **Variance.** The last number is the number of items, as a literal. -/
theorem variance_found (pivot : load g = (l.map (number F load ∘ score)).sum)
    (found : ∀ i ∈ l, squares.find (score i) (.cell g) (.lit l.length) later (t i) = some (v i)) :
    let r := variance (number F load ∘ score)
    fold r.combine r.inject o = (load g, (l.length : K), load g / l.length, (l.map fun i => number F load (t i)).sum) := by
  intro r
  rw [variance_right _ o perm, ← pivot]
  refine Prod.ext rfl (Prod.ext rfl (Prod.ext rfl (congrArg List.sum (List.map_congr_left fun i hi => ?_))))
  rw [number_same agrees load (find_same rfl (found i hi)), Pattern.filled, number_write agrees load]
  simp [squares, distance, value, operands, number, expand, sq]
end

end NormalForm.Core.Twist
