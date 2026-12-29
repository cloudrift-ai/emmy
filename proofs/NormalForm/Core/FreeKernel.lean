import NormalForm.Core.FreeTrips

/-!
# One key, one kernel

`free_key` is about one value inside a kernel. Here the key is that of a whole kernel, up to the names of its buffers, as a fingerprint is. A
buffer goes into it as a label. **If the labels of each kernel are all different, one key is one kernel** (`free_kernel`): the cells of the one are
the cells of the other with the buffers renamed. `Core/FreeTripsExamples` has a pair with one label for two buffers, and one key.
-/
namespace NormalForm.Core.FreeTrips
open Hash
open NormalForm.Terms (Meaning)
open SampledLoops (total)

/-- A cell of the same place in the buffer `g` says. -/
def renamed (g : ℕ → ℕ) (c : Cell) : Cell := ⟨g c.buffer, c.place⟩
private theorem eval_renamed (g : ℕ → ℕ) (t : Term) :
    symbols.hash (map (renamed g) t) = Model.hash { symbols with load := symbols.load ∘ renamed g } t := by
  refine (symbols.eval_fill symbols.load _ t).trans ?_
  unfold Model.hash; induction t <;> simp_all [Model.eval]
/-- A value with its buffers renamed. -/
def under (g : ℕ → ℕ) : Meaning → Meaning := Quotient.map (map (renamed g)) fun s t h =>
  (symbols_exact _ _).1 (by rw [eval_renamed, eval_renamed]; exact Model.one_hash _ h)
theorem under_under (g h : ℕ → ℕ) : ∀ m, under h (under g m) = under (h ∘ g) m := by
  rintro ⟨t⟩; exact congrArg Meaning.mk (map_map _ _ _ _ fun _ _ => rfl)
theorem under_id : ∀ m, under id m = m := by rintro ⟨t⟩; exact congrArg Meaning.mk (map_id t)

variable {I : Type} [Countable I] (F : Formulas I)
/-- A body with its buffers renamed. -/
def Body.named (g : ℕ → ℕ) : Body I → Body I
  | .lit q => .lit q
  | .number p => .number p
  | .load b p => .load (g b) p
  | .add x y => .add (x.named g) (y.named g)
  | .mul x y => .mul (x.named g) (y.named g)
  | .max x y => .max (x.named g) (y.named g)
  | .div x y => .div (x.named g) (y.named g)
  | .call f x => .call f (x.named g)
  | .choose t x y => .choose t (x.named g) (y.named g)
  | .fold op n a x => .fold op n a (x.named g)

omit [Countable I] in
theorem named_reads (g : ℕ → ℕ) (x : Body I) : (x.named g).reads F = x.reads F := by
  induction x <;> simp_all [Body.named, Body.reads]
omit [Countable I] in
theorem named_right (g ν : ℕ → ℕ) (x : Body I) : (x.named g).Right F ν ↔ x.Right F ν := by
  induction x <;> simp_all [Body.named, Body.Right, named_reads]
omit [Countable I] in
theorem named_value (g : ℕ → ℕ) (x : Body I) : ∀ e, (x.named g).value F e = under g (x.value F e) := by
  have two (o : Meaning → Meaning → Meaning) (h : ∀ x y, under g (o x y) = o (under g x) (under g y)) {x y v w : Meaning}
      (a : v = under g x) (b : w = under g y) : o v w = under g (o x y) := by rw [h, a, b]
  have lit (q : ℚ) : under g (q • 1) = q • 1 := rfl
  have all (op : Reduction) (l : Multiset Meaning) : under g (total op l) = total op (l.map (under g)) := by
    have add : ∀ x y, under g (x + y) = under g x + under g y := by rintro ⟨x⟩ ⟨y⟩; rfl
    have max : ∀ x y, under g (Meaning.max x y) = Meaning.max (under g x) (under g y) := by rintro ⟨x⟩ ⟨y⟩; rfl
    cases op <;> exact Multiset.induction_on l rfl fun a l ih => by simp_all [total]
  induction x with intro e
  | lit q => exact (lit q).symm
  | number p => exact (lit _).symm
  | load b p => rfl
  | add x y hx hy => exact two (· + ·) (by rintro ⟨x⟩ ⟨y⟩; rfl) (hx e) (hy e)
  | mul x y hx hy => exact two symbols.times (by rintro ⟨x⟩ ⟨y⟩; rfl) (hx e) (hy e)
  | max x y hx hy => exact two symbols.join (by rintro ⟨x⟩ ⟨y⟩; rfl) (hx e) (hy e)
  | div x y hx hy => exact two symbols.over (by rintro ⟨x⟩ ⟨y⟩; rfl) (hx e) (hy e)
  | call f x hx =>
    have hom : ∀ m, under g (symbols.call f m) = symbols.call f (under g m) := by rintro ⟨x⟩; rfl
    exact (congrArg (symbols.call f) (hx e)).trans (hom _).symm
  | choose t x y hx hy => simp only [Body.named, Body.value]; split <;> simp_all
  | fold op n a x hx => simp only [Body.named, Body.value, all, Multiset.map_map, Function.comp_def, hx]

/-- What one nest stores: the buffer, how many cells it has along each coordinate, and the value at a cell. The coordinates are the names `0`,
`1` and so on. -/
structure Stored (I : Type) where
  buffer : ℕ
  sizes : List ℕ
  value : Body I
/-- **What a kernel computes:** each cell that is stored, with its value. -/
def cells (K : List (Stored I)) : Set (Cell × Meaning) :=
  {c | ∃ s ∈ K, ∃ p : List ℤ, List.Forall₂ (fun (i : ℤ) (n : ℕ) => 0 ≤ i ∧ i < n) p s.sizes ∧
    c = (⟨s.buffer, p⟩, s.value.value F (p.getD · 0))}
/-- **The key of a kernel.** Each buffer goes into it as its label, and each stored value as its key with every trip free. No order of the stores
is in it. -/
noncomputable def kernelKey (label ν : ℕ → ℕ) (K : List (Stored I)) : Set (ℕ × List ℕ × Meaning) :=
  {k | ∃ s ∈ K, k = (label s.buffer, s.sizes, (s.value.named label).key F ν)}
/-- The rule for free trips holds in each stored value, and a coordinate keeps its name for a number. -/
def Ruled (ν : ℕ → ℕ) (K : List (Stored I)) : Prop := ∀ s ∈ K, s.value.Right F ν ∧ ∀ a ∈ s.value.reads F, ν a = a
/-- Cells and what they hold, with the buffers renamed. -/
def onto (g : ℕ → ℕ) (c : Cell × Meaning) : Cell × Meaning := (renamed g c.1, under g c.2)

variable {ν μ : ℕ → ℕ} {K L : List (Stored I)}
/-- With any labels, one key says that the two kernels are one *once each buffer is called by its label*. That is all it says where two buffers
share a label. -/
theorem free_labelled {g h : ℕ → ℕ} (hK : Ruled F ν K) (hL : Ruled F μ L) (one : kernelKey F g ν K = kernelKey F h μ L) :
    onto g '' cells F K = onto h '' cells F L := by
  have part {g h ν μ : ℕ → ℕ} {K L : List (Stored I)} (hK : Ruled F ν K) (hL : Ruled F μ L)
      (one : kernelKey F g ν K ⊆ kernelKey F h μ L) :
      onto g '' cells F K ⊆ onto h '' cells F L := by
    rintro _ ⟨_, ⟨s, hs, p, hp, rfl⟩, rfl⟩
    obtain ⟨t, ht, e⟩ := one ⟨s, hs, rfl⟩
    simp only [Prod.mk.injEq] at e
    obtain ⟨b, z, k⟩ := e
    refine ⟨_, ⟨t, ht, p, z ▸ hp, rfl⟩, ?_⟩
    simp only [onto, renamed, b, Prod.mk.injEq, true_and, ← named_value]
    exact (free_key F ((named_right F ..).2 (hK s hs).1) ((named_right F ..).2 (hL t ht).1) k
      (fun a ha => by rw [(hK s hs).2 a (named_reads F g _ ▸ ha)]) fun a ha => by rw [(hL t ht).2 a (named_reads F h _ ▸ ha)]).symm
  exact (part hK hL one.subset).antisymm (part hL hK one.superset)

/-- **One key, one kernel, if all labels differ.** `g` and `h` are the labels of the two kernels, and each is one to one: no two buffers of a kernel
have one label, be they loaded or stored. Then the second kernel is the first with each buffer renamed to the one that has its label. There is no
condition on where the labels come from. Where two buffers tie, a search over their orders gives each a number of its own, and those are such
labels again. Stopped ahead of that, with one label for two buffers, a key only proposes (`free_labelled`).

A key here is exact, where a program has a hash of it. The sizes are numbers. -/
theorem free_kernel {g h : Equiv.Perm ℕ} (hK : Ruled F ν K) (hL : Ruled F μ L) (one : kernelKey F g ν K = kernelKey F h μ L) :
    onto (g.trans h.symm) '' cells F K = cells F L := by
  have again (g h : ℕ → ℕ) (c) : onto h (onto g c) = onto (h ∘ g) c := Prod.ext rfl (under_under g h c.2)
  have back (c) : onto h.symm (onto h c) = c := by
    rw [again, show ⇑h.symm ∘ ⇑h = id from funext h.symm_apply_apply]; exact Prod.ext rfl (under_id c.2)
  have := congrArg (onto h.symm '' ·) (free_labelled F hK hL one)
  simp only [Set.image_image, back, Set.image_id'] at this
  simp only [again] at this; exact this

end NormalForm.Core.FreeTrips
