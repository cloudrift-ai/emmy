import Mathlib.Data.Finset.Sort
import Mathlib.Data.Multiset.Fintype
import Mathlib.Data.Set.Lattice.Indexed
import Mathlib.Order.PiLex
import Mathlib.Order.Prod.Lex.Basic
import Mathlib.Order.PropInstances

/-!
# In what order the loops of a kernel stand: the axes

Each cell is stored once, so the loops around a store may stand in any order. `ShareLevels` takes that order as given. Here
it is one order for the whole kernel. An *axis* is a class of coordinates that the indices tie: `O[i, j] = f(A[i, j])` ties
the first of `O` to the first of `A`. An axis that a second one never goes without stands outside it. Every nest takes its
loops in this order, and two nests share the longest run of loops that they have in common from the outside.

An axis only orders the loops. Whether two loops are one is still asked of their ends and their level, so loops on two axes
that nothing ties may be shared too.

The coordinates have a fixed order, taken as given: that of the buffers, and in one buffer that of the places.
-/

namespace NormalForm

open Relation

variable {κ α ν : Type}

/-- The loops of a nest with these coordinates: its axes, and for each the first loop on it, the second and so on. In
`O[i, j] = A[i] * A[j]` both loops are on the axis of `A`. An axis is written as its least coordinate. -/
def loopsOn [DecidableEq κ] (axis : κ → κ) (coordinates : List κ) : Finset (κ ×ₗ ℕ) :=
  ((coordinates.map axis : Multiset κ).toEnumFinset).map toLex.toEmbedding

/-- `loops a` are those of the nest `a`. The loop `x` covers `y` when every nest that has `y` has `x` too. -/
def Covers (loops : ν → Finset α) (x y : α) : Prop := ∀ a, y ∈ loops a → x ∈ loops a

/-- **The key of a loop:** which loops it covers, the least first, and then the loop itself. Covered is less than not. So of
two loops the one outside is the one that covers the least loop that only one of them covers. Where neither covers another
loop, that is the lesser one. -/
def key (covers : α → α → Prop) (x : α) : Lex (α → Prop) ×ₗ α := toLex (toLex fun z => ¬ covers x z, x)

/-- `x` stands outside `y`. -/
def Outside [LinearOrder α] (covers : α → α → Prop) (x y : α) : Prop := key covers x < key covers y

/-- `order` is a way to write the nests: for each, its loops from the outermost. -/
def Orders (loops : ν → Finset α) (order : ν → List α) : Prop := ∀ a, (order a).Nodup ∧ ∀ x, x ∈ order a ↔ x ∈ loops a

/-- From the outside, both nests have all the loops first that they have in common, in one order. -/
def ShareAll (loops : ν → Finset α) (order : ν → List α) (a b : ν) : Prop :=
  ∃ run, run <+: order a ∧ run <+: order b ∧ ∀ x ∈ loops a, x ∈ loops b → x ∈ run

/-- Of any two loops of the nest `a`, one covers the other. -/
def Chain (loops : ν → Finset α) (a : ν) : Prop := ∀ x ∈ loops a, ∀ y ∈ loops a, Covers loops x y ∨ Covers loops y x

/-- The blocks of `d` numbers in `0..n` stand inside the blocks of `e`, or those of `e` inside those of `d`. -/
def BlocksNest (n d e : ℕ) : Prop :=
  (∀ x < n, ∀ y < n, x / d = y / d → x / e = y / e) ∨ ∀ x < n, ∀ y < n, x / e = y / e → x / d = y / d

/-! ## What is proved -/

namespace Statement

/-- **The axes are one result.** Each coordinate has one least coordinate it is tied to, over any number of steps, and two
have the same one exactly when they are tied. So no order of joining exists. -/
def axes_exist : Prop :=
  ∀ (κ : Type) [LinearOrder κ] [WellFoundedLT κ] (tied : κ → κ → Prop), ∃! axis : κ → κ,
    (∀ c, IsLeast {d | EqvGen tied c d} (axis c)) ∧ ∀ c d, axis c = axis d ↔ EqvGen tied c d

/-- **One order.** It is total, and a loop stands outside those it covers. Of two that cover each other the lesser one does. -/
def axes_ordered : Prop :=
  ∀ (α ν : Type) [LinearOrder α] [WellFoundedLT α] (loops : ν → Finset α),
    IsStrictTotalOrder α (Outside (Covers loops)) ∧
    ∀ x y, Covers loops x y → (Covers loops y x → x < y) → Outside (Covers loops) x y

/-- **No pair of nests is tried.** The order reads which loop covers which, and nothing else of the nests. So it is the same
in whichever order they are given, and however often. -/
def axes_read_once : Prop :=
  ∀ (α ν μ : Type) [LinearOrder α] (loops : ν → Finset α),
    (∀ again : μ → Finset α, (∀ x y, Covers loops x y ↔ Covers again x y) →
      Outside (Covers loops) = Outside (Covers again)) ∧
    ∀ given : μ → ν, given.Surjective → Outside (Covers (loops ∘ given)) = Outside (Covers loops)

/-- **When nothing is lost.** Every nest has one list of its loops in this order. Two nests that are chains share all loops
they have in common. And where some way to write the nests, each in an order of its own, does that for every two nests, every
nest is a chain. So the rule shares all there is to share whenever any way does. -/
def axes_share : Prop :=
  ∀ (α ν : Type) [LinearOrder α] [WellFoundedLT α] (loops : ν → Finset α),
    ∃! order, Orders loops order ∧ (∀ a, (order a).Pairwise (Outside (Covers loops))) ∧
      (∀ a b, Chain loops a → Chain loops b → ShareAll loops order a b) ∧
      ((∃ other, Orders loops other ∧ ∀ a b, ShareAll loops other a b) ↔ ∀ a, Chain loops a)

/-- **The common cut of an axis.** Each store cuts the range `0..n` into whole blocks of some sizes. A cut that has the blocks
of every store exists exactly when of any two sizes one divides the other. The least one is all the sizes together. -/
def cuts_common : Prop :=
  ∀ (n : ℕ) (σ : Type) (cut : σ → Set ℕ), 0 < n → (∀ s, ∀ d ∈ cut s, d ∣ n) →
    let common := {C : Set ℕ | (∀ s, cut s ⊆ C) ∧ ∀ d ∈ C, ∀ e ∈ C, BlocksNest n d e}
    (common.Nonempty ↔ ∀ d ∈ ⋃ s, cut s, ∀ e ∈ ⋃ s, cut s, d ∣ e ∨ e ∣ d) ∧
    (common.Nonempty → IsLeast common (⋃ s, cut s))

end Statement

/-! ## The proofs -/

theorem axes_exist : Statement.axes_exist := fun κ _ _ tied => by
  have least (c) : ∃ d, IsLeast {d | EqvGen tied c d} d := by
    obtain ⟨m, hm, h⟩ := WellFounded.has_min (wellFounded_lt (α := κ)) {d | EqvGen tied c d} ⟨c, .refl c⟩
    exact ⟨m, hm, fun d hd => not_lt.1 (h d hd)⟩
  choose axis h using least
  refine ⟨axis, ⟨h, fun c d => ⟨fun e => .trans _ _ _ (h c).1 (e ▸ .symm _ _ (h d).1), fun t => (h c).unique ?_⟩⟩,
    fun _ h' => funext fun c => (h'.1 c).unique (h c)⟩
  exact ⟨.trans _ _ _ t (h d).1, fun _ u => (h d).2 (.trans _ _ _ (.symm _ _ t) u)⟩

section Order
variable [LinearOrder α] [WellFoundedLT α] {loops : ν → Finset α}

theorem outside_of_covers {x y : α} (h : Covers loops x y) (h' : Covers loops y x → x < y) :
    Outside (Covers loops) x y := by
  have le : (fun z => ¬ Covers loops x z) ≤ fun z => ¬ Covers loops y z := fun z no hz => no fun a m => h a (hz a m)
  refine Prod.Lex.toLex_lt_toLex.2 (or_iff_not_imp_right.2 fun no => Pi.toLex_strictMono (lt_of_le_not_ge le fun ge => ?_))
  have back : Covers loops y x := not_not.1 fun n => ge x n fun _ => id
  exact no ⟨congrArg toLex (le_antisymm le ge), h' back⟩

noncomputable local instance : LinearOrder Prop := Prop.linearOrder

/-- The loops in the order of their keys. -/
noncomputable abbrev byKey (loops : ν → Finset α) : LinearOrder α :=
  LinearOrder.lift' (key (Covers loops)) fun _ _ h => (Prod.ext_iff.1 h).2

theorem axes_ordered : Statement.axes_ordered := fun α _ _ _ loops =>
  ⟨@instIsStrictTotalOrderLt α (byKey loops), fun _ _ => outside_of_covers⟩

end Order

theorem axes_read_once : Statement.axes_read_once := fun α _ μ _ loops => by
  have same (again : μ → Finset α) (h : ∀ x y, Covers loops x y ↔ Covers again x y) :
      Outside (Covers loops) = Outside (Covers again) := by
    rw [show Covers loops = Covers again from funext₂ fun x y => propext (h x y)]
  exact ⟨same, fun given onto => (same _ fun x y => onto.forall).symm⟩

/-- Where the loops in common stand outside all others of both nests, they are a run of both. -/
theorem run_of_first [LinearOrder α] {s t : Finset α} {l : List α} (hl : l.Pairwise (· < ·)) (mem : ∀ x, x ∈ l ↔ x ∈ s)
    (first : ∀ y ∈ s, y ∈ t → ∀ x ∈ s, x ∉ t → y < x) : (s ∩ t).sort <+: l := by
  refine ⟨(s \ t).sort, List.Perm.eq_of_pairwise (le := (· < ·)) (fun a b _ _ h h' => absurd h' h.asymm) ?_ hl ?_⟩
  · refine List.pairwise_append.2 ⟨(Finset.sortedLT_sort _).pairwise, (Finset.sortedLT_sort _).pairwise, ?_⟩
    simp only [Finset.mem_sort, Finset.mem_inter, Finset.mem_sdiff]
    exact fun y hy x hx => first y hy.1 hy.2 x hx.1 hx.2
  · refine (List.perm_ext_iff_of_nodup ?_ hl.nodup).2 fun x => ?_
    · refine List.nodup_append'.2 ⟨Finset.sort_nodup .., Finset.sort_nodup .., fun x h h' => ?_⟩
      simp_all
    · simp only [List.mem_append, Finset.mem_sort, Finset.mem_inter, Finset.mem_sdiff, mem]
      tauto

/-- If all is shared in some way, two loops of one nest cannot both be missed by a nest that has the other. -/
theorem chain_of_shared {loops : ν → Finset α} {order : ν → List α} (h : Orders loops order)
    (all : ∀ a b, ShareAll loops order a b) (a : ν) : Chain loops a := fun x hx y hy => by
  by_contra! no
  simp only [Covers, not_forall] at no
  obtain ⟨⟨c, yc, xc⟩, b, xb, yb⟩ := no
  obtain ⟨r, ra, rb, hr⟩ := all a b
  obtain ⟨q, qa, qc, hq⟩ := all a c
  have xr := hr x hx xb
  have yq := hq y hy yc
  rcases List.prefix_or_prefix_of_prefix ra qa with p | p
  · exact xc (((h c).2 x).1 (qc.subset (p.subset xr)))
  · exact yb (((h b).2 y).1 (rb.subset (p.subset yq)))

theorem axes_share : Statement.axes_share := fun α ν _ _ loops => by
  have first {a b} (h : Chain loops a) : ∀ y ∈ loops a, y ∈ loops b → ∀ x ∈ loops a, x ∉ loops b →
      Outside (Covers loops) y x := fun y hy yb x hx xb =>
    outside_of_covers ((h y hy x hx).resolve_right fun c => xb (c b yb)) fun c => absurd (c b yb) xb
  let _ := byKey loops
  let order (a : ν) : List α := (loops a).sort
  have sorted (a) : (order a).Pairwise (· < ·) := (Finset.sortedLT_sort _).pairwise
  have ok : Orders loops order := fun a => ⟨Finset.sort_nodup .., fun x => Finset.mem_sort ..⟩
  have two (a b) (ha : Chain loops a) (hb : Chain loops b) : ShareAll loops order a b := by
    refine ⟨(loops a ∩ loops b).sort, run_of_first (sorted a) (ok a).2 (first ha), ?_, fun x hx hx' => by simp [hx, hx']⟩
    rw [Finset.inter_comm]
    exact run_of_first (sorted b) (ok b).2 (first hb)
  refine ⟨order, ⟨ok, sorted, two, ⟨fun ⟨_, h, all⟩ => chain_of_shared h all, fun h => ⟨_, ok, fun a b => two a b (h a) (h b)⟩⟩⟩, ?_⟩
  refine fun other h => funext fun a => List.Perm.eq_of_pairwise (le := (· < ·)) (fun a b _ _ h h' => absurd h' h.asymm)
    (h.2.1 a) (sorted a) ((List.perm_ext_iff_of_nodup (h.1 a).1 (ok a).1).2 fun x => ((h.1 a).2 x).trans ((ok a).2 x).symm)

theorem cuts_common : Statement.cuts_common := fun n σ cut hn whole => by
  have nest {d e : ℕ} (hd : d ∣ n) (he : e ∣ n) : (∀ x < n, ∀ y < n, x / d = y / d → x / e = y / e) ↔ d ∣ e := by
    have := Nat.pos_of_dvd_of_pos hd hn
    have := Nat.pos_of_dvd_of_pos he hn
    refine ⟨fun h => ?_, fun ⟨k, hk⟩ x _ y _ same => by rw [hk, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul, same]⟩
    rcases (Nat.le_of_dvd hn he).eq_or_lt with rfl | lt
    · exact hd
    by_contra no
    have step := h (e - 1) (by omega) e lt (by
      have := Nat.succ_div_of_not_dvd (a := e - 1) (b := d) (by rwa [Nat.sub_add_cancel (by omega)])
      rw [Nat.sub_add_cancel (by omega)] at this
      exact this.symm)
    rw [Nat.div_self (by omega), Nat.div_eq_of_lt (by omega)] at step
    omega
  have all {d} (hd : d ∈ ⋃ s, cut s) : d ∣ n := by obtain ⟨s, hs⟩ := Set.mem_iUnion.1 hd; exact whole s d hs
  intro common
  have iff : common.Nonempty ↔ ∀ d ∈ ⋃ s, cut s, ∀ e ∈ ⋃ s, cut s, d ∣ e ∨ e ∣ d := by
    refine ⟨fun ⟨C, sub, h⟩ d hd e he => ?_, fun h => ⟨_, Set.subset_iUnion cut, fun d hd e he => ?_⟩⟩
    · have := h d (Set.iUnion_subset sub hd) e (Set.iUnion_subset sub he)
      exact this.imp (nest (all hd) (all he)).1 (nest (all he) (all hd)).1
    · exact (h d hd e he).imp (nest (all hd) (all he)).2 (nest (all he) (all hd)).2
  exact ⟨iff, fun some => ⟨⟨Set.subset_iUnion cut, fun d hd e he =>
    (iff.1 some d hd e he).imp (nest (all hd) (all he)).2 (nest (all he) (all hd)).2⟩, fun _ h => Set.iUnion_subset h.1⟩⟩

end NormalForm
