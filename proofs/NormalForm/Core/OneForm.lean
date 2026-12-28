import NormalForm.Core.HashLimits
import NormalForm.Core.Listed

/-!
# One form for the body of a loop, however its loads are spelled

`X[a] + X[a]`, `2 * X[a]` and `X[3 - 3 + a] + X[a]` are one computation. Here the body of one loop gets a form that no text is in, for
all indices with quotients and remainders by literals, clamps and choices. From some trip on, the trips fall into classes, and on
each class every index is a line: a start and a step. So the indices are linear there, and no identity between quotients is needed.

* `one_body`: where every index is a line, two bodies that are equal at enough trips are one body.
* `form_exists`, `one_form`: every body has a form, and two bodies are equal at every trip exactly where they have one form.
* `loop_in_classes`: a loop of any length is its classes, the last trips included.
* `settled_same`: for the loops of a whole kernel, where they are read to settled nests.

The number of classes is the least that the *body* needs. The digits that a body writes do not count, and neither do those that one
index needs and the body does not (the last example).
-/

namespace NormalForm.Core.OneForm
open Finset hiding map
open Hash

/-! ### On one piece, where each index is a line -/

/-- A load that moves: each index has a start and a step. -/
abbrev Moving := Buffer × List (ℤ × ℤ)
/-- The cell that it reads at a trip. -/
def Moving.at (x : ℤ) (l : Moving) : Cell := ⟨l.1, l.2.map fun p => p.1 + p.2 * x⟩
/-- The load written down: a cell whose place is the starts and the steps. -/
def Moving.name (l : Moving) : Cell := ⟨l.1, l.2.flatMap fun p => [p.1, p.2]⟩

/-- Two different loads read one cell at one trip at most. -/
theorem meet_once {l m : Moving} {x y : ℤ} (ne : x ≠ y) (hx : l.at x = m.at x) (hy : l.at y = m.at y) : l = m := by
  obtain ⟨b, l⟩ := l
  obtain ⟨c, m⟩ := m
  simp only [Moving.at, Cell.mk.injEq] at hx hy
  refine Prod.ext hx.1 ?_
  replace hx := hx.2
  replace hy := hy.2
  induction l generalizing m with
  | nil => exact (List.map_eq_nil_iff.1 hx.symm).symm
  | cons p l ih =>
    obtain _ | ⟨q, m⟩ := m
    · simp at hx
    simp only [List.map_cons, List.cons.injEq] at hx hy
    have step : p.2 = q.2 := mul_right_cancel₀ (sub_ne_zero.2 ne) (by linear_combination hx.1 - hy.1)
    exact congrArg₂ _ (Prod.ext (by have := hx.1; rw [step] at this; omega) step) (ih m hx.2 hy.2)

theorem name_injective : Function.Injective Moving.name := by
  rintro ⟨b, l⟩ ⟨c, m⟩ h
  simp only [Moving.name, Cell.mk.injEq] at h
  refine Prod.ext h.1 ?_
  replace h := h.2
  induction l generalizing m with
  | nil => cases m <;> simp_all
  | cons p l ih =>
    obtain _ | ⟨q, m⟩ := m
    · simp at h
    simp only [List.flatMap_cons, List.cons_append, List.nil_append, List.cons.injEq] at h
    exact congrArg₂ _ (Prod.ext h.1 h.2.1) (ih m h.2.2)

private theorem map_map {α β γ : Type} (f : β → γ) (g : α → β) (h : α → γ) (t : Expr α)
    (same : ∀ a ∈ leaves t, f (g a) = h a) : map f (map g t) = map h t := by
  induction t <;> simp_all [map, fill, leaves]

/-- **One body on a piece.** Two bodies whose indices are lines are equal at more trips than there are pairs of different loads in
the two. Then they are one body, whatever cells the loads stand for. With `n` loads in each that is more than `n * (2 * n - 1)` trips,
and how deep the operations stand does not matter: at one of the trips no two loads meet. -/
theorem one_body {s t : Expr Moving} {T : Finset ℤ} (few : (leaves s ++ leaves t).toFinset.card.choose 2 < #T)
    (same : ∀ x ∈ T, Equal (map (·.at x) s) (map (·.at x) t)) (cell : Moving → Cell) :
    Equal (map cell s) (map cell t) := by
  classical
  set L := (leaves s ++ leaves t).toFinset
  obtain ⟨x, hx, apart⟩ : ∃ x ∈ T, ∀ l ∈ L, ∀ m ∈ L, l.at x = m.at x → l = m := by
    by_contra! no
    choose! l hl m hm eq ne using no
    obtain ⟨x, hx, y, hy, xy, pair⟩ := exists_ne_map_eq_of_card_lt_of_maps_to (t := L.powersetCard 2)
      (f := fun x => {l x, m x}) (by simpa using few)
      fun x hx => mem_powersetCard.2 ⟨by simp [insert_subset_iff, hl x hx, hm x hx], card_pair (ne x hx)⟩
    refine ne x hx (meet_once xy (eq x hx) ?_)
    have a : l x ∈ ({l y, m y} : Finset Moving) := pair ▸ mem_insert_self ..
    have b : m x ∈ ({l y, m y} : Finset Moving) := pair ▸ mem_insert_of_mem (mem_singleton_self _)
    simp only [mem_insert, mem_singleton] at a b
    rcases a with a | a <;> rcases b with b | b <;> rw [a, b] <;> simp [eq y hy]
  let f (c : Cell) : Cell := if h : ∃ l ∈ L, l.at x = c then cell h.choose else c
  have move : ∀ l ∈ L, f (l.at x) = cell l := fun l hl => by
    have h : ∃ m ∈ L, m.at x = l.at x := ⟨l, hl, rfl⟩
    simp only [f, dite_eq_left h]
    exact congrArg cell (apart _ h.choose_spec.1 _ hl h.choose_spec.2)
  rw [← map_map f (·.at x) _ s fun l hl => move l (by simp [L, hl]),
    ← map_map f (·.at x) _ t fun l hl => move l (by simp [L, hl])]
  exact equal_map f (same x hx)

/-! ### Over all trips of a loop -/

/-- What a body computes at a trip. -/
abbrev along (s : Along) (x : ℕ) : Term := map (cellOf x) s

/-- From the trip `past` on, the trips fall into `period` classes, and each class has one body whose indices are lines. -/
structure Lines (E : ℕ → Term) (past period : ℕ) (B : ℕ → Expr Moving) : Prop where
  pos : 0 < period
  lines : ∀ r < period, ∀ q : ℕ, Equal (map (·.at q) (B r)) (E (past + r + q * period))

/-- The form: the spelled body at each trip ahead of `past`, and one spelled body for each class after it. -/
structure BodyForm where
  past : ℕ
  period : ℕ
  first : List Tree
  bodies : List Tree

/-- `F` is the form of what `E` computes at each trip. Its period is the least that serves, and then its threshold is. No text of a
body is in it. -/
structure FormOf (E : ℕ → Term) (F : BodyForm) : Prop where
  bodies : ∃ B, Lines E F.past F.period B ∧ F.bodies = (List.range F.period).map fun r => spell (map Moving.name (B r))
  first : F.first = (List.range F.past).map fun x => spell (E x)
  period_least : ∀ past period B, Lines E past period B → F.period ≤ period
  past_least : ∀ past B, Lines E past F.period B → F.past ≤ past

/-- One threshold and one period serve every index in a list. -/
theorem straight_all (l : List Formula) : ∃ past period, 0 < period ∧ ∀ a ∈ l, Straight a.eval past period := by
  induction l with
  | nil => exact ⟨0, 1, one_pos, by simp⟩
  | cons a l ih =>
    obtain ⟨past, period, pos, h⟩ := ih
    have ha := formula_straight a
    have both := Nat.lcm_pos ha.pos pos
    refine ⟨max a.shape.past past, a.shape.period.lcm period, both, fun b hb => ?_⟩
    rcases List.mem_cons.1 hb with rfl | hb
    · exact ha.wider (le_max_left ..) (Nat.dvd_lcm_left ..) both
    · exact (h b hb).wider (le_max_right ..) (Nat.dvd_lcm_right ..) both

theorem lines_exist (s : Along) : ∃ past period B, Lines (along s) past period B := by
  obtain ⟨past, period, pos, h⟩ := straight_all ((leaves s).flatMap (·.2))
  refine ⟨past, period, fun r => map (fun l => (l.1, l.2.map fun a =>
    (a.eval (past + r), a.eval (past + r + period) - a.eval (past + r)))) s, pos, fun r _ q => ?_⟩
  rw [map_map _ _ (cellOf (past + r + q * period)) s fun l hl => ?_]
  · exact .refl _
  simp only [Moving.at, cellOf, List.map_map, Cell.mk.injEq, true_and]
  refine List.map_congr_left fun a ha => ?_
  have := (h a (List.mem_flatMap.2 ⟨l, hl, ha⟩)).many (x := past + r) (Nat.le_add_right ..) q
  simp only [Function.comp, this]
  ring

/-- **Every body has a form,** whatever its indices are: quotients and remainders by literals, clamps and choices, in any order. -/
theorem form_exists (s : Along) : ∃ F, FormOf (along s) F := by
  classical
  obtain ⟨past, period, B, h⟩ := lines_exist s
  have some : ∃ period past B, Lines (along s) past period B := ⟨period, past, B, h⟩
  have some' := Nat.find_spec some
  obtain ⟨B, hB⟩ := Nat.find_spec some'
  exact ⟨⟨Nat.find some', Nat.find some, (List.range _).map fun x => spell (along s x),
      (List.range _).map fun r => spell (map Moving.name (B r))⟩, ⟨B, hB, rfl⟩, rfl,
    fun past period B h => Nat.find_min' some ⟨past, B, h⟩,
    fun past B h => Nat.find_min' some' ⟨B, h⟩⟩

theorem Lines.congr {E E' : ℕ → Term} {past period : ℕ} {B : ℕ → Expr Moving} (h : Lines E past period B)
    (same : ∀ x, Equal (E x) (E' x)) : Lines E' past period B := ⟨h.pos, fun r hr q => (h.lines r hr q).trans (same _)⟩

/-- **One form for each computation.** Two bodies give equal values at every trip exactly where they have one form. -/
theorem one_form {E E' : ℕ → Term} {F G : BodyForm} (hF : FormOf E F) (hG : FormOf E' G) :
    (∀ x, Equal (E x) (E' x)) ↔ F = G := by
  obtain ⟨past, period, first, bodies⟩ := F
  obtain ⟨past', period', first', bodies'⟩ := G
  obtain ⟨⟨B, hB, isB⟩, isF, least, least_past⟩ := hF
  obtain ⟨⟨C, hC, isC⟩, isG, least', least_past'⟩ := hG
  dsimp only at *
  subst isB isF isC isG
  constructor
  · intro same
    have back x := (same x).symm
    obtain rfl : period = period' := le_antisymm (least _ _ _ (hC.congr back)) (least' _ _ _ (hB.congr same))
    obtain rfl : past = past' := le_antisymm (least_past _ _ (hC.congr back)) (least_past' _ _ (hB.congr same))
    refine congrArg₂ (BodyForm.mk past period) (List.map_congr_left fun x _ => (spell_iff _ _).1 (same x))
      (List.map_congr_left fun r hr => (spell_iff _ _).1 ?_)
    have hr := List.mem_range.1 hr
    let trips := (range ((leaves (B r) ++ leaves (C r)).toFinset.card.choose 2 + 1)).map (Nat.castEmbedding (R := ℤ))
    refine one_body (T := trips) (by simp [trips]) (fun x hx => ?_) _
    obtain ⟨q, -, rfl⟩ := mem_map.1 hx
    exact (hB.lines r hr q).trans ((same _).trans (hC.lines r hr q).symm)
  · intro same x
    obtain ⟨rfl, rfl, first, bodies⟩ := BodyForm.mk.inj same
    by_cases lt : x < past
    · exact (spell_iff _ _).2 (List.map_inj_left.1 first x (List.mem_range.2 lt))
    have hr := Nat.mod_lt (x - past) hB.pos
    have is : x = past + (x - past) % period + (x - past) / period * period := by
      have := Nat.mod_add_div' (x - past) period; omega
    have one := (spell_iff _ _).2 (List.map_inj_left.1 bodies _ (List.mem_range.2 hr))
    have read (s : Expr Moving) (q : ℤ) :
        map (fun c => (Function.invFun Moving.name c).at q) (map Moving.name s) = map (·.at q) s :=
      map_map _ _ _ s fun l _ => by rw [Function.leftInverse_invFun name_injective l]
    have := equal_map (fun c => (Function.invFun Moving.name c).at ((x - past) / period : ℕ)) one
    rw [read, read] at this
    rw [is]
    exact (hB.lines _ hr _).symm.trans (this.trans (hC.lines _ hr _))

/-- A body whose indices are lines from the first trip on has them for its form. -/
theorem one_class {E : ℕ → Term} {b : Expr Moving} (h : ∀ q : ℕ, Equal (map (·.at q) b) (E q)) :
    FormOf E ⟨0, 1, [], [spell (map Moving.name b)]⟩ :=
  ⟨⟨fun _ => b, ⟨one_pos, fun r hr q => by simpa [Nat.lt_one_iff.1 hr] using h q⟩, rfl⟩, rfl, fun _ _ _ h => h.pos,
    fun _ _ _ => Nat.zero_le _⟩

/-! ### The loops -/

/-- **The loop is its classes.** A loop of `t` trips passes the trips ahead of `past`, and then each class from 0 on, for as many
trips as it has. The last trips need not fill a period. -/
theorem loop_in_classes {E : ℕ → Term} {past period : ℕ} {B : ℕ → Expr Moving} (h : Lines E past period B) {t : ℕ}
    (long : past ≤ t) :
    (range t).val.map (fun x => spell (E x)) = (range past).val.map (fun x => spell (E x)) +
      ∑ r ∈ range period, (range ((t - past - r + (period - 1)) / period)).val.map fun q : ℕ => spell (map (·.at q) (B r)) := by
  have pos := h.pos
  have count {r q : ℕ} (hr : r < period) : q < (t - past - r + (period - 1)) / period ↔ past + r + q * period < t := by
    rw [Nat.lt_iff_add_one_le, Nat.le_div_iff_mul_le pos, add_mul, one_mul]
    omega
  have asked : Asked (range period) (fun r => range ((t - past - r + (period - 1)) / period)) (Ico past t)
      fun r q => past + r + q * period := by
    have back {r q : ℕ} (hr : r < period) : (past + r + q * period - past) % period = r := by
      rw [add_assoc, Nat.add_sub_cancel_left, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hr]
    refine ⟨fun r hr => image_subset_iff.2 fun q hq => ?_, fun r _ q _ q' _ e => ?_, fun r hr r' hr' ne => ?_, ?_⟩
    · exact mem_Ico.2 ⟨by omega, (count (mem_range.1 hr)).1 (mem_range.1 hq)⟩
    · exact Nat.eq_of_mul_eq_mul_right pos (by simpa using e)
    · refine disjoint_left.2 fun x hx hx' => ne ?_
      obtain ⟨q, -, rfl⟩ := mem_image.1 hx
      obtain ⟨q', -, e⟩ := mem_image.1 hx'
      rw [← back (q := q) (mem_range.1 hr), ← e, back (mem_range.1 hr')]
    · refine sdiff_eq_empty_iff_subset.2 fun x hx => ?_
      obtain ⟨low, high⟩ := mem_Ico.1 hx
      have is : past + (x - past) % period + (x - past) / period * period = x := by
        have := Nat.mod_add_div' (x - past) period; omega
      have hr := Nat.mod_lt (x - past) pos
      exact mem_biUnion.2 ⟨_, mem_range.2 hr, mem_image.2 ⟨_, mem_range.2 ((count hr).2 (lt_of_eq_of_lt is high)), is⟩⟩
  rw [← step_keeps asked (e' := fun x => spell (E x)) fun r hr q _ => ((spell_iff _ _).1 (h.lines r (mem_range.1 hr) q)).symm,
    ← Multiset.map_add]
  refine congrArg _ ?_
  rw [← disjUnion_val (h := disjoint_left.2 fun x hx hx' => by simp at hx hx'; omega)]
  refine congrArg _ (ext fun x => ?_)
  simp only [mem_disjUnion, mem_range, mem_Ico]
  omega

/-- **One computation, one set of nests.** Two kernels that compute the same and are both read to settled nests are read to the same
ones. So every key of what is read is one key. -/
theorem settled_same {K L : Kernel} {D D' : List Stored} (same : NormalForm.table K = NormalForm.table L)
    (hK : List.Forall₂ (fun N p => N.Settled ∧ N.entries.Perm p) D (parts (NormalForm.table K)))
    (keptK : said D = NormalForm.table K)
    (hL : List.Forall₂ (fun N p => N.Settled ∧ N.entries.Perm p) D' (parts (NormalForm.table L)))
    (keptL : said D' = NormalForm.table L) :
    D = D' :=
  Option.some.inj ((settled_read (more := []) hK keptK).symm.trans ((congrArg _ same).trans (settled_read hL keptL)))

/-! ### The spellings that were asked about -/

namespace Examples
/-- `X[i]`, where `i` is an expression of the trip `a`. -/
def X (i : Formula) : Along := .leaf (0, [i])
def a : Formula := .var
/-- The form of `2 * X[a]`: one class, and one load. -/
def twice : BodyForm := ⟨0, 1, [], [spell (.mul (.lit 2) (.leaf ⟨0, [0, 1]⟩))]⟩
/-- The form of `X[0] * X[1]`. -/
def pair : BodyForm := ⟨0, 1, [], [spell (.mul (.leaf ⟨0, [0, 0]⟩) (.leaf ⟨0, [1, 0]⟩))]⟩

theorem two (x : Term) : Equal (.mul (.lit 2) x) (.add x x) := by
  have := ((Equal.one_mul x).symm.add (Equal.one_mul x).symm).trans (.like 1 1 x)
  norm_num at this
  exact this.symm

/-- `2 * X[a]`. -/
example : FormOf (along (.mul (.lit 2) (X a))) twice :=
  one_class (b := .mul (.lit 2) (.leaf (0, [(0, 1)]))) fun q => by simp [map, fill, X, a, cellOf, Moving.at, Formula.eval]; exact .refl _
/-- `X[a] + X[a]`. -/
example : FormOf (along (.add (X a) (X a))) twice :=
  one_class (b := .mul (.lit 2) (.leaf (0, [(0, 1)]))) fun q => by
    simp [map, fill, X, a, cellOf, Moving.at, Formula.eval]; exact two _
/-- `b = 3; X[b - 3 + a] + X[a]`, with the 3 in the place of `b`. -/
example : FormOf (along (.add (X (((Formula.lit 3).sub (.lit 3)).add a)) (X a))) twice :=
  one_class (b := .mul (.lit 2) (.leaf (0, [(0, 1)]))) fun q => by
    simp [map, fill, X, a, cellOf, Moving.at, Formula.eval]; exact two _
/-- `X[a / 4 * 4 + a % 4] + X[a]`. The digits that a body writes do not count: this form has one class. -/
example : FormOf (along (.add (X (((a.div 4).mul 4).add (a.mod 4))) (X a))) twice :=
  one_class (b := .mul (.lit 2) (.leaf (0, [(0, 1)]))) fun q => by
    have : (4 : ℤ) * (q / 4) + q % 4 = q := Int.mul_ediv_add_emod ..
    simp [map, fill, X, a, cellOf, Moving.at, Formula.eval, this]; exact two _
/-- `X[a % 2] * X[1 - a % 2]` is `X[0] * X[1]`. Each index needs the digit `a % 2`, and the body does not. -/
example : FormOf (along (.mul (X (a.mod 2)) (X ((Formula.lit 1).sub (a.mod 2))))) pair :=
  one_class (b := .mul (.leaf (0, [(0, 0)])) (.leaf (0, [(1, 0)]))) fun q => by
    rcases Int.emod_two_eq_zero_or_one q with h | h <;> simp [map, fill, X, a, cellOf, Moving.at, Formula.eval, h]
    · exact .refl _
    · exact .mul_comm _ _
end Examples

end NormalForm.Core.OneForm
