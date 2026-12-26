import Mathlib.Data.List.Induction
import NormalForm.Statements

/-!
# Step 2. An index has one spelling

The proofs of step 2 of `Statements`. Both parts go by the last item. The last quotient of a loop is zero at every trip
but the last, so the other multiples are fixed without it, and the last trip fixes its own. The last loop of an index is
zero at its first trip, so the other loops are fixed without it, and a point where it takes all its trips fixes its own
multiples.
-/

namespace NormalForm

open Statement (Reached)

/-! ### One loop -/

/-- One more multiple adds one more quotient. -/
theorem quotients_concat (b : List ℤ) (c : ℤ) (x : ℕ) :
    quotients (b ++ [c]) x = quotients b x + c * ((x / (b.length + 1) : ℕ) : ℤ) := by
  simp [quotients, List.mapIdx_append]

/-- At the first trip every quotient is zero. -/
theorem quotients_zero (b : List ℤ) : quotients b 0 = 0 := by
  induction b using List.reverseRecOn with
  | nil => rfl
  | append_singleton b c ih => simp [quotients_concat, ih]

/-- The last quotient is zero at every trip but the last. -/
theorem quotients_concat_before (b : List ℤ) (c : ℤ) {x : ℕ} (h : x ≤ b.length) :
    quotients (b ++ [c]) x = quotients b x := by
  simp [quotients_concat, Nat.div_eq_of_lt (Nat.lt_succ_of_le h)]

/-- The last quotient is one at the last trip. -/
theorem quotients_concat_last (b : List ℤ) (c : ℤ) :
    quotients (b ++ [c]) (b.length + 1) = quotients b (b.length + 1) + c := by
  simp [quotients_concat]

/-- Every function has multiples that give it at the trips up to `n`. -/
theorem quotients_exist (f : ℕ → ℤ) (n : ℕ) :
    ∃ b : List ℤ, b.length = n ∧ ∀ x ≤ n, f x = f 0 + quotients b x := by
  induction n with
  | zero => exact ⟨[], rfl, fun x hx => by simp [Nat.le_zero.mp hx, quotients_zero]⟩
  | succ n ih =>
      obtain ⟨b, rfl, hb⟩ := ih
      refine ⟨b ++ [f (b.length + 1) - f 0 - quotients b (b.length + 1)], by simp, fun x hx => ?_⟩
      rcases Nat.le_succ_iff.mp hx with h | rfl
      · rw [quotients_concat_before b _ h, hb x h]
      · rw [Nat.succ_eq_add_one, quotients_concat_last]; omega

/-- Multiples that agree at every trip are the same. -/
theorem quotients_injective (n : ℕ) (b d : List ℤ) (hb : b.length = n) (hd : d.length = n)
    (h : ∀ x ≤ n, quotients b x = quotients d x) : b = d := by
  induction n generalizing b d with
  | zero => rw [List.length_eq_zero_iff.mp hb, List.length_eq_zero_iff.mp hd]
  | succ n ih =>
      obtain ⟨b, c, rfl⟩ := List.eq_nil_or_concat' b |>.resolve_left (by rintro rfl; simp at hb)
      obtain ⟨d, e, rfl⟩ := List.eq_nil_or_concat' d |>.resolve_left (by rintro rfl; simp at hd)
      simp only [List.length_append, List.length_singleton, Nat.add_right_cancel_iff] at hb hd
      obtain rfl : b = d := ih b d hb hd fun x hx => by
        have := h x (by omega)
        rwa [quotients_concat_before b c (by omega), quotients_concat_before d e (by omega)] at this
      have := h (b.length + 1) (by omega)
      rw [quotients_concat_last, quotients_concat_last] at this
      rw [add_left_cancel this]

theorem quotients_unique : Statement.quotients_unique := by
  intro N f hN
  obtain ⟨b, hb, hf⟩ := quotients_exist f (N - 1)
  refine ⟨(f 0, b), ⟨hb, fun x hx => hf x (by omega)⟩, ?_⟩
  rintro ⟨c, d⟩ ⟨hd, hg⟩
  -- the constant is the value at the first trip
  obtain rfl : f 0 = c := by simpa [quotients_zero] using hg 0 (by omega)
  rw [quotients_injective (N - 1) d b hd hb fun x hx =>
    add_left_cancel ((hg x (by omega)).symm.trans (hf x hx))]

/-! ### The points of several loops -/

/-- A point of one more loop is a point around it and a trip. -/
theorem mem_extend {points : List (List ℕ)} {count : List ℕ → ℕ} {q : List ℕ} :
    q ∈ extend points count ↔ ∃ p ∈ points, ∃ k < count p, p ++ [k] = q := by
  simp [extend]

/-- A point has a trip for each loop. -/
theorem Statement.Reached.length {extents points} (h : Reached extents points) :
    ∀ p ∈ points, p.length = extents.length := by
  induction h with
  | none => simp
  | loop extent count _ _ _ ih =>
      intro q hq
      obtain ⟨p, hp, k, _, rfl⟩ := mem_extend.mp hq
      simp [ih p hp]

/-- The box of one more loop inside. -/
theorem box_concat (sizes : List ℕ) (n : ℕ) : box (sizes ++ [n]) = extend (box sizes) fun _ => n := by
  induction sizes with
  | nil => simp [box, extend, ← List.map_eq_flatMap]
  | cons m rest ih => simp [box, ih, extend, List.flatMap_assoc, List.flatMap_map, List.map_flatMap, Function.comp_def]

/-- The first point of a box. -/
theorem zeros_mem_box (sizes : List ℕ) (h : 0 ∉ sizes) : sizes.map (fun _ => 0) ∈ box sizes := by
  induction sizes with
  | nil => simp [box]
  | cons n rest ih =>
      simp only [List.mem_cons, not_or] at h
      simpa [box, Nat.pos_of_ne_zero (Ne.symm h.1)] using ih h.2

theorem box_reached : Statement.box_reached := by
  intro sizes h
  induction sizes using List.reverseRecOn with
  | nil => exact .none
  | append_singleton sizes n ih =>
      simp only [List.mem_append, List.mem_singleton, not_or] at h
      rw [box_concat]
      exact .loop n _ (ih h.1) (fun _ _ => ⟨Nat.pos_of_ne_zero (Ne.symm h.2), le_rfl⟩)
        ⟨_, zeros_mem_box sizes h.1, rfl⟩

/-! ### An index of several loops -/

/-- The index without its last loop, and the multiples of that loop. -/
theorem Affine.Fits.split {extents : List ℕ} {extent : ℕ} {a : Affine} (h : a.Fits (extents ++ [extent])) :
    ∃ parts b, a = ⟨a.constant, parts ++ [b]⟩ ∧ Affine.Fits extents ⟨a.constant, parts⟩ ∧ b.length = extent - 1 := by
  obtain ⟨constant, parts⟩ := a
  simp only [Affine.Fits, List.map_append, List.map_cons, List.map_nil] at h
  obtain ⟨front, last, rfl, hfront, hlast⟩ := List.map_eq_append_iff.mp h
  obtain ⟨b, rfl, hb⟩ := List.map_eq_singleton_iff.mp hlast
  exact ⟨front, b, rfl, hfront, hb⟩

/-- An index has the multiples of each loop. -/
theorem Affine.Fits.length {extents : List ℕ} {a : Affine} (h : a.Fits extents) : a.parts.length = extents.length := by
  simpa using congrArg List.length h

/-- The last loop adds its quotients. -/
theorem Affine.at_concat (c : ℤ) (parts : List (List ℤ)) (b : List ℤ) (p : List ℕ) (k : ℕ)
    (h : parts.length = p.length) :
    Affine.at_ ⟨c, parts ++ [b]⟩ (p ++ [k]) = Affine.at_ ⟨c, parts⟩ p + quotients b k := by
  simp [Affine.at_, List.zipWith_append h, add_assoc]

theorem index_unique : Statement.index_unique := by
  intro extents points a b h
  induction h generalizing a b with
  | none =>
      intro ha hb heq
      obtain ⟨c, parts⟩ := a
      obtain ⟨d, others⟩ := b
      obtain rfl : parts = [] := by simpa [Affine.Fits] using ha
      obtain rfl : others = [] := by simpa [Affine.Fits] using hb
      simpa [Affine.at_] using heq
  | @loop extents points extent count hr hcount hall ih =>
      intro ha hb heq
      obtain ⟨parts, u, ea, hparts, hu⟩ := ha.split
      obtain ⟨others, v, eb, hothers, hv⟩ := hb.split
      have at_point : ∀ p ∈ points, ∀ k < count p,
          Affine.at_ ⟨a.constant, parts⟩ p + quotients u k = Affine.at_ ⟨b.constant, others⟩ p + quotients v k := by
        intro p hp k hk
        have := heq _ (mem_extend.mpr ⟨p, hp, k, hk, rfl⟩)
        rwa [ea, eb, Affine.at_concat _ _ _ _ _ (hparts.length.trans (hr.length p hp).symm),
          Affine.at_concat _ _ _ _ _ (hothers.length.trans (hr.length p hp).symm)] at this
      -- the first trip of the last loop fixes the loops around it
      have around : ∀ p ∈ points, Affine.at_ ⟨a.constant, parts⟩ p = Affine.at_ ⟨b.constant, others⟩ p :=
        fun p hp => by simpa [quotients_zero] using at_point p hp 0 (hcount p hp).1
      have front := ih _ _ hparts hothers around
      -- a point with all its trips fixes the last loop
      obtain ⟨p, hp, hfull⟩ := hall
      have last : u = v := quotients_injective (extent - 1) u v hu hv fun k hk => by
        have := at_point p hp k (by have := (hcount p hp).1; omega)
        rw [around p hp] at this
        exact add_left_cancel this
      rw [ea, eb, last]
      simp only [Affine.mk.injEq] at front ⊢
      exact ⟨front.1, by rw [front.2]⟩

theorem index_exists : Statement.index_exists := by
  rintro extents points f h ⟨c, part, hf⟩
  induction h generalizing f c with
  | none => exact ⟨⟨c, []⟩, rfl, by simp [Affine.at_, hf]⟩
  | @loop extents points extent count hr hcount hall ih =>
      -- the last loop gives its own multiples, and the value at its first trip goes to the constant
      obtain ⟨b, hb, hpart⟩ := quotients_exist (part extents.length) (extent - 1)
      obtain ⟨a, ha, hat⟩ := ih (fun p => c + part extents.length 0 + (p.mapIdx part).sum) _ fun p _ => rfl
      refine ⟨⟨a.constant, a.parts ++ [b]⟩, ?_, fun q hq => ?_⟩
      · simpa [Affine.Fits, hb] using ha
      · obtain ⟨p, hp, k, hk, rfl⟩ := mem_extend.mp hq
        rw [Affine.at_concat _ _ _ _ _ (ha.length.trans (hr.length p hp).symm), hat p hp, hf _ hq]
        have := hpart k (by have := (hcount p hp).2; omega)
        simp only [List.mapIdx_append, List.sum_append, hr.length p hp, List.mapIdx_cons, List.mapIdx_nil,
          List.sum_singleton, Nat.zero_add, this]
        omega

end NormalForm
