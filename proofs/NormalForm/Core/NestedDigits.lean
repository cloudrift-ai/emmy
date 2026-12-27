import NormalForm.Core.NestedExamples

/-!
# Quotients and remainders: a loop read in its digits

An index that holds `x / D` or `x % D` is no whole-number sum of `x`. It is one of the digits `q` and `r` of `x`, where
`x = D * q + r` and `0 <= r < D`, and so is every sum of `x`. So the coordinate `x` is put ahead in its digits, and the
reader of `Nested` goes on as before: the loops are over `q` and `r`, and `x` itself is a sum of them. This is a way like
that of the box, and nothing is proved of the reader again.

A clamp is not read. `min` and `max` are no sum of digits either.
-/

namespace NormalForm.Core

open Finset

/-! ### When the digits are a nest -/

/-- The digits of the numbers `0..size`, as trips of two loops. -/
def digitTrips (D size : ℕ) : Finset ((Unit × ℤ) × ℤ) := (range size).image fun x => (((), (x / D : ℕ)), (x % D : ℕ))

/-- They are a loop over the blocks, and in it a loop of `D` trips, or of `r` in the last block. -/
lemma digitTrips_eq {D m r : ℕ} (hr : r < D) : digitTrips D (D * m + r) =
    inside (inside {()} (fun _ => 0) fun _ => m + if r = 0 then 0 else 1) (fun _ => 0) fun x => if x.2 = m then r else D := by
  ext ⟨⟨⟨⟩, q⟩, s⟩
  rw [mem_inside, mem_inside]
  simp only [digitTrips, mem_image, mem_range, Prod.mk.injEq, true_and, mem_singleton]
  constructor
  · rintro ⟨x, hx, rfl, rfl⟩
    have split := Nat.div_add_mod x D
    have := Nat.mod_lt x (by omega : D > 0)
    have le : x / D ≤ m := Nat.lt_succ_iff.1 ((Nat.div_lt_iff_lt_mul (by omega)).2 (by rw [Nat.succ_mul, mul_comm]; omega))
    obtain e | lt := le.eq_or_lt
    · rw [e] at split ⊢
      split_ifs <;> omega
    · generalize x / D = q at *
      generalize x % D = s at *
      split_ifs <;> omega
  · rintro ⟨⟨hq, hq'⟩, hs, hs'⟩
    lift q to ℕ using hq
    lift s to ℕ using hs
    have lt : s < D := by split_ifs at hs' <;> omega
    refine ⟨D * q + s, ?_, by rw [Nat.mul_add_div (by omega), Nat.div_eq_of_lt lt, add_zero],
      by rw [Nat.mul_add_mod, Nat.mod_eq_of_lt lt]⟩
    by_cases e : q = m
    · subst e; simpa using hs'
    · have : D * (q + 1) ≤ D * m := Nat.mul_le_mul_left D (by split_ifs at hq' <;> omega)
      rw [mul_add] at this
      omega

/-- **The digits of a range are a nest when its last block is whole, or when it has two blocks at most.** A short last
block makes the last row shorter than the others. Any two lengths lie on a line. Two that are equal and a third that is
not do not. -/
theorem digits_level {D m r : ℕ} (hr : r < D) (some : 0 < D * m + r) :
    Level 2 (digitTrips D (D * m + r)) ↔ r = 0 ∨ m ≤ 1 := by
  have blocks : 0 < m + if r = 0 then 0 else 1 := by
    split_ifs with h
    · exact Nat.pos_of_ne_zero (by rintro rfl; simp [h] at some)
    · omega
  rw [digitTrips_eq hr]
  set V : Finset (Unit × ℤ) := inside {()} (fun _ => 0) fun _ => m + if r = 0 then 0 else 1 with hV
  have mem (q : ℤ) : ((), q) ∈ V ↔ 0 ≤ q ∧ q < m + if r = 0 then 0 else 1 := mem_inside.trans (by simp)
  have level : Level 1 V := (level_inside (n := 0) (V := {()}) fun _ _ => by exact_mod_cast blocks).2
    ⟨singleton_nonempty (), ((m : ℤ) + if r = 0 then 0 else 1 : ℤ), fun _ _ => rfl⟩
  refine (level_inside (n := 1) (V := V) (t := fun x => if x.2 = m then r else D) ?_).trans ((and_iff_right level).trans ?_)
  · rintro ⟨⟨⟩, q⟩ hq
    have := (mem q).1 hq
    dsimp only
    split_ifs at this ⊢ <;> omega
  have sums : (∃ e : Sum 1, ∀ x ∈ V, (if x.2 = m then (r : ℤ) else D) = e.at x) ↔
      ∃ c a : ℤ, ∀ q : ℤ, (0 ≤ q ∧ q < m + if r = 0 then 0 else 1) → (if q = m then (r : ℤ) else D) = c + a * q :=
    ⟨fun ⟨(c, a), h⟩ => ⟨c, a, fun q hq => h ((), q) ((mem q).2 hq)⟩,
      fun ⟨c, a, h⟩ => ⟨((c : ℤ), a), fun (_, q) hq => h q ((mem q).1 hq)⟩⟩
  refine sums.trans ⟨fun ⟨c, a, h⟩ => ?_, fun h => ?_⟩
  · by_contra! ne
    rw [ite_eq_right ne.1] at h
    have h0 := h 0 (by omega)
    have h1 := h 1 (by omega)
    have h2 := h m (by omega)
    rw [ite_eq_right (by omega)] at h0 h1
    have : a = 0 := by linarith
    simp [this] at h0 h2
    omega
  · obtain rfl | h | h : r = 0 ∨ m = 0 ∨ m = 1 := by omega
    · exact ⟨D, 0, fun q hq => by rw [ite_eq_right (by simp at hq; omega)]; ring⟩
    · exact ⟨r, 0, fun q hq => by rw [ite_eq_left (by split_ifs at hq <;> omega)]; ring⟩
    · refine ⟨D, r - D, fun q hq => ?_⟩
      obtain rfl | rfl : q = 0 ∨ q = 1 := by split_ifs at hq <;> omega
      all_goals simp [h]

/-! ### The ways, and the reader -/

/-- The coordinates that `chosen` picks by their places in their digits by `D`, and the others as they are. -/
def digitsBy (D : ℕ) (chosen : ℕ → Bool) : Way := fun _ k =>
  k.zipIdx.flatMap fun (c, i) => if chosen i then [c / D, c % D] else [c]

/-- One coordinate in digits, and then all of them, by every number that is no larger than some integer of the table. -/
def digitWays (T : List (Cell × Tree)) : List Way :=
  let coordinates := (T.map fun e => max e.1.place.length e.2.key.length).foldr max 0
  let most := ((T.flatMap fun e => e.1.place ++ e.2.key).map Int.natAbs).foldr max 0
  (List.range' 2 most).flatMap fun D => (List.range coordinates).map (fun i => digitsBy D (· == i)) ++ [digitsBy D fun _ => true]

/-- **The nested form, with digits.** They are tried where there is no form without. -/
def inDigits : Reader said := .first said fun T =>
  [(parts T).map (readStored [plain, boxed])] ++ [(parts T).map (readStored ([plain, boxed] ++ digitWays T))]

/-- A form without digits stays. -/
theorem inDigits_keeps {T : List (Cell × Tree)} {D : List Stored} (h : (nested [plain, boxed]).read T = some D) :
    inDigits.read T = some D := Reader.first_grows _ h

/-- It finds a form where the cells and the loads tell the loops apart once some coordinates are in digits. -/
theorem inDigits_finds {K : Kernel} (wf : K.WellFormed)
    (h : ∀ p ∈ parts (NormalForm.table K), ReadsAs ([plain, boxed] ++ digitWays (NormalForm.table K)) p) :
    (inDigits.read (NormalForm.table K)).isSome := by
  obtain ⟨D, hD, right⟩ := Reader.first_finds.1 (nested_finds wf h)
  exact Reader.first_finds.2 ⟨D, List.mem_append_right _ hD, right⟩

/-! ### Kernels -/

namespace Examples

open NormalForm.Examples Stmt

def digitForm (K : Kernel) : Option (List String) :=
  (inDigits.read (NormalForm.table K)).map (·.map (textStored ["A", "B", "O"]))

/-- `O[x] = A[x / D, x % D]` for `size` numbers. In the forms `k` takes one trip: it is the flat index. -/
def split (size D : ℕ) :=
  kernel [4, 4] [] [size] [.loop 0 size none [load 0 0 [.div (a 0) D, .mod (a 0) D], write 2 [a 0] (v 0)]]

/-- `O[4 * i + k] = A[i, k]`. -/
def flat := kernel [4, 4] [] [8]
  [.loop 0 2 none [.loop 1 4 none [load 0 0 [a 0, a 1], write 2 [(4 : ℤ) * a 0 + a 1] (v 0)]]]

/-- `sum over x of A[x] * B[x / 4, x % 4]`. -/
def digitSum := kernel [8] [2, 4] [1] [.loop 0 8 none [load 0 0 [a 0], load 1 1 [.div (a 0) 4, .mod (a 0) 4],
  accum 2 .add (v 0 * v 1) [0]], write 2 [0] (v 2)]

/-- `O[x] = sum over the l below x / 2 + 1 of A[l]`. -/
def quotientRange := kernel [4] [] [6] [.loop 0 6 none [.loop 1 4 (some (.div (a 0) 2 + 1)) [load 0 0 [a 1],
  accum 2 .add (v 0) [1]], write 2 [a 0] (v 2)]]

/-- `O[x] = A[max(x - 1, 0)]`. -/
def clamp := kernel [6] [] [6] [.loop 0 6 none [load 0 0 [.max (a 0 - 1) 0], write 2 [a 0] (v 0)]]

-- Two loops, for the quotient and the remainder and for the flat index.
#guard digitForm (split 8 4) = some ["for i in 0..2: for j in 0..4: for k in 4i+j..1+4i+j: O[k] = A[i, j]"]
#guard digitForm flat = digitForm (split 8 4)
#guard form (split 8 4) = none
-- In a sum the flat index is a sum of the two loops, and in a range the quotient is one of them.
#guard digitForm digitSum = some ["for i in 0..1: O[i] = sum j in 0..2: sum k in 0..4: A[4j+k]*B[j, k]"]
#guard digitForm quotientRange =
  some ["for i in 0..3: for j in 0..2: for k in 2i+j..1+2i+j: O[k] = sum l in 0..1+i: A[l]"]
-- A short last block: two blocks are a nest, three are refused.
#guard digitForm (split 6 4) = some ["for i in 0..2: for j in 0..4+-2i: for k in 4i+j..1+4i+j: O[k] = A[i, j]"]
#guard digitForm (split 9 4) = none
-- A clamp is refused.
#guard digitForm clamp = none

end Examples
end NormalForm.Core
