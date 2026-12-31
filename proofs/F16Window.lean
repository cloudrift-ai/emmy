import Mathlib.Algebra.Order.Floor.Ring
import Mathlib.Tactic.NormNum
import NormalForm.Core.Rounding

/-!
# A matrix product that is summed in `f16`, window by window

One instruction adds a *group* of products to an accumulator in `f16`. After a *window* of instructions the partial sum is added to a sum in
`f32`, and the accumulator starts at nought again. When is the result off, and does a smaller window help?

**What is assumed of the card, by name.**
- `Precision` (`Core/Rounding`): a result is rounded with an error of at most `unit * (|x| + small)`, up to the largest number `top`. For `f16`
  the three are `2 ^ (-11)`, `2 ^ (-14)` and 65504, and for `f32` the unit is `2 ^ (-24)`.
- *One rounding for a group.* The products of a group and their sum are exact, and only the sum with the accumulator is rounded. How large a group
  is, is a fact of the card: 16 products, or 8, where one instruction is two groups. So a window of `S` instructions is `S` or `2 * S` groups.
- *Every window is added to one `f32` sum,* in order.

**What is not said here.** Which error is usual: the bounds are for the worst roundings, and random ones take off far less.
-/
namespace F16Window
open NormalForm.Core.Rounding

section
variable {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- The products that are added with one rounding, each a pair of inputs. -/
abbrev Group (K : Type) := List (K × K)
/-- The groups that are added in `f16` before the partial sum is taken over. -/
abbrev Window (K : Type) := List (Group K)

/-- The exact sum of the products of a group, and **its size**: the same with every product made positive. -/
def dot (g : Group K) : K := (g.map fun x => x.1 * x.2).sum
def size (g : Group K) : K := (g.map fun x => |x.1 * x.2|).sum
/-- The same for the groups of a window, and for the windows of a product. -/
def total (f : Group K → K) (w : Window K) : K := (w.map f).sum
def whole (f : Group K → K) (p : List (Window K)) : K := (p.map (total f)).sum

/-- **The accumulator** behind a window, which starts at nought. `s` is `f16`. -/
def partialSum (s : Precision K) (w : Window K) : K := w.foldl (fun held g => s.apply (held + dot g)) 0
/-- **What the tile computes.** `t` is `f32`. -/
def tile (s t : Precision K) (p : List (Window K)) : K := p.foldl (fun sum w => t.apply (sum + partialSum s w)) 0

omit [LinearOrder K] [IsStrictOrderedRing K] in
theorem total_cons (f : Group K → K) (g : Group K) (w : Window K) : total f (g :: w) = f g + total f w := by simp [total]
omit [LinearOrder K] [IsStrictOrderedRing K] in
theorem whole_cons (f : Group K → K) (w : Window K) (p : List (Window K)) : whole f (w :: p) = total f w + whole f p := by simp [whole]
theorem size_nonneg (g : Group K) : 0 ≤ size g := List.sum_nonneg (by simp only [List.mem_map]; rintro _ ⟨x, _, rfl⟩; exact abs_nonneg _)
theorem dot_size (g : Group K) : |dot g| ≤ size g := by
  induction g with
  | nil => simp [dot, size]
  | cons x g ih => simp only [dot, size, List.map_cons, List.sum_cons] at *; exact (abs_add_le _ _).trans (by gcongr)
theorem total_nonneg (w : Window K) : 0 ≤ total size w := List.sum_nonneg (by simp only [List.mem_map]; rintro _ ⟨g, _, rfl⟩; exact size_nonneg g)

/-! ### The bound -/

private theorem fold_near (s : Precision K) {T : ℕ} {m : K} (inside : (1 + s.unit) ^ T * m ≤ s.top) :
    ∀ (w : Window K) {j : ℕ} {y x a : K}, Close y x ((1 + s.unit) ^ j) a → j + w.length ≤ T → a + total size w + w.length * s.small ≤ m →
      Close (w.foldl (fun held g => s.apply (held + dot g)) y) (x + total dot w) ((1 + s.unit) ^ (j + w.length))
        (a + total size w + w.length * s.small)
  | [], j, y, x, a, h, _, _ => by simpa [total] using h
  | g :: w, j, y, x, a, h, len, most => by
    have pu := s.unit_nonneg; have ps := s.small_nonneg; have pw := total_nonneg w
    have one : (1 : K) ≤ 1 + s.unit := by linarith
    have rest : (0 : K) ≤ w.length * s.small := by positivity
    simp only [List.length_cons, total_cons, Nat.cast_add, Nat.cast_one, add_mul, one_mul] at *
    have added : Close (y + dot g) (x + dot g) ((1 + s.unit) ^ j) (a + size g) := by
      have := h.add ((Close.same (dot g)).more (one_le_pow₀ one (n := j)))
      rw [max_self] at this
      exact ⟨this.growth, this.size.trans (by gcongr; exact dot_size g), this.near.trans (by
        have := sub_nonneg.2 this.growth; gcongr; exact dot_size g)⟩
    have low : (1 + s.unit) ^ j * (a + size g) ≤ s.top := by
      refine le_trans ?_ inside
      have : a + size g ≤ m := by linarith
      have := added.nonneg
      gcongr; omega
    have rounded : Close (s.apply (y + dot g)) (x + dot g) ((1 + s.unit) ^ (j + 1)) (a + size g + s.small) := by
      rw [pow_succ]; exact added.round s low
    have next := fold_near s inside w rounded (by omega) (by linarith)
    rw [List.foldl_cons, show x + (dot g + total dot w) = x + dot g + total dot w by ring, show j + (w.length + 1) = j + 1 + w.length by omega,
      show a + (size g + total size w) + (w.length * s.small + s.small) = a + size g + s.small + total size w + w.length * s.small by ring]
    exact next

/-- **The error of one window** of at most `T` groups: `(1 + unit) ^ T - 1` of its size. `inside` says that no partial sum can pass the largest
number. -/
theorem partial_near (s : Precision K) {T : ℕ} {w : Window K} (short : w.length ≤ T)
    (inside : (1 + s.unit) ^ T * (total size w + T * s.small) ≤ s.top) :
    Close (partialSum s w) (total dot w) ((1 + s.unit) ^ T) (total size w + T * s.small) := by
  have ps := s.small_nonneg; have pu := s.unit_nonneg
  have len : (w.length : K) * s.small ≤ T * s.small := by gcongr
  have := fold_near s inside w (j := 0) (y := 0) (x := 0) (a := 0) (by simpa using Close.same (0 : K)) (by omega) (by linarith)
  simp only [zero_add] at this
  have := this.more (pow_le_pow_right₀ (by linarith) short)
  exact ⟨this.growth, this.size.trans (by gcongr), this.near.trans (by have := sub_nonneg.2 this.growth; gcongr)⟩

/-- The size that the error is measured against: that of the products, and a little for each rounding, for numbers under the smallest normal one. -/
def scale (s t : Precision K) (T : ℕ) (p : List (Window K)) : K := whole size p + p.length * (T * s.small + t.small)

/-- **The error of the tile.** `T` is how many groups a window has at most, and `p.length` is how many windows there are. -/
theorem tile_near (s t : Precision K) {T : ℕ} (p : List (Window K)) (short : ∀ w ∈ p, w.length ≤ T)
    (inside : ∀ w ∈ p, (1 + s.unit) ^ T * (total size w + T * s.small) ≤ s.top)
    (wide : (1 + s.unit) ^ T * (1 + t.unit) ^ p.length * scale s t T p ≤ t.top) :
    |tile s t p - whole dot p| ≤ ((1 + s.unit) ^ T * (1 + t.unit) ^ p.length - 1) * scale s t T p := by
  have pu := s.unit_nonneg; have pv := t.unit_nonneg; have ps := s.small_nonneg; have pt := t.small_nonneg
  have one : (1 : K) ≤ 1 + t.unit := by linarith
  have base : (1 : K) ≤ (1 + s.unit) ^ T := one_le_pow₀ (by linarith)
  suffices all : ∀ (q : List (Window K)) {j : ℕ} {y x a : K}, (∀ w ∈ q, w ∈ p) → Close y x ((1 + s.unit) ^ T * (1 + t.unit) ^ j) a →
      j + q.length ≤ p.length → a + scale s t T q ≤ scale s t T p →
      Close (q.foldl (fun sum w => t.apply (sum + partialSum s w)) y) (x + whole dot q) ((1 + s.unit) ^ T * (1 + t.unit) ^ (j + q.length))
        (a + scale s t T q) by
    have := all p (j := 0) (y := 0) (x := 0) (a := 0) (fun _ h => h)
      (by simpa using (Close.same (0 : K)).more (by simpa using base)) (by simp) (by simp)
    simpa [tile] using this.near
  intro q
  induction q with
  | nil => intro j y x a _ h _ _; simpa [whole, scale] using h
  | cons w q ih =>
    intro j y x a mem h len most
    have pq : 0 ≤ whole size q := List.sum_nonneg (by simp only [List.mem_map]; rintro _ ⟨g, _, rfl⟩; exact total_nonneg g)
    have rest : (0 : K) ≤ q.length * (T * s.small + t.small) := by positivity
    have small : (0 : K) ≤ T * s.small := by positivity
    have grown : (1 + s.unit) ^ T ≤ (1 + s.unit) ^ T * (1 + t.unit) ^ j := le_mul_of_one_le_right (by positivity) (one_le_pow₀ one)
    have added := h.add ((partial_near s (short w (mem w (by simp))) (inside w (mem w (by simp)))).more grown)
    rw [max_self] at added
    simp only [scale, whole_cons, List.length_cons, Nat.cast_add, Nat.cast_one, add_mul, one_mul] at *
    have low : (1 + s.unit) ^ T * (1 + t.unit) ^ j * (a + (total size w + T * s.small)) ≤ t.top := by
      refine le_trans ?_ wide
      have more : a + (total size w + T * s.small) ≤ whole size p + p.length * (T * s.small + t.small) := by linarith
      refine mul_le_mul ?_ more added.nonneg (by positivity)
      gcongr; omega
    have rounded : Close (t.apply (y + partialSum s w)) (x + total dot w) ((1 + s.unit) ^ T * (1 + t.unit) ^ (j + 1))
        (a + (total size w + T * s.small) + t.small) := by rw [pow_succ, ← mul_assoc]; exact added.round t low
    have next := ih (fun v hv => mem v (by simp [hv])) rounded (by omega) (by linarith)
    rw [List.foldl_cons, show x + (total dot w + whole dot q) = x + total dot w + whole dot q by ring,
      show j + (q.length + 1) = j + 1 + q.length by omega]
    convert next using 1; ring

/-- **How it grows:** by one unit of `f16` for each group of *one* window, and one of `f32` for each window. So it grows with the window, and the
length of the product is in the second part alone. -/
theorem growth_le {u v : K} (pu : 0 ≤ u) (pv : 0 ≤ v) (T W : ℕ) (h : T * u + W * v ≤ 1) :
    (1 + u) ^ T * (1 + v) ^ W - 1 ≤ (T * u + W * v) + (T * u + W * v) ^ 2 := by
  have step {z x g : K} (pz : 0 ≤ z) (px : 0 ≤ x) (hz : z + x ≤ 1) (hg : g ≤ 1 + z + z ^ 2) : g * (1 + x) ≤ 1 + (z + x) + (z + x) ^ 2 := by
    have : g * (1 + x) ≤ (1 + z + z ^ 2) * (1 + x) := by gcongr
    have : z ^ 2 * x ≤ z * x := by
      have : z ^ 2 ≤ z := by rw [sq]; exact mul_le_of_le_one_left pz (by linarith)
      gcongr
    nlinarith [sq_nonneg x]
  have one : ∀ T : ℕ, T * u ≤ 1 → (1 + u) ^ T ≤ 1 + T * u + (T * u) ^ 2 := by
    intro T
    induction T with
    | zero => intro _; simp
    | succ T ih =>
      intro h
      have e : ((T + 1 : ℕ) : K) * u = T * u + u := by push_cast; ring
      rw [e] at h ⊢; rw [pow_succ (1 + u)]
      exact step (by positivity) pu h (ih (by linarith))
  have two : ∀ W : ℕ, T * u + W * v ≤ 1 → (1 + u) ^ T * (1 + v) ^ W ≤ 1 + (T * u + W * v) + (T * u + W * v) ^ 2 := by
    intro W
    induction W with
    | zero => intro h; simpa using one T (by simpa using h)
    | succ W ih =>
      intro h
      have e : T * u + ((W + 1 : ℕ) : K) * v = T * u + W * v + v := by push_cast; ring
      rw [e] at h ⊢; rw [pow_succ (1 + v), ← mul_assoc]
      exact step (by positivity) pv h (ih (by linarith))
  linarith [two W h]

/-- **The bound is reached,** by a rounding that always errs by a whole unit to one side. So with no more known of the card, no better one holds,
and it does grow with the window. -/
theorem reached (u : K) (pu : 0 ≤ u) (T : ℕ) (d : K) :
    let s : Precision K := ⟨fun x => (1 + u) * x, u, 0, 0, pu, le_rfl, fun x _ => by
      rw [add_zero, show (1 + u) * x - x = u * x by ring, abs_mul, abs_of_nonneg pu]⟩
    partialSum s ([(d, 1)] :: List.replicate T []) - d = ((1 + u) ^ (T + 1) - 1) * d := by
  intro s
  have rest : ∀ (n : ℕ) (y : K), (List.replicate n ([] : Group K)).foldl (fun held g => s.apply (held + dot g)) y = (1 + u) ^ n * y := by
    intro n
    induction n with
    | zero => simp
    | succ n ih => intro y; simp only [List.replicate_succ, List.foldl_cons, ih]; simp [dot, s, pow_succ]; ring
  simp only [partialSum, List.foldl_cons, rest]
  simp [dot, s, pow_succ]; ring

/-! ### Products of one sign -/

/-- **Where no product is negative the size is the result.** Then the bound is one against the result itself. -/
theorem one_sign (p : List (Window K)) (sign : ∀ w ∈ p, ∀ g ∈ w, ∀ x ∈ g, 0 ≤ x.1 * x.2) : whole size p = whole dot p := by
  refine congrArg List.sum (List.map_congr_left fun w hw => congrArg List.sum (List.map_congr_left fun g hg => congrArg List.sum
    (List.map_congr_left fun x hx => abs_of_nonneg (sign w hw g hg x hx))))

/-! ### No infinity -/

/-- **No partial sum passes the largest number,** where the inputs of the two sides are at most `A` and `B`, a group has at most `n` products and a
window at most `T` groups. The smaller the window, the larger the inputs may be. It is the condition `inside` of the bound. -/
theorem no_infinity (s : Precision K) {T n : ℕ} {A B : K} {w : Window K} (short : w.length ≤ T) (narrow : ∀ g ∈ w, g.length ≤ n)
    (pA : 0 ≤ A) (pB : 0 ≤ B) (inputs : ∀ g ∈ w, ∀ x ∈ g, |x.1| ≤ A ∧ |x.2| ≤ B) (room : (1 + s.unit) ^ T * (T * n * (A * B) + T * s.small) ≤ s.top) :
    (1 + s.unit) ^ T * (total size w + T * s.small) ≤ s.top := by
  have pu := s.unit_nonneg
  have group : ∀ g ∈ w, size g ≤ n * (A * B) := fun g hg => by
    have := List.sum_le_length_nsmul (g.map fun x => |x.1 * x.2|) (A * B) (by
      simp only [List.mem_map]; rintro _ ⟨x, hx, rfl⟩
      obtain ⟨ha, hb⟩ := inputs g hg x hx
      rw [abs_mul]; gcongr)
    rw [List.length_map, nsmul_eq_mul] at this
    exact this.trans (by gcongr; exact narrow g hg)
  have := List.sum_le_length_nsmul (w.map size) (n * (A * B)) (by simp only [List.mem_map]; rintro _ ⟨g, hg, rfl⟩; exact group g hg)
  rw [List.length_map, nsmul_eq_mul] at this
  refine le_trans ?_ room
  have : total size w ≤ T * n * (A * B) := this.trans (by rw [mul_assoc]; gcongr)
  gcongr

/-! ### The largest window for a wished bound -/

/-- **A window for a wished bound.** `r` is how many groups one instruction adds, `S` the window in instructions, and `W` how many windows there are.
If `r * S * u + W * v` is at most `b / (1 + b)`, the error is at most `b` of the size. -/
theorem window_for {u v b : K} (pu : 0 ≤ u) (pv : 0 ≤ v) (pb : 0 ≤ b) {r S W : ℕ} (h : (r * S : ℕ) * u + W * v ≤ b / (1 + b)) :
    (1 + u) ^ (r * S) * (1 + v) ^ W - 1 ≤ b := by
  have pos : 0 < 1 + b := by linarith
  have less : b / (1 + b) ≤ 1 := by rw [div_le_one pos]; linarith
  refine (growth_le pu pv _ _ (h.trans less)).trans ?_
  have pz : 0 ≤ ((r * S : ℕ) : K) * u + W * v := by positivity
  calc _ ≤ b / (1 + b) + (b / (1 + b)) ^ 2 := by gcongr
    _ = b * ((1 + 2 * b) / (1 + b) ^ 2) := by field_simp; ring
    _ ≤ b * 1 := by gcongr; rw [div_le_one (by positivity)]; nlinarith [sq_nonneg b]
    _ = b := mul_one b
/-- **The formula:** the largest whole number of instructions for the bound `b`, as a compiler can compute it. -/
def largest [FloorRing K] (u v b : K) (r W : ℕ) : ℕ := ⌊(b / (1 + b) - W * v) / (r * u)⌋₊
theorem largest_right [FloorRing K] {u v b : K} (pu : 0 < u) (pv : 0 ≤ v) (pb : 0 ≤ b) {r S W : ℕ} (pr : 0 < r) (room : W * v ≤ b / (1 + b))
    (h : S ≤ largest u v b r W) : (1 + u) ^ (r * S) * (1 + v) ^ W - 1 ≤ b := by
  refine window_for pu.le pv pb ?_
  have pos : (0 : K) < r * u := by positivity
  have := (Nat.le_floor_iff (div_nonneg (sub_nonneg.2 room) pos.le)).1 h
  rw [le_div_iff₀ pos] at this
  push_cast; linarith

end

/-! ### `f16` and `f32` themselves -/

/-- The growth of the bound at window 8 for 3,072 products, on a card that rounds twice an instruction and on one that rounds once: 0.8% and 0.4% of
the size. The length has almost no part in it: the `f32` sums of ten times as many products add less than 0.002%. -/
theorem numbers :
    ((1 + f16.unit) ^ 16 * (1 + f32.unit) ^ 24 - 1 < 0.00785 ∧ (1 + f16.unit) ^ 8 * (1 + f32.unit) ^ 24 - 1 < 0.00392) ∧
    (1 + f32.unit) ^ 240 - 1 < 0.00002 := by
  norm_num [f16, f32, binary]
/-- For an error of at most 1% of the size, with 24 windows: 10 instructions where one rounds twice, and 20 where it rounds once. For 0.1%: 1 and
2. -/
example : largest f16.unit f32.unit (1 / 100) 2 24 = 10 ∧ largest f16.unit f32.unit (1 / 100) 1 24 = 20 ∧
    largest f16.unit f32.unit (1 / 1000) 2 24 = 1 ∧ largest f16.unit f32.unit (1 / 1000) 1 24 = 2 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> (rw [largest, Nat.floor_eq_iff (by norm_num [f16, f32, binary])]; norm_num [f16, f32, binary])
/-- **How large the inputs may be.** With `|a| * |b|` at most 500 no partial sum of a window of 128 products can be an infinity, with one rounding for
8 products or for 16. At one instruction it may be 4,000. -/
theorem inputs_for :
    ((1 + f16.unit) ^ 16 * ((16 : ℕ) * (8 : ℕ) * 500 + (16 : ℕ) * f16.small) ≤ f16.top ∧
      (1 + f16.unit) ^ 8 * ((8 : ℕ) * (16 : ℕ) * 500 + (8 : ℕ) * f16.small) ≤ f16.top) ∧
    (1 + f16.unit) ^ 2 * ((2 : ℕ) * (8 : ℕ) * 4000 + (2 : ℕ) * f16.small) ≤ f16.top := by
  norm_num [f16, binary]

/-! ### No window bounds the error against the result -/

/-- A number between `2 ^ e` and `2 ^ (e + 1)` goes to the nearest `m` steps. -/
private theorem rounds {bits : ℕ} {low : ℤ} {top x : ℚ} (e m : ℤ) (above : 2 ^ e ≤ |x|) (below : |x| < 2 ^ (e + 1)) (big : low ≤ e)
    (near : (m : ℚ) ≤ x / 2 ^ (e - bits + 1) + 1 / 2 ∧ x / 2 ^ (e - bits + 1) + 1 / 2 < m + 1) :
    (binary bits low top).apply x = m * 2 ^ (e - bits + 1) := by
  have pos : 0 < |x| := lt_of_lt_of_le (by positivity) above
  have log : Int.log 2 |x| = e := le_antisymm
    (Int.lt_add_one_iff.1 ((Int.lt_zpow_iff_log_lt (by norm_num) pos).1 (by exact_mod_cast below)))
    ((Int.zpow_le_iff_le_log (by norm_num) pos).1 (by exact_mod_cast above))
  change nearest bits low x = _
  simp only [nearest, log, max_eq_left big, round_eq, Int.floor_eq_iff.2 near]
private theorem keeps_zero (bits : ℕ) (low : ℤ) (top : ℚ) : (binary bits low top).apply 0 = 0 := by
  change nearest bits low 0 = 0; simp [nearest]

/-- `2048 + 1/2`, then `-2048`, then `-(1/2) + 2 ^ (-12)`: three instructions, the inputs numbers of `f16`. Their sum is `2 ^ (-12)`. -/
def one : Group ℚ := [(2048, 1), (1 / 2, 1)]
def two : Group ℚ := [(-2048, 1)]
def three : Group ℚ := [(-2047 / 4096, 1)]
/-- The three with a window of one instruction, of two, and of three or more. -/
def windows : List (List (Window ℚ)) := [[[one], [two], [three]], [[one, two], [three]], [[one, two, three]]]
/-- **The digits are lost at the first rounding,** where `2048.5` becomes `2048`. So the result is the same for every window, one instruction
included: it is about -1/2, where the exact sum is 1/4096. It is off by 2,048 times the result, and no choice of the window mends it. -/
theorem no_window_helps : ∀ p ∈ windows,
    whole dot p = 1 / 4096 ∧ tile f16 f32 p = -2047 / 4096 ∧ |tile f16 f32 p - whole dot p| = 2048 * |whole dot p| := by
  have a : f16.apply (4097 / 2) = 2048 := (rounds 11 1024 (by norm_num) (by norm_num) (by norm_num) (by norm_num)).trans (by norm_num)
  have b : f16.apply (-2048) = -2048 := (rounds 11 (-1024) (by norm_num) (by norm_num) (by norm_num) (by norm_num)).trans (by norm_num)
  have c : f16.apply (-2047 / 4096) = -2047 / 4096 :=
    (rounds (-2) (-2047) (by norm_num) (by norm_num) (by norm_num) (by norm_num)).trans (by norm_num)
  have d : f32.apply 2048 = 2048 := (rounds 11 8388608 (by norm_num) (by norm_num) (by norm_num) (by norm_num)).trans (by norm_num)
  have e : f32.apply (-2047 / 4096) = -2047 / 4096 :=
    (rounds (-2) (-16769024) (by norm_num) (by norm_num) (by norm_num) (by norm_num)).trans (by norm_num)
  have z : f16.apply 0 = 0 ∧ f32.apply 0 = 0 := ⟨keeps_zero .., keeps_zero ..⟩
  have first : (2048 : ℚ) + 2⁻¹ = 4097 / 2 := by norm_num
  intro p hp
  have : tile f16 f32 p = -2047 / 4096 ∧ whole dot p = 1 / 4096 := by
    simp only [windows, List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl | rfl <;> refine ⟨?_, by norm_num [whole, total, dot, one, two, three]⟩ <;>
      simp [tile, partialSum, dot, one, two, three, first, a, b, c, d, e, z]
  rw [this.1, this.2]; norm_num

/-! ### Nothing is assumed beside this -/

/-- info: 'F16Window.tile_near' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms tile_near
/-- info: 'F16Window.no_window_helps' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms no_window_helps
/-- info: 'F16Window.largest_right' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms largest_right

end F16Window
