import NormalForm.Core.RoundingSoftmax

/-!
# The relaxed theory: what FAST_MATH adds

With FAST_MATH a kernel also rounds the operands of a matrix product, sums a part of it at `f16`, calls a function with a larger
error, and flushes small numbers to nought. The one rule bounds each: these are more roundings, or larger ones, of the same exact
value. Two statements are of another kind. One is an average over the signs of the weights, which does not grow with the length of
the product. The other carries an error in the scores through a softmax.
-/
namespace NormalForm.Core.Rounding

variable {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-! ### A matrix product with less precision -/

section
variable {β : Type} (t s : Precision K) (F : Function → K → K) (v : β → K)

/-- A product whose operands are rounded at `s` first, and one with its operands as they are. The product itself is exact: a tensor core
adds it with no rounding of its own. -/
def coarse (i : β × β) : Rounded K β := .mul (.round s (.leaf i.1)) (.round s (.leaf i.2))
def full (i : β × β) : Rounded K β := .mul (.leaf i.1) (.leaf i.2)

/-- **Operands at a coarser type.** Two roundings of that type on every term, and the sum as before, whatever the length is. -/
theorem operands_cost (o : Grouping (β × β)) (h : (o.sum t (coarse s)).Fits F v) :
    |(o.sum t (coarse s)).computed v - (o.leaves.map fun i => v i.1 * v i.2).sum| ≤
      ((1 + s.unit) ^ 2 * (1 + t.unit) ^ o.depth - 1) *
        ((o.leaves.map fun i => (|v i.1| + s.small) * (|v i.2| + s.small)).sum + (o.leaves.length - 1) * t.small) := by
  have near := Rounded.computed_near F v _ h
  rw [Grouping.sum_exact] at near
  refine near.trans ?_
  have grown := Grouping.sum_growth t (coarse s) (g := (1 + s.unit) ^ 2) (by positivity) o
    fun i => le_of_eq (by simp only [coarse, Rounded.growth]; ring)
  have := (Rounded.close F v _ h).nonneg
  rw [Rounded.error]; rw [Grouping.sum_size] at this ⊢
  exact mul_le_mul_of_nonneg_right (sub_le_sub_right grown 1) this

/-- A sum in chunks: each chunk is summed at `s`, and the chunks are added at `t`. -/
def chunked (f : β × β → Rounded K β) (o : Grouping (Grouping (β × β))) : Rounded K β := o.sum t fun c => c.sum s f

omit [IsStrictOrderedRing K] in
theorem chunked_exact (f : β × β → Rounded K β) (o : Grouping (Grouping (β × β))) :
    (chunked t s f o).exact F v = ((o.leaves.flatMap Grouping.leaves).map fun i => (f i).exact F v).sum := by
  rw [chunked, Grouping.sum_exact]
  induction o.leaves <;> simp_all [Grouping.sum_exact]

/-- **Sums at a coarser type, in chunks.** A chunk costs its depth in roundings of that type. The number of chunks does not matter to
that part: they are added at the finer type. -/
theorem chunks_cost (o : Grouping (Grouping (β × β))) {d : ℕ} (deep : ∀ c ∈ o.leaves, c.depth ≤ d) (h : (chunked t s full o).Fits F v) :
    |(chunked t s full o).computed v - ((o.leaves.flatMap Grouping.leaves).map fun i => v i.1 * v i.2).sum| ≤
      ((1 + s.unit) ^ d * (1 + t.unit) ^ o.depth - 1) * (chunked t s full o).size F v := by
  have near := Rounded.computed_near F v _ h
  rw [chunked_exact] at near
  refine near.trans (mul_le_mul_of_nonneg_right (sub_le_sub_right ?_ 1) (Rounded.close F v _ h).nonneg)
  have us := s.unit_nonneg; have ut := t.unit_nonneg
  clear near h
  induction o with
  | one c =>
    have := Grouping.sum_growth s (full (K := K) (β := β)) (g := 1) zero_le_one c fun _ => by simp [full, Rounded.growth]
    rw [one_mul] at this
    simpa [chunked, Grouping.sum, Grouping.depth] using this.trans (pow_le_pow_right₀ (by linarith) (deep c (by simp [Grouping.leaves])))
  | two l r hl hr =>
    have hl := hl fun c hc => deep c (List.mem_append_left _ hc); have hr := hr fun c hc => deep c (List.mem_append_right _ hc)
    simp only [chunked, Grouping.sum, Rounded.growth, Grouping.depth] at *
    rw [pow_succ, ← mul_assoc]
    gcongr
    exact max_le (hl.trans (by gcongr; exacts [by linarith, le_max_left ..])) (hr.trans (by gcongr; exacts [by linarith, le_max_right ..]))

end

/-! ### The average over the signs of the weights -/

/-- Every way to flip the signs of the weights of a row, the first of each pair. There are `2 ^ n`, and each is there once. -/
def flips : List (K × K) → List (List (K × K))
  | [] => [[]]
  | (a, b) :: rest => (flips rest).flatMap fun p => [(a, b) :: p, (-a, b) :: p]

omit [LinearOrder K] [IsStrictOrderedRing K] in
/-- **Over all signs the cross terms cancel:** the squares of a sum add up to the squares of its terms. -/
theorem flips_square (g : K × K → K) (odd : ∀ a b, g (-a, b) = -g (a, b)) (row : List (K × K)) :
    ((flips row).map fun p => (p.map g).sum ^ 2).sum = 2 ^ row.length * (row.map fun x => g x ^ 2).sum := by
  induction row with
  | nil => simp [flips]
  | cons x rest h =>
    obtain ⟨a, b⟩ := x
    have two (l : List (List (K × K))) : ((l.flatMap fun p => [(a, b) :: p, (-a, b) :: p]).map fun p => (p.map g).sum ^ 2).sum =
        2 * (l.length * g (a, b) ^ 2) + 2 * (l.map fun p => (p.map g).sum ^ 2).sum := by
      induction l with
      | nil => simp
      | cons p l ih =>
        simp only [List.flatMap_cons, List.map_append, List.sum_append, ih, List.map_cons, List.sum_cons, List.length_cons, odd]
        simp; ring
    have count : ∀ l : List (K × K), (flips l).length = 2 ^ l.length := by
      intro l; induction l <;> simp_all [flips, List.length_flatMap, pow_succ]
    rw [flips, two, h, count]; simp only [List.map_cons, List.sum_cons, List.length_cons]; push_cast; ring

/-- **Operands at a coarser type, on average.** Over all signs of the weights, the mean square of the error is at most
`(2 * unit + unit ^ 2) ^ 2` of the mean square of the output. The length is not in it. The sum itself is taken as exact here. -/
theorem average_cost (s : Precision K) (odd : ∀ x, s.apply (-x) = -s.apply x) (row : List (K × K))
    (normal : ∀ x ∈ row, |s.apply x.1 - x.1| ≤ s.unit * |x.1| ∧ |s.apply x.2 - x.2| ≤ s.unit * |x.2|) :
    ((flips row).map fun p => (p.map fun x => s.apply x.1 * s.apply x.2 - x.1 * x.2).sum ^ 2).sum ≤
      (2 * s.unit + s.unit ^ 2) ^ 2 * ((flips row).map fun p => (p.map fun x => x.1 * x.2).sum ^ 2).sum := by
  rw [flips_square _ fun a b => by simp only [odd]; ring, flips_square _ fun a b => by ring, mul_left_comm]
  gcongr
  rw [← List.sum_map_mul_left]
  refine List.sum_le_sum fun x hx => ?_
  obtain ⟨ha, hb⟩ := normal x hx
  have pu := s.unit_nonneg
  have close (a : K) (h : |s.apply a - a| ≤ s.unit * |a|) : Close (s.apply a) a (1 + s.unit) |a| := ⟨by linarith, le_rfl, by linarith⟩
  have := ((close _ ha).mul (close _ hb)).near
  rw [← mul_pow, sq_le_sq, abs_mul, abs_mul, abs_of_nonneg (by positivity : 0 ≤ 2 * s.unit + s.unit ^ 2)]
  exact this.trans (le_of_eq (by ring))

/-! ### Fast forms -/

/-- **A function in two forms,** each with its own relative error. -/
theorem forms_cost {f x y e e' : K} (h : |x - f| ≤ e * |f|) (k : |y - f| ≤ e' * |f|) : |x - y| ≤ (e + e') * |f| := by
  rw [abs_sub_comm] at k; linarith [abs_sub_le x f y]

/-- **A quotient as a product with a computed reciprocal** `c`, whose relative error is `e`. -/
theorem reciprocal_cost (t : Precision K) {x y c e : K} (pe : 0 ≤ e) (h : |c - y⁻¹| ≤ e * |y⁻¹|) (top : (1 + e) * |x / y| ≤ t.top) :
    |t.apply (x * c) - x / y| ≤ ((1 + e) * (1 + t.unit) - 1) * (|x / y| + t.small) := by
  have c' : Close c y⁻¹ (1 + e) |y⁻¹| := ⟨by linarith, le_rfl, by linarith⟩
  have := ((Close.same x).mul c').round t (by rwa [one_mul, ← abs_mul, ← div_eq_mul_inv])
  rw [one_mul, ← abs_mul, ← div_eq_mul_inv] at this; exact this.near

/-- **A sigmoid from a computed `exp`,** `1 / (1 + y)` with `y` for `E`: twice the error of `exp`, and three roundings. -/
theorem sigmoid_cost (t : Precision K) {y E e : K} (pE : 0 < E) (pe : 0 ≤ e) (h : |y - E| ≤ e * E)
    (half : 2 * (((1 + e) * (1 + t.unit) - 1) * (1 + E + t.small)) ≤ 1 + E) (top : (1 + e) * (1 + E) ≤ t.top)
    (top' : ((1 + e) * (1 + t.unit)) ^ 2 * ((1 + E + t.small) / (1 + E) ^ 2) ≤ t.top) :
    |t.apply (1 / t.apply (1 + y)) - 1 / (1 + E)| ≤
      (((1 + e) * (1 + t.unit)) ^ 2 * (1 + t.unit) - 1) * ((1 + E + t.small) / (1 + E) ^ 2 + t.small) := by
  have a : Close y E (1 + e) E := ⟨by linarith, (abs_of_pos pE).le, by linarith⟩
  have b := (Close.same (1 : K)).add a
  rw [abs_one, max_eq_right (by linarith : (1 : K) ≤ 1 + e)] at b
  have c := (Close.same (1 : K)).div (b.round t top) (by positivity) (by rwa [abs_of_pos (by positivity)])
  rw [abs_one, one_mul, one_mul] at c
  exact (c.round t top').near

/-- **A type that flushes to nought** what is below `low`. It is a rounding as before with a larger `small`, so every bound holds for it. -/
def Precision.flush (t : Precision K) (pos : 0 < t.unit) (low : K) : Precision K where
  apply x := if |x| < low then 0 else t.apply x
  unit := t.unit
  small := max t.small (low / t.unit)
  top := t.top
  unit_nonneg := t.unit_nonneg
  small_nonneg := t.small_nonneg.trans (le_max_left _ _)
  near x h := by
    have := t.unit_nonneg
    split_ifs with lt
    · have : low ≤ t.unit * max t.small (low / t.unit) := by
        rw [← div_le_iff₀' pos]; exact le_max_right _ _
      rw [zero_sub, abs_neg, mul_add]; nlinarith [mul_nonneg pos.le (abs_nonneg x)]
    · exact (t.near x h).trans (by gcongr; exact le_max_left _ _)

/-! ### An error in the scores of a softmax -/

/-- **A softmax of scores that are off by at most `t`:** each weight is off by at most `exp(2 * t) - 1` of itself. -/
theorem weight_moved {ι : Type} (S : Finset ι) (s s' : ι → ℝ) {t : ℝ} (h : ∀ i ∈ S, |s' i - s i| ≤ t) {i : ι} (hi : i ∈ S) :
    |Real.exp (s' i) / ∑ j ∈ S, Real.exp (s' j) - Real.exp (s i) / ∑ j ∈ S, Real.exp (s j)| ≤
      (Real.exp (2 * t) - 1) * (Real.exp (s i) / ∑ j ∈ S, Real.exp (s j)) := by
  have up (j) (hj : j ∈ S) : Real.exp (s' j) ≤ Real.exp t * Real.exp (s j) := by
    rw [← Real.exp_add]; exact Real.exp_le_exp.2 (by linarith [(abs_le.1 (h j hj)).2])
  have down (j) (hj : j ∈ S) : Real.exp (s j) ≤ Real.exp t * Real.exp (s' j) := by
    rw [← Real.exp_add]; exact Real.exp_le_exp.2 (by linarith [(abs_le.1 (h j hj)).1])
  have sums (f g : ι → ℝ) (k : ∀ j ∈ S, Real.exp (f j) ≤ Real.exp t * Real.exp (g j)) :
      ∑ j ∈ S, Real.exp (f j) ≤ Real.exp t * ∑ j ∈ S, Real.exp (g j) := by rw [Finset.mul_sum]; exact Finset.sum_le_sum k
  have pos (f : ι → ℝ) : 0 < ∑ j ∈ S, Real.exp (f j) := Finset.sum_pos (fun j _ => Real.exp_pos _) ⟨i, hi⟩
  have u := up i hi; have d := down i hi; have su := sums _ _ up; have sd := sums _ _ down
  have p := pos s; have p' := pos s'
  have two : Real.exp (2 * t) = Real.exp t * Real.exp t := by rw [← Real.exp_add]; ring_nf
  have et := Real.exp_pos t
  generalize Real.exp t = T at *; generalize ∑ j ∈ S, Real.exp (s j) = A at *; generalize ∑ j ∈ S, Real.exp (s' j) = B at *
  have ex := Real.exp_pos (s i); have ey := Real.exp_pos (s' i)
  generalize Real.exp (s i) = x at *; generalize Real.exp (s' i) = y at *
  have high : y / B ≤ T * T * (x / A) := by
    rw [mul_div_assoc', div_le_div_iff₀ p' p]
    calc y * A ≤ T * x * (T * B) := by gcongr
      _ = _ := by ring
  have low : x / A ≤ T * T * (y / B) := by
    rw [mul_div_assoc', div_le_div_iff₀ p p']
    calc x * B ≤ T * y * (T * A) := by gcongr
      _ = _ := by ring
  have pw : 0 < x / A := by positivity
  have pz : 0 < y / B := by positivity
  rw [two]; generalize x / A = w at *; generalize y / B = z at *; generalize T * T = Q at *
  have : 0 ≤ (Q * z - w) := by linarith
  rw [abs_le]; constructor
  · by_contra! lt
    have : 1 ≤ Q := by nlinarith
    nlinarith
  · linarith

end NormalForm.Core.Rounding
