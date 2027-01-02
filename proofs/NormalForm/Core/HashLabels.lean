import NormalForm.Core.HashLimits

/-!
# Fewer runs for a key

The key of a kernel takes a run for each buffer, again and again, to tell the buffers apart with no name. Here is what may be left
out of that: which first labels are right, which buffers need a run, and how the runs share one pass over the kernel.
-/

namespace NormalForm.Core.Hash

section
variable {G B X S W : Type} [Group G] [MulAction G X] [MulAction G B] [DecidableEq B] [LinearOrder W]

/-- **The search that is built.** Refine the labels. Where no buffer is tied the fingerprint is the answer. Else each tied buffer gets
a label of its own in turn, and the least answer counts. `⊤` says that `n` turns were too few. -/
def search (sign : X → (B → S) → W) (refine : X → (B → S) → B → S) (tied : X → (B → S) → Finset B) (own : S → S) (x : X) :
    ℕ → (B → S) → WithTop W
  | 0, _ => ⊤
  | n + 1, l => if tied x (refine x l) = ∅ then ↑(sign x (refine x l)) else
      (tied x (refine x l)).inf fun b => search sign refine tied own x n (Function.update (refine x l) b (own (refine x l b)))

omit [Group G] [MulAction G X] [MulAction G B] in
/-- **An answer of the search is the fingerprint under labels with no tie.** So where it gives one answer for two kernels, `free_match` holds for the two
labellings that gave it. -/
theorem search_ends (sign : X → (B → S) → W) (refine : X → (B → S) → B → S) (tied : X → (B → S) → Finset B) (own : S → S) (x : X) :
    ∀ n l (w : W), search sign refine tied own x n l = w → ∃ m, tied x m = ∅ ∧ sign x m = w := by
  intro n
  induction n with
  | zero => exact fun _ _ h => absurd h (by simp [search])
  | succ n ih =>
    intro l w h
    rw [search] at h
    split_ifs at h with e
    · exact ⟨_, e, WithTop.coe_injective h⟩
    · obtain ⟨b, _, hb⟩ := Finset.exists_mem_eq_inf (tied x (refine x l)) (Finset.ne_empty_iff_nonempty.1 e) fun b =>
        search sign refine tied own x n (Function.update (refine x l) b (own (refine x l b)))
      exact ih _ w (hb.symm.trans h)

/-- **The key reads no name, from any first labels that move with the buffers.** `x` is a kernel with its declarations, and `g • x` is
that kernel renamed, so a declared type or shape moves with its buffer and may be the first label. How often the labels are refined, and
which ties are searched, is free as long as it follows a renaming too. Where the fingerprints under labels with no tie tell apart all that
differs, so does the key. -/
theorem short_search (sign : X → (B → S) → W) (refine : X → (B → S) → B → S) (tied : X → (B → S) → Finset B) (own : S → S)
    (start : X → B → S) (n : ℕ) (starts : ∀ (g : G) x b, start (g • x) (g • b) = start x b)
    (follows : ∀ (g : G) x l, sign (g • x) (fun b => l (g⁻¹ • b)) = sign x l)
    (refines : ∀ (g : G) x l b, refine (g • x) (fun b => l (g⁻¹ • b)) (g • b) = refine x l b)
    (ties : ∀ (g : G) x l b, g • b ∈ tied (g • x) (fun b => l (g⁻¹ • b)) ↔ b ∈ tied x l) :
    let key x := search sign refine tied own x n (start x)
    (∀ (g : G) x, key (g • x) = key x) ∧
      ((∀ x y l m, tied x l = ∅ → tied y m = ∅ → sign x l = sign y m → ∃ g : G, g • x = y) →
        ∀ x y, key x ≠ ⊤ → (key x = key y ↔ ∃ g : G, g • x = y)) := by
  intro key
  have all (g : G) x : ∀ n l, search sign refine tied own (g • x) n (fun b => l (g⁻¹ • b)) = search sign refine tied own x n l := by
    intro n
    induction n with
    | zero => exact fun _ => rfl
    | succ n ih =>
      intro l
      have r : refine (g • x) (fun b => l (g⁻¹ • b)) = fun b => refine x l (g⁻¹ • b) :=
        funext fun b => by simpa using refines g x l (g⁻¹ • b)
      have t : tied (g • x) (fun b => refine x l (g⁻¹ • b)) = (tied x (refine x l)).image (g • ·) := by
        ext b; rw [← smul_inv_smul g b, ties]; simp only [Finset.mem_image, smul_left_cancel_iff, exists_eq_right]
      simp only [search, r, t, Finset.image_eq_empty, follows, Finset.inf_image]
      refine if_congr .rfl rfl (Finset.inf_congr rfl fun b _ => ?_)
      rw [Function.comp_apply, ← ih]
      congr 1; ext c
      simp only [Function.update_apply, inv_smul_smul, inv_smul_eq_iff]
  have same (g : G) x : key (g • x) = key x := by
    change search _ _ _ _ _ _ _ = search _ _ _ _ _ _ _
    rw [← all g x n (start x), show start (g • x) = fun b => start x (g⁻¹ • b) from funext fun b => by simpa using starts g x (g⁻¹ • b)]
  refine ⟨same, fun exact_ x y top => ⟨fun e => ?_, fun ⟨g, h⟩ => h ▸ (same g x).symm⟩⟩
  obtain ⟨w, hw⟩ := WithTop.ne_top_iff_exists.1 top
  obtain ⟨l, hl, a⟩ := search_ends sign refine tied own x n _ w hw.symm
  obtain ⟨m, hm, b⟩ := search_ends sign refine tied own y n _ w (e.symm.trans hw.symm)
  exact exact_ x y l m hl hm (a.trans b.symm)

omit [LinearOrder W] in
/-- **A round may mark the tied buffers alone.** The others keep their labels. The new label holds the old one, so a round splits ties
and makes none, as long as `seed` tells its arguments apart. -/
theorem round_follows (sign : X → (B → S) → W) (tied : X → (B → S) → Finset B) (mark : S → S) (seed : S → W → S)
    (follows : ∀ (g : G) x l, sign (g • x) (fun b => l (g⁻¹ • b)) = sign x l)
    (ties : ∀ (g : G) x l b, g • b ∈ tied (g • x) (fun b => l (g⁻¹ • b)) ↔ b ∈ tied x l) :
    let round x l b := if b ∈ tied x l then seed (l b) (sign x (Function.update l b (mark (l b)))) else l b
    (∀ (g : G) x l b, round (g • x) (fun b => l (g⁻¹ • b)) (g • b) = round x l b) ∧
      (Function.Injective2 seed → ∀ x l b c, b ∈ tied x l → c ∈ tied x l → round x l b = round x l c → l b = l c) := by
  refine ⟨fun g x l b => ?_, fun inj x l b c hb hc e => ?_⟩
  · simp only [ties, inv_smul_smul]
    rw [← follows g x (Function.update l b _)]
    congr 3; ext c; simp only [Function.update_apply, inv_smul_eq_iff]
  · simp only [hb, hc, ite_true] at e; exact (inj e).1
end

/-! ### Runs side by side -/

variable {ι V : Type} [AddCommGroup V] [Module ℚ V] (A : ι → Model V)

/-- Models side by side: a value has a component for each, and every operation is done on each component. -/
def side : Model (ι → V) :=
  let all {f g : ι → V} (h : ∀ i, f i = g i) : f = g := funext h
  ⟨fun c i => (A i).load c, fun i => (A i).one, fun x y i => (A i).times (x i) (y i), fun x y i => (A i).join (x i) (y i),
    fun x y i => (A i).over (x i) (y i), fun f x i => (A i).call f (x i), fun _ _ => all fun i => (A i).times_comm _ _,
    fun _ _ _ => all fun i => (A i).times_assoc _ _ _, fun _ _ _ => all fun i => (A i).times_scale _ _ _,
    fun _ => all fun i => (A i).times_one _, fun _ _ => all fun i => (A i).join_comm _ _,
    fun _ _ _ => all fun i => (A i).join_assoc _ _ _, fun _ => all fun i => (A i).join_self _, fun _ _ => all fun i => (A i).join_lit _ _,
    fun _ _ h => all fun i => (A i).over_exact _ h, fun _ _ h => all fun i => (A i).over_lit _ _ h,
    fun _ => all fun i => (A i).zero_over _, fun _ _ _ h => all fun i => (A i).call_lit _ _ _ h⟩

/-- **One pass gives every run.** Component `i` of the pass with the models side by side is the run in model `i`, of the one kernel
that the pass goes through. -/
theorem side_by_side (K : Kernel) (i : ι) :
    ((side A).run K).map (·.map fun e => (e.1, e.2 i)) = (A i).run K := by
  have one (t : Term) : (side A).hash t i = (A i).hash t := by
    unfold Model.hash; induction t <;> simp_all [Model.eval, side]
  rw [Model.run_hash, Model.run_hash, Option.map_map]
  exact congrArg (Option.map · _) (funext fun l => by simp [Model.cells, one])

end NormalForm.Core.Hash
