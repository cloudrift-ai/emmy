import NormalForm.Core.FreeTrips

/-!
# Any nest that fits a text computes what the text says

A key is a text: names, and for each name the operation that gives it, or the fold of one loop. A nest written from the text has to choose
which folds share a loop, the order of the loops, and the order of the statements. `run_told` says that no such choice is wrong if the nest *fits*
(`Nest.Fits`):
- a name stands behind all that it is computed from, and a fold behind its loop,
- a trip is new where its loop starts, and a fold reads the trip of no other fold that shares its loop.

So a writer owes a nest that fits, and nothing about how it chose. No operation has a lemma of its own: a `Text` holds any.

A reader that reads each loop once is a run of one round. So the same statement says that the nest is read back as the text (`Lines.read_back`),
and that it computes the values of the text (`Lines.computes`). Two nests of one key then agree (`one_key`).
-/
namespace NormalForm.Core.AnyNest
open _root_.Function (update)
open FreeTrips (Trips Formulas Body total)
open NormalForm.Terms (Meaning)

/-- A nest of loops, one statement after the other. A loop holds a count, what is inside, and the folds that share it. -/
inductive Nest (C : Type)
  | done
  | put (name : ℕ) (rest : Nest C)
  | loop (count : C) (inside : Nest C) (folds : List ℕ) (rest : Nest C)

/-- What a text says of each name: the names that it is computed from, the count of its loop if it is a fold, the trip of that loop, and the
trips that it depends on. -/
structure Shape (C : Type) where
  uses : ℕ → List ℕ
  count : ℕ → Option C
  trip : ℕ → ℕ
  reads : ℕ → Set ℕ

/-- **What the names stand for** at given trips. An operation takes the values that it uses. A fold takes one list of them for each round. -/
structure Text {C : Type} (T : Shape C) (V : Type) where
  told : ℕ → Trips → V
  op : ℕ → List V → Trips → V
  fold : ℕ → List (List V) → V
  rounds : C → Trips → ℕ
  same {v e f} : (∀ a ∈ T.reads v, e a = f a) → told v e = told v f
  of_op {v} : T.count v = none → ∀ e, told v e = op v ((T.uses v).map (told · e)) e
  of_fold {v c} : T.count v = some c → ∀ e,
    told v e = fold v ((List.range (rounds c e)).map fun k : ℕ => (T.uses v).map (told · (update e (T.trip v) k)))

variable {C V : Type} (T : Shape C)
/-- In round `k` of a loop, the trip of each of its folds is `k`. -/
noncomputable def together (folds : List ℕ) (k : ℕ) (e : Trips) : Trips :=
  open Classical in fun a => if ∃ s ∈ folds, T.trip s = a then k else e a

namespace Nest
/-- The names that stand behind a nest: those ahead of it, and what it leaves. Of the names in a loop, the folds alone are left. -/
def after : Nest C → Set ℕ → Set ℕ
  | .done, S => S
  | .put v r, S => r.after (insert v S)
  | .loop _ _ out r, S => r.after (S ∪ {s | s ∈ out})
/-- **A nest fits a text.** -/
def Fits : Nest C → Set ℕ → Prop
  | .done, _ => True
  | .put v r, S => T.count v = none ∧ (∀ u ∈ T.uses v, u ∈ S) ∧ r.Fits (insert v S)
  | .loop c i out r, S => i.Fits S ∧ r.Fits (S ∪ {s | s ∈ out}) ∧ ∀ s ∈ out, T.count s = some c ∧
      (∀ v ∈ S, T.trip s ∉ T.reads v) ∧ ∀ u ∈ T.uses s, u ∈ i.after S ∧ ∀ t ∈ out, T.trip t ≠ T.trip s → T.trip t ∉ T.reads u
/-- What it computes, run as it is written, from the values ahead of it. -/
noncomputable def run {T : Shape C} (X : Text T V) : Nest C → (ℕ → V) → Trips → ℕ → V
  | .done, m, _ => m
  | .put v r, m, e => r.run X (update m v (X.op v ((T.uses v).map m) e)) e
  | .loop c i out r, m, e => r.run X (fun s => if s ∈ out then
      X.fold s ((List.range (X.rounds c e)).map fun k => (T.uses s).map (i.run X m (together T out k e))) else m s) e
end Nest

/-- **A nest that fits computes what the text says,** whichever folds share a loop and in whatever order it stands. -/
theorem run_told {T : Shape C} (X : Text T V) : ∀ (P : Nest C) {S : Set ℕ} {m : ℕ → V} {e : Trips}, P.Fits T S →
    (∀ v ∈ S, m v = X.told v e) → ∀ v ∈ P.after S, P.run X m e v = X.told v e
  | .done, _, _, _, _, hm => hm
  | .put v r, S, m, e, ⟨hv, us, hr⟩, hm => run_told X r hr fun u hu => by
      by_cases h : u = v
      · subst h; simp only [Function.update_self]
        exact (congrArg (X.op u · e) (List.map_congr_left fun w hw => hm w (us w hw))).trans (X.of_op hv e).symm
      · simpa [h] using hm u (hu.resolve_left h)
  | .loop c i out r, S, m, e, ⟨hi, hr, hs⟩, hm => run_told X r hr fun s h => by
      by_cases ho : s ∈ out
      · obtain ⟨hc, -, us⟩ := hs s ho
        simp only [ho, ite_true]; rw [X.of_fold hc e]
        refine congrArg _ (List.map_congr_left fun k _ => List.map_congr_left fun u hu => ?_)
        rw [run_told X i hi (e := together T out k e) (fun v hv => ?_) u (us u hu).1]
        · -- a fold does not read the trip of another
          refine X.same fun a ha => ?_
          by_cases h : a = T.trip s
          · subst h; simpa [together] using fun h => (h s ho rfl).elim
          · have : ¬∃ t ∈ out, T.trip t = a := fun ⟨t, ht, e⟩ => (us u hu).2 t ht (e ▸ h) (e ▸ ha)
            simp [together, h, this]
        · -- the trips of a loop are new to what stands ahead of it
          rw [hm v hv]
          refine X.same fun a ha => ?_
          have : ¬∃ t ∈ out, T.trip t = a := fun ⟨t, ht, e⟩ => (hs t ht).2.1 v hv (e ▸ ha)
          simp [together, this]
      · simpa [ho] using hm s (h.resolve_right ho)

/-! ## The text of a key -/
variable {I : Type} [Countable I] (F : Formulas I)

/-- A line of a text. An operation puts values together, and computes from what they are. -/
inductive Line
  | op (uses : List ℕ) (make : List (Body I) → Body I) (run : List Meaning → Trips → Meaning)
      (hom : ∀ l e, (make l).value F e = run (l.map (·.value F e)) e)
  | fold (op : Reduction) (count : I) (trip of : ℕ)

/-- Lines, and for each name the value that they come to with all put in. -/
structure Lines where
  line : ℕ → Line F
  body : ℕ → Body I
  right v : body v = match line v with
    | .op uses make _ _ => make (uses.map body)
    | .fold op n a u => .fold op n a (body u)

namespace Lines
variable {F} (L : Lines F)
def shape : Shape I where
  uses v := match L.line v with | .op uses .. => uses | .fold _ _ _ u => [u]
  count v := match L.line v with | .op .. => none | .fold _ n .. => some n
  trip v := match L.line v with | .op .. => 0 | .fold _ _ a _ => a
  reads v := (L.body v).reads F
/-- Each loop read once. -/
def reading : Text L.shape (Body I) where
  told v _ := L.body v
  op v l _ := match L.line v with | .op _ make .. => make l | .fold .. => L.body v
  fold v l := match L.line v, l with | .fold op n a _, [[x]] => .fold op n a x | _, _ => L.body v
  rounds _ _ := 1
  same _ := rfl
  of_op {v} h _ := by have := L.right v; revert h this; simp only [shape]; split <;> simp_all
  of_fold {v c} h _ := by have := L.right v; revert h this; simp only [shape]; split <;> simp_all
/-- All rounds run, from the values of the names. -/
noncomputable def running : Text L.shape Meaning where
  told v e := (L.body v).value F e
  op v l e := match L.line v with | .op _ _ run _ => run l e | .fold .. => 0
  fold v l := match L.line v with | .fold op .. => total op (l.map fun x => x.headD 0) | .op .. => 0
  rounds n e := (F.at_ n e).toNat
  same h := FreeTrips.free_key F (own _) (own _) rfl h fun _ _ => rfl
  of_op {v} h e := by
    have := L.right v; revert h this; simp only [shape]; split
    · rename_i uses make run hom _; intro _ h; rw [h, hom, List.map_map]; rfl
    · simp
  of_fold {v c} h e := by
    have := L.right v; revert h this; simp only [shape]; split
    · simp
    · intro h hb; cases h; rw [hb]; simp [*, Body.value, Multiset.range, List.map_map, Function.comp_def]
where
  own : ∀ x : Body I, x.Right F id
    | .lit _ | .number _ | .load .. => trivial
    | .add x y | .mul x y | .max x y | .div x y | .choose _ x y => ⟨own x, own y⟩
    | .call _ x => own x
    | .fold _ _ _ x => ⟨own x, fun _ _ h => h⟩

omit [Countable I] in
/-- **The nest is read back as the text,** so the key of what is written is the key that it is written from. -/
theorem read_back {P : Nest I} (fits : P.Fits L.shape ∅) {m e v} (h : v ∈ P.after ∅) : P.run L.reading m e v = L.body v :=
  run_told L.reading P fits (by simp) v h
/-- **And it computes the values of the text.** -/
theorem computes {P : Nest I} (fits : P.Fits L.shape ∅) {m e v} (h : v ∈ P.after ∅) : P.run L.running m e v = (L.body v).value F e :=
  run_told L.running P fits (by simp) v h
end Lines

/-- **Two nests of one key agree,** each with loops shared in its own way. Nothing is around them, so no trip is free. -/
theorem one_key {L M : Lines F} {P Q : Nest I} (hP : P.Fits L.shape ∅) (hQ : Q.Fits M.shape ∅)
    {v w : ℕ} (hv : v ∈ P.after ∅) (hw : w ∈ Q.after ∅)
    {ν μ : ℕ → ℕ} (rv : (L.body v).Right F ν) (rw : (M.body w).Right F μ) (cv : (L.body v).reads F = ∅) (cw : (M.body w).reads F = ∅)
    (one : (L.body v).key F ν = (M.body w).key F μ) (m n : ℕ → Meaning) (e : Trips) : P.run L.running m e v = Q.run M.running n e w :=
  (L.computes hP hv).trans ((FreeTrips.free_key F rv rw one (e := e) (by simp [cv]) (by simp [cw])).trans (M.computes hQ hw).symm)
end NormalForm.Core.AnyNest
