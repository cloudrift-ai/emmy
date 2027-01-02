import NormalForm.Core.FreeTrips

/-!
# A body read at another trip

A rule that moves or turns a loop writes its body again, with `a + d` or `d - a` in the place of the trip `a`. That is right on one condition, and
it is easy to miss: no loop inside may have the name of a trip that the new formula reads (`Body.Open`).
-/
namespace NormalForm.Core.FreeTrips
open _root_.Function (update)

variable {I : Type} (F : Formulas I)
/-- Formulas in which a formula can be put in the place of a name. -/
structure Puts where
  put : ℕ → I → I → I
  at_put (a q p e) : F.at_ (put a q p) e = F.at_ p (update e a (F.at_ q e))
variable {F} (P : Puts F)
/-- **A body read at another trip:** the formula `q` in the place of the trip `a`. A loop inside that is called `a` too has a trip of its own. -/
def Body.put (a : ℕ) (q : I) : Body I → Body I
  | .lit c => .lit c
  | .number p => .number (P.put a q p)
  | .load b p => .load b (p.map (P.put a q))
  | .add x y => .add (x.put a q) (y.put a q)
  | .mul x y => .mul (x.put a q) (y.put a q)
  | .max x y => .max (x.put a q) (y.put a q)
  | .div x y => .div (x.put a q) (y.put a q)
  | .call f x => .call f (x.put a q)
  | .choose t x y => .choose (P.put a q t) (x.put a q) (y.put a q)
  | .fold op n b x => .fold op (P.put a q n) b (if b = a then x else x.put a q)
  | .before p => .before (p.map (P.put a q))
  | .recurrence l x y p => .recurrence l (if a ∈ l then x else x.put a q) (if a ∈ l then y else y.put a q) (p.map (P.put a q))
/-- **What it asks:** no loop inside has the name of a trip that `q` reads, and no recurrence. Else that trip is taken for the one inside. -/
def Body.Open (a : ℕ) (q : I) : Body I → Prop
  | .lit _ | .number _ | .load .. | .before _ => True
  | .add x y | .mul x y | .max x y | .div x y | .choose _ x y => x.Open a q ∧ y.Open a q
  | .call _ x => x.Open a q
  | .fold _ _ b x => b = a ∨ (b ∉ F.reads q ∧ x.Open a q)
  | .recurrence l x y _ => a ∈ l ∨ ((∀ b ∈ l, b ∉ F.reads q) ∧ x.Open a q ∧ y.Open a q)
/-- A name that is bound inside holds nothing of what it held, and any other holds it still. -/
private theorem bound_update {a : ℕ} (k : ℤ) (e : Trips) : ∀ l v,
    bound l v (update e a k) = if a ∈ l then bound l v e else update (bound l v e) a k
  | [], _ => by simp [bound]
  | b :: l, v => by
    rw [bound, bound_update k e l]
    by_cases ab : a = b
    · subst ab; split <;> simp [bound]
    · by_cases hl : a ∈ l
      · simp [bound, hl]
      · simp [bound, hl, ab, Function.update_comm ab]
/-- **Then it has the value at that trip.** -/
theorem put_value (a : ℕ) (q : I) (x : Body I) :
    ∀ s e, x.Open (F := F) a q → (x.put P a q).run F s e = x.run F s (update e a (F.at_ q e)) := by
  have same {b : ℕ} (h : b ∉ F.reads q) (e : Trips) (k : ℤ) : F.at_ q (update e b k) = F.at_ q e :=
    (F.right (ν := id) (e := e) fun c hc => by simp [show c ≠ b from fun h' => h (h' ▸ hc)]).symm.trans (F.right (ν := id) fun _ _ => rfl)
  have still {l : List ℕ} (h : ∀ b ∈ l, b ∉ F.reads q) (v : List ℤ) (e : Trips) : F.at_ q (bound l v e) = F.at_ q e := by
    induction l generalizing v with
    | nil => rfl
    | cons b l ih => rw [bound, same (h b (by simp)), ih fun c hc => h c (by simp [hc])]
  induction x with intro s e h
  | lit | number | load | before => simp [Body.put, P.at_put, Function.comp_def]
  | add x y hx hy | mul x y hx hy | max x y hx hy | div x y hx hy => simp only [Body.put, Body.run, hx s e h.1, hy s e h.2]
  | call f x hx => simp only [Body.put, Body.run, hx s e h]
  | choose t x y hx hy => simp only [Body.put, Body.run, hx s e h.1, hy s e h.2, P.at_put]
  | fold op n b x hx =>
    simp only [Body.put, Body.run, P.at_put]
    refine congrArg (op.value _) (funext fun k => ?_)
    by_cases hb : b = a
    · subst hb; simp
    · obtain ⟨free, h⟩ := h.resolve_left hb
      rw [ite_eq_right hb, hx s _ h, same free, Function.update_comm hb]
  | recurrence l x y p hx hy =>
    simp only [Body.put, Body.run, List.map_map, Function.comp_def, P.at_put, bound_update]
    by_cases hl : a ∈ l
    · simp only [hl, ite_true]
    · obtain ⟨free, ox, oy⟩ := h.resolve_left hl
      simp only [hl, ite_false, hx _ _ ox, hy _ _ oy, still free]

/-- **A loop that is moved, inside a key.** `q` is the trip plus `d`. -/
theorem moved_inside {n q : I} {a : ℕ} {x : Body I} {e : Trips} {d : ℤ} (free : x.Open (F := F) a q) (plus : ∀ k, F.at_ q (update e a k) = k + d) :
    let S : ℤ → NormalForm.Terms.Meaning := runningSum fun k => x.value F (update e a k)
    (Body.fold .running n a (x.put P a q)).value F e = S (F.at_ n e + d) - S d := by
  simp only [Body.value, Body.run, Fold.value, put_value P a q x _ _ free, plus, Function.update_idem]
  exact runningSum_moved (fun k => x.value F (update e a k)) d _
/-- **And one that is turned.** `q` is `d` less the trip. -/
theorem turned_inside {n q : I} {a : ℕ} {x : Body I} {e : Trips} {d : ℤ} (free : x.Open (F := F) a q) (less : ∀ k, F.at_ q (update e a k) = d - k) :
    let S : ℤ → NormalForm.Terms.Meaning := runningSum fun k => x.value F (update e a k)
    (Body.fold .running n a (x.put P a q)).value F e = S (d + 1) - S (d + 1 - F.at_ n e) := by
  simp only [Body.value, Body.run, Fold.value, put_value P a q x _ _ free, less, Function.update_idem]
  exact runningSum_turned (fun k => x.value F (update e a k)) d _

/-- The trips of a whole loop, counted back from the last, are the same trips. -/
theorem back_to_front {α : Type} (f : ℤ → α) (n : ℤ) :
    ((Multiset.range n.toNat).map fun k : ℕ => f (n - 1 - k)) = (Multiset.range n.toNat).map fun k : ℕ => f k := by
  refine Multiset.map_eq_map_of_bij_of_nodup _ _ (Multiset.nodup_range _) (Multiset.nodup_range _) (fun k _ => n.toNat - 1 - k) ?_ ?_ ?_ ?_ <;>
    simp only [Multiset.mem_range]
  · intro k h; omega
  · intro k h l h'; omega
  · intro k h; exact ⟨n.toNat - 1 - k, by omega, by omega⟩
  · intro k h; congr 1; omega
/-- **So a whole loop that is turned has the value of the first,** for a sum and for a maximum. A key may read the loop both ways and keep the
reading that comes first in some order. -/
theorem turned_whole {op : Reduction} {n q : I} {a : ℕ} {x : Body I} {e : Trips} (free : x.Open (F := F) a q)
    (back : ∀ k, F.at_ q (update e a k) = F.at_ n e - 1 - k) :
    (Body.fold (.all op) n a (x.put P a q)).value F e = (Body.fold (.all op) n a x).value F e := by
  simp only [Body.value, Body.run, Fold.value, put_value P a q x _ _ free, back, Function.update_idem]
  exact congrArg (total op) (back_to_front (fun k => x.value F (update e a k)) _)

end NormalForm.Core.FreeTrips
