import NormalForm.OneToOne
import NormalForm.Pieces
import NormalForm.Tied

/-!
# Repeated work, ties and shared loops of a bent place, piece by piece

A trip of the whole is a trip of one piece with the same cell (`bent_trips`), so what is asked of all trips, or of two of
them, is asked of the pieces. A tie to a piece counts the trips from the first one of the piece, and `ownStart` writes it
in the coordinates of the whole.
-/

namespace NormalForm

variable {n k m : ℕ}

open Place

/-- A trip of the whole, as a trip of its piece. -/
theorem in_piece {B : Bent n m} {cut : Fin n → List ℕ} (h : B.Cut cut) {x : Fin n → ℤ} (hx : x ∈ B.trips) :
    ∃ p ∈ piecesOf cut, x - first p ∈ (B.piece p).trips ∧ (B.piece p).cell (x - first p) = B.cell x := by
  obtain ⟨p, ⟨hp, hp'⟩, -⟩ := (bent_trips n m B cut h).1 x hx
  exact ⟨p, hp, hp', by rw [← ((bent_trips n m B cut h).2 p hp _ hp').2, sub_add_cancel]⟩

/-! ### The tie -/

theorem bent_tie : Statement.bent_tie := by
  intro n k m W R cut hW h
  have tie {p} (hp : p ∈ piecesOf cut) := tie_exists n k m W (R.piece p) hW fun j => piece_pos (h j).pos (mem_pieces.1 hp j)
  constructor
  · intro loads p hp
    refine (tie hp).1 fun y hy => ?_
    obtain ⟨hy', e⟩ := (bent_trips k m R cut h).2 p hp y hy
    exact e ▸ loads _ hy'
  · intro ties y hy
    obtain ⟨p, hp, hy', e⟩ := in_piece h hy
    exact e ▸ (tie hp).2 (ties p hp) _ hy'

/-- The tie of a piece, at a trip in the coordinates of the whole. -/
theorem writerTrip_own (M : Fin n → Fin k → ℤ) (c : Fin n → ℤ) (p : Fin k → ℕ × ℕ) (y : Fin k → ℤ) :
    writerTrip M (ownStart M c p) y = writerTrip M c (y - first p) := by
  funext i
  simp only [writerTrip, ownStart, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib]
  ring

theorem bent_tie_trip : Statement.bent_tie_trip := by
  intro n k m W R cut hW h p hp M c tied y hy
  obtain ⟨inside, e⟩ := tied _ hy
  have := ((bent_trips k m R cut h).2 p hp _ hy).2
  rw [sub_add_cancel] at this
  rw [writerTrip_own, this]
  exact ⟨inside, fun x hx => ⟨fun e' => place_injective n m W hW hx inside (e'.trans e.symm), fun e' => e' ▸ e⟩⟩

/-! ### Dependences and shared loops -/

theorem mem_dependences {W : Place n m} {R : Place k m} {s : Trip × Trip} : s ∈ W.dependences R ↔
    ∃ x ∈ W.trips, ∃ y ∈ R.trips, W.cell x = R.cell y ∧ s = (List.ofFn x, List.ofFn y) := by
  simp only [Place.dependences, List.mem_map, Finset.mem_toList, Finset.mem_filter, Finset.mem_product, Prod.exists]
  exact ⟨fun ⟨x, y, ⟨⟨hx, hy⟩, e⟩, h⟩ => ⟨x, hx, y, hy, e, h.symm⟩, fun ⟨x, hx, y, hy, e, h⟩ => ⟨x, y, ⟨⟨hx, hy⟩, e⟩, h.symm⟩⟩

theorem zip_first (y : Fin k → ℤ) (p : Fin k → ℕ × ℕ) :
    List.zipWith (· + ·) (List.ofFn y) (List.ofFn (first p)) = List.ofFn (y + first p) :=
  List.ext_getElem (by simp) (by simp)

theorem mem_pieceDependences {W : Place n m} {R : Bent k m} {p : Fin k → ℕ × ℕ} {s : Trip × Trip} :
    s ∈ Bent.pieceDependences W R p ↔ ∃ x ∈ W.trips, ∃ y, y - first p ∈ (R.piece p).trips ∧
      W.cell x = (R.piece p).cell (y - first p) ∧ s = (List.ofFn x, List.ofFn y) := by
  simp only [Bent.pieceDependences, List.mem_map, mem_dependences]
  constructor
  · rintro ⟨_, ⟨x, hx, y, hy, e, rfl⟩, rfl⟩
    exact ⟨x, hx, y + first p, by rwa [add_sub_cancel_right], by rwa [add_sub_cancel_right], by rw [← zip_first]⟩
  · rintro ⟨x, hx, y, hy, e, rfl⟩
    exact ⟨_, ⟨x, hx, _, hy, e, rfl⟩, by rw [zip_first, sub_add_cancel]⟩

theorem bent_dependences : Statement.bent_dependences := by
  intro n k m W R cut h s
  simp only [mem_pieceDependences]
  simp only [Bent.dependences, List.mem_map, Finset.mem_toList, Finset.mem_filter, Finset.mem_product, Prod.exists]
  constructor
  · rintro ⟨x, y, ⟨⟨hx, hy⟩, e⟩, rfl⟩
    obtain ⟨p, hp, hy', e'⟩ := in_piece h hy
    exact ⟨p, hp, x, hx, y, hy', e.trans e'.symm, rfl⟩
  · rintro ⟨p, hp, x, hx, y, hy, e, rfl⟩
    obtain ⟨hy', e'⟩ := (bent_trips k m R cut h).2 p hp _ hy
    rw [sub_add_cancel] at hy' e'
    exact ⟨x, y, ⟨⟨hx, hy'⟩, e.trans e'.symm⟩, rfl⟩

theorem bent_share : Statement.bent_share := by
  intro n k m W R cut h d
  simp only [LegalToShare, bent_dependences n k m W R cut h]
  exact ⟨fun legal p hp s hs => legal s ⟨p, hp, hs⟩, fun legal s ⟨p, hp, hs⟩ => legal p hp s hs⟩

theorem piece_dependences : Statement.piece_dependences := by
  intro n k m W R p M c hW solves s
  simp only [Bent.pieceDependences, List.mem_map, tie_dependences n k m W (R.piece p) M c hW solves]
  constructor
  · rintro ⟨_, ⟨y, hy, hx, rfl⟩, rfl⟩
    exact ⟨y + first p, by rwa [add_sub_cancel_right], by rwa [writerTrip_own, add_sub_cancel_right], by
      rw [writerTrip_own, add_sub_cancel_right, ← zip_first]⟩
  · rintro ⟨y, hy, hx, rfl⟩
    rw [writerTrip_own] at hx ⊢
    exact ⟨_, ⟨_, hy, hx, rfl⟩, by rw [zip_first, sub_add_cancel]⟩

theorem piece_share_back : Statement.piece_share_back := by
  intro n k m W R p M c hW solves d hn hk back s hs
  obtain ⟨y, hy, -, rfl⟩ := (piece_dependences n k m W R p M c hW solves s).1 hs
  refine take_le d _ _ (by simpa using hn) (by simpa using hk) fun i hi => ?_
  obtain ⟨a, ha, e⟩ := back ⟨i, hi⟩
  have := e y hy
  simp only [Fin.castLE_mk] at this
  simp only [List.getElem_ofFn, this]
  omega

theorem bent_share_ahead : Statement.bent_share_ahead := by
  intro n k m W R cut hW h p hp M c solves y hy hx ahead legal
  have := legal _ ((bent_dependences _ _ m W R cut h _).2
    ⟨p, hp, (piece_dependences _ _ m W R p M c hW solves _).2 ⟨y, hy, hx, rfl⟩⟩)
  simp only [List.ofFn_succ, List.take_succ_cons, List.take_zero] at this
  exact this.not_gt (List.cons_lt_cons_iff.2 (.inl ahead))

end NormalForm
