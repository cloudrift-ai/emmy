import NormalForm.Statements

/-!
# Sharing every loop has one result

A step of sharing keeps two things: the nests, and which loops there are, each named by its key and the keys of the loops
around it (`paths`). In a body where every loop is shared these fix it up to order: the first statement of one is found in
the other, and what is inside it and what is after it have the same nests and the same loops again. Where no loop is
empty, the nests alone say which loops there are.
-/

namespace NormalForm

namespace Body

variable {κ α : Type}

/-- The loops of a body, each as its key with the keys of the loops around it ahead of it. -/
def paths : Body κ α → List (List κ)
  | done => []
  | store _ rest => rest.paths
  | loop k inside rest => [k] :: inside.paths.map (k :: ·) ++ rest.paths

/-- The two bodies have the same nests and the same loops. -/
def Alike (F G : Body κ α) : Prop := F.nests.Perm G.nests ∧ ∀ p, p ∈ F.paths ↔ p ∈ G.paths

/-! ### One body and then another -/

@[simp] theorem then_done : ∀ F : Body κ α, F.then_ done = F
  | done => rfl
  | store _ r => by rw [then_, then_done r]
  | loop _ _ r => by rw [then_, then_done r]

@[simp] theorem nests_then (G : Body κ α) : ∀ F : Body κ α, (F.then_ G).nests = F.nests ++ G.nests
  | done => rfl
  | store _ r => by simp [then_, nests, nests_then G r]
  | loop _ _ r => by simp [then_, nests, nests_then G r]

@[simp] theorem paths_then (G : Body κ α) : ∀ F : Body κ α, (F.then_ G).paths = F.paths ++ G.paths
  | done => rfl
  | store _ r => by simp [then_, paths, paths_then G r]
  | loop _ _ r => by simp [then_, paths, paths_then G r]

@[simp] theorem keys_then (G : Body κ α) : ∀ F : Body κ α, (F.then_ G).keys = F.keys ++ G.keys
  | done => rfl
  | store _ r => by simp [then_, keys, keys_then G r]
  | loop _ _ r => by simp [then_, keys, keys_then G r]

@[simp] theorem loops_then (G : Body κ α) : ∀ F : Body κ α, (F.then_ G).loops = F.loops + G.loops
  | done => by simp [then_, loops]
  | store _ r => by simp [then_, loops, loops_then G r]
  | loop _ _ r => by simp only [then_, loops, loops_then G r]; omega

theorem shared_then (G : Body κ α) :
    ∀ F : Body κ α, (F.then_ G).Shared ↔ F.Shared ∧ G.Shared ∧ ∀ k ∈ F.keys, k ∉ G.keys
  | done => by simp [then_, Shared, keys]
  | store _ r => by simp [then_, Shared, keys, shared_then G r]
  | loop _ _ r => by simp [then_, Shared, keys, shared_then G r]; tauto

theorem noEmptyLoop_then (G : Body κ α) :
    ∀ F : Body κ α, (F.then_ G).NoEmptyLoop ↔ F.NoEmptyLoop ∧ G.NoEmptyLoop
  | done => by simp [then_, NoEmptyLoop]
  | store _ r => by simp [then_, NoEmptyLoop, noEmptyLoop_then G r]
  | loop _ _ r => by simp [then_, NoEmptyLoop, noEmptyLoop_then G r, and_assoc]

/-! ### The loops of a body -/

theorem nil_not_mem_paths : ∀ F : Body κ α, [] ∉ F.paths
  | done => by simp [paths]
  | store _ r => nil_not_mem_paths r
  | loop _ _ r => by simp [paths, nil_not_mem_paths r]

/-- The first key of a loop's path is that of a loop directly in the body. -/
theorem key_of_path {k : κ} {p : List κ} : ∀ {F : Body κ α}, k :: p ∈ F.paths → k ∈ F.keys
  | store _ r, h => key_of_path (F := r) h
  | loop _ _ r, h => by
    simp only [paths, List.cons_append, List.mem_cons, List.mem_append, List.mem_map, List.cons.injEq] at h
    rcases h with h | ⟨_, _, h⟩ | h
    · exact List.mem_cons.2 (.inl h.1)
    · exact List.mem_cons.2 (.inl h.1.symm)
    · exact List.mem_cons_of_mem _ (key_of_path h)

theorem mem_keys {k : κ} : ∀ {F : Body κ α}, k ∈ F.keys ↔ [k] ∈ F.paths
  | done => by simp [keys, paths]
  | store _ r => mem_keys (F := r)
  | loop _ b r => by simp [keys, paths, mem_keys (F := r), nil_not_mem_paths b]

/-- So is the first key of a nest. -/
theorem key_of_nest {k : κ} {p : List κ} {a : α} : ∀ {F : Body κ α}, (k :: p, a) ∈ F.nests → k ∈ F.keys
  | store _ r, h => key_of_nest (F := r) (by simpa [nests] using h)
  | loop _ _ r, h => by
    simp only [nests, List.mem_append, List.mem_map, Prod.mk.injEq, List.cons.injEq] at h
    rcases h with ⟨_, _, h⟩ | h
    · exact List.mem_cons.2 (.inl h.1.1.symm)
    · exact List.mem_cons_of_mem _ (key_of_nest h)

/-- A body with no empty loop and no nest has no statement. -/
theorem eq_done : ∀ {F : Body κ α}, F.NoEmptyLoop → F.nests = [] → F = done
  | done, _, _ => rfl
  | loop _ b _, h, e => absurd (eq_done h.2.1 (by simp_all [nests])) h.1

/-- Where no loop is empty, the loops are those of the nests: the first loops of a nest, one or more. -/
theorem mem_paths : ∀ {F : Body κ α}, F.NoEmptyLoop → ∀ p, p ∈ F.paths ↔ p ≠ [] ∧ ∃ n ∈ F.nests, p <+: n.1
  | done, _, p => by simp [paths, nests]
  | store a r, h, p => by
    have := mem_paths (F := r) h p
    simp only [paths, nests, List.mem_cons, exists_eq_or_imp, List.prefix_nil, this]
    exact and_congr_right fun hp => by simp [hp]
  | loop k b r, h, [] => by simp [nil_not_mem_paths]
  | loop k b r, h, j :: p => by
    have inner := mem_paths h.2.1 p
    have after := mem_paths h.2.2 (j :: p)
    obtain ⟨n, hn⟩ := List.exists_mem_of_ne_nil _ fun e => h.1 (eq_done h.2.1 e)
    simp only [paths, nests, List.cons_append, List.mem_cons, List.mem_append, List.mem_map, List.cons.injEq, after,
      ne_eq, reduceCtorEq, not_false_eq_true, true_and, or_and_right, exists_or, exists_exists_and_eq_and,
      List.cons_prefix_cons]
    constructor
    · rintro (⟨rfl, rfl⟩ | ⟨q, hq, rfl, rfl⟩ | h)
      · exact .inl ⟨n, hn, rfl, List.nil_prefix⟩
      · obtain ⟨_, m, hm, hp⟩ := inner.1 hq
        exact .inl ⟨m, hm, rfl, hp⟩
      · exact .inr h
    · rintro (⟨m, hm, rfl, hp⟩ | h)
      · rcases eq_or_ne p [] with rfl | hne
        · exact .inl ⟨rfl, rfl⟩
        · exact .inr (.inl ⟨p, inner.2 ⟨hne, m, hm, hp⟩, rfl, rfl⟩)
      · exact .inr (.inr h)

/-! ### Another order of the statements -/

theorem Alike.symm {F G : Body κ α} (h : F.Alike G) : G.Alike F := ⟨h.1.symm, fun p => (h.2 p).symm⟩

theorem Alike.trans {F G H : Body κ α} (h : F.Alike G) (h' : G.Alike H) : F.Alike H :=
  ⟨h.1.trans h'.1, fun p => (h.2 p).trans (h'.2 p)⟩

theorem Alike.keys {F G : Body κ α} (h : F.Alike G) (k : κ) : k ∈ F.keys ↔ k ∈ G.keys := by
  rw [mem_keys, mem_keys, h.2]

theorem Reordered.symm {F G : Body κ α} (h : F.Reordered G) : G.Reordered F := by
  induction h with
  | refl F => exact .refl F
  | trans _ _ h h' => exact h'.trans h
  | swap F G => exact .swap G F
  | store a _ h => exact .store a h
  | loop k _ _ h h' => exact .loop k h h'

theorem Reordered.alike {F G : Body κ α} (h : F.Reordered G) : F.Alike G := by
  induction h with
  | refl F => exact ⟨.refl _, fun _ => .rfl⟩
  | trans _ _ h h' => exact h.trans h'
  | swap F G => exact ⟨by simpa using List.perm_append_comm, fun p => by simp [or_comm]⟩
  | store a _ h => exact ⟨h.1.cons _, h.2⟩
  | loop k _ _ h h' => exact ⟨(h.1.map _).append h'.1, fun p => by simp [paths, h.2, h'.2]⟩

theorem Reordered.shared {F G : Body κ α} (h : F.Reordered G) : F.Shared ↔ G.Shared := by
  induction h with
  | refl F => rfl
  | trans _ _ h h' => exact h.trans h'
  | swap F G =>
    rw [shared_then, shared_then]
    exact ⟨fun ⟨f, g, h⟩ => ⟨g, f, fun k hg hf => h k hf hg⟩, fun ⟨g, f, h⟩ => ⟨f, g, fun k hf hg => h k hg hf⟩⟩
  | store a _ h => exact h
  | loop k _ r h h' => simp only [Shared, h, h', r.alike.keys]

/-- A store of the body can stand first. -/
theorem store_first {a : α} : ∀ {F : Body κ α}, ([], a) ∈ F.nests → ∃ r, F.Reordered (store a r)
  | store b r, h => by
    rcases List.mem_cons.1 h with h | h
    · cases h; exact ⟨r, .refl _⟩
    · obtain ⟨r', h⟩ := store_first h
      exact ⟨_, (Reordered.store b h).trans (.swap (store b done) (store a r'))⟩
  | loop k b r, h => by
    obtain ⟨r', h⟩ := store_first (F := r) (by simpa [nests] using h)
    exact ⟨_, (Reordered.loop k (.refl b) h).trans (.swap (loop k b done) (store a r'))⟩

/-- A loop of the body can stand first. -/
theorem loop_first {k : κ} : ∀ {F : Body κ α}, k ∈ F.keys → ∃ b r, F.Reordered (loop k b r)
  | store a r, h => by
    obtain ⟨b, r', h⟩ := loop_first (F := r) h
    exact ⟨b, _, (Reordered.store a h).trans (.swap (store a done) (loop k b r'))⟩
  | loop j c r, h => by
    rcases List.mem_cons.1 h with rfl | h
    · exact ⟨c, r, .refl _⟩
    · obtain ⟨b, r', h⟩ := loop_first h
      exact ⟨b, _, (Reordered.loop j (.refl c) h).trans (.swap (loop j c done) (loop k b r'))⟩

/-! ### What two alike bodies hold -/

theorem alike_of_store {a : α} {F G : Body κ α} (h : (store a F).Alike (store a G)) : F.Alike G :=
  ⟨h.1.cons_inv, h.2⟩

/-- Two lists split by one test are the same up to order part by part. -/
theorem perm_parts {β : Type} (p : β → Prop) {A B C D : List β} (h : (A ++ B).Perm (C ++ D)) (a : ∀ x ∈ A, p x)
    (b : ∀ x ∈ B, ¬ p x) (c : ∀ x ∈ C, p x) (d : ∀ x ∈ D, ¬ p x) : A.Perm C ∧ B.Perm D := by
  classical
  have yes := h.filter (fun x => decide (p x))
  have no := h.filter (fun x => !decide (p x))
  have all {L : List β} {q : β → Bool} (h : ∀ x ∈ L, q x = true) : L.filter q = L := List.filter_eq_self.2 h
  have none {L : List β} {q : β → Bool} (h : ∀ x ∈ L, ¬ q x = true) : L.filter q = [] := List.filter_eq_nil_iff.2 h
  simp only [List.filter_append] at yes no
  rw [all (L := A) (by simpa using a), all (L := C) (by simpa using c), none (L := B) (by simpa using b),
    none (L := D) (by simpa using d), List.append_nil, List.append_nil] at yes
  rw [all (L := B) (by simpa using b), all (L := D) (by simpa using d), none (L := A) (by simpa using a),
    none (L := C) (by simpa using c)] at no
  exact ⟨yes, no⟩

/-- A path of `loop k b r` is that loop, one inside it, or one after it. The last kind does not start with `k`. -/
theorem loops_of_loop {k : κ} {b r c s : Body κ α} (hr : k ∉ r.keys)
    (h : ∀ p, p ∈ (loop k b r).paths → p ∈ (loop k c s).paths) :
    (∀ p ∈ b.paths, k ∉ s.keys → p ∈ c.paths) ∧ ∀ p ∈ r.paths, p ∈ s.paths := by
  simp only [paths, List.cons_append, List.mem_cons, List.mem_append, List.mem_map] at h
  constructor
  · intro p hp hs
    rcases h (k :: p) (.inr (.inl ⟨p, hp, rfl⟩)) with h | ⟨q, hq, h⟩ | h
    · cases h; exact absurd hp (nil_not_mem_paths b)
    · cases h; exact hq
    · exact absurd (key_of_path h) hs
  · intro p hp
    rcases h p (.inr (.inr hp)) with rfl | ⟨q, _, rfl⟩ | h
    · exact absurd (key_of_path hp) hr
    · exact absurd (key_of_path hp) hr
    · exact h

theorem alike_of_loop {k : κ} {b r c s : Body κ α} (hr : k ∉ r.keys) (hs : k ∉ s.keys)
    (h : (loop k b r).Alike (loop k c s)) : b.Alike c ∧ r.Alike s := by
  have other {F : Body κ α} (hF : k ∉ F.keys) : ∀ n ∈ F.nests, ¬ n.1.head? = some k := by
    rintro ⟨_ | ⟨j, p⟩, a⟩ hn e
    · simp at e
    · cases e; exact hF (key_of_nest hn)
  have same (F : Body κ α) : ∀ n ∈ F.nests.map fun n => (k :: n.1, n.2), n.1.head? = some k := by simp
  obtain ⟨inner, after⟩ := perm_parts (fun n => n.1.head? = some k) h.1 (same b) (other hr) (same c) (other hs)
  have there := loops_of_loop hr fun p => (h.2 p).1
  have back := loops_of_loop hs fun p => (h.2 p).2
  refine ⟨⟨(List.map_perm_map_iff ?_).1 inner, fun p => ⟨fun hp => there.1 p hp hs, fun hp => back.1 p hp hr⟩⟩,
    after, fun p => ⟨there.2 p, back.2 p⟩⟩
  rintro ⟨_, _⟩ ⟨_, _⟩ e
  simpa using e

/-- Where every loop is shared, the nests and the loops fix the body up to order. -/
theorem reordered_of_alike : ∀ {F G : Body κ α}, F.Shared → G.Shared → F.Alike G → F.Reordered G
  | done, done, _, _, _ => .refl _
  | done, store _ _, _, _, h => by simpa [nests] using h.1.length_eq
  | done, loop k _ _, _, _, h => by simpa [paths] using h.2 [k]
  | store a r, G, hF, hG, h => by
    obtain ⟨s, e⟩ := store_first (h.1.mem_iff.1 List.mem_cons_self)
    have rest : r.Alike s := alike_of_store (h.trans e.alike)
    exact (Reordered.store a (reordered_of_alike (F := r) (G := s) hF (e.shared.1 hG) rest)).trans e.symm
  | loop k b r, G, hF, hG, h => by
    obtain ⟨c, s, e⟩ := loop_first ((h.keys k).1 List.mem_cons_self)
    have hG := e.shared.1 hG
    obtain ⟨inner, after⟩ := alike_of_loop hF.1 hG.1 (h.trans e.alike)
    exact (Reordered.loop k (reordered_of_alike hF.2.1 hG.2.1 inner) (reordered_of_alike hF.2.2 hG.2.2 after)).trans
      e.symm

/-! ### Merging -/

theorem Merge.alike {F G : Body κ α} (h : F.Merge G) : F.Alike G := by
  induction h with
  | here k F between G rest =>
    refine ⟨?_, fun p => by
      simp only [paths, paths_then, List.map_append, List.cons_append, List.mem_cons, List.mem_append]
      tauto⟩
    simp only [nests, nests_then, List.map_append, List.append_assoc]
    refine .append_left _ ?_
    rw [← List.append_assoc, ← List.append_assoc]
    exact List.perm_append_comm.append_right _
  | afterStore a _ h => exact ⟨h.1.cons _, h.2⟩
  | afterLoop k b _ h => exact ⟨h.1.append_left _, fun p => by simp [paths, h.2]⟩
  | inside k r _ h => exact ⟨(h.1.map _).append_right _, fun p => by simp [paths, h.2]⟩

theorem Merges.alike {F G : Body κ α} (h : F.Merges G) : F.Alike G := by
  induction h with
  | refl => exact (Reordered.refl F).alike
  | tail _ h h' => exact h'.trans h.alike

theorem Merge.noEmptyLoop {F G : Body κ α} (h : F.Merge G) : F.NoEmptyLoop → G.NoEmptyLoop := by
  induction h with
  | here k F between G rest =>
    simp only [NoEmptyLoop, noEmptyLoop_then]
    rintro ⟨hF, hF', hb, _, hG', hr⟩
    exact ⟨by cases F <;> simp_all [then_], ⟨hF', hG'⟩, hb, hr⟩
  | afterStore a _ h => exact h
  | afterLoop k b _ h => exact fun ⟨hb, hb', hF⟩ => ⟨hb, hb', h hF⟩
  | inside k r m h => exact fun ⟨_, hF, hr⟩ => ⟨by cases m <;> simp, h hF, hr⟩

theorem Merges.noEmptyLoop {F G : Body κ α} (h : F.Merges G) (hF : F.NoEmptyLoop) : G.NoEmptyLoop := by
  induction h with
  | refl => exact hF
  | tail _ m h => exact m.noEmptyLoop h

/-- The body up to its loop with the key `k`, and what is after that loop. -/
theorem split_at {k : κ} : ∀ {F : Body κ α}, k ∈ F.keys → ∃ (A b r : Body κ α), F = A.then_ (loop k b r)
  | store a r, h => by
    obtain ⟨A, b, r', rfl⟩ := split_at (F := r) h
    exact ⟨store a A, b, r', rfl⟩
  | loop j c r, h => by
    rcases List.mem_cons.1 h with rfl | h
    · exact ⟨done, c, r, rfl⟩
    · obtain ⟨A, b, r', rfl⟩ := split_at h
      exact ⟨loop j c A, b, r', rfl⟩

theorem shared_of_no_merge : ∀ {F : Body κ α}, (¬ ∃ G, F.Merge G) → F.Shared
  | done, _ => trivial
  | store a r, h => shared_of_no_merge (F := r) fun ⟨_, m⟩ => h ⟨_, .afterStore a m⟩
  | loop k b r, h =>
    ⟨fun hk => by obtain ⟨A, c, s, rfl⟩ := split_at hk; exact h ⟨_, .here k b A c s⟩,
      shared_of_no_merge fun ⟨_, m⟩ => h ⟨_, .inside k r m⟩, shared_of_no_merge fun ⟨_, m⟩ => h ⟨_, .afterLoop k b m⟩⟩

theorem Merge.not_shared {F G : Body κ α} (h : F.Merge G) : ¬ F.Shared := by
  induction h with
  | here k F between G rest => simp [Shared, keys]
  | afterStore a _ h => exact h
  | afterLoop k b _ h => exact fun s => h s.2.2
  | inside k r _ h => exact fun s => h s.2.1

end Body

open Body

/-- Each nest in loops of its own. -/
def apart {κ α : Type} : List (List κ × α) → Body κ α
  | [] => done
  | (keys, a) :: rest => (keys.foldr (fun k F => loop k F done) (store a done)).then_ (apart rest)

theorem nests_apart {κ α : Type} : ∀ N : List (List κ × α), (apart N).nests = N
  | [] => rfl
  | (keys, a) :: N => by
    have : ∀ keys : List κ, (keys.foldr (fun k F => loop k F done) (store a done)).nests = [(keys, a)] := fun keys => by
      induction keys with
      | nil => rfl
      | cons k keys h => simp [nests, h]
    rw [apart, nests_then, this, nests_apart N, List.singleton_append]

theorem noEmptyLoop_apart {κ α : Type} : ∀ N : List (List κ × α), (apart N).NoEmptyLoop
  | [] => trivial
  | (keys, a) :: N => by
    refine (noEmptyLoop_then _ _).2 ⟨?_, noEmptyLoop_apart N⟩
    induction keys with
    | nil => trivial
    | cons k keys h => exact ⟨by cases keys <;> simp, h, trivial⟩

/-! ### The theorems -/

theorem merge_nests : Statement.merge_nests := fun _ _ _ _ h => h.alike.1

theorem merge_loops : Statement.merge_loops := fun _ _ _ _ h => by
  induction h <;> simp only [loops, loops_then] at * <;> omega

theorem merge_done : Statement.merge_done := fun _ _ _ => ⟨fun h ⟨_, m⟩ => m.not_shared h, shared_of_no_merge⟩

theorem merge_reaches {κ α : Type} (F : Body κ α) : ∃ G, F.Merges G ∧ G.Shared := by
  by_cases h : ∃ G, F.Merge G
  · obtain ⟨G, m⟩ := h
    have := merge_loops _ _ _ _ m
    obtain ⟨H, hG, hH⟩ := merge_reaches G
    exact ⟨H, .head m hG, hH⟩
  · exact ⟨F, .refl, shared_of_no_merge h⟩
termination_by F.loops

theorem merge_one_result : Statement.merge_one_result := fun _ _ F =>
  ⟨merge_reaches F, fun _ _ hG hH sG sH => reordered_of_alike sG sH (hG.alike.symm.trans hH.alike)⟩

theorem shared_unique : Statement.shared_unique := fun _ _ F G sF sG eF eG =>
  ⟨fun h => reordered_of_alike sF sG ⟨h, fun p => by simp only [mem_paths eF, mem_paths eG, h.mem_iff]⟩,
    fun h => h.alike.1⟩

theorem shared_exists : Statement.shared_exists := fun _ _ N => by
  obtain ⟨G, m, s⟩ := merge_reaches (apart N)
  exact ⟨G, s, m.noEmptyLoop (noEmptyLoop_apart N), by simpa [nests_apart] using m.alike.1.symm⟩

theorem relation_two_results : Statement.relation_two_results := by
  intro ν alike refl symm a b c ab bc ac
  have ne : a ≠ b := by rintro rfl; exact ac bc
  have ne' : a ≠ c := by rintro rfl; exact ac (refl a)
  simp [NothingLeftToShare, refl, ab, bc, ac, symm _ _ ab, symm _ _ bc, ne, ne.symm, ne']

end NormalForm
