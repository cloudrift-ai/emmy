import NormalForm.Core.SampledLoops

/-!
# What the conditions on sampled loops let in, and what they keep out

The trips around a body come innermost first. A buffer has two coordinates here.
-/
namespace NormalForm.Core.SampledLoops
open Code

/-- `A[p, q] * B[r, t]` summed over `m` trips of `k`, for a store at `i` and `j`. The trips are `[k, j, i]`. -/
def product (m : ℕ) (a b : ℤ → ℤ → ℤ → Fin 2 → ℤ) : Code 2 1 :=
  let at_ (f : ℤ → ℤ → ℤ → Fin 2 → ℤ) : Trips → Fin 2 → ℤ | [k, j, i] => f i j k | _ => 0
  .sampled .add (fun _ => 0) (fun _ => m) (.mul (.load 0 (at_ a)) (.load 1 (at_ b)))

/-- A step for each of the two buffers. -/
def by_ (a b : Fin 2 → ℤ) : Step 2 := fun c => if c = 0 then a else b

/-- **A matrix product is as the method asks,** and so is each kernel near to it. So where such a kernel is another one, it has another key. -/
example (m : ℕ) (i j : ℤ) : ∀ x ∈ [product m (fun i _ k => ![i, k]) (fun _ j k => ![k, j]), product m (fun i _ k => ![i, k]) (fun _ j k => ![j, k]),
    product m (fun i _ k => ![i, k + 1]) (fun _ j k => ![k, j]), product m (fun i _ k => ![k, i]) (fun _ j k => ![k, j]),
    product m (fun i _ k => ![i, 11 - k]) (fun _ j k => ![k, j]), product m (fun i j _ => ![i, j]) (fun _ j k => ![k, j])], x.Asked [j, i] := by
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq, product, Asked]
  refine ⟨⟨⟨by_ ![0, 1] ![1, 0], ?_⟩, by simp⟩, ⟨⟨by_ ![0, 1] ![0, 1], ?_⟩, by simp⟩, ⟨⟨by_ ![0, 1] ![1, 0], ?_⟩, by simp⟩,
    ⟨⟨by_ ![1, 0] ![1, 0], ?_⟩, by simp⟩, ⟨⟨by_ ![0, -1] ![1, 0], ?_⟩, by simp⟩, ⟨⟨by_ ![0, 0] ![1, 0], ?_⟩, by simp⟩⟩ <;>
  · intro k _
    constructor <;> funext c <;> fin_cases c <;> simp [by_] <;> ring

/-- And along the two loops of its store. -/
example (m : ℕ) (i j : ℤ) : let x := product m (fun i _ k => ![i, k]) (fun _ j k => ![k, j])
    x.Moved (by_ ![1, 0] 0) [j, i] [j, i + 1] ∧ x.Moved (by_ 0 ![0, 1]) [j, i] [j + 1, i] := by
  simp only [product, Moved]
  refine ⟨⟨trivial, fun k _ => ?_⟩, trivial, fun k _ => ?_⟩ <;> constructor <;> funext c <;> fin_cases c <;> simp [by_] <;> ring

/-- `X[f a b]` summed over `b` inside and `a` outside, both over `m` trips. -/
def one (m : ℕ) (f : ℤ → ℤ → ℤ) : Code 1 2 :=
  .sampled .add (fun _ => 0) (fun _ => m) (.sampled .add (fun _ => 0) (fun _ => m) (.load 0 fun | [b, a] => ![f a b] | _ => 0))
/-- **An index may be a sum of both loops,** -/
example (m : ℕ) (p q r : ℤ) : (one m fun a b => p * a + q * b + r).Asked [] := by
  refine ⟨⟨fun _ => ![p], fun a _ => ⟨rfl, fun b _ => ?_⟩⟩, fun a _ => ⟨⟨fun _ => ![q], fun b _ => ?_⟩, fun _ _ => trivial⟩⟩ <;>
  · funext c; fin_cases c; simp; ring
/-- **and not a product of them:** along `a` the step would be another one at each `b`. -/
example : ¬ (one 9 fun a b => a * b).Asked [] := by
  rintro ⟨⟨s, h⟩, -⟩
  have at0 := congrFun ((h 0 (by decide)).2 0 (by decide)) 0
  have at1 := congrFun ((h 0 (by decide)).2 1 (by decide)) 0
  simp at at0 at1
  omega

/-- **A load that stands still beside one that moves** is by another step: `X[a] * X[0]` is kept out. -/
example : ¬ (Code.sampled .add (fun _ => 0) (fun _ => 9) (.mul (.load 0 fun | [a] => ![a] | _ => 0) (.load 0 fun _ => 0)) : Code 1 1).Asked [] := by
  rintro ⟨⟨s, h⟩, -⟩
  have both := h 0 (by decide)
  have at0 := congrFun both.1 0
  have at1 := congrFun both.2 0
  simp at at0 at1
  omega
/-- `X[a + b] * X[2 * a + b]`: two steps along `a`, and one along `b`. -/
def two : Code 1 0 := .mul (.load 0 fun | [b, a] => ![a + b] | _ => 0) (.load 0 fun | [b, a] => ![2 * a + b] | _ => 0)
/-- **Loads by different steps** are kept out where the loop is sampled, -/
example : ¬ (Code.sampled .add (fun _ => 0) (fun _ => 9) (.sampled .add (fun _ => 0) (fun _ => 9) two) : Code 1 2).Asked [] := by
  rintro ⟨⟨s, h⟩, -⟩
  have both := (h 0 (by decide)).2 0 (by decide)
  have at0 := congrFun both.1 0
  have at1 := congrFun both.2 0
  simp at at0 at1
  omega
/-- **and let in where it runs whole,** though the loop inside is sampled. -/
example : (Code.whole .add (fun _ => 0) (fun _ => 9) (.sampled .add (fun _ => 0) (fun _ => 9) two) : Code 1 1).Asked [] :=
  fun a _ => ⟨⟨fun _ => ![1], fun b _ => by constructor <;> funext c <;> fin_cases c <;> simp <;> ring⟩, fun _ _ => ⟨trivial, trivial⟩⟩

/-- A trip of an outer loop: over the trips of a loop inside that runs whole, the cells that `X[e * t] * X[a + 1 - e * t]` loads, for each buffer with
its own `t`. The `e` are 0 or 1, all of them in turn, and the last makes their sum even, or `odd`. One load of each buffer stands still along `a`. -/
def trip (ts : List ℕ) (odd a : ℕ) : List (List (List ℤ)) :=
  let few := ts.length - 1
  ((List.range (2 ^ few)).map fun c =>
    let e := (List.range few).map fun j => c / 2 ^ j % 2
    ((e ++ [(e.sum + odd) % 2]).zip ts).map fun (e, t) => let p : ℤ := e * t; let q : ℤ := a + 1 - e * t; [min p q, max p q]).mergeSort
/-- **No fixed number of trips more is enough** for a load that stands still beside one that moves. With so many buffers two kernels are alike at so
many trips of 9, the first and the last ones, and at no other. -/
def alike (ts : List ℕ) : List ℕ := (List.range 9).filter fun a => trip ts 0 a = trip ts 1 a
#guard [[1, 2, 8, 9], [1, 2, 3, 8, 9], [1, 2, 3, 7, 8, 9], [1, 2, 3, 4, 7, 8, 9]].map alike =
  [[0, 1, 7, 8], [0, 1, 2, 7, 8], [0, 1, 2, 6, 7, 8], [0, 1, 2, 3, 6, 7, 8]]

end NormalForm.Core.SampledLoops
