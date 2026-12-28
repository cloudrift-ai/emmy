import NormalForm.Core.HashTestsExamples
import NormalForm.Core.HashInputs

/-!
# Runs that pick their numbers

Kernels with a named size and with loaded whole numbers, run at picked numbers, and pairs that one pick tells apart and another does not.
-/

namespace NormalForm.Core.Hash.Inputs

/-- `O[i] = X[e]` for `i` in `0..N`. -/
def along (e : Index → Index → Index) (N : ℕ) : Kernel := kernel [(0, [N])] [(1, [N])] do
  loop N fun i => do emit (.write 1 [i] (← load 0 [e i (.lit N)]))
/-- The same with the loop walked backwards. -/
def back (e : Index → Index → Index) (N : ℕ) : Kernel := kernel [(0, [N])] [(1, [N])] do
  loop N fun j => do let i := .sub (.sub (.lit N) 1) j; emit (.write 1 [i] (← load 0 [e i (.lit N)]))
-- **Two spellings of one kernel with a size,** at the sizes 1, 2, 7 and 8. Another index is another kernel.
#guard [1, 2, 7, 8].all fun N => same (along (fun i N => .sub (.sub N 1) i) N) (back (fun i N => .sub (.sub N 1) i) N)
#guard [1, 2, 7, 8].map (fun N => same (along (fun i N => .sub (.sub N 1) i) N) (along (fun i _ => i) N)) = [true, false, false, false]

-- **Too small a size:** `X[min(i, 5)]` is `X[i]` at size 4 and not at 8.
#guard [4, 8].map (fun N => same (along (fun i _ => .min i 5) N) (along (fun i _ => i) N)) = [true, false]
-- **Above the largest literal is not enough.** `min(N, 5 + 5)` turns at 10, and `min(5 * N, 4 * N + 7 * 5)` at 35. `far` gives both.
#guard [Index.min N (.add 5 5), .min (.mul 5 N) (.add (.mul 4 N) (.mul 7 5))].map (fun e => (line (0, 0) e).map (·.2)) = [some 10, some 35]
-- **And no size is large enough for a remainder.** `N // 4 * 4` is `N` at every multiple of 4, and `min(N % 4, 1)` is 1 at all others.
def size (e : Index) (n : ℤ) : Option ℤ := e.eval [(1, n)]
#guard [5039, 5040, 5041].map (fun n => size (.mul 4 (.div N 4)) n == size N n) = [false, true, false]
#guard [5039, 5040, 5041].map (fun n => size (.min (.mod N 4) 1) n == some 1) = [true, false, true]
-- **A prime is never a whole number of blocks,** so a last block that is cut off shows: four at a time is all of `0..N` at 8 and not at 7.
def blocks (count : ℕ → ℕ) (N : ℕ) : Kernel := kernel [(0, [N])] [(1, [N])] do
  loop (count N) fun q => loop 4 fun r => do let i := .add (.mul 4 q) r; emit (.write 1 [i] (← load 0 [i]))
#guard [8, 7].map (fun N => fp (blocks (· / 4) N) == fp (along (fun i _ => i) N)) = [true, false]
-- **Primes alone are not enough.** All but 2 are odd: `N % 2` is 1, and `(N + 1) // 2 * 2` is `N + 1`. An even size tells them apart.
#guard [430081, 2150399, 430080].map (fun n => size (.mod N 2) n == some 1) = [true, true, false]
#guard [430081, 2150399, 430080].map (fun n => size (.mul 2 (.div (.add N 1) 2)) n == size (.add N 1) n) = [true, true, false]
-- **A size that cannot be:** with the blocks rounded up the kernel stores outside of its buffer at 7. It gives nothing there, and 0 is
-- the fingerprint of nothing. So such a run says nothing, and those at 4 and 8 have to.
#guard [4, 7, 8].map (fun N => fp (blocks (fun N => (N + 3) / 4) N) == 0) = [false, true, false]
-- A small size has to run too: `min(N, 3) - 1` is not 2 at the sizes 1 and 2.
#guard [1, 2, 3, 5040].map (fun n => size (.sub (.min N 3) 1) n == some 2) = [false, false, true, true]
/-- `O[0] = sum of X[0] over 0..n`, and `exp` of the same over `0..m`: no buffer has either size as an extent. -/
def bounds (n m : ℕ) : Kernel := kernel [(0, [1])] [(1, [1])] do
  let a ← reduce .add n fun _ => load 0 [0]; let b ← reduce .add m fun _ => load 0 [0]
  loop 1 fun i => do emit (.write 1 [i] (a + .call .exp b))
-- **Two sizes need two numbers,** and each of the two has to be the larger one in some run: `min(n, m)` is `n` where `n` is smaller.
#guard same (bounds 3 3) ((fun n m => bounds m n) 3 3) ∧ apart (bounds 3 5) ((fun n m => bounds m n) 3 5)
#guard [(3, 5), (5, 3)].map (fun (n, m) => same (bounds (min n m) 2) (bounds n 2)) = [true, false]
-- **A size with no extent gets a label like a buffer:** the fingerprint with its number changed. It names the same size in both spellings.
def labels (K : ℕ → ℕ → Kernel) : ℚ × ℚ := (fp (K 5 3), fp (K 3 5))
#guard labels (fun n m => bounds m n) = (labels bounds).swap ∧ (labels bounds).1 ≠ (labels bounds).2

/-- An index with a loaded whole number in it, here name 0, at the number `n`. -/
def loaded (e : Index) (n : ℤ) : Option ℤ := e.eval [(0, n)]
def draws : List ℤ := [-4097, -4096, -33, -8, -3, -1, 0, 1, 2, 7, 31, 32, 4095]
-- **Digits:** by 1, and by two divisors. A quotient toward zero is another function below 0.
#guard draws.all fun n => loaded (.mod i 1) n = some 0 ∧ loaded (.div i 1) n = some n ∧
  loaded (.div (.div i 4) 8) n = loaded (.div i 32) n ∧ loaded (.div (.div i 2) 3) n = loaded (.div (.div i 3) 2) n
#guard loaded (.div i 4) (-1) = some (-1) ∧ (-1 : ℤ).tdiv 4 = 0
-- **A sum of bytes that wraps,** 200 and 100: half of it is 22 and not 150. It may wrap at any step.
#guard (Index.div (.mod (.add i 100) 256) 2).eval [(0, 200)] = some 22 ∧ (Index.div (.add i 100) 2).eval [(0, 200)] = some 150
#guard draws.all fun n => loaded (.mod (.add (.mod (.add i 100) 256) 200) 256) n = loaded (.mod (.add i 300) 256) n
-- **What a draw misses,** of the 64 pairs from -3 to 4: `i % 2` and `j % 2` agree in half of them, and `i == 3` fails for 7 numbers of 8.
def pool : List ℤ := (List.range 8).map fun n => (n : ℤ) - 3
#guard ((pool.product pool).filter fun (n, m) => n % 2 = m % 2).length = 32 ∧ (pool.filter (· ≠ 3)).length = 7

end NormalForm.Core.Hash.Inputs
