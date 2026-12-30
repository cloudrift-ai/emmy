import Mathlib.Tactic.NormNum.Prime

/-!
# The list of sizes that tests a program

No key reads this list: a named size is free in a key (`Core/FreeKernel`). Two kernels with one key have to agree in each of these runs.
A run gives each named size a number (`Core/HashInputs`), and the list is one for all kernels. The place of a number is
that of the size in the order of the labels. "Which numbers" in `ARCHITECTURE.md` says why each kind is there, and each theorem
below is one of its rules. A program reads the list from `proofs/sizes.json`.
-/
namespace NormalForm.Core.Sizes

inductive Kind | small | multiple | twoMoreThanFour | prime | middle | equal
  deriving DecidableEq

/-- `2 ^ 12 * 3 * 5 * 7`: every block of a size that divides it is whole at a multiple of it. -/
def block : ℕ := 430080

def runs : List (Kind × List ℕ) := [
  (.small, [1, 2, 3, 1, 2, 3]),
  (.small, [2, 3, 1, 2, 3, 1]),
  (.small, [3, 1, 2, 3, 1, 2]),
  (.multiple, [4730880, 5591040, 7311360, 8171520, 9891840, 12472320]),
  (.multiple, [12472320, 9891840, 8171520, 7311360, 5591040, 4730880]),
  (.twoMoreThanFour, [1000018, 1000058, 1000082, 1000114, 1000138, 1000166]),
  (.prime, [430081, 1720321, 2150399, 3870719, 3870721, 4300801]),
  (.prime, [4300801, 8171519, 3870719, 5591041, 1720321, 5160959]),
  (.prime, [5160959, 1720321, 5591041, 3870719, 8171519, 4300801]),
  (.prime, [5591039, 5160959, 4300801, 3870721, 3870719, 2150399]),
  (.prime, [5591041, 7741441, 8171519, 10321919, 430081, 1720321]),
  (.prime, [7741441, 2150399, 5591039, 430081, 4300801, 8171519]),
  (.middle, [67, 71, 73, 79, 83, 89]),
  (.middle, [1024, 1028, 1036, 1040, 1048, 1052]),
  (.middle, [16381, 16411, 16417, 16421, 16427, 16433]),
  (.equal, [430081, 430081, 430081, 430081, 430081, 430081])]

def places : List ℕ := List.range 6
/-- The runs of a kind. -/
def of (k : Kind) : List (List ℕ) := (runs.filter (·.1 = k)).map Prod.snd
/-- The runs that give each size a number of its own. -/
def differing : List (List ℕ) := (runs.filter fun r => r.1 ≠ .small ∧ r.1 ≠ .equal).map Prod.snd

/-- Sixteen runs, no two alike, each with a number for six sizes. -/
theorem sixteen : runs.length = 16 ∧ (runs.map Prod.snd).Nodup ∧ ∀ r ∈ runs, r.2.length = 6 := by decide
/-- The small runs give every place 1, 2 and 3. -/
theorem small : ∀ i ∈ places, ∀ n ∈ [1, 2, 3], ∃ v ∈ of .small, v[i]? = some n := by decide
/-- Two runs have multiples of the block. -/
theorem multiple : (of .multiple).length = 2 ∧ ∀ v ∈ of .multiple, ∀ n ∈ v, n % block = 0 := by decide
/-- One run has sizes that are 2 more than a multiple of 4. -/
theorem two_more : (of .twoMoreThanFour).length = 1 ∧ ∀ v ∈ of .twoMoreThanFour, ∀ n ∈ v, n % 4 = 2 := by decide
/-- Six runs have large primes. -/
theorem primes : (of .prime).length = 6 ∧ ∀ v ∈ of .prime, ∀ n ∈ v, n.Prime := by
  have all : ∀ n ∈ [430081, 1720321, 2150399, 3870719, 3870721, 4300801, 5160959, 5591039, 5591041, 7741441, 8171519, 10321919],
      n.Prime := by simp only [List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]; norm_num
  have sub : ∀ v ∈ of .prime, ∀ n ∈ v, n ∈ [430081, 1720321, 2150399, 3870719, 3870721, 4300801, 5160959, 5591039, 5591041,
      7741441, 8171519, 10321919] := by decide
  exact ⟨by decide, fun v hv n hn => all n (sub v hv n hn)⟩
/-- Each large prime is 1 more or 1 less than a multiple of the block, and every place meets both. -/
theorem beside : (∀ v ∈ of .prime, ∀ n ∈ v, n % block = 1 ∨ n % block = block - 1) ∧
    ∀ i ∈ places, ∀ r ∈ [1, block - 1], ∃ v ∈ of .prime, v[i]?.map (· % block) = some r := by decide
/-- Three runs have sizes in the middle. In one of them each is a multiple of 4 and none of 3, as in no other run. In the other two
each is a prime. -/
theorem middle : (of .middle).map (·.head?) = [some 67, some 1024, some 16381] ∧
    ∀ v ∈ of .middle, (∀ n ∈ v, n % 4 = 0 ∧ n % 3 ≠ 0) ∨ ∀ n ∈ v, n.Prime := by
  refine ⟨by decide, ?_⟩
  have all : ∀ n ∈ [67, 71, 73, 79, 83, 89, 16381, 16411, 16417, 16421, 16427, 16433], n.Prime := by
    simp only [List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]; norm_num
  have sub : ∀ v ∈ of .middle, (∀ n ∈ v, n % 4 = 0 ∧ n % 3 ≠ 0) ∨
      ∀ n ∈ v, n ∈ [67, 71, 73, 79, 83, 89, 16381, 16411, 16417, 16421, 16427, 16433] := by decide
  exact fun v hv => (sub v hv).imp_right fun h n hn => all n (h n hn)
/-- One run gives all sizes one number, which is large. -/
theorem equal : of .equal = [List.replicate 6 (block + 1)] := by decide
/-- In every other run past the small ones no number divides another, so no two are equal. -/
theorem no_multiple : ∀ v ∈ differing, ∀ i ∈ places, ∀ j ∈ places, i ≠ j → v.getD i 0 % v.getD j 0 ≠ 0 := by decide
/-- Of two places each has the larger number in some run. -/
theorem each_larger : ∀ i ∈ places, ∀ j ∈ places, i ≠ j → ∃ v ∈ differing, v.getD j 0 < v.getD i 0 := by decide

/-! ### The file -/

def Kind.name : Kind → String
  | .small => "small" | .multiple => "multiple" | .twoMoreThanFour => "2 mod 4" | .prime => "prime"
  | .middle => "middle" | .equal => "equal"
def file : String :=
  "[\n" ++ ",\n".intercalate (runs.map fun (k, v) => s!"  \{\"kind\": \"{k.name}\", \"sizes\": {v}}") ++ "\n]\n"

end NormalForm.Core.Sizes
