# Can a compiler find a secretly associative reduction by itself?

Some computations are two loops, where the second loop reads what the first one found. Written so, they need two
passes over the data. A few of them are *secretly associative*: with the right state for a chunk of the items, one
pass does both loops, and the chunks can be joined in any order. A softmax, attention and a variance are such. The
compiler knows them by recipes that a person wrote. The question of this report: **can it derive them from what its
operations do, with no recipe?** This is research. Nothing in the compiler changes.

**The answer.** In principle yes, for a class with a clear edge. It is the class where the summand of the second loop
is a *finite sum of products*, each product one factor of the item and one factor of what the first loop found.

- From such a sum, one construction writes down the one pass. It gives all three, and this is proved.
- Finding the sum in a written summand is one walk over the expression. This is argued, and no program was written.
- The stable form does not come for free. It takes three conditions, and for the variance somebody has to say that the
  literal in `S / 4096` is a count.
- For softmax and attention a derivation was published before. For the variance and its kin I found no published rule.

Each claim has a mark:

| Mark | It means |
| --- | --- |
| **PROVED** | In Lean, in `NormalForm/Core/Shift`, `ShiftRecipes` or `ShiftLimits`. The name is given |
| **ARGUED** | By hand here, and not proved |
| **CHECKED** | A script ran it on random rationals and found no fault |
| **MEASURED** | A script ran it at f32 against f64 |
| **READ** | In the paper or the code itself |

Numbers are exact unless the text says f32.

## What was there before

**RedFuser derives softmax and attention with no recipe** (Tang and others, ASPLOS 2026). It takes two loops where the
second reads the first. It asks if the summand is one product, `F(x, d) = G(x) * H(d)`. If so, it writes down the one
pass, for chunks as well as for single items. It finds `G` and `H` by fixing a point, and tests the split with a
computer algebra system. So the first half of the question was answered before it was asked here.

What I verified of it, and how:

- *The method* (READ): sections 3.2, 3.3 and 4.2 of the paper, arXiv 2603.10026. Its test is equation 23.
- *The code* (READ): `decompose.py` in `alibaba/redfuser` at commit `56bf0b2`. It runs that test and gives an error
  where it fails. Splitting `sum(A + B)` into two sums is a TODO there.
- *One term only* (CHECKED): I wrote equation 23 out and ran it. It accepts `exp(s - m)` and refuses `(x - m)²`.
- *A variance it does not explain* (READ): appendix A.6 reports times for a fused variance and a fused moment of
  inertia, and says they "are amenable to fusion". It does not say how. The examples in the repository have neither.
- It says nothing of numerical stability, and I found no statement of where its class ends. I did not read appendices
  A.2.2 and A.3 to A.5 closely.

**What is left over, and what this report is about:**

1. Several terms by one rule: the variance, and others like it.
2. Where the class ends, and what a "no" means there.
3. The stable form is not free.

I may have missed other work. "Related work" lists what I looked at and how closely.

## The idea on two examples

Two loops run over the same items. The second one reads the result of the first. To make one pass of them, look at two
chunks `A` and `B`, each with its own results, and ask how to join them.

### Softmax

The loops are `m = max s` and `d = Σ exp(s - m)`.

1. **Split.** Over both chunks, `d = Σ_A exp(s - m) + Σ_B exp(s - m)`, with `m = max(m_A, m_B)`.
2. **The trouble.** Chunk `A` has not seen `m`. It has `d_A = Σ_A exp(s - m_A)`.
3. **Move from `m_A` to `m`.** `exp(s - m) = exp(m_A - m) * exp(s - m_A)`. The first factor reads no item, so it
   leaves the sum: `Σ_A exp(s - m) = exp(m_A - m) * d_A`.
4. **Read off the combine.** `d = exp(m_A - m) * d_A + exp(m_B - m) * d_B`.
5. **One item** is a chunk of one: its maximum is `s`, and its sum is `exp(s - s) = 1`.

That is the online softmax. The only things used are `exp(a + b) = exp(a) * exp(b)` and `exp(0) = 1`.

### Variance

The loops are `S = Σ x` and `Σ (x - μ)²`, with `μ = S / n`.

1. **Split,** as before.
2. **Move from `μ_A` to `μ`.** Let `t = μ_A - μ`. Then `(x - μ)² = (x - μ_A)² + 2t (x - μ_A) + t²`.
3. **Three terms, so three sums:** `Σ (x - μ_A)²`, `Σ (x - μ_A)` and `Σ 1`. These are what a chunk has to hold.
4. **Move each of the three.** `Σ 1` stays. `Σ (x - μ)` is `Σ (x - μ_A) + t Σ 1`. The square is as in step 2.
5. **Simplify.** `Σ 1` is the count `n`, which the first loop needs anyway. `Σ (x - μ_A)` is `S_A - μ_A n_A`, and that
   is nought, because `μ_A` is `S_A / n_A`.
6. **Read off the combine.** With `M2` for the sum of squares: `M2 = M2_A + n_A (μ_A - μ)² + M2_B + n_B (μ_B - μ)²`.
7. **One item** gives `(x, 1, 0)`.

This is equation (4) of the blog post *Learning FlashAttention the Hard Way*.

> **What the three terms are.** One expects `n`, `mu` and `M2`, the three states of the well-known one-pass variance
> of Welford. The first sketch of this idea said so too, and it was wrong. The terms are the count, **a sum that is
> always nought**, and `M2`. The mean is no term of the square: it is `S / n`, read off the first loop.

## What a shift law is

The two examples do one thing: they go from one number `c` to another without looking at the items again. That is a
**shift law**. It has two parts.

- *A finite family of functions* of the item and `c`. The summand is one of them, or a combination of them.
- *A move:* a matrix `T(a, b)` that takes the values of the family at `a` to those at `b`. It reads no item.

| Operation | Its family | The move from `a` to `b`, with `t = a - b` |
| --- | --- | --- |
| `exp(x - c)` | itself | times `exp(t)` |
| `(x - c)²` | `1`, `x - c`, `(x - c)²` | `1`; `z + t`; `q + 2t z + t²` |
| `(x - c)^k` | all powers up to `k` | the binomial formula |
| `sin(x - c)`, `cos(x - c)` | both | a rotation |
| `(x / c)^k`, with `c` not 0 | itself | times `(a / b)^k` |

The last row is a scaling and not a shift. The name is short for the usual case. The definition does not ask how `c`
comes in.

**When is there one?** Exactly when the summand is a finite sum `a₁(c) b₁(x) + … + aₖ(c) bₖ(x)`: PROVED,
`law_iff_products` for a family of `k` members. RedFuser's test is the case `k = 1`. The square needs `k = 3`
(CHECKED).

**One summand has several laws.** The square is also `x² - 2c x + c²`. Its family is then `1`, `x`, `x²`, and the move
does nothing at all. That is a law too, and it gives plain sums of `x` and `x²`. It matters below.

## The construction

**In:** the first loop, how its result is read (`m` itself, or `S / n`), and a law for the summand. **Out:**

| | |
| --- | --- |
| The state of a chunk | the first loop's state, and the sum of each family member, taken against the chunk's own `c` |
| What one item enters as | the family at the item's own `c` |
| The combine | join the first states, move both sides to the new `c`, add |
| An empty chunk | the empty state of the first loop, and nought. For a maximum that is `-∞`, or a mark that says "empty" |

There is no search in this step. What is PROVED of it (`Core/Shift`):

- **It is a recipe** of the kind that a person writes (`Law.recipe`, an instance of `Recipe` in `Core/Twist`): on
  twisted states the combine does what plain sums do on plain ones (`agrees`), and the twist can be undone (`undone`).
  A *twisted monoid* is no more than that: plain sums in other coordinates. The twist is the move from a fixed number,
  so it is derived too. Taken from 0 it is the known one: `D * exp(-m)`, and `W - T² / n`.
- **It is right:** in any grouping, one pass gives the values of both loops (`Law.one_pass`). This follows from the one
  theorem on all recipes.
- **It is associative** where the first loop is, on all states and not only on those that items reach (`associative`).
  Where the first loop has an empty state, so has the pair (`neutral`). At f32 an empty chunk needs a guard: `-∞ - -∞`
  and `0 / 0` are no numbers.

**How a law is found for a written summand** is ARGUED, and no program for it was written. It is one walk over the
expression. Each operation says how it takes a split operand apart:

| Operation | Its operands | Then the result is |
| --- | --- | --- |
| any | read only the item, or only `c` | one factor |
| `+`, `*` | are finite sums of products | the same |
| `exp` | are `a(x) + b(c)` | one product |
| a whole power | are `a(x) + b(c)` | the binomial formula |
| `sin`, `cos` | are `a(x) + b(c)` | two products |
| `abs`, `1 / y`; for positive factors `sqrt` and any power | are one product | one product |
| `log`, for positive factors | are one product | `a(x) + b(c)` |
| `maximum`, `floor`, a comparison | mix the item and `c` | the walk finds no law |

Three small rules go with it, and each is seen in the examples:

- **Take out first what reads only `c`.** Attention sums `exp(s - m) / d * v`. With `/ d` taken out, the state is the
  known `(m, d, o)`. With `/ d` left inside, the state is `o / d`, and every join divides. Both are right (CHECKED).
  RedFuser writes the second.
- **Drop a sum that is known already.** Write each new sum in those already there, and leave it out where it comes to
  a copy or to nought.
- **Two loops at a time.** A fused pair is again a plain reduction, so it can be the first loop of a third.

**Where the law of `exp` is used.** Only inside such a derivation, and in Lean only as a hypothesis (`Exponential`),
the same one that the written recipe has. For the question which kernel it is, `exp` stays opaque. The stable softmax
and the unstable one stay two kernels.

## What it derives, beside the written recipes

| | Derived | The written recipe, in `Core/TwistRecipes` | |
| --- | --- | --- | --- |
| Softmax | `exp(m_A - m) d_A + exp(m_B - m) d_B` | the same | **One recipe, in all its parts.** PROVED: `softmax_derived` |
| Attention | the same with values `v`; `/ d` behind the loop | the same | PROVED: `softmax_derived`, with `(1, v)` for the value. So `attention_right` holds for the derived one. `attention` says the same with no start value |
| Variance | state `S`, `n`, `M2`; the combine of step 6 | state `S`, `n`, `mean`, `M2`; `M2_A + M2_B + δ² n_A n_B / n`, with `δ = μ_B - μ_A` | **Equal in value and written differently.** PROVED: `variance_derived`, where no chunk is empty; `variance_state` |

The written recipes in Lean follow the compiler's, and that was READ. The one for the variance keeps the mean so as
not to divide again. It is always `S / n`. The base-2 form of the blog post is no other derivation: any function with
`E(a + b) = E(a) * E(b)` and `E(0) = 1` will do.

**Others that come out of the same construction:**

| Reduction | Terms | |
| --- | --- | --- |
| Log-sum-exp | 1 | The softmax, and `m + log d` at the end: ARGUED |
| Softmax with a temperature, `exp((s - m) / τ)` | 1 | CHECKED. The compiler's pattern is `exp(s - m)`, with no factor |
| Entropy of a softmax, `Σ exp(s - m) * (s - m)` | 2 | The law is PROVED: `entropy`. The compiler has to refuse it today: its recipe for a softmax takes no value that reads the maximum |
| Weighted variance; moment of inertia along one axis | 3 | PROVED: `variance_state`, `variance_combine`, where no chunk has weight 0. In space it is one such sum for each axis |
| Covariance | 4 | CHECKED. The two sums of plain distances are nought |
| Third and fourth moment | 4, 5 | The law is PROVED for every power: `powers`. Only the sum of plain distances is nought |
| `Σ (x / m)²` with `m = max abs(x)` | 1 | CHECKED. `m` must not be 0 |
| Scaling by the largest absolute value | 1 | Without rounding. With `round`, as real quantization has it: no law |

## The stable form is not free

It is easy to think that the derived form is the stable one, since each chunk stays relative to its own result. The
first sketch of this idea said so, and **that was wrong too**. Two choices are open, and exact numbers do not care
about either.

**The first choice: which number a chunk is held against.** Each chunk on the way may be held against any number at
all. Only the last one, for the whole list, has to be the kernel's own: PROVED, `any_choice`. The bad choice is close
at hand. The kernel does not say `S / n`. It says `S / 4096`, with the length of its loop as a literal. Keep that
literal in every chunk, and the construction gives a one-pass variance. It is right on exact numbers. Lean runs one
such case beside the good one, and the end is the same (`Examples` in `ShiftRecipes`).

**The second choice: which law.** With the family `1`, `x`, `x²` each chunk may well be held against its own mean. It
changes nothing, since the move does nothing. The large numbers cancel at the end.

At f32, joined one item after another (a chain) or in pairs (a tree):

| One pass over 4,096 items, mean 1,000 times the spread | Error, in a chain | Error, in a tree |
| --- | --- | --- |
| Each chunk against its own mean, `S / n` | 4e-6 | 3e-8 |
| The same, with the sum that is nought left out | 1e-5 | 1e-6 |
| The compiler's Welford | 5e-6 | 1e-6 |
| **The literal kept, `S / 4096`** | **0.42** | 0.035 |
| **The law `1`, `x`, `x²`,** each chunk against its own mean | **1.9** | 0.07 |
| Every chunk against 0: plain sums of `x` and `x²` | 1.9 | 0.07 |

*MEASURED: relative error of `M2`, the median of 20 draws, normal numbers with spread 1, at f32 against f64. The two
loops as written give 8e-7 in a chain.*

**Which rule picks the stable form?** Three conditions. That they are the right ones is ARGUED, from the examples.

1. **Take the law that has the summand itself in its family.** Then the answer is one of the sums, and no subtraction
   comes at the end. *The construction can say this.* The walk above finds the other law as easily, since it splits a
   square into `x² - 2c x + c²`. So it has to stop at `x - c` and keep the powers of it.
2. **Hold each chunk against its own result:** what the two loops would find on the items of that chunk alone. *The
   construction can say this.* It is what its combine does, and `one_pass` states it for every chunk. But it needs to
   be told how the first result is read on a chunk of any length. For a maximum there is nothing to tell. For a mean,
   someone must say that the literal is the length of the loop, and so stands for the count. *That stays a choice.*
   The natural rule: a literal equal to the length of the loop is read as the count. The hand-written recipe has it
   too.
3. **A move must not grow the error.** *This is a check on the output.*
   - For the softmax the factor `exp(m_A - m)` is at most 1, because `m` is a maximum. With a minimum it would grow.
   - For the variance, with weights that are not negative, all terms of the sum are at least 0. So they do not cancel.
   - A third moment has terms of both signs, so it has no such promise.
   - The move has to be written as one step. From 100 to 101, `exp(a) * exp(-b)` is infinite at f32, and `exp(a - b)`
     is 0.37 (MEASURED). A law that says how to move from `a` to `b` has the good text. A split into `G(x) * H(c)` has
     to be simplified first.

One surprise: the sum that is nought is worth keeping. At f32 it is not nought. It holds the rounding of the mean, and
the tree above is 40 times more accurate with it.

## Where it stops

**For a function of `x - c` the answer is classical.** `f(x + y) = Σ aᵢ(x) bᵢ(y)` is the Levi-Civita equation. Its
continuous solutions are the *exponential polynomials*: sums of polynomials times exponentials, with `sin` and `cos`
among them (Székelyhidi 1982, Laczkovich 2018; both READ). PROVED here is a step on the way: every space of functions
that is closed under shifts has a law, with as many members as it has dimensions (`translates`). That the spaces of
finite dimension hold just these functions is the classical part.

So there is no law for these:

- `|x - c|`: PROVED, `no_law`.
- A sigmoid of `x - c`: it follows from the classical theorem.
- `1 / (x - c)` and `log(x - c)`: they are not defined everywhere, so the theorem does not speak of them. ARGUED: a
  table of values of `1 / (x - c)` is a Cauchy matrix, whose determinant is never 0. A law for `log` would give one
  for its derivative, which is `1 / (x - c)`.

**But what does "no law" mean for the reduction?** There might be a clever state of some other kind. For the *mean
absolute deviation*, `Σ |x - mean|`, no state helps, short of one that keeps every item.

> **PROVED, `no_state`.** Take any state that is brought along from item to item, and that the mean and the deviation
> can be read from. If it is the same for two lists, then the two lists have the same items.

So such a state tells every item, though not their order. The reason is short. More items may still come, and they can
bring the mean anywhere. So the state must know `Σ |x - c|` for *every* `c`. That function has a bend at each item, so
it gives every item away. It follows that `k` real numbers which depend continuously on the items can not do it for
more than `k` items (ARGUED: a continuous one-to-one map does not lower the dimension). "Continuously" is needed: on
paper, one real number can encode a whole list in its digits.

**In general** (ARGUED). Let the summand be smooth, and let later items be able to bring `c` anywhere. Then a state of
bounded size that changes continuously exists exactly where the summand is a finite sum of products. The state must
know `Σ F(xᵢ, c)` as a function of `c`. With no finite sum of products these functions need as many dimensions as
there are items. This is the *Pitman-Koopman-Darmois theorem* of statistics in other words. There, a fixed number of
values can sum up any amount of data only for the exponential families.

**"Anywhere" matters.** `Σ |x - max|` can be done in one pass, although `|x - c|` has no law. The maximum is never
below an item, so the summand is `max - x`, which is two products (CHECKED). A walk over the expression does not see
that unless it knows the sign. The theorem of statistics has the same condition: the support must not move with the
parameter.

**A median fails earlier.** There the first loop itself has no small state. Munro and Paterson (1980) show that even
two passes need storage in the order of `√N`.

## Related work

The marks say how closely I looked.

| Work | What it does | Beside this |
| --- | --- | --- |
| **RedFuser**: Tang, Li, Wang, Shu, Ling, Xing, Zhou, Liu, ASPLOS 2026, [arXiv 2603.10026](https://arxiv.org/abs/2603.10026). READ, with its code | One product per summand, found and tested by itself. Chunks and single items | The nearest. No several terms, no edge, no stability |
| **Flashlight**: You, Wang, Mustafaoglu, Jangda, Moreira, Dathathri, Mahajan, Pingali, MLSys 2026, [arXiv 2511.02043](https://arxiv.org/abs/2511.02043). READ in part | Turns the stable softmax into the online one inside the PyTorch compiler, for an operation with `E(a + b) = E(a) * E(b)` | One product, item by item. It does not say how a case is found |
| **Lighthouse** (LLVM), pull requests [295](https://github.com/llvm/lighthouse/pull/295) and [297](https://github.com/llvm/lighthouse/pull/297), October 2026. Their descriptions READ | Marks each value as a sum or a product in the first result, with `exp` as the bridge. The correction is the new factor over the old one | The nearest to the walk above. One product |
| **Opera**: Wang, Pailoor, Prakash, Wang, Dillig, PLDI 2024, [arXiv 2404.04743](https://arxiv.org/abs/2404.04743). READ in part | Finds an online program for a batch one with a solver. Welford's variance is its running example | It searches. Item by item, with no join of chunks in what I read |
| **Farzan and Nicolet**, PLDI 2017, [paper](https://www.cs.toronto.edu/~azadeh/resources/papers/pldi17.pdf). READ in part | Unfolds a loop, rewrites it with algebraic rules, and keeps what is left as new states. Then it searches for the join | The nearest in spirit. Loops with one pass, no `exp`. Complete only if the rules and the search are |
| **AutoLifter**: Ji and others, [arXiv 2202.12193](https://arxiv.org/abs/2202.12193). READ in part | Finds extra states and the join together, by splitting the task | It searches from examples |
| **Morita and others**, PLDI 2007. Abstract only | Gets a join from a left fold and a right fold, by a weak inverse | Needs the state to be given |
| **GRASSP**: Fedyukovich, Ahmad, Bodík, PLDI 2017. READ in part | Finds the merge of a loop with one pass by synthesis | It searches |
| **Raychev, Musuvathi, Mytkowicz**, SOSP 2015. READ in part | Runs a chunk on an unknown start | No loop that reads a finished one |
| **Sato and Iwasaki**, PLDI 2011. Abstract only | Reductions as products of matrices, with `max` | Such a loop does not come up in the abstract |
| **Gibbons**, *The Third Homomorphism Theorem*, 1996. Abstract only | A left fold and a right fold give a join | Says that a join exists, for a state one has. Here the state is what is found |
| **Chan, Golub, LeVeque** 1979; **Pébay** 2008. Through others | The join of a variance, and of any central moment | The formulas are known. Here they are derived |

For the edge: Székelyhidi, *Note on exponential polynomials*, Pacific J. Math. 103, 1982; Laczkovich, [arXiv
1812.06434](https://arxiv.org/abs/1812.06434), 2018; Koopman, *On distributions admitting a sufficient statistic*,
1936, through others; Munro and Paterson, *Selection and sorting with limited storage*, 1980, through others.

**What may be new,** as far as I looked: one rule for several terms, with the variance as its output; the edge stated
for two loops in a compiler; and machine-checked proofs of the construction and of `no_state`. The formulas and the
classical theorems are not.

## What is proved, and what is not

| | |
| --- | --- |
| **PROVED** | The construction in any grouping, as a recipe, associative and with an empty state where the first loop has them. Any choice on the way is right. The laws of `exp`, of a square with weights, of the entropy, of every power, and of every space closed under shifts. The derived softmax with attention is the written recipe, and the derived variance has the values of the written one. A law exists exactly for a finite sum of products. `\|x - c\|` has none. Every state of a mean absolute deviation tells all the items |
| **ARGUED** | The walk that finds a law, and that it is not complete. The conditions for stability. That no `k` numbers do for a mean absolute deviation. The edge for smooth summands |
| **CHECKED** | Covariance, temperature, scaling by a maximum, `Σ \|x - max\|`, attention with `/ d` inside, RedFuser's test on the square |
| **MEASURED** | The table at f32. There is no bound for it |

What rounding costs belongs to [`rewritings.json`](rewritings.json). It has a proved bound for the softmax in one
pass. For the variance it has only what was measured.

## If it were built

The table of operations would get one column: how an operation takes a split operand apart. The recipes would be its
output, and the entropy or a covariance would need no new code. The matcher would ask "does this summand split?" and
no longer "does it look like this pattern?". Three things would have to be decided: how the length of a loop is told
from any other literal, how the stable law is picked and an unstable result refused, and when more states pay. `k`
more states cost up to `k²` products in each join, so that is a question for evidence.

## Open questions

- **Can the stable form be derived?** For instance by comparing the moves of two laws, and taking the one that never
  grows. The three conditions here come from examples.
- **How much does the walk miss?** It misses `|x - max|`. A complete test exists for each fixed number of terms `k`:
  compare the summand with its values at `k` items and `k` numbers `c`. It needs a program that decides such
  equations.
- **How are signs brought in,** so that `|x - max|` is found?
- **Is the general edge provable in Lean?** It needs a theorem on continuous maps between dimensions.
- **Does a variance in one pass have an error bound?** The measurements suggest one, and nothing here proves it.
