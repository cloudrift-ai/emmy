# When are two kernels one?

A report on the *key* of a kernel: how Emmy decides that two kernels are the same computation, how that design came
about, what is proved and measured of it, and what was there before. It is written for a compiler engineer who has not
followed the work. The theory itself is in [`ARCHITECTURE.md`](ARCHITECTURE.md), "The key".

**The question.** The fastest way to run a GPU kernel is found by measuring, and measurements are stored. So a
compiler has to see that the kernel at hand is one that was measured, although it is written in another way. A missed
match costs time. A wrong match gives wrong numbers.

**The answer.** Run the kernel *once, on symbols*. The trip of each loop is a symbol, each unknown size is a symbol,
and each loaded value is a symbol. Every value is kept in one canonical form, and a loop that sums is one symbol made
of what one trip adds. Then write down what the kernel stores, with its buffers numbered in an order that no name
decides. **That text is the key. Two kernels with one text are one kernel. Two texts mean "not told",** and the kernel
is compiled as if nothing were stored.

**Why this one.** Four other answers were tried first, and each looked at something other than the computation. The
exact text sees only how a kernel is written. A normal form of the body needs a rule for every choice that a writer
can make, and nothing says which choice is right. A comparison of two kernels side by side knew too few laws and was
wrong too often. A run on sampled trips takes time that grows with the depth of the loops, and no list of samples is
enough: that is a theorem. A fifth, one run with random numbers in place of symbols, is the direct predecessor of this
key.

**How it stands:**

- *Proved, in Lean:* for a core language, two kernels with one key are one kernel at every trip and at every size, and
  the key says which buffer is which.
- *Measured, on a prototype:* 1,632 of 1,642 stored kernels have a key, and all of them take 3.0 seconds on one core.
  No wrong match in 400,000 random pairs, after seven faults were mended.
- *Not yet:* the compiler does not use this key. A branch runs the predecessor with random numbers. The program that
  reads a kernel is outside the proof, and most faults were there.

**What is new.** Less than we thought at the start. To store tuning results under a canonical form was published in
January 2026, for einsums. Values in this form, a loop as one symbol, names by colours: each part has an earlier
source. What we did not find elsewhere is all of it in one key for general loop kernels, and a machine-checked proof
that such a key decides. Section 8 goes through this with care, closest work first.

Each claim has a mark, or stands in a section that has one:

| Mark | It means |
| --- | --- |
| **PROVED** | In Lean, on `main`. The theorem is named |
| **MEASURED** | Counted or timed in a working note. Appendix A says which. "Prototype" and "compiler" say on what |
| **RUN** | Run again for this report |
| **ARGUED** | By hand, and not proved |

## 1. The problem

**A measured kernel has to be found again.** Emmy turns a model into small GPU programs called kernels. How fast a
kernel runs depends on its schedule: the tiles, the order of the loops, where a value is kept. The best schedule
cannot be computed. It is found by measuring, which takes minutes for one kernel on one card. So each measurement is
stored, and the next compile looks it up.

The lookup needs an answer to one question: *is this kernel the one that was measured?* The same computation arrives
in many spellings. Another model names its buffers in another way. Another frontend writes the loops in another order.
A change to the compiler moves a statement. If a spelling is not recognized, the measurement is lost and the kernel is
tuned again, or runs with a guess. If two different kernels are taken for one, the user gets wrong numbers. So the two
mistakes do not weigh the same: **a missed match costs time, and a wrong match is a wrong answer.**

### The example of this report

A projection, each row divided by its norm:
`O[i, j] = (sum over k of X[i, k] * W[k, j]) / sqrt(sum over k of X[i, k]²)`. In Loop IR, the language in which Emmy
holds a kernel, it can be written so:

```
for i in 0..40:                                    # kernel A
  for k in 0..32:
    f32 x = load X[i, k]
    q = x * x
    s <- add(s, q) over k
  n = sqrt(s)
  for j in 0..16:
    for k2 in 0..32:
      f32 y = load X[i, k2]
      f32 w = load W[k2, j]
      m = y * w
      p <- add(p, m) over k2
    o = p / n
    O[i, j] = o
```

`s <- add(s, q) over k` is a *fold*: `s` starts at 0 and takes in `q` at each trip of the loop `k`. A *trip* is one
turn of a loop. Now the same computation, written by somebody else:

```
for a in 0..40:                                    # kernel B: other names, the factors in another order,
  for b in 0..16:                                  # the norm computed inside the loop over the columns
    for c in 0..32:
      f32 u = load Q[c, b]
      f32 v = load P[a, c]
      m = u * v
      p <- add(p, m) over c
    for d in 0..32:
      f32 v2 = load P[a, d]
      q = v2 * v2
      s <- add(s, q) over d
    n = sqrt(s)
    o = p / n
    R[a, b] = o
```

Five more will come up. Each is `A` with one thing changed:

| | What is changed | The same kernel as `A`? |
| --- | --- | --- |
| `turned` | The norm runs over `X[i, 31 - k]` | Yes |
| `cut` | The sum over `k2` is two loops, over `0..16` and over `16..32`, and their results are added | Yes |
| `digits` | The loop over `i` is two loops, `h` in `0..5` and `g` in `0..8`, and `i` is `8 * h + g` | Yes |
| `column` | The norm is that of the column of `W`: it sums `W[k, j]²` in the loop over `j` | **No** |
| `early` | `X[i, k2]` is divided by the norm ahead of the product, and the sum is not divided | **No**: see section 2 |

`column` has the same loops, the same operations and the same number of loads as `B`. Only one index differs.

## 2. What "the same" means

**Two kernels are the same if they store the same values, up to a fixed list of laws, and up to the names of their
buffers.** The definition does not mention loops or statements:

- A kernel says one thing: its *table*. For each cell that it stores, the table has the formula of that cell over the
  loaded values. The formula of `O[3, 5]` in the example is a sum of 32 products divided by the root of a sum of 32
  squares.
- Two formulas are equal if a list of laws turns the one into the other.
- Two kernels are one if a renaming of the buffers makes their tables equal.

The laws are where a compiler for floats has to be careful. Floats round, so two formulas that are equal in school
algebra can give different numbers. The list has only what the compiler does to a kernel in any case:

| A law | Not a law |
| --- | --- |
| The operands of a sum, a product and a maximum have no order and no brackets | `a * (b + c)` is not `a * b + a * c` |
| Equal terms merge: `x + 2 * x` is `3 * x`. A literal factor goes into a sum | `x / 3` is not `x * (1 / 3)`, but `x / 4` is `x * 0.25`, which is exact |
| `max(x, x)` is `x` | `max(a + c, b + c)` is not `max(a, b) + c` |
| Arithmetic on literals is computed | `exp(a + b)` is not `exp(a) * exp(b)` |

The order of a sum is a law although it changes the rounding. Every parallel schedule of a reduction adds in another
order, so the compiler gives up that order from the start. The right column would change the rounding in ways that no
schedule does. That is why `early` is another kernel: it divides 32 times and adds, where `A` adds and divides once.
**The laws that are left out are as much a part of the design as those that are in.**

**This definition is sound, and it is no program.** A kernel of an attention layer stores millions of cells, and each
has a long formula. For a small language it is proved that every kernel has exactly one normal form, which is that
table rolled up in loops (PROVED: `uniqueness`, `existence`). No compiler can write the table down. So the question of
the whole work is: *what can be computed from the text of a kernel that stands for its table?*

## 3. Why the obvious answers fail

Four answers were tried ahead of this family of keys, and sections 3.1 to 3.4 take them in turn. Here is what they say
about the example (RUN for this report, see the appendix). The comparison of section 3.3 is not in the table, since it
was a judge behind the sampled fingerprint and no key. *One run with random numbers* is the design of section 4 with a
random number wherever that has a symbol.

| Compared with `A` | Exact text | Normal form of the body | Sampled fingerprint | One run with random numbers | The key |
| --- | --- | --- | --- | --- | --- |
| `B`: names, order, place of the norm | two | one | one | one | **one** |
| `turned` | two | one | one | two | **one** |
| `cut` | two | one | two | two | **one** |
| `digits` | two | two | one | one | **one** |
| `column`: another kernel | two | two | two | two | **two** |
| `early`: another kernel | two | two | two | two | **two** |

The normal form of the body does well here. It was not dropped for missing matches. The key has the rules of section
4.4 switched on, and the run with random numbers has none of them.

### 3.1 The exact text

Hash the text of the kernel. It is fast and never wrong, and it finds nothing that was written in another way. Of 485
kernels that a fresh compile made, the exact text found 9 among 1,642 stored ones, and the design in force at that
time found 163 (MEASURED in the compiler, 2026-12-28). It keeps one use: it *names* a stored kernel (section 4.7).

### 3.2 A normal form of the body

Rewrite each kernel until all spellings have one text, then hash that. Compilers do this everywhere, and Emmy's `main`
does it today. The trouble is the word *all*. There are two such forms:

- **Written out.** List every cell with its formula. This form is unique, and that is proved. It cannot be built: see
  section 2.
- **Compact.** Keep the loops, and choose one way to write them. Now somebody has to choose, for *every* question that
  a writer of loops can ask. Do two nests share a loop? Which goes first? Does a value that is used twice get a name?
  Is a chain rolled from its first step or from its shortest?

Each answer is a rule, and each rule met a kernel for which it had no answer. The smallest one: three nests `a`, `b`
and `c`, where `a` can share a loop with `b`, and `b` with `c`, but not `a` with `c`. There are two results, `ab, c`
and `a, bc`. Both compute the same, so nothing says which is right. A rule for this has to invent a preference, and
the next kernel breaks it. More than twenty such picks were written down before the owner ended it: *"Stop requiring
one body, remove all rules."* The reason stands in the theory now: **a pick between two bodies with one table has
nothing that it can be checked against.** (ARGUED. The list is in [`ARCHITECTURE.md`](ARCHITECTURE.md), "No longer in
force: they chose one body".)

What it gave up is real. On 5,723 respellings of 400 stored kernels, the old form with its rules found 5,286. The
branch that dropped them found 2,285 at that time (MEASURED in the compiler). The rules of section 4.4 win a large
part of this back, as laws about values and not as rules for a text.

### 3.3 Two kernels side by side

Do not compute anything from one kernel alone. Walk through both together, match their loops and buffers, and compare
what is left. This was built as the judge behind a fingerprint: *a fingerprint proposes, a walk decides*. It failed
twice.

- **It found little.** A walk can only accept a difference for which it knows a law, and it knew one. Of 168 pairs of
  spellings with one fingerprint, it confirmed 25 and could not decide 143 (MEASURED in the compiler). The owner: *"We
  should find as many matches as possible and walk rejects a lot of them."*
- **It was wrong more often than the thing it judged.** Seven causes were found for a wrong "the same". In one search
  aimed at folds that are read while they run, 5,976 of its 43,575 yeses went to kernels with two keys (MEASURED,
  before the mends). In each case the reader ahead of the walk had left something out. A second look at the same
  incomplete reading does not help.

It also has a structural cost. A comparison needs two kernels, so a store cannot be searched with it. One needs a key
first in any case.

### 3.4 Sampled cells

Give every loaded value a random number, run the kernel, and hash what it stores. Two kernels with one table give the
same numbers. Two different ones give different numbers, but for a very small chance. This idea is from the 1970s, and
section 8 gives it its due.

A run of the whole kernel is too long: 900 of the 1,642 stored kernels do not finish one (MEASURED). So the
fingerprint kept a few trips of each loop: the first two, the last two, and those next to each place where a test
turns. The owner put the doubt in one line: *"algorithm is exponential in loop depth, and we somehow cannot identify
good points to sample to give us fingerprint."* Both halves are right.

- **The points multiply.** `p` trips of each of `d` loops are `p ^ d` runs of the innermost statement. With four
  trips, five loops deep, that is 1,024. This key took 889 s for the stored kernels and gave an answer for 940 of them
  (MEASURED in the compiler).
- **There is no good list of points.** For every fixed list of trips there are two kernels that agree on the list and
  differ elsewhere (PROVED: `fixed_misses`). The reason is short: a test `k < c`, with `c` between two points of the
  list.
- **It joined kernels that differ.** The sum of `X[a]` over 6,000 trips and the product of `X[a]` over 6,000 trips had
  one key: from 5,000 trips on, a fold was read at a few trips only and its operation was lost (RUN again for this
  report; at 4,000 trips the two are apart).

The second fact cannot be mended by more points. And the exponent bought almost nothing. Reading each loop *once*, and
writing short loops out, gave one key to 149 of 265 spellings. The full product over stretches, directions and short
loops gave 150 (MEASURED on a prototype).

### 3.5 A list of sizes

Many kernels are compiled for a size that is known only when the model runs. The fingerprint picked a number for each
such name, and ran the kernel for a list of 16 numbers. This is the same mistake with sizes in place of trips. A
kernel that takes one path below `N = 100` and one that takes it below `N = 200` have one key if no number on the list
lies between. So do `X[(N + 7) / 16, i]` and `X[(N + 8) / 16, i]` (RUN again for this report). Among 9,600 random
pairs that differ, the list joined 223 (MEASURED on a prototype). `fixed_misses` says that no longer list helps.

### 3.6 What the failures say

Each design looked at something that is not the computation. The text and the compact form look at *how it is
written*. The samples look at *some of what it does*. **What is wanted is all of what it does, in a size that follows
the text and not the number of trips.** A loop does one thing at every trip, with one number changed. So read it once,
and leave that number open.

## 4. The design

**A kernel is run once, on symbols in place of numbers. What it stores is written out as a text. That text is the
key.**

```
  body of the kernel
        |
        |  1. steps on the body:   short loops written out;  the loops of a store read in digits
        v
        |  2. one run on symbols:  a trip, a size, a load  ->  a symbol
        |                          an operation            ->  the canonical form of its result
        |                          a fold                  ->  one symbol, or S(b) - S(a)
        v
  what each store holds, over the symbols
        |
        |  3. names:   colour the buffers and sizes; try the ties; number them; keep the least text
        v
  the key:  a text   ---- 128-bit hash ---->  candidates in the store
        |                                          |
        +------------- the two texts are equal? ---+---->  one kernel, and which buffer is which
                                                           otherwise: not told, compile it as it came
```

### 4.1 A value has one form

During the run each value is a *sum*: a literal, and terms with exact rational coefficients. A *term* is a product of
factors, each with a power. A *factor* is an atom, or a whole sum that is left as it is. Terms and factors are sorted.
Every sum, term and atom is stored once in a table and has a number there, so two equal values are the same number.

With this, the laws of section 2 need no rule. `x + 2 * x` and `3 * x` are the same entry. `u * v` and `v * u` are the
same entry. What is *not* a law shows in what is kept closed:

- **A product of sums is not multiplied out.** `a * (b + c)` is a term with two factors, and one of the factors is a
  sum. To multiply out would claim a law that rounding breaks. It would also grow without a bound: 20 sums of two
  terms are a million terms multiplied out, and 1.7 KB as they stand (MEASURED on the prototype).
- **In an index it is multiplied out,** since whole numbers do not round. `8 * (h + 1)` and `8 * h + 8` are one place.
- A quotient, `sqrt`, `exp`, a comparison and a rounding to a type are atoms that hold their operands in order. A
  maximum is an atom that holds a set. A choice `t ? x : y` is `y + [t] * (x - y)`, with an atom for the test.

### 4.2 Trips, sizes and loads are symbols

- **A trip is a symbol.** The loop is entered once. An index such as `31 - k` is a formula with that symbol in it.
- **A size is a symbol** in the same way. `N` is a loop around the whole kernel, of which one trip is read. There is
  no list of sizes and no second run.
- **A load is an atom:** the buffer, and the symbolic places. `X[i, k]` is a symbol, whatever the buffer holds.
- **A test that is not settled by the ranges is an atom.** `k < 32` inside `0..32` is always true. `k < 7` stays as it
  is.

### 4.3 A fold is one atom

`s <- add(s, q) over k` becomes one atom that says five things: the operation, what it starts from, how many trips,
what one trip adds, and *which symbol was the trip*. A sum is taken term by term, and a term that does not read the
trip is multiplied by the number of trips.

**The last of the five needs care, and it is the one place where the design can be wrong by itself.** Loops have no
names, since names must not matter. So each loop takes a number, and its trip is `t0`, `t1` and so on. Take

```
for a in 0..12:                      for a in 0..12:
  x = load X[a]                        x = load X[a]
  for b in 0..12:                      for b in 0..12:
    y = load Y[b]                        y = load Y[a]
    m = x * y                            m = x * y
    s <- add(s, m) over b                s <- add(s, m) over b
  O[a] = s                             O[a] = s
```

If both loops take the number 0, both bodies read `X[t0] * Y[t0]`, and the two are one. They are different kernels.
The rule: **a loop never takes the number of a loop around it whose trip its body reads.** Here the loop over `b` has
to be `t1`. To see a dependence that is not there costs a match. To miss one joins two kernels. This is the only
condition of the main theorem.

### 4.4 A loop that is shifted, turned or cut

A sum over `0..32` is one atom. A sum over `0..16` plus a sum over `16..32` would be two. They are brought together by
holding every sum as a difference:

> the sum from `a` to `b` is `S(b) - S(a)`, where `S(n)` is the sum of the first `n` trips.

Then `cut` is `S(16) + (S(32) - S(16))`, and the canonical form of a sum cancels it to `S(32)`. Nobody compares loops,
and no body is rewritten. Before that, the trip is counted from a place that is read off the body, and in a direction
that is read off the body: `X[31 - k]` over `0..32` becomes `X[t]` over the same. So `turned` meets `A` as well. A
fourth rule puts two loops that stand straight inside each other in one order.

A maximum cannot be taken back, so it has no difference. Two maxima are joined where their ranges meet, and may even
overlap. A *carried state*, where each trip reads what the last one left, can be shifted and cut in order. It cannot
be turned.

Two further rules were tried and left out. To write out the last few trips of a sum can go in circles. To read the
loop of a sum in digits can grow the text: one kernel did not finish in ten minutes (MEASURED on the prototype).

**These rules are not the rules of section 3.2 again.** Those said how a kernel *must be written*. These are laws
about values, used inside the key. Nothing is printed, compiled or refused because of them. If one is missing, a match
is lost, and nothing else happens.

### 4.5 The loops around a store

The loops around `O[i, j] = o` are not summed. They say *which cells* are written. The run stores at coordinates, `c0`
and `c1`, and says for each how far it goes. `digits` writes `O[8 * h + g, j]` with `h` in `0..5` and `g` in `0..8`.
The two loops together walk `0..40` once, so they are read as one coordinate, and `i` is found again. This is a step
on the body ahead of the run.

A loop of up to 8 trips can be written out. Then a sum of three taps and its loop are one key. This is a trade: it
finds more spellings, and one stored kernel then takes 12 s and 515 KB. The bound is open (section 9).

### 4.6 Names

The text may not read a name, or `B` would never meet `A`. It must still say which buffer is which. So the buffers are
put in an order that follows from the kernel:

1. **Colour.** Each buffer starts with what is declared: its type, its shape, and whether the kernel stores it. In the
   example the three shapes differ, so this step already ends it.
2. **Spread.** Each value takes on the colours of what it is made of. Each buffer takes on the colours of the places
   where it is read. Repeat until no two buffers come apart any more.
3. **Try the ties.** If two buffers still have one colour, put each first in turn, go back to step 2, and keep the
   least text.

This is the standard way to give a graph a canonical form. Of 1,632 stored kernels, 1,440 need no trying. The other
192 have up to 12 tied buffers and are read at most 25 times (MEASURED on the prototype). Sizes are ordered in the
same way. A buffer that no stored value reads, as `X` in `X[i] - X[i]`, is not in the text at all.

### 4.7 The text decides

This is the key of `A`, as the prototype prints it. The comments are added here.

```
b1 f32 40x32                              # the three buffers, in the order that was found
b2 f32 40x16
b3 f32 32x16
n0 = trip [0]                             # t0
v0 = n0
n1 = coordinate [1]                       # c1, the column
v1 = n1
n2 = load b3[v0, v1]                      # W[t0, c1]
n3 = coordinate [0]                       # c0, the row
v2 = n3
n4 = load b1[v2, v0]                      # X[c0, t0]
v3 = n2*n4
v4 = 32
v5 = 0
n5 = sum over trips v3, v4, v5            # S(32) of the product, over the trip number 0
v6 = n5
v7 = n4^2
n6 = sum over trips v7, v4, v5            # S(32) of the square, over the trip number 0
v8 = n6
n7 = sqrt v8
v9 = n7
n8 = quotient v6, v9
v10 = n8
v11 = 40
v12 = 16
store b2 of 2, along 0: by 1, along 1: by 1 v10, v2, v5, v11, v1, v5, v12
```

`B`, `turned`, `cut` and `digits` print the same 422 bytes. `column` differs in one line, `v7 = n2^2`. `early` has its
quotient inside the sum. With `N` in place of 40, `v11` is `size [0]` and all else stays.

- **The hash only finds.** 128 bits of the text find the candidates in a store. Then the two texts are compared. A
  clash of two hashes costs one comparison and joins nothing. So there is no chance in the answer.
- **The matching comes out.** Buffer 1 of the one kernel is buffer 1 of the other.
- **A stored kernel is named by the exact hash of its own body,** and the key only finds it. A measured time belongs
  to the body that was measured. So the plan is to compile the stored body, with the caller's buffers put in. This is
  not built.

### 4.8 What is refused, and why that is safe

Some kernels get no key: a cell that is stored twice in a way that is not understood, a name that is read ahead of its
definition, a number too large to be held exactly (over 16,384 bits). Others get two keys although they are one
kernel. Both answers mean *not told*. The kernel is then compiled as it came, as if the store were empty. So the
design has one direction in which it may be weak and one in which it may not:

> **One key: one kernel. Two keys: not told.**

This is what makes the design easy to change. A new rule can be left out. A reader that meets something new can say
no. Nothing has to be complete.

### 4.9 In short, for somebody who wants to build it

```
key(body):
    body  := read the loops of each store in digits; write out the short loops
    for each order of the tied buffers and sizes:            # most kernels have no tie
        run body once:
            a loop        ->  number := the least one that is on no loop around whose trip this body reads
                              trip   := symbol(number)
                              then the statements inside, once
            a size        ->  symbol(label)
            a load        ->  atom(label of the buffer, values of the indices)
            + and *       ->  canonical sum and product; do not multiply out, but in an index
            other ops     ->  atom(operation, operands)      # max: a set; power-of-two divisor: a multiple
            a test        ->  true or false if the ranges settle it, else atom
            a fold        ->  for each term of the summand:
                                  not moved by the trip:  count * term
                                  else:                   S(term, to) - S(term, from), counted and turned by the body
            anything else ->  refuse
        text := for each stored buffer: its label, the runs of its coordinates, its value
    return the least text

same(kernel, stored):
    key(kernel) == key(stored)            # hash first, then the text
```

The loop number has to be known before the body is read, so a program asks first which trips a body depends on.
"Reads" includes every way: through a value that was computed outside, a test, a range, or a call.

## 5. What is proved, and what is not

The proofs are in Lean 4, in [`NormalForm`](NormalForm). They have no `sorry` and add no axiom. They are about a
*core*: kernels as values over loads, with sums and maxima over loops to any depth, recurrences, choices on a loop's
trip, ranges, quotients of index formulas, and named sizes.

| Statement, in words | Theorem | What it assumes |
| --- | --- | --- |
| Two kernels compute the same exactly when their normal forms are equal, and each kernel has one | `uniqueness`, `existence` | A small language: one float type, fixed sizes, no recurrence, no test on a loaded value |
| **Two values with one key are equal at every trip of every loop, to any depth** | `free_key` | The rule on loop numbers of section 4.3, also for the names of a recurrence |
| The step of a recurrence may be written for the range it is read in alone | `walk_inside` | Every read, also one in the step, is inside the range |
| **Two kernels with one key are one kernel at every size, with each buffer renamed to the one that has its label** | `free_kernel` | The same, and no two buffers of one kernel share a label |
| The same if dead buffers share labels | `free_match` | They are dead: any other buffer could stand there |
| With labels that are shared, a key only proposes | `free_labelled` | - |
| If a buffer that is marked does not move the key, it is dead | `dead_told` | All labels differ |
| Kernels with one table have one fingerprint, in any model of the laws | `same_fingerprint` | - |
| With symbols for values, one fingerprint means one table | `symbols_exact`, `fingerprint_exact` | Every cell is read |
| Two terms are equal by the laws exactly when their sorted form is one | `spell_iff` | The laws of section 2 |
| No fixed list of points tells every kernel | `fixed_misses` | A test may turn anywhere |
| The search over tied buffers ends, and the least key does not depend on the names | `search_ends`, `names_free` | - |
| A loop may be moved, turned, changed over or read in digits, and a factor taken out | `moved`, `swapped`, `in_digits`, `step_keeps`, `out_of_loop` | Each old trip is one new trip |
| Two values with one key may stand for each other inside a larger one | `key_decides`, `put_in` | - |

In short: *for the core, one key is one kernel, at every trip and every size, and the key says which buffer is which.*
The converse is false on purpose.

**What no theorem covers, and what holds it instead:**

| Outside the proofs | What holds it |
| --- | --- |
| The reader, which turns the text of a kernel into values. *Most faults were here* | Pairs of kernels in data files, and random searches against an independent run |
| The prototype and the compiler themselves: the theorems speak of the key and not of the code | The same |
| Loops with a carried state, windows, types and casts, loads of cells that the kernel stores | They go into the text in full. That this is enough is ARGUED |
| That a sum from `a` to `b` is `S(b) - S(a)`, also for `b` below `a` | ARGUED from `step_keeps`. It is the one statement that the rules of section 4.4 still need |
| That the program finds the least text | Nothing has to. A fault here loses a match. It was tried against all orders on 48,000 random kernels |
| For the key made of random numbers: that two hashes differ | ARGUED: below `2^-60` for a million operations. The key made of symbols does not need it |

## 6. Measurements

"Prototype" means the program was written for the experiment. "Compiler" means the branch that is to replace the
compiler's normal form. **The key of symbols is a prototype. The branch runs the key of random numbers with one run,
and the symbols are being moved into it. Emmy's `main` has neither.** All rows use the stored kernels of one card, an
RTX 5090: 1,642 of them, 10 of which are refused by every key.

| Design | Where | Kernels with a key | Time for all |
| --- | --- | --- | --- |
| Sampled trips, 16 sizes | Compiler | 940 | 889 s |
| One run, random numbers | Compiler | 1,632 | 82 s, later 61 s |
| One run, random numbers | Prototype | 1,632 | 13.5 s on one core |
| **One run, symbols** | Prototype | 1,632 | **3.0 s** on one core, 4.4 s with the four rules for loops |

The times of the compiler and of the prototypes were taken in different ways. Compare them only within one kind.

**Why are symbols faster than numbers?** The key of numbers finds the order of the buffers by running the kernel again
and again, up to 168 times, and it ran 16 sizes. The symbols are worked out once, and the colours spread through them.

| The key of symbols (prototype) | Middle | 99% | Largest |
| --- | --- | --- | --- |
| Bytes, every loop a symbol | 763 | 8,881 | 16,583 |
| Bytes, loops of up to 8 trips written out | 1,589 | 80,542 | 513,740 |

All texts together are 2.0 MB. To look up all stored kernels and compare the texts takes about 1 ms.

**Which respellings are found.** Each stored kernel was compared with itself with one loop rewritten, 1,298 times for
each kind (prototype):

| Rewritten | No rule | The rules for shift, turn and cut |
| --- | --- | --- |
| Shifted | 1,298 | 1,298 |
| Turned | 0 | 1,269 |
| Cut | 0 | 1,247 |

Of 445 pairs of spellings that the tests of the old normal form collected, 281 have one key as they stand (short loops
written out), 397 with the loops of a store read in digits, and 399 with the rules for loops as well. 20 stay apart
and 26 are refused.

**Wrong joins.** After the mends of section 7, none in 400,000 random pairs. About 134,000 of those pairs had one key,
and each was checked by a separate run (prototype). The key of numbers in the compiler: none in 408,228 pairs with one
key, from 1.85 million random kernels.

**What the store gains.** Of 485 kernels of a fresh compile, looked up among the stored ones (compiler, key of
numbers):

| | Found by its exact text | By the key, buffers in the same roles | By the key, in other roles | Not found, or no key |
| --- | --- | --- | --- | --- |
| Sampled fingerprint and walk | 9 | 124 | 30 | 322 |
| One run | 125 | 43 | 141 | 176 |

Part of the change in the first column is another mend that was made in between. *In other roles* means that the key
finds the kernel, and its stored schedule cannot be used as it stands, because the two bodies have other loops. That
is what the plan in section 4.7 is for.

**What was not measured:** other cards for the key of symbols; what the lookup gains with symbols in place of numbers;
whether a match with a stored body makes a model faster.

## 7. What went wrong on the way

**More than a dozen ways to join two different kernels were found, and none by reading the code.** A selection, each
with what it broke:

| Fault | What had one key | Where |
| --- | --- | --- |
| A fold did not say which loop it was over | A softmax whose maximum is that of the row, and one whose maximum is of another row | Walk, and the key of numbers |
| An update that names another loop was dropped | A sum, and the same sum with that update left out | Both keys |
| `s <- add(s, s)` was read as nothing | A sum that doubles, and one that does not | Both keys |
| A running value in an expression was taken for a size | `exp` of a running sum, whatever is summed | Walk |
| A short loop shared its number with the loop around it | `X[a, b]` and `X[a, a]`, in effect | Both keys, with short loops written out |
| A loop was read in digits although its fold starts again at each trip | An inner sum that goes on from trip to trip, and one that starts again at each | Both keys |
| Two live buffers were taken for dead, since they had one label | `(P - Q)² * (B * C)` and `(P - Q)² * (B * B)` | Key of numbers |
| A list of sizes | `N < 100` and `N < 200` | Key of numbers |
| A number that is a multiple of `2^61 - 1` counted as zero | A cell, and the cell `2^61 - 1` behind it | Key of numbers |

Before the mends, 328 of 20,000 aimed random pairs were joined wrongly by the key of symbols. After them, none of
400,000. The stored kernels had none of these faults: every one kept its key.

**What they have in common.** The idea was never wrong. Each time the program that reads a kernel had *left something
out*, and what is left out cannot differ. Symbols make chance impossible and make the first fault impossible. They do
not help against the others, because no kind of value brings back a statement that was dropped.

**The proofs did not find them and could not.** They start at the values that a reader made. What they did was to say
*where to look*: each condition of a theorem is a thing that a program can break, and most of them were broken at some
point.

**A key that says "two" also found a bug of the compiler.** Two nests that were fused had one loop name and two
ranges, 40 and 12, and the compiler kept one range for both. The kernel stored 96 of 320 cells. It was found because a
kernel and its lowered form had two keys. It was on the branch and not on `main`: 9,855 stored kernels of `main` were
checked, and none has it.

### The practice that came out of it

1. **A claim about the key comes with a search that tries to break it,** aimed at the kind of kernel the claim is
   about. Several clean sweeps of hundreds of thousands of pairs were clean because they held no kernel of the kind
   that failed.
2. **The judge shares no code with what it judges.** One fault was in both the key and the full run that served as its
   judge, and only a small separate interpreter saw it.
3. **The expected answer is written by Lean.** [`kernels.json`](kernels.json) and its sisters are pairs of kernels as
   text. For each pair Lean says whether the two are one, and lists the matchings of the buffers. The tests of the
   compiler read these files, so the program and the theory are held to one statement.
4. **A test is red first.** Each fault became a pair that failed before it was mended.
5. **A refusal is cheap, so refuse.** Most mends are one line that says no.

## 8. Prior work, and what is new

The closest work comes first. Appendix B says what was read of each work, and how closely. A few old ones could not be
obtained and are known only from papers that cite them. The text says so where it matters. "Not found" means that a
search of one day did not find it. It never means that it does not exist.

### 8.1 What changes how this work should be described

**The idea to store tuning results under a canonical form of a kernel is published.** Feinsum, by Kulkarni and
Klöckner (January 2026), does exactly that for one kind of kernel, *batched einsums*. It brings an einsum to a normal
form and uses the form as the key of a database of tuned transformations and their times. It carries a stored result
back over the renaming of indices and arrays. It names things by canonical labelling of a graph, which is what section
4.6 does. For its relation (other names, other order) it is sound *and complete*. On a single plain einsum our key
does the same job in the same way. So "the first canonical key for tuned kernels" would be false, and so would "the
first kernel database that does not depend on names".

What Feinsum does not have is everything past an einsum: formulas in an index, a sum of several terms, equal terms
merged, a reduction inside a function inside a reduction, a maximum, a loop that is cut or turned, and a link from
"one form" to "one value". It lets an operand be a function, and leaves that function out of the form on purpose: it
looks for a schedule that fits, and not for an equal kernel. The key in its paper has sizes as numbers.

Three more works are close in one part each, and all are recent:

- **Volta** (Driscoll and others, 2025, revised August 2026) runs two GPU kernels on symbols and compares what each
  cell holds. *Its values have nearly the form of section 4.1:* sorted sums with exact rational coefficients, sorted
  factors, maxima as sets, opaque functions as atoms, each part stored once. It differs in the rest. Sizes are fixed,
  and loops are in effect run trip by trip. It multiplies products out, since it compares over the real numbers. It
  answers yes or no for two kernels and gives no key. It is sound, and complete for a class that it states.
- **Yang and others** (September 2026) walk once over a compiled GPU kernel. *A loop becomes one node, an address is a
  formula over symbols, the operands of `+` are sorted, and a hash of the result is the signature.* This is the
  nearest to "read a loop once". Their question is another one: do two kernels give the same *bits*? So the two
  operands of one `+` may change places, and the brackets of a longer sum count. For loops inside each other they say
  that one node would be a guess, and add the trip counts. The hash decides.
- **SentryWard** (Wu and others, November 2026) checks a GPU kernel against a reference and keeps a loop as a fold. It
  compares the ranges of two sums by *generating functions*. That joins a cut loop, and a tiled one as well, which our
  key does not do for a sum. It works on pairs, at fixed shapes.

### 8.2 The table

"Key" means a value computed from one program. "Pair" means that both are needed, so nothing can be looked up.

| Work | Key or pair | Sizes | Loops that reduce | Laws of `+`, `*`, `max` | Complete | Proof |
| --- | --- | --- | --- | --- | --- | --- |
| **The key of this report** | Key | Symbols | One atom, any depth | Order, brackets, equal terms | No | Lean, for a core |
| Feinsum, 2026 | Key | Numbers | Sums of an einsum | Order of a product | For names and order | Paper |
| Yang and others, 2026 | Key | Symbols in addresses | One node; nests keep trip counts | Order of two operands | No | Tests on hardware |
| EinNet, 2023 | Key | Numbers | A loop is its range | Order of operands | No, and it joins some that differ | None |
| Volta, 2025 | Pair | Numbers | Run trip by trip | All, and it multiplies out | For a class | Paper |
| SentryWard, 2026 | Pair | Numbers | Compact folds | Those of exponential polynomials | Not claimed | Paper |
| TensorLean, 2026 | Pair with a specification | Symbols | Symbolic, by proved laws | Rewriting and a solver | Not claimed | Lean and a solver |
| Iooss and others, 2014 | Pair | Symbols | Yes, finds the matching | Order, brackets | No | Paper |
| Verdoolaege and others, 2012 | Pair | Symbols | As recurrences | For a fixed number of operands | No | Paper |
| SPORES, 2020 | A form, compared by matching | All sizes | Full sums | Sums and products, multiplied out | **For its fragment** | Paper |
| TensorRight, 2025 | Pair, with hints | Symbols, any rank | Opaque, matched by a hint | By a solver | No | Solver |
| D-Hammer, 2025 | Form of one term | Symbolic sets | Sums over sets | Sums and products, multiplied out | Not claimed | Paper; earlier rules in Coq |
| TVM, XLA (tuning caches) | Key | Numbers | As written | None | No | None |

### 8.3 By topic

**Random numbers for variables.** To test an identity between polynomials at a random point is from DeMillo and Lipton
(1978), Zippel (1979) and Schwartz (1980). Blum, Chandra and Wegman (1980) used it to decide if two programs of a
simple kind are equal: each yes-or-no variable gets a number that is neither yes nor no. Gulwani and Necula (2003,
2004) ran whole programs so, with a random weight where two branches meet. *The dropped keys of sections 3.4 and 6 are
of this family, and the idea to read a loop once with a random number for its trip is a small step inside it.* One
detail is worth a citation: Gulwani and Necula found that a random function mixes wrongly with `+`, and hash its
result first. That is why `exp` is an atom here. In their work a loop is repeated until nothing changes, and nobody
that we found puts the random number in the place of the *trip*. Tensor compilers use random inputs to test a rewrite,
at fixed sizes: TASO (2019) confirms by a solver, PET (2021) and Mirage (2025) rely on the test. PET has a theorem
that a few cells stand for a whole region, for programs that are linear in each input. That is the nearest published
relative of the sampled key.

**Value numbering.** Kildall (1973), Alpern, Wegman and Zadeck (1988), Rüthing, Knoop and Steffen (1999) and Gulwani
and Necula (2004) find equal variables *inside one program*, with operations as opaque symbols. The last find all such
equalities up to a size of term, in polynomial time. None gives a name that a second program could be looked up by,
and in none is a loop a value with laws. Tristan, Govereau and Morrisett (2011) evaluate two functions to one shared
graph, normalize and compare. That is the shape of our run, on pairs. A loop is a cycle in their graph, so a turned or
cut one is not joined.

**E-graphs.** Equality saturation (Tate and others, 2009; egg, 2021) keeps many equal forms of a program at once.
Tensat, Glenside and SPORES use it for tensors. An e-graph shows that two terms *given to it* are equal. It gives no
name that a second run would find again. It answers another question: *what is a better form?*

**Normal forms of sums.** SPORES has the strongest theorem that we found here. Sums of products over indices have a
normal form, and two of them are equal on inputs of *all sizes* exactly when their forms are the same up to names. So
"the structure of an indexed sum decides equality at every size" was known. SPORES is complete there, and our key
claims nothing of the kind. It needs to multiply out, and it has no index formulas, no ranges, no maximum and no
opaque functions. For SQL, UDP (Chu and others, 2018) has a normal form with unbounded sums, and builds its proofs in
Lean. Two forms are then compared by trying to match their variables. D-Hammer (2025) gives a term with sums over
symbolic sets one text. As we read it, it has no rule for two operands that tie, as in the sum over `i, j, k` of
`A[i, j] * A[k, i]`. The prototype gives that sum one key in the orders and names we tried (RUN). And a theorem of the
shape of ours is old in a simpler world: the `ring` tactic of Coq (Grégoire and Mahboubi, 2005) brings two polynomials
to a normal form, with a proof that one form means one value, and says that the converse is not proved. It has no
loops.

**Loop programs with symbolic sizes.** This line of work has our exact subject. Barthou, Feautrier and Redon (2002)
showed that equality of affine recurrences cannot be decided in general. So "not told" cannot be avoided once such
programs are let in. Shashidhar and others (2005), Verdoolaege, Janssens and Bruynooghe (2009, 2012) and Karfa and
others (2011) compare two array programs step by step. **Iooss, Alias and Rajopadhye (2014) handle reductions with
symbolic sizes.** They search for a matching between the trips of two sums, and find turned, split and tiled ones.
*They join more loops than our key does.* They need both programs, are told which input is which, merge no terms, and
have no machine-checked proof. TensorLean (December 2026) checks compiled GPU kernels against a specification for all
shapes, with laws for symbolic reductions proved in Lean. It proves far more of a program than we do, and finds
nothing in a store.

**Recognizing algorithms.** Metzger and Wen (2000) bring a program to a canonical form and look it up in a library. We
could not get the book, and know it from others who cite it. *It should be read before anything is said about being
early with "canonical form, then lookup".*

**Reuse of schedules.** Trümper and others (2025) normalize loop nests so that tuned schedules are found again: split
the loops as far as possible, then order them by stride. This is our motive with the opposite answer. The form is not
claimed to be unique, and the lookup takes the *nearest* neighbour. It can help where two kernels are only alike,
which an exact key cannot. Tensor Comprehensions (2018) saved tuning results under the text of a kernel, with names
replaced in order of appearance.

**Production compilers.** TVM numbers variables where they are defined, and keeps the order of operands. Its database
finds an entry by hash and then compares. XLA's tuning cache has the printed text as its key. PyTorch's Inductor
hashes the generated text. All are syntactic. So "the hash finds and a full comparison decides" is ordinary practice.

**Names.** Weisfeiler and Leman (1968) described colour refinement. McKay (1981) and McKay and Piperno (2014) made it
a fast canonical form of graphs: refine, try the ties, keep the best leaf. **Section 4.6 is an instance of that scheme
and nothing more.** It was used before us for einsums, for tensor indices (SeQuant), for queries (Salas and Hogan) and
for formulas. Salas and Hogan even have our whole order of steps for SPARQL queries: rewrite by laws, then label, then
the text is the key of a cache. They are complete for a fragment and sound beyond it. Such methods prune with
symmetries, which we do only in part. Hashing under renamed loop variables is solved by Maziarz and others (2021).
Blaauwbroek and others (2024) show that numbering by depth goes wrong for a part that is taken out of its context.
This is the fault of section 4.3 in another field. Leßmann and others (November 2026) look for equal theorems in a
library: rewrite, colour, find by a hash, then decide exactly. They prove in Lean that the hash does not depend on
names. Our steps in another field once more, and with proofs. They do not prove that their relation keeps the meaning.
A complete canonical form of graphs has been proved in Lean as well (hex-graph-iso, 2026).

**One hash that shows why the trip must keep a number.** EinNet (2023) hashes an expression with sums, and stands for
each summed index by its range alone. By that rule the sum over `x, y` of `A[x, y] * B[x, y]` and that of
`A[x, y] * B[y, x]` have one hash. There it can cost a search step and no more. The prototype gives that pair two keys
(RUN).

**Two loops as one pass.** The recipes for softmax and attention change what a kernel computes in floats, so they are
rewritings and no part of the key. Their prior work is in [`SECRETLY_ASSOCIATIVE.md`](SECRETLY_ASSOCIATIVE.md).

### 8.4 What appears to be new

Each line is a candidate, with what could still take it away.

1. **The combination.** One key, computed from one kernel, that covers whole loop bodies: index formulas, reductions
   inside opaque functions inside reductions, sums and maxima, symbolic trips *and* symbolic sizes, no names, and an
   exact comparison at the end. *Each part is known. We did not find them together.* The nearest are Feinsum (the use
   and the names), Volta (the values) and Yang and others (the loop as one node). Two keys that we found take in more
   than an einsum and see more than syntax: that of Yang, which is about bits, and that of EinNet, which joins some
   programs that differ.
2. **The proof about a key.** In Lean: one key means one kernel, at every trip, every size and any depth, and the
   labels say which buffer is which. *We found proofs about pairs of programs, about rewritings, about polynomials
   without loops and about labelling, and none that ties a key of a program with loops to what the program computes.*
   It has two limits that have to be said with it: it is about a core, and it is about the key and not about the
   program that computes it.
3. **A sum as `S(b) - S(a)` inside a key.** The identity is in every textbook on sums. As a way to give a cut loop and
   a whole one the same key, without comparing loops, we did not find it. *This is a small claim.* SentryWard gets the
   same effect, and more, by other means.
4. **A measured result:** on 265 spellings of real loop shapes, all the extra sample points together found one match
   more than one run with short loops written out. *This is a count on our kernels, and no law.* That one run is
   enough to tell two kernels apart is argued by the old theory of random tests.

**The laws as a design choice** deserve a paragraph in a paper, and are no invention. Others compare bits (Yang) or
real numbers (Volta). Here the line lies between: the order of a sum is free, as in every parallel schedule, equal
terms merge, and nothing is multiplied out.

### 8.5 What is not new

- Storing tuning results under a canonical form. (Feinsum. Older, for the results of a search: Hartono and others,
  2005.)
- Running a kernel on symbols, and holding values as sorted sums with exact coefficients, each part once. (Volta.)
- Random numbers in place of variables. (Since 1978.)
- Colours for names, and trying the ties. (Since 1968.)
- A hash that finds and a comparison that decides. (TVM, XLA.)
- Reductions compared at symbolic sizes. (Iooss and others, 2014.)
- A proof in Lean about symbolic reductions of GPU kernels. (TensorLean.)
- A machine-checked proof that one normal form means one value. (`ring`, 2005, without loops.)
- Leaving out a match rather than risking a wrong one.
- **Test pairs whose answer comes from a proof assistant.** We expected to claim this and drop it. Cedar, Amazon's
  policy language, tests its production code against an executable model in Lean, and says so in print (2024). What is
  ours is only the use on the reader of a compiler.

### 8.6 What could not be settled

- *If somebody has read a loop once with a random or symbolic trip to get a key under laws like ours.* About twenty
  searches found only the works above. Gulwani's thesis is the place to look next, and it was not reached.
- *What Metzger and Wen's canonical form covers.*
- *Whether completeness is within reach.* SPORES has it for full sums of products. For our core without index formulas
  and with products multiplied out a like theorem may hold. As it stands, a reviewer can ask why a method of 2020 is
  complete on its fragment and this one on none.
- *How the key compares by count.* No tool of any other paper was run on our kernels. The fairest first test is
  Feinsum on our einsums.
- Industrial code without a paper would not have been found.

## 9. Limits and open questions

**What loses a match, by design:**

- *A law that rounding forbids:* everything in the right column of section 2.
- *Sizes that are equal in another spelling:* `N / 2 + (N + 1) / 2` and `N`, `N * M / N` and `M`. Six such kinds are
  known. No stored kernel has one.
- *A sum's loop in digits:* `X[16 * h + l]` summed over `h` and `l`, and `X[k]` summed over `k`. Only the loops of a
  store are read in digits.
- *A long sum that is written out,* and tests that are written in another order inside each other.
- *A carried state that is scaled,* and a recurrence beside its written-out steps.

**What could join two kernels:** a reader that leaves something out, or a rule on values that is wrong. Chance is no
longer on this list. Nothing stands behind the key. Before a stored body is used in place of a fresh one, the two are
to be run on a few cells with real numbers, by a program that shares nothing with the key. That is decided and not
built.

**What is not built:** the key of symbols in the compiler; the replacement of a kernel by the stored one; that check.

**What is open:**

1. *How far to write out short loops.* It finds 65 more of the 445 pairs of spellings, and makes the largest key 30
   times longer. A bound on the number of copies would have to be the same for all spellings of one kernel.
2. *The loops ahead of the key.* Fusion on the branch joins kernels and does not bring their loops to one form. The
   key makes up for a part of that: the loops of a store by digits, those of a sum by the rules of section 4.4.
3. *Many equal buffers.* `k` buffers that are all alike cost about `k³ / 3` readings: 0.3 to 0.7 s for 16 of them and
   7 to 13 s for 32. No stored kernel is near that. The known methods for graphs prune with symmetries, and this
   program does so only in part.
4. *A sum as a difference* needs its theorem.
5. *Carried states and types* need a place in the proofs.
6. *Can the numbering of loops go?* With symbols a loop could take a fresh symbol, and be numbered at the end from the
   finished value. The one condition of the main theorem would then hold by construction. This is ARGUED and not
   built.

## Appendix A. Where the numbers come from

All are from 2026-12-28 and 2026-12-29, on the stored kernels of the RTX 5090 or on random kernels. The notes are
working notes and not in the repository. The programs behind them were written for the measurement.

| Note | What is taken from it |
| --- | --- |
| *Can a kernel's key be made of symbols* (branch `claude/symbolic-key-2aee17`, commit `31cad39b5`) | The key of symbols: times, sizes, respellings, form cases, wrong joins, the seven faults, the plan for the stored body |
| *Every trip kept free* and *the time of the fingerprint* (branch `claude/fp-time-8535b2`) | One run with random numbers; the sampled key on a prototype; `N < 100` and its kind |
| *What the exponent buys* and *sizes kept free* | 149 and 150 of 265 spellings; 223 of 9,600 pairs under a list of sizes |
| *The built walk* and *a search against the key's reader* | The faults of the walk and of the compiler's key |
| *What fusion leaves to the key* | 5,723 respellings of 400 stored kernels; the loop with two ranges; the check of 9,855 kernels on `main` |
| The compiler branch's own counts (`prototype/subroutine-three-steps`) | 940 and 1,632 kernels with a key, 889 s, 82 s and 61 s; 25 of 168; the lookups of 485 fresh kernels |

**Run again for this report.** The table at the head of section 3 and the text in section 4.7 come from the prototype
at `31cad39b5` and, for the normal form of the body, from `normalize_body` on `main` at `cf10a8350`. Names of buffers
were set aside when the bodies were compared. The rules for shift, turn, cut and order were on. The sampled
fingerprint was run as it was last built: a kernel of up to 10,000 trips whole, and a longer one at its kept trips.
The pairs of sections 3.4 and 3.5, the pair of EinNet and the pair for D-Hammer were run in the same way.

## Appendix B. What was read, and how closely

*Whole*: the paper. *Closely*: the sections that define the method and state its theorems. *In part*: passages, found
by search. *Second hand*: known from another paper.

| Work | Read |
| --- | --- |
| Kulkarni, Klöckner, *Canonicalization of Batched Einstein Summations for Tuning Retrieval*, [arXiv 2601.12220](https://arxiv.org/abs/2601.12220), 2026 | Closely, and parts of its code |
| Driscoll, Dubey, Wei, Kayal, Sharma, Aiken, *Equivalence Checking of ML GPU Kernels* (Volta), [arXiv 2511.12638](https://arxiv.org/abs/2511.12638), 2025 | Closely |
| Yang, Riasanovsky, Deng, Sarkar, *Taming Bitwise Behavior in GPU Kernels with Tensor Core*, [arXiv 2609.11356](https://arxiv.org/abs/2609.11356), 2026 | Section 6 closely |
| Wu and others, *SentryWard*, [arXiv 2611.33817](https://arxiv.org/abs/2611.33817), 2026 | Sections 7 and 8 closely |
| Qiang, Yang, Rong, Gu, *TensorLean*, [arXiv 2612.05654](https://arxiv.org/abs/2612.05654), 2026 | In part |
| Iooss, Alias, Rajopadhye, *On Program Equivalence with Reductions*, SAS 2014, [HAL](https://inria.hal.science/hal-01096110) | Whole |
| Barthou, Feautrier, Redon, *On the Equivalence of Two Systems of Affine Recurrence Equations*, Euro-Par 2002 | Whole. The report with the proof was not obtained |
| Verdoolaege, Janssens, Bruynooghe, *Equivalence Checking of Static Affine Programs*, CAV 2009, TOPLAS 2012 | In part |
| Shashidhar and others, DATE and CC 2005; Karfa and others, ISVLSI 2011 | In part. Karfa's journal paper of 2013 was not obtained |
| Wang and others, *SPORES*, PVLDB 2020, [arXiv 2002.07951](https://arxiv.org/abs/2002.07951) | Section 2 and appendix A closely |
| Chu and others, *Axiomatic Foundations and Algorithms for Deciding Semantic Equivalences of SQL Queries* (UDP), PVLDB 2018, [arXiv 1802.02229](https://arxiv.org/abs/1802.02229) | Sections 3 and 5 |
| Xu, Zhou, Barthe, *D-Hammer*, CAV 2025, [arXiv 2505.08633](https://arxiv.org/abs/2505.08633) | The normalization closely. That it has no rule for ties is our reading, and its program was not run |
| Arora and others, *TensorRight*, POPL 2025, [arXiv 2511.17838](https://arxiv.org/abs/2511.17838) | In part |
| Zheng and others, *EinNet*, OSDI 2023 | Section 6.2 and the code of its hash |
| Trümper and others, *A Priori Loop Nest Normalization*, CGO 2025, [arXiv 2412.20179](https://arxiv.org/abs/2412.20179) | Whole main text |
| Vasilache and others, *Tensor Comprehensions*, 2018, [arXiv 1802.04730](https://arxiv.org/abs/1802.04730) | Section 6.1 and the code of its cache |
| Hartono and others, *Automated Operation Minimization of Tensor Contraction Expressions*, ICCS 2005 | The part on its table |
| Metzger, Wen, *Automatic Algorithm Recognition and Replacement*, MIT Press, 2000 | **Second hand** |
| DeMillo, Lipton 1978; Zippel 1979; Schwartz 1980 | The report of 1977; section 3.1; **second hand** |
| Blum, Chandra, Wegman, *Equivalence of Free Boolean Graphs*, IPL 1980 | **Second hand** |
| Gulwani, Necula: POPL 2003, POPL 2004, SAS 2004 | Closely, in the full reports |
| Kildall 1973; Alpern, Wegman, Zadeck 1988 | In part, from poor scans |
| Rüthing, Knoop, Steffen, *Detecting Equalities of Variables*, SAS 1999 | **Second hand.** Gulwani and Necula dispute how complete it is |
| Grégoire, Mahboubi, *Proving Equalities in a Commutative Ring Done Right in Coq*, TPHOLs 2005 | Closely |
| Tristan, Govereau, Morrisett, *Evaluating Value-Graph Translation Validation for LLVM*, PLDI 2011 | Closely |
| Tate and others, POPL 2009; egg, POPL 2021; Tensat, MLSys 2021; Glenside, MAPS 2021 | In part |
| TASO, SOSP 2019; PET, OSDI 2021; Mirage, OSDI 2025 | The sections on testing closely |
| TVM (v0.18.0 and `main`), XLA, PyTorch Inductor | The code of the keys, at December 2026 |
| Weisfeiler, Leman 1968; McKay 1981; McKay, Piperno 2014 | Opening parts; the scheme closely in the last |
| Salas, Hogan, *Semantics and Canonicalisation of SPARQL 1.1*, Semantic Web Journal | In part. The conference paper of 2018 was not obtained |
| SeQuant, [arXiv 2511.09943](https://arxiv.org/abs/2511.09943), 2025 | The canonicalizer |
| Maziarz and others, PLDI 2021; Blaauwbroek and others, PLDI 2024 | In part |
| Leßmann, Henniger, Poesia, Amin, *Hashing Theorems Modulo Rewrites and Binder Permutation*, [arXiv 2611.29603](https://arxiv.org/abs/2611.29603), 2026 | Whole |
| [hex-graph-iso](https://github.com/leanprover/hex-graph-iso), 2026 | Its description. The proofs were not built |
| Disselkoen and others, *How We Built Cedar*, [arXiv 2407.01688](https://arxiv.org/abs/2407.01688), 2024 | The sections on testing |

Not looked at: research on code clones and on merging functions, signatures of shared queries in databases, and the
caches of IREE, tinygrad, Loopy and JAX.
