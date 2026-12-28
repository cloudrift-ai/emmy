# A fingerprint as the identity of a kernel

Written 2026-12-27, and again the same day after the owner's answers. No code of the repository was changed. The code
is read and measured at `d3819253f` of `prototype/subroutine-three-steps`, the state before the deletion. The rebuild
has begun since, by `plans/rebuild.md` and `plans/clean-slate.md` on that branch. This file is the part they leave to
it: what a schedule's keys become, and the cost.

**How each claim is marked.** **[code]** read from the code. **[scratch]** measured with a program outside the
repository. **[plan]** or **[proof]** read there. **[owner]** his word, as relayed. **[mine]** my judgment. A table is
marked once, above it.

## The answer first

1. **Yes, it can replace the exact identity.** The cost is no obstacle once each loop is cut to a few trips: a median
   of 0.0016 s a kernel on the RTX 5090 golden.
2. **Schedules: a key names a site by the fingerprint of the value the site computes.** This works for all three kinds
   of site a key names today: a subroutine, a kept state and a node of the Tile term. All of them come out of one run
   of the kernel. The format of a key stays.
3. **A row fits a body when every key of the row names a site there, and the body has no further site of those
   families.** If a key names nothing, the row is no evidence for that body. It is never applied to another site.
4. **One thing has to change in how rows are stored.** Most keys have no address, and mean "the one site there is". On
   another body that can be another site. A stored row has to spell the address always.
5. **A few trips do miss differences.** Two groups of different kernels of the golden got one fingerprint, three
   kernels in one and two in the other. They differ only in the middle of a range of 80. Types and shapes in the key
   tell them apart, but the next ones need not differ in those. So the exact comparison behind the fingerprint is
   needed, and is no mere precaution.
6. **The clustered identity cannot be derived the same way in full.** Today it makes a sum and a product one
   operation. No hash that follows the laws can do that. I would drop it: on 814 kernels it joined no two.

# Part 1: where identity is used

The identity gives two things: the **key**, and the **order of the roles**, which says which buffer of one kernel is
which of another. **A fingerprint has to give both.** The labels it finds for the buffers are that order. [code]

What a use needs. **E**: equal computations get equal keys. **D**: different ones get different keys. **S**: the same
in every process. **O**: the order of the roles.

[code] for the use, [mine] for the need:

| Use | Where | Needs |
| --- | --- | --- |
| Join of measured rows | `SearchDB.best_per_op_time`, `measured`; `policy/greedy.py` | **E** D S |
| Price of a kernel-set decision: parent, arm, child | `SearchDB.priced_arms` | **E** D S |
| Import, restamp and check of goldens | `golden/evidence.py`, `restamp.py`, `realize.py` | **E** D S |
| Tune DB: primary key, `VERSION`; pinned identities | `search/db/__init__.py`, `test_db.py` | D S |
| Is this kernel known? | `db/admission.py`, `inventory.py`, `bench_record.py` | **E** D S |
| Dataset, export, ranking | `db/export.py`, `dataset/`, `ranking.py` | D S |
| Name of a kernel, `k_` and 12 hex digits: PTX entry point, dumps, logs, listings, pins `FAMILY@k_…` | `wire.kernel_name`, `knob.py` | D S |
| Name of a subroutine and of a cut, `PLACE@s_…` | `_subroutine.py` | **E** D S O |
| Name of a kept state, `STAGE@s_…` | `TileOp.state_routes` | **E** D S |
| **Arguments a compiled kernel is called with** | `lowering/cuda/010_lower_kernelop.py`, `kernel_cache.py` | O |
| Kernel cache in one compile | `pipeline/kernel_cache.py` | D O |
| Names of buffers a cut or a state makes | `seam_token`, `_fromloop.py` | D S |
| Pools, replay of a decision, memos of the greedy pick | `040_schedule.py`, `pipeline.py`, `greedy.py` | D, today the clustered identity |
| Key of a graph | `Graph.structural_key` | D |
| Tests of one form | `forms/cases`, `forms/identity`, the gates on goldens | **E** D |

**Checked against the list I was given.** Two points came out otherwise. [code]

- The join of evidence uses the key alone. It binds no buffers. The order of roles matters for the arguments of a
  compiled kernel, for the kernel cache, and for `.1`, `.2` and `store.<n>` in a cut's name.
- The kernel cache is keyed by identity, hints and pins, and not by the name `k_…`.

**The hexagon.** With the arguments passed in the order of the roles, two bodies that share a compiled kernel must
agree on that order. The labels give it, and where labels tie, the least fingerprint over the ties does. If two orders
give the same least fingerprint, the kernel is symmetric in those buffers and either order is right. [proof] for the
fingerprint, [mine] for the arguments.

**Memos keyed by a body** (normal forms, written-out forms, the lift of a nest) stay right. Two spellings are then
worked on twice. That costs time. It also may give the two spellings two sets of kernels, unless the body writer gives
them one body. [mine]

**What the hash of the form has cost.** The `VERSION` line changed in 42 commits from 2026-11-19 to 2026-12-24, and
each empties every tune DB. Most of them changed the normal form. [code, from git] A fingerprint does not move with
the form.

# Part 2: schedules

## The rule

> A key names a site by the fingerprint of what the site computes, never by where it stands in a body.

[owner]: "Subroutines are just like kernels and should be able to use the same fingerprint", "Loops and Tile paths
should use the fingerprint too", "derive site fingerprint from text and retain format".

**What is run.** The kernel is run once more after its buffers have their labels. In that run every site gets its
values. The fingerprint of a site is the order-free sum, over the cells of its free coordinates, of a hash of the cell
and the value there. That is the fingerprint of a kernel, with the site's value as the one output. It costs no run of
its own.

**Two hashes of a subroutine are needed, for two purposes** [mine]:

- **Its name in a body** is the fingerprint of its own text, with its buffers and parameters as inputs. One subroutine
  called on two sets of buffers is one definition, so its name may not depend on the buffers.
- **Its address in a key** is the hash of its value inside the kernel, under the kernel's labels. A key is always read
  against one kernel, so nothing is lost. This hash tells two calls on different buffers apart, so the suffixes `.1`
  and `.2` go. That answers "Two subroutines of one content" in `plans/clean-slate.md`: the site's address holds the
  buffers.

**The order of the parameters.** Today it is an order in a text. In the fingerprint a parameter gets a label as a
buffer does: by how it is used, and the least over ties. In the address each parameter is known by the place it is
read at. Which parameters there are still has to be one: `p / 8` and `p % 8`, or `p`. That is the one structure of the
loops, and the readers of stage 1 have to give it. [mine]

## Every kind of site, one by one

[code] for today, [mine] for what it becomes:

| Key today | What it names | What text is run | It becomes |
| --- | --- | --- | --- |
| `PLACE@s_<hex>`, `.1`, `.2` | a value that is cut out | the subroutine, over all its parameters | `PLACE@s_<hex>`, no suffix |
| `PLACE@store.<n>` | the region that stores the n-th output | none | stays; `n` counts by the labels |
| `STAGE@s_<hex>`, `_2` | where a kept state is stored | the nest that stores the state, its value at every step | `STAGE@s_<hex>`, no suffix |
| `TILE@map.1/twist.1/inner` | a node of the Tile term | the node, over its free axes | `TILE@s_<hex>/inner` |
| `REDUCE@<route>`, `STAGE@<route>` | a node, by the same grammar | the same | the same |
| `TILE`, `REDUCE`, `STAGE` alone | the only site of that family | the same | in a stored row, always with its address |
| `WORK`, `RASTER` | the whole kernel | none | stays |
| `LAYOUT@<buffer name>` | a constant stored turned | none | the label of the buffer, in place of its name |

**A route is one node and nothing more.** The path says how to walk to it, `kind.i` a step, and the last word is the
kind of the node reached: `map`, `reduce`, `inner`, `twist` or `scan`. The kind is computed from the node and not
stored. [code] So every stored path comes apart as asked: the node's fingerprint and that word. **I went through all
27 paths of the RTX 5090 golden, and there is none that does not.** I would keep the word. It tells a `map` from the
reduction whose value it passes on, a person can read it, and a stale key fails at once.

**A twisted node** folds several states together, as a softmax does with its maximum and its sum. Its value is all of
them, each hashed with its role in the recipe. A **scan** is its value at every step.

**No key names a loop.** I had expected some. The loops are meant by their order *inside a value*: the `4x8` in
`TILE=f4x8`, or the units of `WORK`. The first number is for one axis and the second for the other, and which is which
follows from the order of the axes in the body. [code] So this order has to come from the computation, or a row lands
turned by 90 degrees on another body, without a word. It is the order of the coordinates of the stored buffer, and for
a sum the places its axis ties in the loaded buffers. For a product of two matrices it also says which operand is `A`.

*Can an axis be named so?* [scratch], on the 1,021 kernels with a measured row that were reached, loops of one trip
left out:

- 2,482 loops around stores. 2,160 stand alone in some place of an index. The other 322 stand there only beside
  another loop, as a digit of a coordinate. Their name is the place and the divisor.
- 2,419 loops of sums. 2,206 stand alone in some place. 212 are digits. **One is in no index at all**: nothing says
  which loop it is but the sum it belongs to.
- In 376 of 1,393 kernels, two loops of sums tie the very same places. In a softmax the maximum and the sum both run
  over the row. So an axis alone does not name a loop of a sum. The node does. No two loops around stores were alike.

## When two sites have one fingerprint

- **One value reached twice** is one site today already, at the first place it is met. [code]
- **Two sites that a symmetry of the kernel swaps.** The labels tie, and the least fingerprint picks. Either choice
  gives the same work, so nothing more is needed. [mine]
- **A copy.** A value that only passes on another holds the same buffer. A cut at either is one cut. One of the two is
  offered. [mine]
- **A node split in two.** The term may hold one sum over `a` and `b` as two nodes, one inside the other. The inner
  one is another value for each order. Two bodies that nest them otherwise have other inner sites. 11 of the 295 keys
  with a path end directly below a reduction, where this can happen.
- **Two values that differ only at a trip that was not run.** Here the fingerprint is wrong. With the first four trips
  it happened in 2 of 596 kernels: a choice and its first branch looked alike, as the second branch was never run.
  With the last two trips it was gone. The exact comparison has to look at any two sites of one kernel with one hash.
  If it says they differ, that is an error, raised and counted.

**The count.** [scratch] The RTX 5090 golden, the first two and the last two trips of a loop:

| Kind | Keys | Defined and alone in its kernel |
| --- | ---: | --- |
| `PLACE` on a subroutine | 425, and 87 with a suffix | 607 kernels have a decision or a key with a path. 596 were run, with 3,535 subroutines. In 595 kernels all are told apart. In the last one three share a hash, and they are copies of one value |
| of those, kernels that need a suffix today | 43 kernels | all 43, with no suffix |
| `PLACE@store.<n>` | 110 | by the labels |
| a path, in rows | 295 keys in 74 rows, on 61 kernels | 50 of the 61 were run. In all 50 every reduction has a hash of its own |
| a path, in kernel-set decisions | 12 | not counted apart |
| `TILE`, `REDUCE`, `STAGE` alone | 2,197 | alone by definition; see below |
| `STAGE@s_<hex>` | 0 | no stored row has one |
| `LAYOUT` | 18 | a buffer has a label |

The 11 kernels that did not run have a kind of reduction my program does not take. I counted reductions in the Loop IR
and not nodes in the Tile term, since this worktree has no built extension. A twisted node is there two reductions.
**The stored hexes are stale already.** Of the 422 names in the golden's cuts, not one is among the names my program
forms with the code of `d3819253f`. So the full restamp loses nothing here that was still alive.

## What makes a row's schedule fit

Today one identity is one body, so a row fits by itself. Once one identity may be two bodies, this is the rule [mine]:

1. The kernels are one: one fingerprint, and the exact comparison agrees.
2. **Every key of the row names a site of the live body**: the hex and the kind are there.
3. **The live body has no site of those families that the row is silent about.** If it has, the row does not say what
   to do there. A site with one legal value spells no key and does not count.
4. The sizes inside a value are read in an order that comes from the computation.

Then the row takes the same decisions on the same values. In one line: **two bodies fit each other's rows when they
have the same set of site fingerprints, each with its kind.** For a cut, a shorter condition is enough: that value is
there.

**If a key names nothing,** the row is no evidence for this body, and its microseconds do not count. A restamp may
keep what is left of it as a proposal to be measured, as it does today with a re-keyed kernel.

**The bare key is the trap.** `REDUCE` alone says "the one place where it applies". If the live body has another one
place, the row is applied there and nothing notices. It is 2,197 of the 2,492 keys of these families in the golden. So
a stored row spells the address always. A person's pin may stay bare. The format does not change, only what the codec
writes. [mine]

**A time is still a fact of a body.** One comparison spelled `a + 16 < b + 17` ran 2.5 times slower than `a < b + 1`
in a past measurement. So one body writer for all spellings still matters for speed, though no longer for identity.
[mine]

**A kernel-set decision** carries over whole. The same value, cut over the same coordinates, leaves the same pieces,
and those have the same fingerprints. [mine]

## The two other ways, kept beside it

- **A row travels with its body.** A compile that has no row takes a stored body of the same fingerprint in place of
  its own, with the buffers renamed. It needs no address at all. But a wrong match then gives *wrong values* and not
  just a slow schedule, a stored body has to be read with no rewriting, and an improvement of the body writer never
  reaches a measured kernel. With a full restamp and new measurements decided, its one gain is gone.
- **One identity and one form.** All as today. It keeps every rule that the rebuild removes.

**Recommendation: the rule above.** It fails for no kind of site. I would go back to the first of the two if many live
bodies turn out to have other sites than the stored ones. Step 3 below counts that.

**The invariants.** "Kernel Facts Are Computed, Never Stored" holds: an address is part of a decision, and so an
input. But it is computed by a method, so a change of the hash makes every stored address stale at once, in every
golden. It needs a version, and the kept trips and the seeds belong to it. The golden format gets no field. "Evidence
joins on the kernel's exact identity and the context, nothing else" holds too. Rule 2 says whether a joined row can be
used, as a row that does not realize is dropped today.

# Part 3: cost

## Which trips

[owner]: "we just need to ensure that the loop nest structure matches, and we should do that by loop fusion". So: the
loops in one form, then a few trips of each, then the run. The range as written goes into the hash. `shrunk_same`
proves it right for loops that have the one form. [proof]

One thread on a laptop, an interpreter, values of 32 bytes, all runs for the names included. [scratch]

| Kernel | Every cell | Picked cells, true sizes | First 16 | First 4 | First 2, last 2 | First 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| matrix product, 4,096 cubed | about 21 h a run | 0.24 s | 0.025 s | 0.0004 s | 0.0004 s | 0.0001 s |
| row norm, 4,096 x 4,096 | not run | 0.025 s | 0.0015 s | 0.0001 s | 0.0001 s | 0.0001 s |
| softmax, 4,096 x 4,096 | not run | 1.2 s | 0.002 s | 0.0001 s | 0.0001 s | 0.0001 s |
| causal attention, 32 heads, 4,096 x 4,096, width 128 | not run | 61 s | 1.8 s | 0.005 s | 0.005 s | 0.0005 s |
| recurrence, 512 steps over 64 x 64 | 14.6 s | 4.3 s | 0.009 s | 0.0002 s | 0.0002 s | 0.0001 s |

The old normal form took 0.007 to 0.064 s on these. The 21 hours are multiplied up from 256 cubed, which ran in 18.5
s.

**Memory.** With picked cells, softmax and attention took 1.4 GB, for the operands of their maxima. My program copies
those sets; the proofs session reckons 268 MB where only finished maxima are kept. With 16 trips the whole program
took 6 and 9 MB.

**The kernels of the RTX 5090 golden** [scratch]:

| Trips | Finished, of 1,642 | Median | 90% within | Longest | All, on one thread |
| --- | ---: | ---: | ---: | ---: | ---: |
| first 2 | 1,616 | 0.0003 s | 0.011 s | 4.2 s | 25 s |
| **first 2, last 2** | 1,585 | 0.0016 s | 0.18 s | 7.5 s | 171 s |
| first 4 | 1,577 | 0.0018 s | 0.18 s | 5.0 s | 154 s |
| picked cells, true sizes | 494 of 883 reached | 0.036 s | 0.30 s | 1.1 s | about a quarter over 15 s a run |

22 kernels have the reduction my program does not take. The rest of those not finished passed a limit of 5 or 20
million statements. Finding the loops was done by the old code, as a stand-in: a median of 0.004 s, 1.9 s at most.

## What a few trips miss

**Two spellings may be split, if the loops are not in one form.** Four trips of the loops *as written* split 139 of
the 325 form cases. All trips split 13. [scratch] So the whole weight is on the readers of loops.

- *Stores:* on 1,393 golden kernels the reader of `d3819253f` leaves a store unread in 57. In all but one the store
  stands under a test. [scratch]
- *Names:* on 732 kernels the reader refused none. [scratch]
- *Sums:* there is no reader yet, so I cannot say how many are not read. As a hint, 121 of 1,021 kernels have a sum
  whose loop never stands alone in an index.
- A loop that is not read runs whole. For a whole layer that is minutes to hours. So "not read" has to follow from the
  meaning, or one spelling is cut and the other runs whole, and they split. [proof side]

**Two different kernels may be joined.** This happened. Kernels 1427, 1428 and 1429 of the golden store one attention
layer, cut in three ways. They load different buffers, but only for places 36 to 72 of a range of 80. The first four
trips and the last four miss that, and the three got one fingerprint before types and shapes were in the key. Kernels
252 and 1423 are a second such group: they differ at place 72 of the same range alone.

- **18% of the golden's kernels have a test on a coordinate**, 85 of a sample of 480. With the first two trips alone,
  each of the 85 had a test of which one side never ran. [scratch]
- Keeping also the trips around each number written in a test tells the three apart. It took 14 s each, where 0.3 s
  was enough before, because I kept those trips in every loop. It still left tests with one side unseen in 81 kernels.
- The numbers are facts of a spelling. A test that is never true, in one body only, would then split two equal
  kernels.

So I would not keep them. **Take the first two trips, and the last two where both ends are numbers**, as the note of
the proofs session says, and let the exact comparison find the rest. A wrong join costs a comparison. A wrong split
loses evidence, and nobody sees it.

**The types and shapes of the buffers, by label, belong in the key** [mine]. They cost nothing. They tell apart 1427,
1428 and 1429, as each loads other buffers. **With them, the first two and last two trips joined two pairs in 1,585
kernels, and both pairs are one kernel**: 24 with 962, and 303 with 1290, told of below. The first two trips alone
joined two more pairs of different kernels, 1620 with 1638 and 1622 with 1640. The last two trips tell those apart.
[scratch]

**A cheap warning** [mine]: in every wrong join above, one kernel loads a buffer that nothing hears in the kept trips:
another label for it leaves the fingerprint as it is, since only a branch that never ran takes its value. One run a
buffer finds that. I would count such kernels first, and then decide whether they take more trips.

## A named size

- `0..N` goes into the hash as a range with an end that is a size, and no value is chosen. The trips kept are the same
  for every `N`. An index that reads `N`, as in `X[N - 1 - i]`, takes a hash value for `N`. [proof] for the first,
  [mine] for the last.
- **The size has to get a label, as a buffer does, and not its name.** Kernels 24 and 962 are one matrix product, and
  differ in that one says `seq_len` and the other `num_tokens`. By name they are two. And two sizes of one kernel must
  not be given one value: my program did that, and it would take `N x M` for `N x N`.
- What can be missed: a difference below the kept trips, and one inside a clamp that reads `N`.

## Seeing a collision

[owner], in `plans/rebuild.md`: "It can collide. To disambiguate we do structural comparison". That is the mechanism,
and it is better than the second fingerprint I was asked to cost. How it would work [mine]:

- **When:** only if two bodies with *different texts* meet under one key, in the DB, in the kernel cache, or as two
  sites of one kernel. With types and shapes in the key that was 2 comparisons in 1,585 kernels.
- **If they are not one:** an error, raised and counted, with both bodies. The key must not be bent on the spot, by a
  counter say, because it would then depend on which body came first. The fix is a better hash and a new version.
- **A "no" can also be the comparison's miss.** That is what a second fingerprint is good for: other seeds and more
  trips, only on a "no". If it says they are one, the comparison is at fault. If it says they are two, it was a
  collision.
- **Its price** [scratch]: with other seeds the same as the first, 49 s against 48 s on 781 kernels, and the same
  groups. With eight trips in place of four, 126 s against 8 s on 459 kernels.

**The chance** that the numbers themselves collide is below one in `2^60` [proof side, argued]. Every join I saw came
from trips or cells left out, none from chance.

**A gain seen on the way.** Kernels 303 and 1290 are one product of a layer. One multiplies by `1.0` at the end. The
old identity has them as two, and the fingerprint as one. The comparison has to see it too, so it has to compare built
terms, in which `x * 1.0` is `x`.

# Part 4: the clustered identity

[owner]: "The clustered identity can be easily derived using the same algorithm, it just makes some of the operations
equivalent". It holds for some families, and not for the most used one. [code] for the families, [mine] for the
reading:

| Family today | One set of laws? | As one combining step |
| --- | --- | --- |
| `exp`, `log`, `sin`, `sqrt`, `tanh` and other functions of one operand | yes | one scramble. Works |
| `maximum`, `minimum`, `amax`, with `fmax`, `fmin` and `sign` | no: `sign` has one operand, and `fmax`, `fmin` have no order law | one table for `maximum` and `minimum`, if a literal counts only as "a literal". The rest apart |
| divisions, `remainder`, `fmod`, `mod`, `reciprocal` | no: `reciprocal` has one operand | one ordered scramble. A division by a literal that is exact is a product, so it is in the next family |
| **sums, differences, products, `fma`, `square`, `abs`** | **no** | **none exists** |

**Why none exists.** In any values that follow the laws, `0 * x = 0` and `0 + x = x`. If a sum and a product are one
step, then `x = 0` for every `x`, and all kernels are one.

**Is anything clustered that is no operation?** Yes: the coefficients, the signs and the offset of a sum are dropped,
so `a - 2 * b` and `a + b` are alike. Types, shapes, sizes and numbers in an index are not clustered. [code] Dropping
the numbers breaks the wish that one exact key gives one clustered key: `(x + y) - x` is `y`, but its operands are
`x`, `y`, `x`.

**What I would do: drop it.** It is no evidence anywhere. It names pools, keys memos of the greedy pick and finds a
decision to replay. [code] On the 814 golden kernels I got through, no two shared it without sharing the exact
identity. [scratch] So it saves nothing there. If it is kept, keep it for the first three rows, computed in the same
run. Then two kernels with one exact fingerprint always have one clustered one.

# Part 5: kernels outside the theory

[owner]: "xfail outlier tests, we'll resolve later", and as the identity "just a text hash or something simple". What
is left without a fingerprint:

- a store at a loaded index: the cache writes;
- a store that a loop repeats at one cell;
- two stores that may fill one cell;
- a loop over a window;
- a launched kernel, with its barriers.

Two things follow [mine]. Buffers, loops, values and sizes have to be renamed by first use before the text is hashed,
or the cache write of each layer is a kernel of its own. And the sites of such a kernel take a hash of their text as
well, so the rule for a row that fits holds for them unchanged.

**Order in a kernel that loads what it stores.** `plans/rebuild.md` says that a load ahead of its cell's store reads
the cell as it came in. My program runs a kernel so. Six form cases then have two fingerprints, as they say the
opposite, that the order of the text means nothing there: `reader_given_ahead_of_its_store`, `ring_of_a_state…`, two
of `step_and_value…`, `two_states…` and `state_and_the_value…`. They have to be decided again with that rule.
[scratch]

# Part 6: the way there

This fits into the order of `plans/rebuild.md`. "Full restamp, refit and rebuild", and done is "green CI" [owner], so
no stored row has to be carried over.

1. **The loops of a sum, read and counted.** Nothing here can be trusted before that. Verify: every form case with
   several spellings gives one nest.
2. **The fingerprint of a kernel**, with labels for buffers and sizes, types and shapes in the key. Verify:
   - one fingerprint for each form case, but for the outliers and the six cases of Part 5;
   - the hexagon under other names gives one, and the two triangles another;
   - the same in two processes and under two hash seeds;
   - against the old identity on the goldens, every difference read.
3. **The fingerprint of a site**, out of the same run. Verify: no two sites of a kernel share one, but for copies and
   symmetries. For each form case with several bodies, count whether both have the same set of sites. This is the
   number that decides whether a row of one body fits the other.
4. **The exact comparison**, with its error and its count. Verify: 1427, 1428 and 1429 are three, 252 and 1423 are
   two, 303 and 1290 are one.
5. **The keys.** `Site.path` becomes the hex and the kind, `state_routes` and the cuts lose their suffixes, `LAYOUT`
   takes a label, and the codec writes no bare key into a row. Verify: the codec tests; two bodies with their loops
   the other way round read `TILE=f4x8` alike.
6. **The clustered identity** goes, or keeps three families.
7. **Restamp, record, refit.** One version for the tune DB covers the hash, its seeds and the kept trips.

**Tests that hold things by identity today**, to be looked at in step 2: `forms/identity/`; the gate under several
hash seeds, which compares texts and so tests the body writer from now on;
`test_no_corpus_row_is_of_a_kernel_the_compile_never_forms`; `test_fold_loop_stores.py`, which wants one identity for
two spellings; and the pinned identities of `test_db.py`. [code]

**What would stop it:**

- the loops of a sum cannot be read alike from all spellings in more than a few kernels;
- step 3 shows that equal kernels often have other sites;
- the comparison says "no" for a pair with one fingerprint more than now and then.

# Closed, and open

**Closed by the owner:** the format of the keys; a collision, by the exact comparison; the names, by a full restamp;
kernels outside the theory; what done means.

**Settled by proof:** loops may not be made smaller as they are written (`no_shrink`), only once they have their one
form (`shrunk_same`).

**Open, for the owner:**

1. **Drop the clustered identity?** I recommend yes. The way he had in mind works for functions, maxima and divisions,
   and not for sums and products.
2. **Is the name of a size part of a kernel?** I recommend no.
3. **The first two trips and the last two: is that the pick?** I recommend yes, with the comparison behind it. The
   other choice is to keep the trips where a test turns. It misses less, took 40 times longer on the three attention
   kernels, and can split equal ones.

# Limits of what is here

- The program is an interpreter written in a day. It leaves out windows, one kind of reduction and some types.
- The one form of the loops was the old normal form with its loops in their digits. The new readers may do better or
  worse.
- I looked at every group of kernels with one fingerprint. A difference that the trips miss, and that no second kernel
  of the golden shows, I cannot have seen.
- Not measured: the exact comparison, how often a compile asks for an identity, and the sites of two bodies of one
  kernel.
