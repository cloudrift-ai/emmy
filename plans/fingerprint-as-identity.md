# A fingerprint as the identity of a kernel

Written 2026-12-27, and twice again the same day after the owner's answers. No code of the repository was changed. The
code is read and measured at `d3819253f` of `prototype/subroutine-three-steps`, the state before the deletion. The
rebuild follows `plans/rebuild.md` and `plans/clean-slate.md` on that branch. This file is the part they leave to it:
where identity is used, how a schedule finds its kernel, what a key is, and the cost.

**How each claim is marked.** **[code]** read from the code. **[scratch]** measured with a program outside the
repository. **[plan]** or **[proof]** read there. **[owner]** his word, as relayed. **[mine]** my judgment. A table is
marked once, above it.

## The answer first

1. **A schedule travels with its body.** [owner]: "Yes, take the stored body as it stands". A row stays filed under
   the body it was measured on. A live kernel that is the same computation compiles that body, with its buffers
   renamed.
2. **A match is found in four steps, cheapest first:** the exact text, the types and shapes, the fingerprint, the walk
   of the two graphs. Only the walk decides, and it returns the renaming.
3. **The key of a kernel is an exact hash of its body.** So it is a fact of the body alone, and not of the store. What
   the store decides is *which body* a live kernel is compiled from. Then two stores can be joined in any order.
4. **The stores need no new content.** A golden, the tune DB and a dataset keep the Loop IR beside every key today.
5. **Cost is no obstacle** once each loop is in one form and cut to a few trips: a median of 0.0016 s a kernel. The
   kernels that took over 15 s a run take 0.17 s in the median and 2.4 s at most.
6. **Kernels outside the theory take the same exact hash, and no fingerprint.** They are 62 of the 1,642 kernels of
   the RTX 5090 golden. A loop over a window is inside the theory [owner].
7. **The clustered identity is dropped** [owner]. The key takes its place. Part 5 lists the code that goes with it.
8. **The name of a size is no part of a kernel** [owner]. So a row may no longer file its sizes by name, as it does
   today. See Part 2.

Part 8 is a count for another question: for how many kernels the accesses alone force the loop tree.

# Part 1: where identity is used

## What a kernel's identity has to give

Two things: the **key**, and **which buffer of one kernel is which of another**. Today the second is the order of the
roles. From now on it is the renaming that the walk returns, and for one text the order in which buffers are first
met.

What a use needs. **E**: equal computations are found, however written. **B**: exactly this body. **O**: the buffers.

[code] for the use, [mine] for the need:

| Use | Where | Needs | Served by |
| --- | --- | --- | --- |
| Join of measured rows | `SearchDB.best_per_op_time`, `measured`; `policy/greedy.py` | **E** O | the lookup, then the key of the body it found |
| Price of a kernel-set decision: parent, arm, child | `SearchDB.priced_arms` | **E** O | the same, **for each child too** |
| Import of a golden | `golden/evidence.py` | B | key |
| Restamp and check of goldens | `golden/restamp.py`, `realize.py` | **E** | the lookup |
| Tune DB: primary key; pinned identities | `search/db/__init__.py`, `test_db.py` | B | key |
| Is this kernel known? | `db/admission.py`, `inventory.py`, `bench_record.py` | **E** | the lookup |
| Dataset, export, ranking | `db/export.py`, `dataset/`, `ranking.py` | B | key |
| Name `k_` and 12 hex digits: PTX entry point, dumps, logs, listings, pins `FAMILY@k_…` | `wire.kernel_name`, `knob.py` | B | key |
| Arguments a compiled kernel is called with | `lowering/cuda/010_lower_kernelop.py` | O | order of first use, or the renaming |
| Kernel cache in one compile | `pipeline/kernel_cache.py` | B O | key |
| Names of buffers a cut or a state makes | `seam_token`, `_fromloop.py` | B | key |
| Pools, replay of a decision, memos of the greedy pick | `040_schedule.py`, `pipeline.py`, `greedy.py` | B | key, in place of the clustered identity |
| Key of a graph | `Graph.structural_key` | B | key |
| Tests of one form | `forms/cases`, `forms/identity`, the gates on goldens | **E** | fingerprint and walk |

**The second row is easy to miss.** A decision stores its children by key. The rows of a child may stand under another
body of the same computation, in a store that met that spelling first. `priced_arms` leaves a decision out if one
piece has no price. So the price of a piece has to be asked for by the lookup, and not by the stored key alone.

## What each store keeps

[owner] and `plans/rebuild.md`: a body has to be stored beside every stored fingerprint. [code] for today, [mine] for
the rest:

| Store | Keeps of a kernel today | Has to add | Size | Version |
| --- | --- | --- | --- | --- |
| A golden, a candidate file | its Loop IR; no identity | nothing | as today: 4.0 of 13.4 MB is Loop IR in the RTX 5090 golden, without spaces | none; restamped once |
| Tune DB, table `kernel` | identity, Loop IR (`NOT NULL`), `formed` | nothing in content. An index by types and shapes | 2.4 KB a body on average, 50 KB at most. One more body for each other spelling *with a row* | goes up once, for the new key |
| Dataset of the priors | each definition once, and its identity, in `manifest.json` | nothing | as today | `VERSION` 7 goes up, as the identities move |
| Weights of the priors | nothing | nothing | | refit, as decided |
| Kernel cache | the lowered kernel, under identity, hints and pins | nothing; it lives in one process | at most 128 | none |
| Dumps, logs, PTX | the name | nothing | | |
| Plan cache in serving | the number of the DB's version | nothing | | follows |

**No cache is keyed by the name `k_…`.** [code]

**I would not store the fingerprint at all** [mine]. Types and shapes leave 1,582 of the golden's 1,642 kernels alone,
and no group has more than 3. So a lookup takes the fingerprint of the live kernel and of one or two stored ones, a
few milliseconds. Then a change of the hash, its seeds or its kept trips moves **no key, no row and no version**. If a
store grows so that this is too slow, the fingerprint is added as a cached column under a version.

**For the fit:** two bodies of one computation are two pools, as the features are read off the body. In the
cross-validation they belong in one fold, or the prior is tested on a kernel it was trained on. [mine]

**What the hash of the form has cost.** The `VERSION` line changed in 42 commits from 2026-11-19 to 2026-12-24, and
each empties every tune DB. Most of them changed the normal form. [code, from git] With the key a hash of the body, a
change of the form changes new bodies only. The old ones stay, with their rows, and are found by the walk.

# Part 2: the key

[owner]: "Key with an exact hash of the stored body".

**What is hashed** [mine], the same recipe for every kernel, inside the theory or not:

1. The text of the body as it stands, with the definitions of its subroutines (`body_text`).
2. Buffers, sizes, loops, values and subroutines renamed in the order they are first met in that text. The name of a
   size is out by the owner's word: "size names out".
3. No size hints. The text has them (`~512` behind an extent), and they are no part of a kernel.
4. After the text, for each buffer in that order: its type, its shape with the sizes renamed, and whether it is
   loaded, stored or both.
5. The mark a split leaves on a loop (`window(… partition=true)`) stays in, with the extent of the axis it is a slice
   of, as in the old identity. It goes into the fingerprint too, and the walk compares it.
6. `sha256` over the UTF-8 bytes, with a number for the recipe in front.

So the cache write of layer 3 and the one of layer 4 are one kernel, and so is one kernel hinted at two sizes. It is
the same in every process and on every machine, because it reads a text and an order of first use. It may use neither
the `hash` of Python nor the standard hasher of Rust (`Body.exact_hash`), whose result may change with the compiler's
version. A float is written in its shortest form that reads back as the same number.

*Checked* [scratch]: a rough version of this recipe gives 1,641 hashes for the golden's 1,642 kernels. The one pair is
24 with 962, which differ in the name of a size.

**The key needs no fingerprint in it.** The fingerprint and the exact hash are both computed from the body, so the
first adds nothing to the second. I would leave it out, for the reason in Part 1: then nothing moves when the
fingerprint does. If it is wanted in the name for a person to read, it can be printed beside it.

## What follows

**The key is a fact of the body, not of the store.** I was asked to work out what it means that a key is both. It need
not be. The same body has one key everywhere, whichever store it is in and whichever came first. What depends on the
store is the *choice of the body* a live kernel is compiled from. That is a decision by evidence, as the choice of a
schedule is.

- **A kernel's name before it is looked up** is the key of the body the compiler wrote. If the lookup finds a stored
  body, the kernel *is* that body from then on, and has its name. The compile logs it once: `k_<own>` taken as
  `k_<stored>`. A pin `FAMILY@k_…` should be read before and after that step, so both names reach the kernel.
- **One program can have other kernel names on two machines**, if their stores hold other bodies. Two compiles with
  the same evidence agree. That is so for schedules today.
- **Two stores joined:** the bodies of both are kept, each under its key with its rows. Nothing is renamed and nothing
  is dropped, so the order of the join does not matter. `INSERT OR IGNORE` stays right, as one key is one body again.
  "The first spelling wins" would not have this property, and must not come in by a back door.
- **Several bodies with rows:** the fastest price wins, over all of them, under this card and regime. At equal times
  the least key wins, so the pick is the same everywhere.
- **A stored body without a row for this card is not taken.** The body is taken for its evidence. Without any, the
  compiler's own is as good, and newer.
- **A golden should hold one body for one computation**, though a DB may hold several. `add_kernel` has to ask the
  walk before it adds. A record run that finds the fresh body faster replaces the old one.

**The sizes of a row have to follow the renaming.** This is new with "size names out", and the code does not do it.
[code] A row files the sizes it was measured at by name, `{"num_tokens": 512}`, and `SearchDB.measured` compares that
text. Kernels 24 and 962 have one key now, and rows at `seq_len` 512 and at `num_tokens` 512. Under one key neither
would find the rows of the other. 296 of the golden's 1,420 rows, on 235 kernels, have a size with a name. What I
would do [mine]:

- The DB files the sizes in the order they are first met in the body, as the key does: `{"n0": 512}`. The importer
  translates, and so does each question. A golden keeps its names, as they are inputs and belong to its own body.
- After a walk the renaming it returns covers the sizes, as it covers the buffers.
- `priced_arms` gives a piece the parent's sizes *by name*. A piece may be stored under other names, so a decision has
  to say which size of the parent each size of a piece is.
- The tables `taken` and `constant` file sizes the same way, and change with it.

**The rule "Kernel Facts Are Computed, Never Stored" holds.** The key is computed from the stored Loop IR, a golden
stores none, and the DB keeps it as a key under a version, as today. "Evidence joins on the kernel's exact identity
and the context" has to be reworded: *evidence is looked up by the computation, and a row is applied to the body it
was measured on.*

# Part 3: schedules

## How a compile finds a row

[owner] for the way, [mine] for the steps:

1. **The exact hash of its own body.** If a store has it with a row, all is as today.
2. **Types and shapes.** The stored kernels with the same buffers, by type, shape and loaded or stored, whatever their
   order or names. Nearly always none or one.
3. **The fingerprint** of the live kernel and of each of those. Other fingerprints: other kernels, and done. The run
   also gives every value inside a fingerprint, which the walk needs.
4. **The walk.** Children in order where an operation does not commute. At a sum, a product or a maximum they are
   paired, those with one fingerprint first. Buffers and sizes are matched at the loads and ranges, and stay matched.
   A "yes" is exact, and returns the renaming.
5. **The stored body is renamed** and put in place of the kernel, as it stands. Its cuts, its pieces and its rows
   apply. Three facts stay those of the live kernel, as no body holds them: `split_consumed`, `placement_decided` and
   `layout_decided`. They say which decisions are taken already. [code]
6. **A piece of a cut** is a kernel, and goes through the same steps.

The fingerprint as a question about two bodies, which I had as a way of its own, is steps 2 to 4.

**Is the fingerprint needed at all, if the walk decides?** For most lookups step 2 leaves one candidate, and the walk
alone would do. It needs the fingerprints inside to pair the operands of a long sum without trying all. And the
fingerprint is what tells a test that two spellings are one. [mine]

**A wrong match would now give wrong values**, not just a slow schedule. That is why the walk has to be exact, and why
"not told" has to mean "no". Lost evidence is the only cost of a "no".

## What makes a row's schedule fit

**The row is applied to the body it was measured on.** So it fits as it did then, bare keys included. Nothing has to
be shared between two bodies but the computation.

What can still go stale is the *reading* of a stored body, when the compiler changes:

- the cut makes every reduction a subroutine and names it by its content. If the compiler prints it another way, the
  hex of a stored key is gone. Of the 422 hexes in the RTX 5090 golden's cuts only 189 stand in a stored body. The
  others are made by the compile;
- the lift builds the Tile term from the body. If it builds another one, a path leads elsewhere.

A key that names nothing is dropped, and its row is then no evidence. It is never applied to another site.

**What it costs:**

- **A body must be constructed from its text with no rewriting.** Today every Loop IR body is brought to the normal
  form when it is constructed (`LoopOp._formed`). [code] That is a second way to construct one. `AGENTS.md` says a
  body takes the canonical form at construction, and has to say: a body the compiler writes.
- **Old bodies live on** for as long as they have the fastest row. A tune measures the fresh body, and then the faster
  wins.
- **A later pass meets bodies it did not write.** One it cannot lower does not realize, and its row is dropped.

## Sites by fingerprint, beside it

[owner]: "i think we can derive site fingerprint from text and retain format". With the body travelling, which I had
called way A, this is no longer what a row's fit rests on. It keeps a key valid when the compiler prints a value
another way. **In this order** [mine]:

1. **`PLACE@s_<hex>`**, 512 keys in the RTX 5090 golden, and the kind that goes stale most easily. The deletion took
   the old hash of a subroutine's text away, so its name has to be made anew in any case.
2. **`LAYOUT@<name>`**, 18 keys, by the order of first use in place of the name of a buffer. A renamed body needs it:
   this is the one key that a renaming breaks.
3. **`STAGE@s_<hex>`**, with the first. No stored row has one.
4. **A path**, 295 keys in 74 rows. Last: it moves only if the lift changes, and a stale one fails at once.

**My three objections to naming everything by fingerprint** stand for *another* body, and way A does not need that: a
site has to exist there; an axis that is a digit has no name of its own; a time is a fact of one body.

**How a site gets its fingerprint.** In the run of the kernel every site gets its values. Its fingerprint is the
order-free sum, over the cells of its free coordinates, of a hash of the cell and the value. It costs no run of its
own. In the kernel, under the kernel's labels, two calls of one subroutine on other buffers differ, so `.1` and `.2`
go. The definition in a body keeps a name of its own, from its own text with its buffers as inputs, as one subroutine
may be called on several.

## Every kind of site, one by one

[code] for today, [mine] for what it becomes:

| Key today | What it names | What text is run | It becomes |
| --- | --- | --- | --- |
| `PLACE@s_<hex>`, `.1`, `.2` | a value that is cut out | the subroutine, over all its parameters | `PLACE@s_<hex>`, no suffix |
| `PLACE@store.<n>` | the region that stores the n-th output | none | stays; `n` counts in the order of first use in the body |
| `STAGE@s_<hex>`, `_2` | where a kept state is stored | the nest that stores the state, its value at every step | `STAGE@s_<hex>`, no suffix |
| `TILE@map.1/twist.1/inner` | a node of the Tile term | the node, over its free axes | `TILE@s_<hex>/inner` |
| `REDUCE@<route>`, `STAGE@<route>` | a node, by the same grammar | the same | the same |
| `TILE`, `REDUCE`, `STAGE` alone | the only site of that family | none | stays |
| `WORK`, `RASTER` | the whole kernel | none | stays |
| `LAYOUT@<buffer name>` | a constant stored turned | none | the place of the buffer in the order of first use |

**A route is one node and nothing more.** The path says how to walk to it, `kind.i` a step, and the last word is the
kind of the node reached: `map`, `reduce`, `inner`, `twist` or `scan`. The kind is computed from the node and not
stored. [code] So every stored path comes apart as asked: the node's fingerprint and that word. **I went through all
27 paths of the RTX 5090 golden, and there is none that does not.** I would keep the word. It tells a `map` from the
reduction whose value it passes on, a person can read it, and a stale key fails at once.

**A twisted node** folds several states together, as a softmax does with its maximum and its sum. Its value is all of
them, each hashed with its role in the recipe. A **scan** is its value at every step.

**No key names a loop.** I had expected some. The loops are meant by their order *inside a value*: the `4x8` in
`TILE=f4x8`, or the units of `WORK`. The first number is for one axis and the second for the other, and which is which
follows from the order of the axes in the body. [code] On its own body a row reads it as it was measured. On *another*
body it could land turned by 90 degrees, without a word. That is one more reason for way A. If the order ever has to
come from the computation, it is the order of the coordinates of the stored buffer, and for a sum the places its axis
ties in the loaded buffers. For a product of two matrices it also says which operand is `A`.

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
  With the last two trips it was gone. The walk has to look at any two sites of one kernel with one hash. If it says
  they differ, the key cannot say which is meant, and that is an error, raised and counted.

**The count.** [scratch] The RTX 5090 golden, the first two and the last two trips of a loop:

| Kind | Keys | Defined and alone in its kernel |
| --- | ---: | --- |
| `PLACE` on a subroutine | 425, and 87 with a suffix | 607 kernels have a decision or a key with a path. 596 were run, with 3,535 subroutines. In 595 kernels all are told apart. In the last one three share a hash, and they are copies of one value |
| of those, kernels that need a suffix today | 43 kernels | all 43, with no suffix |
| `PLACE@store.<n>` | 110 | by the order of first use |
| a path, in rows | 295 keys in 74 rows, on 61 kernels | 50 of the 61 were run. In all 50 every reduction has a hash of its own |
| a path, in kernel-set decisions | 12 | not counted apart |
| `TILE`, `REDUCE`, `STAGE` alone | 2,197 | alone by definition |
| `STAGE@s_<hex>` | 0 | no stored row has one |
| `LAYOUT` | 18 | by the order of first use |

The 11 kernels that did not run have a kind of reduction my program does not take. I counted reductions in the Loop IR
and not nodes in the Tile term, since this worktree has no built extension. A twisted node is there two reductions.
**The stored hexes are stale already.** Of the 422 names in the golden's cuts, not one is among the names my program
forms with the code of `d3819253f`. So the full restamp loses nothing here that was still alive.

# Part 4: cost

## Which trips

[owner]: "we just need to ensure that the loop nest structure matches, and we should do that by loop fusion". So: the
loops in one form, then a few trips of each, then the run. The range as written goes into the hash. `shrunk_same`
proves it right for loops that have the one form. [proof] Of the trips: "first and last two trips" [owner].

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

**The slow ones.** Of 32 kernels drawn from those that had passed 2 million statements with picked cells, 20 passed 60
million at their true sizes, which is about 15 s a run or more. With the first two and last two trips all 20 finish: a
median of 0.17 s and 2.4 s at most. With the first two alone it is 0.005 s and 0.16 s. Of all 372 that had passed 2
million, 359 finish, with 5.2 s the longest.

22 kernels have the reduction my program does not take. The rest of those not finished passed a limit of 5 or 20
million statements. Finding the loops was done by the old code, as a stand-in: a median of 0.004 s, 1.9 s at most.

## What a few trips miss

**Two spellings may be split, if the loops are not in one form.** Four trips of the loops *as written* split 139 of
the 325 form cases. All trips split 13. [scratch] So the whole weight is on the readers of loops.

- *Stores:* on 1,393 golden kernels the reader of `d3819253f` leaves a store unread in 57. In all but one the store
  stands under a test, and 52 of the 57 are kernels outside the theory (Part 6). [scratch]
- *Names:* on 732 kernels the reader refused none. [scratch]
- *Sums:* there is no reader yet, so I cannot say how many are not read. As a hint, 121 of 1,021 kernels have a sum
  whose loop never stands alone in an index.
- A loop that is not read runs whole. For a whole layer that is minutes to hours. So "not read" has to follow from the
  meaning, or one spelling is cut and the other runs whole, and they split. [proof side]

**Two different kernels may be joined.** This happened. Kernels 1427, 1428 and 1429 of the golden store one attention
layer, cut in three ways. They load different buffers, but only for places 36 to 72 of a range of 80. The first four
trips and the last four miss that, and the three got one fingerprint where types and shapes were not compared. Kernels
252 and 1423 are a second such group: they differ at place 72 of the same range alone.

- **18% of the golden's kernels have a test on a coordinate**, 85 of a sample of 480. With the first two trips alone,
  each of the 85 had a test of which one side never ran. [scratch]
- Keeping also the trips around each number written in a test tells the three apart. It took 14 s each, where 0.3 s
  was enough before, because I kept those trips in every loop. It still left tests with one side unseen in 81 kernels.
- The numbers are facts of a spelling. A test that is never true, in one body only, would then split two equal
  kernels.

So I would not keep them. **Take the first two trips, and the last two where both ends are numbers**, as the note of
the proofs session says, and let the walk find the rest. A wrong join costs a walk. A wrong split loses evidence, and
nobody sees it.

**The types and shapes of the buffers are compared first** [mine]. They cost nothing. They tell apart 1427, 1428 and
1429, as each loads other buffers. **With them, the first two and last two trips joined two pairs in 1,585 kernels,
and both pairs are one kernel**: 24 with 962, which have one key already, and 303 with 1290, told of below. The first
two trips alone joined two more pairs of different kernels, 1620 with 1638 and 1622 with 1640. The last two trips tell
those apart. [scratch]

## Types

[owner], to this model: "Yes, this model makes sense to me". **Numbers are exact, and a type is a rounding.**

- An operation at a type is the exact operation, and then a rounding to that type. A conversion is a rounding to its
  target.
- A rounding to a type that already holds the value does nothing. So a value carries one tag beside its hash: the
  narrowest type known to hold it.
- Inside one type a sum is one collection, in any order.
- The precision that a schedule picks is no part of the identity.

In the run a rounding is a function of one operand, one for each type, left out where the tag says so. My program has
a part of this. It has no tag, which is one of the gaps behind the form cases it still splits: a stated type on a
copy, and on a difference of integers. Kernels 303 and 1290 need the tag as well: `x * 1.0` at `bf16`, for an `x` that
is `bf16` already, is `x`. The walk has to compare the roundings that are left, with their types. [mine]

## A named size

- `0..N` goes into the hash as a range with an end that is a size, and no value is chosen. The trips kept are the same
  for every `N`. An index that reads `N`, as in `X[N - 1 - i]`, takes a hash value for `N`. [proof] for the first,
  [mine] for the last.
- **The size has to get a label, as a buffer does, and not its name.** Kernels 24 and 962 are one matrix product, and
  differ in that one says `seq_len` and the other `num_tokens`. By name they are two. The key of Part 2 has them as
  one. And two sizes of one kernel must not be given one value: my program did that, and it would take `N x M` for `N
  x N`.
- What can be missed: a difference below the kept trips, and one inside a clamp that reads `N`.

## A collision

[owner]: "I suppose we just use fingerprint as a hash. It can collide. To disambiguate we do structural comparison".
So two kernels are never joined by a fingerprint. A collision costs one walk. With types and shapes compared first,
one walk between different texts was needed in 1,585 kernels, for 303 and 1290. [scratch]

- **A walk that says "no" is counted**, and both bodies are written to the log. It is no error: the two stay two
  kernels.
- **The count is worth reading.** It says that the kept trips miss something, or that the walk does. No second
  fingerprint is needed for either.
- By chance alone it is below one in `2^60` [proof side, argued]. Every join I saw came from trips or cells left out.

**A gain seen on the way.** Kernels 303 and 1290 are one product of a layer. One multiplies by `1.0` at the end. The
old identity has them as two, and the fingerprint as one. The walk has to see it too, so it has to walk built terms,
in which `x * 1.0` is `x`.

# Part 5: the clustered identity is dropped

[owner]: "clustered identity dropped". The key of Part 2 takes its place wherever it named a pool, keyed a memo or
found a decision to replay.

**Why.** It cannot be had from the fingerprint for sums, differences and products, the family used most. In any values
that follow the laws, `0 * x = 0` and `0 + x = x`. If a sum and a product are one step, then `x = 0` for every `x`,
and all kernels are one. And it was no evidence anywhere. [code]

**What changes for a compile.** Two kernels that differ only in an operation, as `relu` and `tanh` at the end of one
product, now decide each for itself. On the 814 golden kernels I got through, no two shared the clustered identity
without sharing the exact one [scratch], so nothing is lost there. The id of a pool is also the seed of the random
draw from it, so the draws change once.

## What goes with it

[code], read at `be264aea6` of `prototype/subroutine-three-steps`. There `canonicalize_identity` already ends in
`not_built` for both readings.

| Where | What goes | What is left |
| --- | --- | --- |
| `crates/emmy-ir/src/identity.rs` | the argument `cluster`; in the tests `clustered_key`, `a_clustered_identity_is_of_the_compute_unit`, `the_clustered_identity_keeps_which_operand_a_sum_subtracts` | one reading |
| `crates/emmy-ir/src/elementwise.rs` | the field `cluster`, its value on every operation, `cluster_representative`, the words in the head | the table of operations |
| `crates/emmy-ir-py/src/lib.rs` | `OP_CLUSTERS` | |
| `crates/emmy-ir-py/src/body.rs` | the argument `cluster` of `_identity` | |
| `crates/emmy-ir/src/protocol/mod.rs` | the test `a_statement_type_holds_its_elementwise_operation_as_op`, whose reason is the clustered reading, unless something else needs that name | |
| `crates/emmy-ir/tests/cases.rs` | the second half of `identities` | the exact one |
| `emmy/compiler/ir/elementwise.py` | the import of `OP_CLUSTERS`, `_OP_CLUSTERS`, `cluster_representative`, their comment. Only a test calls them | |
| `emmy/compiler/ir/stmt/glue.py` | `cluster` of `canonicalize_identity`; `structural` of `Body.identity` and `Body.structural_key` | the two methods |
| `emmy/compiler/ir/base.py` | `_typed_identity_clustered`; `structural` of `identity_key` and `_body_identity` | `with_io`, `with_knobs` |
| `ir/body_op.py`, `ir/loop/ir.py`, `ir/tile/ir.py`, `ir/cuda/ir.py` | the same argument in what they override | |

**These took the clustered reading by default, and take the key now:**

- `040_schedule.py`: the `pool_id` of the CPU forks and of the classic ones;
- `pipeline.py`: `_remember_structural_decision` and `_replay_structural_decision`;
- `policy/greedy.py`: `_decision_key` where a fork has no `pool_id`, and `_kernel_set_key`;
- `graph.py`: `Graph.structural_key`, at the body of an op and at a `TileOp`.

**These say `structural=False` and only lose the word:** 39 lines under `emmy/` and 53 under `tests/`. A call without
it meant the clustered reading before and means the exact one after. So the argument should go in one change, or a
call left behind changes its meaning without a word.

**Tests.** `tests/compiler/ir/test_elementwise_clusters.py` goes whole. In `tile/test_identity_key.py` the test of
`relu` and `tanh` turns round: they are two kernels. `test_loop_op.py::test_identity_binds_buffer_types_to_roles`
loses its untyped line, and `test_kernel_wire.py::_identities` its second half. In `test_graph_structural_key.py` the
words about clusters go, and the test stays. One case in `forms/identity/names_and_orders.loop` was written for the
clustered reading. It stays as a case of the exact one, without that comment.

**Texts:** `GLOSSARY.md` (structural identity), `crates/emmy-ir/ARCHITECTURE.md`, and under `emmy/compiler/` the
`ARCHITECTURE.md` of `ir`, `ir/tile`, `pipeline` and `pipeline/passes`; the heads of `structural.py` and
`kernel_cache.py`; `tests/compiler/forms/ARCHITECTURE.md`. In `plans/clean-slate.md` the lines that keep
`cluster_representative`, and those that ask what the clustered fingerprint needs, are answered.

**What stays, though it has the same words:** `structural=True` on a `DeferredFork` and `_structural_domain`, which
mean a decision about kernel boundaries; `structural_key` of `Context`, `Dim` and `Structural`; the output equivalence
clusters of the splicer; the clusters of a twist; a cluster of CTAs.

# Part 6: kernels outside the theory

[owner]: "Maybe just a text hash or something simple. We don't have many of those kernels, so it is ok if they'll be
unique."

**The hash is the key of Part 2.** Every kernel has it. A kernel outside the theory has no fingerprint beside it, so
its lookup ends at step 1. Two spellings of it are two kernels. Nothing else is special.

**How the compile tells.** One function of the body, asked before a fingerprint is taken [mine]:

1. *A store at a loaded index:* does an index of a store read a value that comes from a load? One look at the body.
2. *A store a loop repeats at one cell:* are there two different trips of the loops around it with one index? One
   question of emptiness. It need not be asked where each loop stands in the index as a plain digit.
3. *Two stores that may fill one cell:* the same question for each pair of stores of one buffer. It need not be asked
   where one coordinate is a different number in each.
4. *A launched kernel* is known by its kind of op. `CudaOp` hashes its code and launch sizes already, and that stays.
   [code]

"Not told" counts as outside. Then one spelling may be judged inside and another outside, and evidence is lost. No
wrong match can come of it.

**A loop over a window that a split makes is inside** [owner]: "Windows inside". Its mark goes into the hash. A window
is a mark on a loop that says which axis it is a slice of. In the goldens of the RTX 5090 and the H100 every window
comes from a split over workgroups. Its range is plain: `3880 * p0 .. 3880 * p0 + 3880`. The theory reads a range that
moves with an outer loop, and my program ran them. As outliers they would have been 126 more kernels. Another kind of
window does not occur in these two goldens. If one comes, it is outside until someone decides. [mine]

**What the mark is, and where it goes.** [code] The old identity took two things of a window: the flag `partition`,
and the *extent* of the parent axis. It took no name of the parent, and there is no offset to take: where a loop walks
is its range, which was hashed apart. So as a number the mark is a hash of the flag and that extent, a number or the
label of a size. It needs no buffer and no place of an axis.

It goes where the range of its loop goes. All 219 marked loops of the two goldens are loops of a reduction with no
store inside [scratch], so that is into the hash of the reduction's value. As a term of its own it would not say which
loop it marks.

**It says nothing about the values.** The range says which cells are read, so for the values "provenance" is right.
But it decides what the compiler may do with the kernel [code]:

- a kernel with the mark is offered no second split, and the `g` half of a `REDUCE` pin is taken off;
- where the parent's extent is the loop's own, the kernel is the one that merges the parts, and a pin that does not
  fit is no error;
- the walk leaves from the start of the block. Without the mark it runs from zero and tests each position.

So a stored body in place of a live one that differs only in the mark gives the *right values*. What goes wrong is the
rest: a part could be split again, and its workspace would have the name of the first one's. That is the reason to
keep the mark. No two kernels of a golden differ in it alone. [scratch]

## What the kernels outside are

Counted by a script over the stored bodies [scratch], unless marked. The kinds are my reading of the bodies. **62 of
the 1,642 kernels of the RTX 5090 golden, and 57 of the 1,431 of the H100.** An earlier version said 63. One of them,
1270, stores at a plain loop variable behind a `let`, and was counted wrongly.

| Reason | RTX 5090 | H100 |
| --- | ---: | ---: |
| a store at a loaded index | 57 | 53 |
| one cell stored by several trips, at a plain index | 5 | 4 |
| two stores that may fill one cell | 0 | 0 |
| a launched kernel | 0 | 0 |

The second line leaves out the first. The scatters, 10 and 11 of the first line, have both reasons. Whether trips meet
at a loaded index is the next table. **The number is closed, and is no lower bound any more:** for every other store
of both goldens the script shows from the index that no two trips fill one cell. That covers sums such as `256 * a +
b`, and `a / 128` beside `a % 128`.

| What it is | RTX 5090 | H100 | Can two trips fill one cell? |
| --- | ---: | ---: | --- |
| write of keys and values into the cache, one row at `position[0]` | 6 | 6 | no |
| the same for several rows, at `position[0] + row` | 16 | 16 | no: the step is one, and there are at most 256 rows for 262,144 places |
| the same, with the places in an array that another kernel made | 20 | 16 | not by the kernel alone |
| the eight best of 256, scattered by rank | 10 | 11 | **yes, always**: every rank from 8 up goes to cell 8 |
| tables of the page cache, at loaded slots | 5 | 4 | not told; some send all misses to one spare cell |
| last state of a recurrence, stored at every step | 3 | 3 | yes, and the last step stands |
| part of a split that adds into memory, `+=` | 2 | 1 | yes, and it is a sum |

In 6 of the 20 a piece of the same cut stores the array, as `position[0] + row`. I did not find the maker of the other
14.

**How large they are.** The lines of a stored body are its statements, with loops and heads of subroutines counted.

| | Least | Median | Most | All kernels, median |
| --- | ---: | ---: | ---: | ---: |
| stores, RTX 5090 | 1 | 2 | 6 | 1 |
| lines, RTX 5090 | 7 | 45 | 198 | 22 |
| stores, H100 | 1 | 2 | 8 | 1 |
| lines, H100 | 7 | 52 | 198 | 23 |

On the RTX 5090, 39 of the 62 have no ordinary store, 22 have one and one has three. None has more than five. On the
H100 one has six, a table of the page cache. The one ordinary store is mostly the turned queries, computed next to the
keys. So they are no large fused kernels with a small write in them.

**How much time.** Only 541 of the golden's 1,420 rows have a time: a restamp takes it away. For 579 more I took the
last time the same row had in the history of the file, from before its kernel was keyed anew. That gives a time to 965
kernels, 29 of the 62 among them. So these are shares of what is timed, on one card, each kernel once, however many
layers use it:

| | RTX 5090 | H100 |
| --- | ---: | ---: |
| best row of each kernel, summed | 121,226 us | 230,344 us |
| in the kernels outside | 1,108 us, 0.91% | 1,124 us, 0.49% |
| of that, one kernel: the last state of a recurrence | 974 us, 0.80% | 1,009 us, 0.44% |
| all stores at a loaded index | 129 us, 0.11% | 111 us, 0.05% |

This sum counts a kernel and its pieces both. With each traced kernel once, at its cheapest set of pieces, 357 of 474
have a price, and the share is 0.17% (H100: 0.07%). Two large kernels outside have no time, 1630 and 1635, a whole
layer with a recurrence.

## If whole numbers are computed in the run

[owner], as relayed: whole numbers are computed in a run on actual numbers, "one run is one possible input". Then a
store at a loaded index is a store at a plain cell in each run. What that brings in [mine]:

- **22 of the 62 for certain** (22 of 57 on the H100), where no two trips can meet: 0.007% of the time.
- **20 more, and the tables where no trips meet, on runs in which the loaded places differ.** Where two are the same,
  the kernel has no fixed answer on a card, as the threads race. So a run has to choose places that differ. The kernel
  does not say so, which makes it a rule of the run and no fact of the body.
- **Not the 10 scatters.** 248 trips fill cell 8 in every run. The order decides what is in it.
- **The other 5 need no loaded number, but a rule each:** a sum into memory is a sum over the trips, and a cell stored
  at every step holds the last one. The second is where nearly all of the time is.

**One such store among ordinary ones.** 23 of the 57 kernels with a store at a loaded index also store a buffer
plainly. They are hashed whole, as the owner said.

## A load of a cell the kernel stores

[owner]: **"By value"**. A load of such a cell reads the stored value, wherever the store stands. So the order of two
nests and the direction of a loop are no part of what a kernel computes. The six form cases that my program split say
just this, and need no new decision: `reader_given_ahead_of_its_store`, `ring_of_a_state…`, two of `step_and_value…`,
`two_states…` and `state_and_the_value…`.

**One exception, for the hash and the walk only.** [owner]: "I don't mean to force the split. I mean just use this
trick for hash computation and comparison". A stored buffer has two values: what came in, and what is stored. A load
of a cell that would *depend on itself* is read in the order written: what came in if its store has not run yet, the
stored term after.

- `B[i] = B[i] + X[i]` is `Bout[i] = Bin[i] + X[i]`.
- In the kernel of the open wrong-value fault every trip loads one cell, which the last trip stores. So all its trips
  read what came in.
- For such a kernel the written order goes into the hash, and the walk compares it. Its loop is not turned, and not
  cut to a few trips. No kernel boundary is forced.

**How it differs from the mix I had proposed.** Mine asked *where* the store stands: between two nests the order said
nothing, between two trips of one loop it did. His asks whether the cell *depends on itself*. They part in two places:

- *One loop, no cell that depends on itself:* `for i, downwards: O[i] = B[i - 1]; B[i] = X[i]`. By mine the load reads
  what came in, as its store runs later. By his it reads `X[i - 1]`, as in the loop upwards.
- *Two nests with a cell that depends on itself:* one nest stores `T` from `B`, the next stores `B` from `T`. Mine had
  no answer. By his, the load of `B` reads what came in.

His is the better rule: it asks the computation, and mine asked the text.

**What it means for the run** [mine]. A load may stand ahead of its store in the text, so the run has to go and
compute the stored cell when a load asks for it. A load that meets its own cell again on that way is one that depends
on itself. The stored cell may also belong to a trip that was not kept, so it is computed for the load and not looked
up. My program does neither: it runs in the order of the text.

**The cost of the exception is small.** None of the 1,642 kernels of the RTX 5090 golden loads a buffer that it
stores, by name, and none of the 1,431 of the H100. [scratch]

# Part 7: the way there

In the order of `plans/rebuild.md`. "Full restamp, refit and rebuild", and done is "green CI" [owner].

1. **The key**, for every kernel, and the check for a kernel outside the theory. It needs no reader, so it can be
   first. Verify: the same in two processes and under two hash seeds; a cache write of two layers is one; one kernel
   hinted at two sizes is one; one body written with two names for a size is one, and a row of either is found from
   the other.
2. **The loops of a sum**, read and counted. Verify: every form case with several spellings gives one nest.
3. **The fingerprint.** Verify: one for each form case, but for the outliers; a kernel with a cell that depends on
   itself keeps its written order, and the wrong-value kernel turned round gives another one; the hexagon under other
   names gives one, and the two triangles another; against the old identity on the goldens, every difference read.
4. **The walk.** Verify: 1427, 1428 and 1429 are three, 252 and 1423 are two, 303 and 1290 are one; the renaming it
   returns turns one body's answers into the other's.
5. **A body taken as it stands**, and the lookup as one `SearchDB` method, pieces included. Verify: a DB that holds
   one spelling prices the other; two DBs joined in both orders give one pick; a stored body and the compiler's own
   give the same answers.
6. **The keys of sites**: `PLACE` first, then `LAYOUT`.
7. **The clustered identity** goes, by the list in Part 5. It needs no other step, so it can be done at any time.
8. **Restamp, record, refit.** A restamp now asks: is the stored kernel still one the program lowers to, by the walk?
   Then it stays as it is.

**To count in step 5:** how often a live kernel is not found by its text and is found by the walk. That is the whole
gain of fingerprint and walk for evidence. If it is nearly zero, they are a good test and no more.

**Tests that hold things by identity today:** `forms/identity/`; the gate under several hash seeds, which compares
texts and so tests the body writer; `test_no_corpus_row_is_of_a_kernel_the_compile_never_forms`;
`test_fold_loop_stores.py`, which wants one identity for two spellings and now has to ask the walk; the pinned
identities of `test_db.py`. [code]

**What would stop it:** a wrong value from a body that was taken; the loops of a sum read differently in more than a
few spellings; a walk that says "no" for a pair that is one more than now and then.

# Part 8: how many loop trees are forced

[owner], on the order and the sharing of loops: "Count first. Count on the goldens how many kernels have a forced
tree, and what the rest look like". Every number here was counted by a script over the stored bodies [scratch], unless
marked. It read 1,610 kernels of the RTX 5090 golden and 1,399 of the H100. It leaves out 32 of each that hold a
recurrence.

**About three of four trees are forced. The rest are ordinary kernels, and the loops shared by range alone are mostly
those of kernels with several outputs.**

## What was counted

- *A statement* is a store, or a sum or maximum over a loop. Its loops are those around it that it reads, and those it
  runs over. Two copies of one reduction in one place are one.
- *A tie* joins loops of two statements with one range: both have their variable alone, at one coordinate of one
  buffer. A digit, a clamp, a test, a variable plus a number and a loaded number are no tie. Also counted was "the
  same expression of loops at the coordinate". With it 1,170 are forced on the RTX 5090 in place of 1,169, and 1,158
  written out.
- *A value is a tie too* [mine]. Where a statement reads a sum that the kernel computes, the sum is a table over the
  loops it depends on, and it is read at the reader's loops. The proofs also take a sum as a cell that is stored.
  Without this tie nothing joins a sum to its reader, and the test is empty: 1,598 of the 1,610 pass.
- *An axis* is what ties join. *Forced:* the sets of statements of any two axes are nested or apart, and no axis has
  two loops of one statement.

No kernel read here loads a buffer that it stores, and none of the 64 left out does. So a tie through a stored buffer
never occurs. What a kernel computes and reads again is a value.

## How many are forced

| | RTX 5090 | H100 |
| --- | ---: | ---: |
| kernels read | 1,610 | 1,399 |
| **forced** | **1,169**, 73% | **1,010**, 72% |
| of these with one statement only | 135 | 118 |
| not forced: two sets overlap | 404 | 348 |
| not forced: an axis with two loops of one statement | 28 | 31 |
| not forced: both | 9 | 10 |

**Reads settle a few more.** In 42 of the 441 (H100: 43 of 389) one side of every conflict cannot be shared anyway,
since a statement needs the whole loop of the other. That leaves 399 and 346 with a real choice, a quarter of all.

**What overlaps** [mine, by reading; counted by script]:

- *A sum over an axis of a value computed in the kernel,* 226 of the 413 on the RTX 5090. Attention is one. The score
  has the key and no output column, the store has the column and no key, and the last sum has both.
- *Two products over one input,* such as gate and up: the other 187, of which I read only a few. The products share
  the loop they sum over, and each shares its column with its own store.

## Does the body share what the ties say?

Two readings: the body as stored, and the body written out, which is what the Tile lift reads. Writing out groups the
loops again, in 246 kernels of the RTX 5090.

| Forced kernels | RTX 5090, stored | written out | H100, stored | written out |
| --- | ---: | ---: | ---: | ---: |
| exactly the ties | 785 | 804 | 679 | 697 |
| more: a loop shared without a tie | 85 | 102 | 64 | 82 |
| less: a tie in two loops | 285 | 247 | 253 | 213 |
| both | 14 | 16 | 14 | 18 |

*Why less,* by kernel, RTX 5090 written out: in 236 a load needs the whole loop, as where a row is normalized and then
read. In 87 the two loops stand under different outer loops. In 30 the loops stand side by side and I see nothing in
the way: two sums over one input, in kernel 1024.

**The loops that two or more statements share, over all kernels:**

| What ties all their statements | RTX 5090, stored | written out | H100, stored | written out |
| --- | ---: | ---: | ---: | ---: |
| all shared loops | 6,039 | 5,917 | 5,382 | 5,398 |
| values alone: a sum inside its reader | 5,299, 88% | 3,926, 66% | 4,735, 88% | 3,550, 66% |
| a stored buffer | 0 | 0 | 0 | 0 |
| a common input is needed | 322, 5% | 1,082, 18% | 283, 5% | 1,123, 21% |
| **not all are tied** | **418, 7%** | **909, 15%** | **364, 7%** | **725, 13%** |

So "most of what real kernels share is not tied by any index" does not hold once a value counts as a tie. Of the loops
that values alone do not tie, about half have no tie: 56% as stored, 46% written out. By indexes alone, with no value,
it does hold: 6% of the shared loops are tied throughout and 17% in part.

**Where range alone decides is the kernel with several outputs.** 446 kernels of the RTX 5090 have two or more stores,
and 418 of them have a loop around every store. In 141 no such loop is tied, in 150 some are, in 127 all. H100: 350 of
376, and 109, 122, 119. Of the loops that are not all tied, 336 of 418 as stored, and 694 of 909 written out, join
parts that each store. Typical are the queries, keys and values of one layer, each normalized from a buffer of its
own.

**Size.** The median kernel has 2 statements and 3 axes. The most are 699 statements, in 1619, and 55 axes, in 678.
Copies of a value in several places are counted there. Written out it is 527 and 43, both in 678.

## What the lowering needs

[code] unless marked.

- **It needs one loop.** The grid is peeled off a single chain of loops: where two nests stand side by side, peeling
  stops (`_peel`). After that only an axis on the path of *every* store joins the grid (`promoted_sweep`), and it is
  compared by name. Loops of two nests get two names.
- **It has that one loop because the lift writes the body out first.** That is the normal form again, and it pairs
  loops left without a tie by their range. So today a stored body could keep them apart, and the lift would join them.
  If the normal form stopped that, nothing else would.
- **One place finds a common sweep itself,** `_align_owned_sweeps`, from equal ranges and equal loads. It serves the
  piece of a cut that is formed again, with one store for each region, and not a whole kernel.
- **What would get slower** [mine, not run]: the 141 kernels would have no loop in common, so no grid, and would run
  in one block. The code says of a like case, a sweep it refuses to share, "slow, and correct". The 150 would keep a
  smaller grid. A cut that gives each output a kernel of its own still helps, at the price of more launches.

## What follows

[mine] The ties cannot replace the pick. A quarter of the kernels have a real choice, and in about a quarter of the
forced ones some tie is not one loop, mostly since a load forbids it. They can go first: where the tree is forced and
every load allows it, there is nothing to search. For loops of one range and no tie there are two ways. The form pairs
them, as today, and needs a rule for which pairs. Or the form leaves them apart, and the lift pairs them for the grid.
The second takes the choice out of identity, and needs `_align_owned_sweeps` to serve whole kernels.

# Closed, and open

**Closed by the owner:** the stored body is taken as it stands; a load of a cell the kernel stores reads by value, and
in the order written only where the cell depends on itself; a type is a rounding of exact numbers; the key is an exact
hash of the stored body; a collision is settled by the walk; kernels outside the theory take a text hash; the format
of the keys stays; full restamp, refit and rebuild; done is green CI.

**Settled by proof:** loops may not be made smaller as they are written (`no_shrink`), only once they have their one
form (`shrunk_same`).

**Closed last**, all four as recommended. [owner]: "Take all four. Windows inside, clustered identity dropped, size
names out, first and last two trips".

1. A loop over a window that a split makes is inside the theory, with its mark in the hash.
2. The clustered identity is dropped, and the key takes its place.
3. The name of a size is no part of a kernel.
4. The first two and the last two trips of each loop are kept, with the walk behind it. The last two only where both
   ends are numbers, as `0..N` has no last trip to run. A loop with a cell that depends on itself runs whole.

**Open, for the owner:** nothing.

**No longer fits, and is for the rebuild:** the sizes of a row are filed by name (Part 2).

# Limits of what is here

- The program is an interpreter written in a day. It leaves out one kind of reduction and most of the rule for types,
  and it loads what a kernel stores in the order of the text and not by value.
- The one form of the loops was the old normal form with its loops in their digits. The new readers may do better or
  worse.
- I looked at every group of kernels with one fingerprint. A difference that the trips miss, and that no second kernel
  of the golden shows, I cannot have seen.
- Not measured: the exact comparison, how often a compile asks for an identity, and the sites of two bodies of one
  kernel.
