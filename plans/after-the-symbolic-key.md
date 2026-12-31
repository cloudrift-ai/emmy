# After PR #1710: the fixes that are left

PR #1710 made the key (what a kernel stores) the identity of a kernel, and stopped rewriting every body into one agreed
text. Some kernels lost a schedule, a match or speed. This plan says what to fix, in which order, and what is already
known about each. Written 2026-12-30.

Every loss has a strict expected-failure mark in the tests, `known gap (#1710, <cause>)`, and the mark says what is
lost. To list the tests of one cause:

```bash
grep -rn "#1710, chain-written-out" tests
```

A fix is done when its marks are gone and the tests pass. A mark is never widened to hide a wrong value. The exception
that allowed the marks was for #1710 alone: a later PR adds none.

## Decisions that stand

These are the owner's. Do not reopen them; build within them.

- The key is the identity. No kernel owes one written text, and no pass may ask for one.
- Normalization takes no knob and no rule for one shape. Fusion has no gate.
- A clamp stays in the index. A reader that needs the range of a masked step takes it from the mask.
- The roll takes a step of several subroutines only where the body would not end written out (2026-12-28).
- Work out a method with the proofs before adding a workaround.

The design notes of #1710 left the tree with it. Fetch the PR's history with `git fetch origin pull/1710/head`, then
read one with `git show d907a26a3^:plans/rebuild.md`; `solver.md`, `normal-form-gaps.md` and `subroutine-form.md` are
there too. They are long, and parts of them are superseded: the `ARCHITECTURE.md` files are the design in force.

## Order of work

### 1. Chains of steps that are not rolled

The largest group: 108 of the 209 marked tests. Causes `chain-written-out`, `chain-too-long`, `roll-not-found`,
`roll-seed`.

A model writes a recurrence as separate steps:

```text
s1 = f(s0, x[0])
s2 = f(s1, x[1])
s3 = f(s2, x[2])
```

Rolled, this is one loop over `t`, launched once a step, with a buffer for the state. Written out, `s3` holds the text
of `s2`, which holds the text of `s1`. The kernel then has no state to cut at or to keep, and the text grows with each
step.

- **Where:** `chains_rolled` in the crate's `normalize/roll.rs`, and the limit of 256 statements for each one the body
  came with in `normalize/plain.rs`.
- **Worst cases:** a Gated DeltaNet prefill of 8 chunks of 8 tokens would write 2.4e20 statements. Program 78 of the
  Qwen3.6 RTX 5090 golden is refused by name.
- **On the card such a kernel hangs.** Three GPU tests are not run for it: a launch passes the runtime's 62 s limit, and
  then holds the card until its process is killed. End the process before you run the next test.
- **Needs the owner first:** a short chain ends written out, so by the rule above it is not rolled. Most of these tests
  need it rolled. Ask whether the roll should take every chain it finds. Bring the count of goldens whose identity would
  move, and the time of a compile.

### 2. NVFP4 products, up to 60 times slower

The thread grid lost its split into blocks. A store over 32 blocks and a store over the 256 values in them no longer
share a loop, so every value computes its block's scale again.

- **Written already:** branch `grid-axis-proposal`, local to the owner's Mac and not pushed. Commit `469a08b68` shares
  the loop over the blocks. It moved the identities of 46 of 1,570 RTX 5090 kernels and no key, when it was written.
- **Do not take `cb9c6e016` alone.** It fixes `fold-names-no-loop`, and turns four masked tests red until item 3 is in.
- **Not checked:** the full suite and any GPU run. Rebase it, then measure the NVFP4 rows on an RTX 5090.
- **Marks:** `blocks-apart`, then `fold-names-no-loop`.

### 3. State under a mask

Cause `mask-clamp`, 16 tests: done. The written kernel keeps the clamp, and the form a schedule takes reads each state
where a step uses it (`states_where_used`). One of the tests had another cause, and its mark says it now: it asks to
keep a value that reads a recurrence (`no-keep`), and the kernel's one subroutines are its recurrences, so no value has
a name to be kept under.

One chunk of the gated delta rule (8 tokens, 48 heads, width 128) takes 39 us on an RTX 5090 as the compile picks it
with nothing measured: it cuts the kernel. It took 113 us before #1710. Open is only that kernel forced whole: 2.2 ms
as the cost model picks it, and at `WORK=t32` 22.8 ms with its states in global memory and 71.2 ms in shared memory,
against 0.9 ms before #1710. The likely cause is that every cell computes the norms of the rows again: a value a loop
repeats has no name any more, so nothing stores it once.

Cause `mask-range`, 1 test, is another thing and is open. A causal mask bounds the keys a query folds, and the split of
a reduction reads the loop's extent alone, so 512 keys are split where 128 are folded.

### 4. Kernels that got slower

Measured on an RTX 5090 with the stored schedule, against `main`.

| Kernel | Slower by | What is known |
| --- | ---: | --- |
| Vision tower normalization, after the block and in the merger | 7.3 to 24.6 times | Only one of its two reductions can be scheduled |
| Softmax over a product, cooperative rows | 1.9 to 10.5 times | One launch group a cell instead of one a row |
| One sum of sigmoid weights | 3.2 times | Not explained; perhaps each unrolled copy computes the shared weights |
| One pointwise kernel, unrolled tiles | 2.0 to 2.9 times | The two axes of the tile changed places |
| One matrix product | 1.9 times | `ptxas` gives it 40 registers instead of 255 |

The compiler itself is slower on some of these: the `gdn-recurrence-join` case of `test_fold_loop_stores.py` takes 209 s
on the card where `main` takes 50 s.

Name the piece that holds the time before explaining a row. A fix is a cut, a schedule or lowering coverage, never a
smaller fused region.

### 5. The smaller causes

| Cause | Tests | Start from |
| --- | ---: | --- |
| `key-refuses` | 14 | The kernel is found by its text alone. Mostly a name read ahead of its binding |
| `cut-gone` | 9 | A stored cut the fresh kernel does not offer. Check first whether a new tune finds a better one |
| `refused-by-name` | 8 | Loads and stores that wait on each other, trip by trip |
| `key-lost-match` | 7 | One computation, two keys. A new law of the key needs its proof in the same PR |
| `two-walks` | 7 | The lowering loads each cell of a row twice |
| `name-twice` | 6 | A body that binds one name twice |
| `read-ahead` | 2 | See below |
| `statistic-row-gone` | 6 | The reader of a head-major product offers no flat row statistic |

The rest have one to three tests each, and their marks say all that is known.

`read-ahead` is new and its cause is not found. The state step of a tiny Gated DeltaNet block, traced for two or four
tokens and fused whole, stops in the kernel compiler: a register row's copy of a value (`in0__48__c636__ar0`) is read
before it is defined. `main` compiles the two-token one; at four tokens it was still compiling after 5 minutes. A first
place to look is `_hoist_k_invariant` in the lowering of the scalar tile, which splits a contraction's operand into what
stays in the loop and what moves out. That is a guess. Reproduce it inside pytest: a script outside the suite samples
many more schedules and takes over ten minutes.

## Measurements and the cost models

- **Timings to record.** `main` had 3,614 golden rows with a time, and #1710 has 2,828. Each card needs a record run;
  the `refresh-golden` skill owns the flow.
- **RTX 5090.** 76 golden rows lost their time. 36 build under their stored schedule and only need measuring. 25 have
  no recorded path from their parent and 13 compile to other kernels, so those need a tune. 2 name a setting that no
  longer applies.
- **Order.** Record after items 1 to 3. They move kernels, and a changed golden means another refit and another gate.
- **The nightly gate is red.** 12 slices of the cost models hold a miss that is on no list. The owner left them for the
  refit after the new timings (2026-12-30). Do not add them to `KNOWN_MISSES` before that; if one is still there after
  it, ask the owner. The refused Qwen3.6 program fails one more nightly test.

  | Card | Cost model | Slices |
  | --- | --- | --- |
  | A100 | placement | 1, 4, 5, 12, 19, 23, 25 |
  | H100 | placement | 2 |
  | H100 | schedule | 21 |
  | RTX PRO 6000 SE | placement | 3, 25, 29 |

- **Two RTX 5090 rows do not finish.** `emmy golden realize` compiled them for almost two hours each before it was
  stopped. Find them with a time limit a row; they are likely chains of item 1.
- **Two rows of other cards are as slow.** Row 166 of the RTX 4090 golden and row 0 of the V100 golden of
  Qwen3.8-27B-AWQ-INT4 are one whole layer over 512 tokens, with the chunks of its recurrence written out. The lift
  takes 65 s and a compile over ten minutes. They are chains of item 1. The lift reads the products of such a layer
  apart, each with a copy of the sums they share: 189,000 statements for 70,000. Today only dead constants hide it from
  the stored kernel.

## How to check a fix

1. Run the tests of its cause, then the crate tests of the whole workspace in debug mode with the lint, as CI does.
2. If an identity moved: the version of the tune DB, a restamp of the goldens, candidates and corpus, and the times put
   back only where the compiled code does the same work.
3. The full suite takes about 13 minutes on 56 cores and the nightly gate about an hour; use a rented machine. Set
   `EMMY_TUNE_DB` and `EMMY_CUBIN_CACHE` to scratch paths in every run outside pytest.
4. Compare values on a GPU before trusting a kernel that schedules in a new way.
