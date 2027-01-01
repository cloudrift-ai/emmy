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
- The roll may take every chain of steps it finds, if it measures well (2026-12-31; it replaces the decision of
  2026-12-28). What it takes: a chain is a recurrence where writing it out would compute a state more than once. Any
  other chain is the operations it is, and is rolled only where the body does not end written out.
- Work out a method with the proofs before adding a workaround.

The design notes of #1710 left the tree with it. Fetch the PR's history with `git fetch origin pull/1710/head`, then
read one with `git show d907a26a3^:plans/rebuild.md`; `solver.md`, `normal-form-gaps.md` and `subroutine-form.md` are
there too. They are long, and parts of them are superseded: the `ARCHITECTURE.md` files are the design in force.

## Order of work

### 1. Chains of steps: what the roll leaves

The roll finds the recurrences a model writes as separate steps, also one inside the step of another, from the first
step to the last. `crates/emmy-ir/ARCHITECTURE.md` owns the rule. It asks whether writing the chain out computes a state
more than once, because of whole layers that read a history of four tokens as a sum of four terms, written term by term:
rolled, one such layer (program 418 of the RTX 5090 golden) compiled to 4 kernels instead of 2.

What is left:

- **The outputs of the chunks stay apart** (`chunks-copied`). The next step. A model stacks what each chunk gives, so
  the kernel holds one copy of the output's work for each chunk, each under a test on the chunk. They are one value
  read at the chunk. Until they are, a value of a step cannot be kept, a tile over the sweep is not offered, and the
  kernel grows with the chunks. The smallest case is `_KEPT` of `test_kept_value.py` at two chunks:

  ```text
  for c in 0..2:  o[c] = select: f(s0, q[0]) when c == 0;  f(s1, q[1]) when true
  ```
- **A chain whose steps also read what it starts from is not rolled** (`chain-written-out`). `a = a + eye[i] * (low[i]
  @ a)` starts from `low` and reads it at every step (`_INVERSE` of `test_carry_split.py`). With another matrix in the
  place of `low[i]` its 7 steps are one loop.
- **The first and the last step of a row loop stay apart past 8 rows** (`chain-written-out`): 13 of 15 steps of 16 rows
  are rolled, 7 of 7 of 8 rows. The key goes through every trip of a loop of 8 or fewer, so the likely cause, not
  shown, is that it has no law past that for a test that pins a coordinate to one number.
- **Two tiles of one output**: a row that tiles the products of two chunks is offered, and the binder refuses it.
- **The Qwen3.5 delta rule compiles slowly**: 9, 20, 36 and 190 s at 1, 2, 4 and 8 chunks of 8 tokens. Name the pass
  that takes the time first.
- **Three corpus cases** store a cut that names the steps as they were (`cut-gone`): record them again on their card.

### 2. A fold that names no loop

Done: no mark of `fold-names-no-loop` is left.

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
| `key-refuses` | 5 | The kernel is found by its text alone: it stores a cell twice, or loads a cell it stores |
| `cut-gone` | 9 | A stored cut the fresh kernel does not offer. Check first whether a new tune finds a better one |
| `refused-by-name` | 8 | Loads and stores that wait on each other, trip by trip |
| `key-lost-match` | 7 | One computation, two keys. A new law of the key needs its proof in the same PR |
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
