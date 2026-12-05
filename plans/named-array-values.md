# Keep shared array values as subroutines, and make a carried state one of them

Written 2026-12-04. Not started. No branch yet.

## The problem

A value that a later statement reads at cells other than its own has two spellings today. It is inlined into its
reader and recomputed, or it is cut into a kernel of its own that writes a global buffer. The only array a kernel
keeps for itself is a carried state (`Carry`).

The 5090 goldens show both costs (survey of 2026-12-04, recorded rows only):

- Recompute. The readout norm of Qwen3.6 `gdn1024` runs 347 µs of a 919 µs root: a statistic over a 128-wide row,
  computed again for each of its 128 cells. The query and key norms of the prefill attention root in the hardware
  golden run 459 and 228 µs for the same reason.
- Launches and global buffers. Qwen3.6 `gdn1` (one token) is 22 kernels and 38.3 µs; 19 of them run 3 µs or less and
  sum to 23.7 µs. The substitution of the Gated DeltaNet prefill is 7 chained kernels (15 to 40 µs), each writing
  16 KB per head and chunk for one reader.
- Outside Gated DeltaNet and decode-size roots the cost is about 1% of recorded time. MLP, expert and attention
  chains are bound by their weights or too large for a CTA. Do not expect them to move.

## The design

**The statement exists.** A `Subroutine` is a pure function of coordinates over captured buffers, and a `Call` reads
it at any coordinates. Fusion already builds a region out of them, shares identical calls by their arguments, and
then expands every call, because normalization refuses a body that holds one. Expanding is where the recompute comes
from, and it is why `030_cut` has to find the shared value again on the lifted tree.

**Keep the calls.** The normal form holds the subroutines and the calls. Normalization takes no decision here: every
value fusion shares is a subroutine, with no size or cost test. Expansion stops being part of fusion and becomes one
arm of a decision.

**Storage is the measured decision.** A subroutine's placement site takes three arms where a seam has two:

| Arm | Meaning | Today |
| --- | --- | --- |
| inline | expand each call | what fusion always does |
| keep | one kernel computes the value once per CTA and reads it back | carried states only |
| cut | a kernel of its own writes a workspace | `PLACE@<seam>=cut` |

Keep and cut are both memoization; they differ in where the table lives. Where a kept value lives (shared memory,
registers) is the row's `STAGE` at the subroutine's route, as for a carried state now. Keeping a value ties the grid
to the coordinates the CTA owns, so it loses where those are few and the work under them is large. That is why it is
an arm and not a rule.

**A carried state is a subroutine that calls itself one step back, with a seed.** `Carry` stops being a separate
statement. Its arms are the same: keep is today's shared-memory or register storage, cut is a launch per step over a
state buffer, and inline does not exist because the value reads itself.

Maximal fusion is unchanged: subroutine boundaries never limit it, as now.

## Examples

The bodies are cut down from recorded kernels and use the text the crate already prints and reads: `sub name(coords)
-> result:` and `call name[buffers](coords)`. Only the `seed` clause in example 2 is new.

### 1. A statistic read by every cell of its row (Qwen3.6 `gdn1024` readout norm, 347 µs)

Today, after expansion. The sum over `a2` reads `a0` only as `a0 / 128`, so it is computed 128 times per head:

```
for a0 in 0..4096:                       # head * 128 + column
  for a1 in 0..1024:                     # token
    for a2 in 0..128:
      in2 = load q_state[a1 / 64, a1 % 64, a0 / 128, a2]
      in3 = load q_keys[a1 / 64, a1 % 64, a0 / 128, a2]
      bf16 v3 = in3 + in2 * v1
      acc0 <- add(acc0, v3 * v3) over a2
    v6 = rsqrt(0.0078125 * acc0 + 1e-06)
    in4 = load q_state[a1 / 64, a1 % 64, a0 / 128, a0 % 128]     # the same row again, one cell
    in5 = load q_keys[a1 / 64, a1 % 64, a0 / 128, a0 % 128]
    bf16 v8 = in5 + in4 * v1
    out[a1, a0] = v8 * v6 * ...
```

With the calls kept. The root body keeps its own loops; the two shared values are functions of their coordinates:

```
sub row(t in 0..1024, h in 0..32, c in 0..128) -> v:              # 128 bf16 per token and head
  in0 = load q_state[t / 64, t % 64, h, c]
  in1 = load q_keys[t / 64, t % 64, h, c]
  in2 = load cumsum[0, h, t / 64, t % 64]
  bf16 v = in1 + in0 * 0.0884 * exp(in2)
sub stat(t in 0..1024, h in 0..32) -> v:                          # one f32 per token and head
  for c in 0..128:
    x = call row[q_state, q_keys, cumsum](t, h, c)
    acc <- add(acc, x * x) over c
  v = rsqrt(0.0078125 * acc + 1e-06)
for a0 in 0..4096:
  for a1 in 0..1024:
    v0 = call row[q_state, q_keys, cumsum](a1, a0 / 128, a0 % 128)
    v1 = call stat[q_state, q_keys, cumsum](a1, a0 / 128)
    out[a1, a0] = v0 * v1 * ...
```

| `row` | `stat` | Kernel set |
| --- | --- | --- |
| inline | inline | one kernel, the 347 µs one above |
| inline | keep | one kernel; a CTA sums a row once and holds 4 bytes |
| keep | keep | one kernel; a CTA holds 256 bytes and reads the two buffers once |
| inline | cut | two kernels, a `[1024, 32]` f32 workspace; what a cut gives today |

### 2. A product inside a product, inside a step (Qwen3.6 `gdn1024` state update, 191 µs)

Today. `acc2` does not read `a2`, so the body states it once for each of the 128 rows of the state, and the second
output states the same value again as `acc3`:

```
for a0 in 0..16:                         # chunk: the step
  for a1 in 0..32:                       # head
    for a2 in 0..128:
      for a3 in 0..128:
        for a4 in 0..64:
          for a5 in 0..128:
            acc2 <- add(acc2, load S[a0 - 1, 0, a1, a5, a3] * load K[0, a1, a0, a4, a5]) over a5
          v2 = load gate[0, a1, a0, a4, 0] * (load V[0, a1, a0, a4, a3] - acc2)
          acc1 <- add(acc1, load Q[0, a1, a0, a4, a2] * v2) over a4
        S[a0, 0, a1, a2, a3] <- acc1 + load S[a0 - 1, 0, a1, a2, a3] * decay   seed state
    for a6 in 0..64:
      for a7 in 0..128:
        for a8 in 0..128:
          acc3 <- add(acc3, load S[a0 - 1, 0, a1, a8, a7] * load K[0, a1, a0, a6, a8]) over a8
        steps1[a0, 0, a1, a6, a7] = load V[0, a1, a0, a6, a7] - acc3
```

With the calls kept. The state is the subroutine that calls itself at the step before; `u` is the nested product:

```
sub u(s in 0..16, h in 0..32, r in 0..64, c in 0..128) -> v:      # 32 KB f32 per head and step
  for k in 0..128:
    acc <- add(acc, call S[...](s - 1, h, k, c) * load K[0, h, s, r, k]) over k
  v = load V[0, h, s, r, c] - acc
sub S(s in 0..16, h in 0..32, i in 0..128, j in 0..128) -> v seed state[0, h, i, j]:
  for r in 0..64:
    acc <- add(acc, load Q[0, h, s, r, i] * load gate[0, h, s, r, 0] * call u[...](s, h, r, j)) over r
  v = acc + decay * call S[...](s - 1, h, i, j)
for a0 in 0..16:
  for a1 in 0..32:
    for a2 in 0..128:
      for a3 in 0..128:
        steps0[a0, 0, a1, a2, a3] = call S[...](a0, a1, a2, a3)
    for a6 in 0..64:
      for a7 in 0..128:
        steps1[a0, 0, a1, a6, a7] = call u[...](a0, a1, a6, a7)
```

`u` calls the state, so it runs inside the step and no cut can take it: today its only arm is inline. Keep is the
one new arm here, 32 KB of shared memory beside the state. `S` shows the whole of what `Carry` says: a call at
`s - 1` and a seed for the step before the first.

### 3. A chain at decode size (27B `pre64`: projection, per-head statistic, apply)

Recorded as three kernels: the FP8 projection (34 µs) writes `[64, 12288]` f32, a 1.3 µs kernel sums each head into
`[64, 24]`, a 1.2 µs kernel applies it.

```
sub p(t in 0..64, o in 0..12288) -> acc:                          # 48 KB per token, 1 KB per head
  for k in 0..5120:
    acc <- add(acc, load x[t, k] * load W[o, k]) over k
sub s(t in 0..64, h in 0..24) -> acc:                             # 4 bytes per token and head
  for c in 0..256:
    y = scale * call p[x, W](t, c + 512 * h)
    acc <- add(acc, y * y) over c
for a0 in 0..64:
  for a1 in 0..24:
    for a2 in 0..256:
      v0 = scale * call p[x, W](a0, a2 + 512 * a1)
      view_3[a0, a2 + 256 * a1] = v0 * rsqrt(0.0039 * call s[x, W](a0, a1) + 1e-06) * ...
```

`p` cut and `s` cut is the recorded set. `p` cut and `s` keep is two kernels. `p` keep and `s` keep is one kernel
whose CTA owns a token's head: the product's tile writes 1 KB to shared memory and the same CTA normalizes it.
At one token (Qwen3.6 `gdn1`, 22 kernels) every such value is under 33 KB and each kept one removes a launch.

### 4. Where keep is offered and loses, or is not offered

- MLP gate/up into down: the value is one 16 to 35 KB row per token, so keep fits. But a CTA that owns a token then
  runs both products alone, and 256 tokens are 16 CTAs on a card with 170 SMs. The cut wins; the evidence says so.
- Attention scores (`[16, 1024, 4096]` f32, one 16 KB to 512 KB row per query): keep fits only for a short cache.
  The fused attention schedule that streams the row is the answer there, not a kept value.
- A value read only at its own cell (`silu(x) * y`) is no subroutine. It stays a scalar inside the loop.

## What fusion extracts today

Checked 2026-12-04 by printing the body fusion holds before it expands the calls (the `Compact fusion` debug line),
for the Qwen3.6 `gdn1024` layer and the 27B `pre64` layer. The run was on the working tree of
`feature/nested-carried-state`, which has uncommitted fusion edits; repeat it on `main` before relying on it.

It works for reductions, and the examples above are what it builds:

- Every reduction is a subroutine, nested ones too, and a reader calls it at its own coordinates. The readout root has
  12, four deep: output projection, norm statistic, the two readout products, and under them the query norm.
- Example 1's statistic is one subroutine, called once in the root. Example 2's nested product is one subroutine,
  called by the state update and by the second output. Example 3's projection and statistic are two.
- No two subroutines of a body were the same text.

Three gaps, in the order they matter:

1. **Only a reduction becomes a subroutine.** A pointwise value read under a coordinate it does not read stays
   inline in every reader. In `pre64` the normalized, FP8-rounded hidden row is spelled inside the reduce loop of
   each of the three projections. The cut does offer such a value as a seam: the recorded sets hold a 1.5 µs piece
   that writes the rounded activation, and a piece that writes a dequantized `[4096, 2048]` weight. So subroutines
   are a subset of the seams today.
2. **A subroutine takes the coordinates of the loop it came from.** The norm statistic is `mean_1_sum_acc0(a0 in
   0..32768)`, reads `a0 % 32`, `a0 / 2048`, `a0 / 32 % 64` inside, and is called at `32 * a0 + a2 / 128`. A kept
   value needs one coordinate per independent axis, so a CTA can own cells and two callers agree on a cell.
3. **A rolled recurrence holds none.** Each unrolled step has its own copies (16 pairs for 16 chunks), compared by
   object and named after the source node. The roller writes its kernel from expanded steps. The readout then reads
   the stacked states through a 16-way select over loads.

A subroutine ends at its reduction, so the scalar tail (`rsqrt(mean + eps)`, a cast) repeats at each caller. That is
fine: the kept value is the sum, as a cut's workspace is today.

## Phases

### Phase 0. Subroutines are the seams

No new capability. The compiler builds the same kernels from the same decisions; the cut gets simpler. This phase
stands on its own and is worth landing if nothing after it is built.

1. **Make extraction complete and canonical.** Close the three gaps above: a subroutine for every reusable part
   (every reduction, and every pointwise value that does not read every coordinate of the scope that computes it),
   parameters that are independent coordinates, and subroutines compared by content. Calls are still expanded, so
   nothing downstream changes. Verify: for every recorded cut arm in the 5090 goldens, the seam's value is a
   subroutine of the compact body; kernels and PTX are unchanged.
2. **Calls in the normal form, and the inline arm.** Normalization, identity, the wire form and the Loop IR runner
   accept a body with calls. Fusion stops expanding; the expansion it has moves behind the placement decision as the
   inline arm. Verify: with every site inline, the PTX of all corpus cases is byte-identical to `main`.

   Decided 2026-12-04:
   - A subroutine of a normal form is canonical itself. Its content is the kernel that stores it: its body under
     loops over its parameters, with one store of the result. Its parameters are `p0..`, its body is that kernel's
     normal form with the parameter loops taken off. Its name is `s_` and the first 12 hex digits of the digest of
     that form's text, the buffers as placeholders. One subroutine is one object per content and buffer binding, so
     two calls agree by object. (First built with the storing kernel's exact identity as the name. That identity
     leaves ties open, so two spellings shared a name, and the one a kernel got depended on what the process had
     compiled before.)
   - Fusion keeps the subroutines that are reused (several calls, or a call under a loop it does not name) and
     expands the rest. Normalization never forms or expands a call.
   - A kernel's identity is the digest of its normal form, calls included. A root that holds a call is a new kernel;
     a root that holds none is unchanged. Stored rows are kept by a one-time rewrite of the goldens: where a stored
     root equals the expansion of the fresh one, the body is replaced and the measurements stay.
   - `LoopOp.expanded` is the kernel with every call expanded, computed where it is read. The lift, the host runner
     and every reader that needs each operation read it.

   Built 2026-12-04, and what it showed:
   - Fusion keeps the seams (`seams`: the reused subroutines and the reductions under one) and expands the rest. The
     splicer reads its source loops expanded, the roller splices each step whole, the lift and the host runner expand.
   - **Measured evidence keeps its key.** A kernel's evidence is keyed by its tile, whose body comes from the term,
     and the term is lifted from the expanded kernel. So the decision above is wrong on one point: a root that holds a
     call is the same kernel to the tune DB. A golden's stored body is the one with calls, and a restamp writes it
     without moving a row.
   - **The expanded kernel is not always spelled as before.** The normal form breaks a tie between equal siblings
     by the spelling it is given. A body that was normalized with its calls and then expanded gives another spelling
     than one expanded first. Same kernel, other positions. Qwen3.6 on the 5090: 20 of 784 kernels re-keyed, 5 measured rows lose their numbers, 6 of the 20 and all 5 rows from
the loop-order rule; OLMoE and Ministral current
   - **A value the region stores and reads was held twice.** The store computed it in the root and the readers
     called its subroutine, so it was no seam, and the expanded kernel spelled it twice: four kernels of the OLMoE
     golden re-keyed. The store now calls the subroutine its readers call.
   - **The loop order no longer follows the spelling where the stores agree.** Where stores of different rank carry
     the free loops at different depths, the normal form takes the order the stores agree on, pair by pair. Before,
     it picked by spelling, and with calls it picked the other order: in `gdn-recurrence-join` and
     `gdn-recurrence-join-shared-key` the row statistic landed under a loop it does not read. Both roots are the
     recorded kernels again.
   - **One recorded cut was re-spelled.** `gdn-conv-cut-inside-contraction` has had a smaller root since the
     prototype: a value read at several places is one subroutine, and bounds every reader already holds fold away.
     The recorded join named its seam by position, and the position moved. The same join on the fresh root keeps two
     of the three pieces; the third is re-keyed. Step 3 ends this kind of break: a cut names a subroutine.
   - **A chain the roller does not roll now fails at the lift.** Fusion builds the region, every stage a call. The
     construction bound is hit when the kernel is expanded.
3. **The cut is a rewrite of the body.** A seam is a subroutine, so a cut happens before the lift: the piece is the
   subroutine under a loop over its parameters, storing to a workspace, and each call becomes a load at its
   arguments. A piece is a body like any other and lifts once. Verify: every recorded cut arm resolves to the same
   kernel set, and the pieces build the same PTX or the difference is named.
4. **Delete what the cut no longer needs.** Read from the descriptions in `passes/tile/_cut.py` (2,658 lines), not
   yet tried:
   - Finding that two cones are one value: the clustering of alpha-equal copies, of copies a host computes inline, of
     one contraction read at block and packed-pair addresses, and of a channel that is another read at other
     coordinates. About 840 lines. A call says all of it: same subroutine, other arguments.
   - Replacing each occurrence and renaming what a half-replaced region still computes in place. About 130 lines.
   - Splitting a coordinate that arrives as `i / c` beside `i % c`. About 175 lines, gone with independent
     parameters.
   - Forming a piece by lowering its term and lifting it a second time to get its grid.
   - In the Tile IR, the pass that makes same-value cones one shared object.

What stays: merging sibling contractions that share an operand into one kernel (a batch, not one value), the
workspace layout, and joined seams. The lift itself changes little: it reads one subroutine at a time.

Done when `emmy/` is smaller by about the lines listed, every repository golden restamps with its cut arms intact,
and the corpus is green. Slower kernels or a recorded arm that no longer resolves are findings for the PR body, not
reasons to keep the old path beside the new one.

#### Prototype, 2026-12-04 (branch `feature/subroutine-seams`, cut from `main`)

What it holds: fusion hands out its body with calls (`Splicer.compact`); every buffer fusion removes is a subroutine,
beside every reduction; `passes/tile/_subroutine.py` has the seam rule (`seams`) and the cut as a rewrite
(`cut_subroutines`). Nothing calls them from the pipeline yet: the cut pass is untouched, and steps 2 and 4 are not
started.

What it showed:

- **The fused kernel does not move.** 259 of the 260 corpus cases lower to their stored kernels with buffers as
  subroutines. The one that moves (`fused/gdn-conv-cut-inside-contraction`) gets a smaller body: three statistics the
  old form computed three times are one. It also prints a select arm as `when 1`, a spelling to fix. Two changes
  were needed for this: expansion no longer reorders the loops of the body with calls before it expands them (it did,
  and a statistic landed inside a loop it does not read), and a subroutine is one key in Python whichever object
  holds it (the root and a subroutine each saw their own object for one subroutine).
- **Gap 1 is closed by one rule: the buffer fusion removed is the subroutine.** No analysis picks the value. The
  seam rule then offers a subroutine that is called more than once or under a loop its call does not name, and the
  reductions under one. On the `gdn1024` roots that is 14 of 52, 33 of 79, 6 of 15 and 4 of 13 subroutines.
- **Recorded cuts come back as the same kernels.** Qwen3.6 `gdn1024`, the four roots with a recorded cut: the readout
  root gives both recorded kernels exactly; two more give the recorded piece exactly; the fourth records one piece
  that writes two workspaces, not compared. 27B `pre64`: the same kernel set by shape, with three differences. The
  weight scale is multiplied on the piece's side, the three projections are three pieces where the record has one,
  and two loops are in the other order.
- **A cut now reaches every call.** On the `gdn1024` root that holds the triangular system's setup, the recorded
  reader loads the stored product once and computes it again in two other places. The rewritten reader has no
  product left.
- **Numbers agree.** 18 of the 21 corpus cases with a cut pin, every subroutine cut alone and all cut together, give
  the fused kernel's output on the host runner (largest relative difference 2.2e-7). The other three use an
  operation the host runner does not render.

What it did not cover: the roots a rolled recurrence writes (gap 3: four of the ten `gdn1024` roots never pass
through the splice), parameters that are independent coordinates (gap 2), workspace dtypes (a workspace takes the
default), pieces merged into one kernel, and a split of the reader by output. No kernel was built or timed.

### Phase 1. The keep arm

A subroutine with no step can stay in its reader's kernel. The lift takes a kept call as an edge to a child term.
Storage reuses a carried state's: shared memory first, then the register fragments. This is the first phase that
adds capability and may grow `emmy/`. Verify on a card against the recorded numbers: the two norms, the substitution
chain, and the `gdn1` root.

### Phase 2. `Carry` becomes a subroutine with a seed

The roller writes a subroutine that calls itself one step back. Remove the `Carry` statement and what only it needs.
Verify: the six recorded register rows and the shared-memory solve keep their numbers.

### Phase 3. Evidence

Record the new arm into the 5090 goldens, promote, refit the placement prior with three arms.

## What done looks like

- Phase 0: the cut module near 1,500 lines, with the same kernel sets from the same decisions.
- Qwen3.6 `gdn1024` readout root under 600 µs (919 recorded), with no new cut.
- Qwen3.6 `gdn1` in under 10 launches (22 recorded).
- The substitution in one launch at no more than the 7-kernel time.
- No `Carry` statement, no seam discovery on the lifted tree, and fewer lines under `emmy/` after phase 2.

## Open questions

- **Identity.** Subroutines compare by object today, which is enough inside fusion. A stored body needs them compared
  by content, in a canonical order and under canonical names.
- **Decided 2026-12-04: every reusable part is a subroutine, and the subroutines are the seams.** A pointwise value
  is reusable when it does not read every coordinate of the scope that computes it. That also names trivial ones
  (`w[k] + 1.0`), whose arm is inline. Watch the number of placement sites this adds to the fork.
- **Several results.** A subroutine returns one value. A cut exports one workspace per state component, and example
  1's `row` and `stat` could share a pass over the row. Decide whether a subroutine returns a tuple.
- **Stored rows.** Phase 0 changes every stored body, so a restamp sees new kernels and drops their microseconds on
  five cards. The inline arm builds the same PTX, so a one-time rewrite that keeps the measurements should be
  possible, as the schedule respelling did. Decide before phase 0's step 2 lands.
- **Schedule keys.** Sites inside a subroutine need a route. A carried state has one today; reuse its spelling.
- **Order of work.** `feature/nested-carried-state` is changing `Carry` now. Phases 0 and 1 do not touch it; phase 2
  waits for that branch.
- **Not covered.** Warp groups with different roles in one CTA, which FlashInfer's one launch uses, stay out of
  reach. So does the fault where a bare `PLACE=cut` on the recurrence gives wrong results; fix it before phase 0
  rewrites the cut.
