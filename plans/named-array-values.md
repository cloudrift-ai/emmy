# Keep shared array values as subroutines, and make a carried state one of them

Written 2026-12-04. Phase 0 is built (the subroutines are the seams, and the cut is a rewrite of the body). Phases 1
to 3 are open.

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
it at any coordinates. Since phase 0 a kernel's outlined body, computed from the stored kernel where the cut reads it,
holds its reusable values that way; the stored kernel holds every call expanded, and so does every piece the cut
leaves. Expanding is where the recompute comes from.

**Keep the calls.** The normal form holds the subroutines and the calls. Normalization takes no decision here: every
value fusion shares is a subroutine, with no size or cost test. Expansion is one arm of a decision.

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

## Phases

### Phase 0. Subroutines are the seams (built)

A stored Loop kernel holds no call: fusion expands every call before the kernel leaves it, and a body with calls forms
the kernel with each call expanded. The body with every seam a call is computed from the stored kernel where the cut
reads it (`outlined`), so a seam has one definition, the cut's, and a kernel's identity does not move when that rule
does. A seam is a subroutine, spelled by its content, and the cut is a rewrite of the outlined body before the lift:
one piece per subroutine storing a workspace, every call a load. The passes `ARCHITECTURE.md` holds the rules. What
phase 0 did not carry over, and a later phase may want back:

- One piece that writes several workspaces. A subroutine returns one value, so a recorded cut whose piece held two
  values is now two pieces, or is not re-spelled by a restamp.
- A cut inside the carrier of a fused softmax or variance: the carrier is one value.
- A workspace over the unpadded part of a clamped read.

### Phase 1. The keep arm (parked 2026-12-06)

Built as a draft and measured on an RTX 5090; it paid on neither target, so it is parked and phase 3 with it.

- Readout root: the only value a block could keep without a new cut is the gated norm's statistic, and the fused
  kernel already computes it once per block (11.2 µs fused, 23.2 µs cut). The keep has nothing to save.
- `gdn1`: 17 launches at 413 µs with eight keeps, against 22 launches at 45 µs recorded. A keep pays only for a value
  one block reads more than once and nobody else reads, where one block owns all of a head's columns. At decode that
  is 16 or 32 blocks, too few to also carry the projections, so the keep cannot replace the projection cuts. The
  pieces ran on untuned schedules.
- The readout root's time is held by its cuts' pieces, not by a missing arm: one piece of the recorded chain runs
  at 25 µs as two kernels where its recorded form takes 819 µs.

What it was to be: a subroutine with no step can stay in its reader's kernel. The lift takes a kept call as an edge to a child term.
Storage reuses a carried state's: shared memory first, then the register fragments. This is the first phase that
adds capability and may grow `emmy/`. Verify on a card against the recorded numbers: the two norms, the substitution
chain, and the `gdn1` root.

### Phase 2. `Carry` becomes a subroutine with a seed

The roller writes a subroutine that calls itself one step back. Remove the `Carry` statement and what only it needs.
Verify: the six recorded register rows and the shared-memory solve keep their numbers.

What landed: a recurrence is a `Subroutine` with a `seed` (a subroutine over the cells), and its body reads itself one
step back with `recur(args)`, which names no target. A stored kernel keeps each recurrence and its calls, and every
other call expanded. Every reader that needs the state as memory (the host runner, the lift, both storages, the cut,
the split) reads the recurrence's storing kernel, which the cut's one writer, `cut_subroutines`, writes in place: a
store into the state buffer at the step and the cell, and the seed beside it. `STAGE` stays at `map.<n>/scan`. The
PTX compiler's carried registers went with `Carry`, with nothing in their place. Every carried kernel re-keys; the
corpus holds none, and the goldens and candidate files need a restamp.

Not done: two state components that couple in one step are two recurrences. If a coupled pair ever appears, group
them over one step: one subroutine with several results, the open question below.

### Phase 3. Evidence (parked with phase 1)

Record the new arm into the 5090 goldens, promote, refit the placement prior with three arms. What stays from it:
the cards record the restamped goldens again, and both priors are refit once, at the end of the stack.

## What done looks like

- Parked with phase 1: Qwen3.6 `gdn1024` readout root under 600 µs (919 recorded), with no new cut; Qwen3.6 `gdn1`
  in under 10 launches (22 recorded); the substitution in one launch at no more than the 7-kernel time.
- No `Carry` statement, no seam discovery on the lifted tree, and fewer lines under `emmy/` after phase 2.

## Open questions

- **Decided 2026-12-04: every reusable part is a subroutine, and the subroutines are the seams.** A pointwise value
  is reusable when it does not read every coordinate of the scope that computes it. That also names trivial ones
  (`w[k] + 1.0`), whose arm is inline. Watch the number of placement sites this adds to the fork.
- **Several results.** A subroutine returns one value. A cut exports one workspace per state component, and example
  1's `row` and `stat` could share a pass over the row. Decide whether a subroutine returns a tuple.
- **Schedule keys.** Sites inside a subroutine need a route. A carried state has one today; reuse its spelling.
- **Not covered.** Warp groups with different roles in one CTA, which FlashInfer's one launch uses, stay out of
  reach. A bare `PLACE=cut` on the recurrence gave wrong results before phase 0 rewrote the cut; check it again
  before phase 2 touches the recurrence.
