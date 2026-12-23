# Native serving to parity with vLLM, and the switch

Goal, from the owner: "Have native serving working comparable to vllm so we can switch to it completely." The native
server replaces the vLLM plugin lane for the two maintained RTX 5090 recipes — `Qwen3.8-27B-NVFP4-NVIDIA` and
`Qwen3.6-35B-A3B-FP8` — once it meets the bar below, serves concurrent traffic, and ships through the recipes' images.
The 27B gates first: its gaps are kernel-level and the closer race; Qwen3.6's largest gap is structural (half its
experts live off the card). Continuous batching lives in this plan: its design and mechanics run beside
single-request parity, and its closing promotion follows parity's.

Written 2026-10-29 from the measured comparison tables in both recipes' DISCOVERYs (the stock-and-plugin session and
the NInfer session, merged through #1304), `emmy/serving/native/ARCHITECTURE.md`, and the open PRs. Revised the same
day, after #1289, #1295, #1303 and #1304 merged and the RTX 5090 tuning plan this plan grew out of was deleted: its
still-open items are the follow-ups list below, and its record-run traps are in the `refresh-golden` skill. Each
milestone here is one PR, stacked on the one before where they touch the same files; a measurement milestone is a
DISCOVERY PR.

## The bar

"Comparable to vLLM" means, on the DISCOVERY protocol (one rented x16 RTX 5090, one session per model, one request at
a time, FP8 KV cache, the MTP drafter at two tokens, the recipe's 262,144-token window, the same prompts and client,
GSM8K 200 questions 5-shot), against stock vLLM 0.32.0 measured in the same session:

- **TPOT** median within **1.2x stock** at the 256- and 7,680-token prompts; within **1.5x stock** at the longest
  prompt both serve (197,632 for the 27B; the window for Qwen3.6).
- **Time to first token** median within **2x stock** at every prompt length both serve.
- **Floor for retiring the plugin lane:** native matches or beats the plugin lane in every cell, the concurrency
  cells milestone 1 measures included. This is the hard condition for the switch; the stock margins are the goal.
- **Standing conditions, every gate:** at concurrency one, the full 262,144-token window still serves on both models;
  device memory at rest not above the session's stock column at the same `--max-num-seqs`; GSM8K no more than one
  standard error below the plugin lane's same-protocol score; probe tokens held or the difference explained by a
  top-two margin.

In today's numbers the bar is: 27B TPOT <= 9.2 / 9.8 / 13.1 ms at 256 / 7,680 / 197,632 tokens, first token
<= 0.24 / 1.28 / 136 s; Qwen3.6 TPOT <= 13.2 / 14.6 / 13.7 ms, first token <= 0.58 / 4.4 / 244 s. NInfer's columns
(27B 6.3 ms / 0.050 s; Qwen3.6 1.75 ms / 0.042 s) are not the bar; they are proof the card has the headroom —
12,300 tokens a second of 27B prefill, a 15.5 ms three-row verify step — at these quantizations.

At concurrency the window is a shared budget, not a per-request promise. Milestone 19's revised design (2026-12-14)
makes it one allocation that holds the cache and the Gated DeltaNet state together: each admitted request takes a
region sized to its own prompt and output budget, and how many run at once follows from what the allocation holds,
the rest waiting in arrival order. The concurrency bar, accepted by the owner on 2026-11-02 against
milestone 1's columns: per-request TPOT and total output tokens per second each within 1.5x stock at concurrency 8
and 32. Its numbers are under "Measured 2026-11-01".

## State (2026-10-29)

Measured medians at a 256-token prompt, from the two comparison sessions (both on main at `b5dddf26c`):

| TPOT / first token | native | plugin | stock vLLM 0.32.0 | NInfer |
|---|---|---|---|---|
| Qwen3.8-27B-NVFP4 | 13.7 ms / 1.34 s | 13.5 ms / 0.23 s | 7.7 ms / 0.12 s | 6.3 ms / 0.050 s |
| Qwen3.6-35B-A3B-FP8 | 19.9 ms / 5.07 s | 77.3 ms / 3.44 s | 11.0 ms / 0.29 s | 1.75 ms / 0.042 s |

Stock is faster in every timing cell both serve, on both models. The full tables, flags and "where the time goes"
sections are in each recipe's DISCOVERY on main.

**The plugin floor's failing cells.** From the 27B table, native loses to the plugin in four long-window cells:
TPOT 32.3 against 17.3 ms at 197,632 tokens and 41.7 against 16.0 at 261,632; first token 505 against 184 s at
197,632 and 815 against 266 s at 261,632. No landed PR touches them; milestones 5, 6 and 9 are their owners, and
they are the switch's hard blockers. Native also trails the plugin's first token at 256 tokens (1.34 against 0.23 s)
and 7,680 (7.78 against 5.31 s) — milestones 4 and 9 own those — and its 256-token TPOT by 0.2 ms, which the merged
step work below already more than covers. On Qwen3.6 the plugin floor fails only at first token (5.07 against
3.44 s at 256; 151 against 101 s at 7,680; 5,774 against 3,581 s at the window) — milestones 13, 14 and 15 own
those — while native beats the plugin's TPOT and GSM8K everywhere.

The diagnosis in brief:

- **27B decode** is the width-3 verify step: 32.3 ms against stock's ~18 and NInfer's 15.5, both sides accepting
  2.45 tokens a step. #1282 (merged) profiled it — two thirds in the width-3 Gated DeltaNet program — and took it to
  24.8 ms, drafted TPOT 12.1 to 9.2 ms on its probes; #1289 (merged) cut the one-row out projection's operand,
  38.5 -> 23.0 + 1.3 us a launch, drafter-off TPOT 17.05 -> 16.28 ms, drafted 9.19-9.41 ms on the probes. The probes
  flatter: their answers repeat and the drafter accepts 85% there against 68% on the protocol's text, so the same
  24.8 ms step reads ~10.5 ms TPOT on the protocol — close to the 9.2 ms cell, not yet at it. The remaining pieces:
  the coded head read once per row (3.1 ms a step; milestone 2), the three-row rotary store on one CTA (0.6 ms; 3),
  the attention partial scaling with the window (6), the width-3 weight readers at 1.0-1.4 TB/s and the rolled
  recurrence's seed read (7's tune), and the in-place state read (follow-ups, taken only if 7 misses).
- **27B long windows**: the step grows 33 -> 81 -> 97 ms at 7,680 -> 197,632 -> 261,632 positions (stock 18 -> 22).
  Native's attention reads each key-value head's cache once per query head — six times at this grouping — and the
  one-row partial scaling grows with the window (14 us a layer at 4,096 positions, 49 at three rows).
- **The 27B first-token budget is two terms.** At width W, first token is (prompt/W) chunks times the per-chunk cost
  plus the attention work, and the attention term does not depend on W. At 197,632 tokens: 3,088 chunks x ~50 ms
  ≈ 154 s of chunk cost, so attention is 505 - 154 ≈ 351 s (at the window: ~204 + ~610 of 815 s). Widening to 512
  rows alone leaves ~370 s; folding attention 3x alone leaves ~271 s; both give ~136 s — exactly the bar. The
  attention fold (5) is the bigger lever at the long prompts; the widening (9) carries the 256- and 7,680-token
  cells, where the chunk term is nearly all of the time.
- **27B prefill**: 1.01 s per 1,000 prompt tokens against the plugin's 0.69 and stock's 0.084 at a 2,048-token
  chunk. A 64-row chunk costs native ~50-55 ms: trunk 41 ms (no per-kernel profile — milestone 8), the rotary cache
  store 9 ms on one CTA (milestone 3, #1318, gives it a grid; the number waits on its gate); attention at 64 rows writes scores and probabilities to memory and grows with the window
  (4.6 ms a layer at 65,536 positions). #1295 (merged) stopped the Gated DeltaNet out projection being computed
  twice under the block amax and re-recorded both NVFP4 goldens: the 512-token attention input target 883 -> 655 us,
  the 64-row out projection piece 44.9 -> 35.7 us.
- **27B short-prompt first token is explained, not uncertain.** The vLLM session read 1.34 s at 256 tokens, the
  NInfer session 0.45 s at its 268-token chat prompt, and both are the carried-state chunk rule on the same pack: a
  chunk takes only prompt tokens before the last, so 256 tokens left 63 single steps (63 x 18.3 ms) where 268 left
  11, and the session's 257-token control measured 246 ms. #1281 (merged 2026-10-26) now takes the tail in
  decode-width chunks: 694 ms at 256 tokens, 6.83 s at 7,680. Milestone 4 (#1313) removed the remaining single
  steps; the number waits on its gate.
- **Qwen3.6 decode**: the one-row step is 19.6-19.8 ms and the drafter buys almost nothing — a verify step's three
  rows of eight picks route past the 8 device slots, and the drafted step reads 44-52 ms. The dev-box split (native
  ARCHITECTURE) put 7.8 ms of a step in the pager's table programs: the decision kernel runs one CTA, ~34 us for
  each of the ~160 paging runs (40 MoE layers x four paged buffers). The x16 split between the Gated DeltaNet
  programs, the expert programs and the paging programs is unmeasured — the NInfer session says so — and
  milestone 1 takes it.
- **Qwen3.6 prefill** is the structural gap: 50 tokens a second at 7,692 positions against stock's ~3,400 and
  NInfer's 19,600. A 64-row chunk reaches ~220 of a layer's 256 experts, so nearly every chunk copies most of the
  host half of every layer: 1.25 s a chunk, 94% of it the expert programs reading pages over the link (gate-up
  24 ms a layer — offered no tensor-core tile once paged — and down 10 ms). NInfer avoids the copies by fitting
  integer experts on the card (20.4 GiB); stock offloads only 10.5 GiB and prefills 2,048-token chunks.
- **Qwen3.6's copy floor, in numbers.** The host half is 15.9 GiB of pinned expert pages; a full-coverage chunk
  copies ~86% of it (~14 GiB), which the link moves in ~0.3 s at the ~48 GB/s the tower's block copies measured
  (0.77 GiB in ~17.5 ms). First token therefore counts full-coverage chunks: at 64-row chunks a 256-token prompt is
  four of them, ~1.2 s of copies against a 0.58 s bar cell; one 256-row chunk is ~0.3 s. The 7,680 and window cells
  need ~1,024-row chunks (7.5 chunks ≈ 2.3 s of copies against 4.4 s; 256 chunks ≈ 77 s against 244 s). This
  arithmetic is what decides 16's fallback question, and 14's gates are set against it.
- **Native's wins, protected by every gate:** the 27B's full 262,144-token window (stock refuses above 198,400);
  the least device memory on Qwen3.6 (24.5 GiB against ~29.8); GSM8K equal or better than stock on both (27B 0.710
  against 0.580; Qwen3.6 0.445 against 0.350); ready in 20-40 s from a pack against 181-236 s; the smallest host
  footprint on the 27B (3.4 GiB).

Merged since the tables: #1281 (tail chunks), #1282 (verify-step records, static prologue twins), #1288 (the
recurrence's double state write removed), #1289 (the out projection's operand cut; the audit names a piece's seams),
#1295 (contraction occurrences group operand-order-free; both NVFP4 goldens restamped and re-recorded), #1303 (a
pinned cut's remainder takes its own fork; a bare `PLACE=cut` cuts the remainder chain; `--pin-route` keeps a
recorded set), #1304 (the NInfer tables — its squash carried #1279's stock and plugin tables, so #1279 is closed,
not merged), #1293 (a cut arm's piece facts computed on the worker that builds the arm), and the tooling fixes
#1283-#1286. Milestone 1 measured the protocol once, below.

## Measured 2026-11-01 (milestones 1 and 8, #1311)

Each DISCOVERY's 2026-11-01 section holds the tables, on main at `ea17c0964`: before #1302 and #1309 changed both
recipe goldens, and with native packs that were not strict. The State above and the numbers quoted in the milestones
are the older sessions'; each gate re-reads its number against these.

The bar in these numbers: 27B TPOT <= 9.2 / 9.1 / 12.0 ms at 256 / 7,680 / 197,632 tokens, first token <= 0.17 / 1.26 /
135 s; Qwen3.6 TPOT <= 13.4 / 14.3 / 23.0 ms, first token <= 0.68 / 5.66 / 288 s.

The concurrency bar, 1.5x stock as the owner accepted it on 2026-11-02. At concurrency 8 / 32, TPOT at most and output
tokens a second at least:

| | 256-token TPOT | 256-token output | 7,680-token TPOT | 7,680-token output |
| --- | --- | --- | --- | --- |
| 27B | 13.8 / 15.2 ms | 504 / 713 | 29.0 / 36.3 ms | 184 / 187 |
| Qwen3.6 | 79.8 / 117.9 ms | 87.7 / 95.9 | 145.5 / 195.8 ms | 38.1 / 39.9 |

The plugin's cells are a low floor: it keeps the recipes' settings, which name one request, and it did not batch.

What the session changes for the milestones:

- **Qwen3.6's first token at 256 tokens went from 5.07 to 15.7 s, and no milestone owned the cause.** It is in the
  follow-ups below. The plugin floor at that cell is 3.54 s.
- **5's budget is larger.** Attention at 197,632 tokens is 544 s of the 27B's 698 s, not ~351 s of 505 s, and 6.7 ms a
  layer at 65,536 positions, not 4.6. The commit that moved it was not bisected. A 3x fold leaves ~181 s against 5's
  117 s; 117 s takes ~4.6x.
- **8 is done, and its floor says 9's gate cannot be met by width.** At 7,680 tokens attention is 1.09 s at any width,
  and 512 rows with no rotary cost at all still leaves 3.85 s against 1.26 s. Wider chunks stop paying near 256 rows.
- **11 and 12 stand, and 12's Gated DeltaNet branch does not apply.** The one-row step is 15.65 of 23.4 ms in the paging
  programs and page copies. The verify step is 44.5 of 57 ms in the expert programs and the pager, 5.5 ms in the Gated
  DeltaNet programs.
- **14's reference chunk moved.** Qwen3.6's 64-row chunk takes 1.44-1.49 s against 1.25 s, 97% expert programs. The card
  and the host memory settings both differ, and that was not separated.

## Measured 2026-11-12 (#1392)

The 27B DISCOVERY's 2026-11-12 section holds the tables: one rented x16 RTX 5090, one session, native and stock, the
pack exported under strict evidence. The plugin lane was not measured, and Qwen3.6 was not served (the host had too
little memory for its export).

The bar in these numbers: 27B TPOT <= 9.44 / 9.28 / 14.3 ms at 256 / 7,680 / 197,632 tokens, first token <= 0.32 /
1.51 / 136 s.

| 27B, native against the bar | 256 | 7,680 | 197,632 |
| --- | --- | --- | --- |
| TPOT | 9.84 ms, missed by 4% | 8.72 ms, met | 11.4 ms, met |
| first token | 0.143 s, met | 4.37 s, missed | 172 s, missed |

The full window serves (11.4 ms, 251 s), device memory at rest is 27.9 GiB against stock's 30.4, and GSM8K holds.

What the session changes for the milestones:

- **2-6 are met.** 6's gate is in its own entry below.
- **The three cells left belong to 7 and 9.** The 256-token TPOT is 7's: the verify step is 21.6 ms, 14.3 ms of it the
  Gated DeltaNet layers, and those prompts accept 2.26 tokens a step. Both first-token cells are 9's.
- **9 is two pieces of work, and width is the smaller one.** A 64-row chunk is 35.9 ms, 27.7 ms of it the Gated
  DeltaNet layers: about 15.6 ms whatever the width plus about 0.32 ms a row, an estimate from two programs, with no
  chunk above 64 rows timed. At that row cost a 256-row chunk gives about 2.9 s at 7,680 tokens, and no width gives
  less than about 2.5 s; the cell needs about 0.14 ms a row at 256 rows. At 197,632 tokens attention is 62 s at any
  width and a 256-row chunk leaves about 75 s for the rest: about 137 s against 136 s.
- **19's design is written** (`emmy/serving/native/ARCHITECTURE.md`) and waits for the owner's approval.
- **The golden has to be watched after a normal-form change.** #1365 left the 27B golden with 225 measured rows of
  415 and a strict export that stopped at its first fork. The file holds 375 of 412 now.

## The open PRs, placed

- **#1294**, beside **#1293** (both merged 2026-10-30): the placement prior prices a kernel set's work; a cut
  arm's piece facts computed on the worker that builds the arm. #1294 stops the prior keeping single-CTA arms
  that recompute a chunk's solve per
  output element (the tiny hybrid's 1e17-statement remainder; the 33-minute cold width-4 picks) and carried its
  featurizer bump and placement refit, reproduction gate green — but its own body says neither the old nor the new
  pick could be timed on the rented card (the width-16 bench worker dies with SIGSEGV, width-4 exceeds the 5,400 s
  wall budget), so it merged on the refit gate, not a speed claim. #1293 measured 575 -> 548 s (5%) on a 3-core
  host and did not measure the width-16 program it was aimed at. Neither is a milestone: evidence joins on exact
  identity, which neither changes.
- **#1290** (draft): the tiny GDN hybrid in the serving regen, capture and completion split apart, and the GPU
  tests it unblocks. #1303 (merged) was one blocker. #1294 (merged) closed part of the other, measured 2026-11-02 on
  a golden regenerated from main at #1310: the one-row programs run in 1.4 ms or less. The six chunk and verify
  programs whose kernels still hung: five were closed on 2026-11-03 by measured cuts recorded into the lane golden,
  program 44's only finishing set computes a wrong answer and stays out (the register has the numbers); the
  drafted-generation GDN test and the plugin's speculative engine test pass on the card. The switch (26) needs its
  tests green.
- **#1299** (open): lands before milestone 2, the first record milestone. It changes the cold bench and the tune DB
  version, so records taken before it would measure a bench about to move. **#1298** (merged 2026-10-30) changed
  kernel sources (identities unchanged) beyond NVFP4 through its wider alignment proof. Neither is on the 5090
  parity path (the 5090's deployed NVFP4 kernels read no pair table).
- **#1302** (merged 2026-11-01): milestone 18 — the native recipe lane, built and measured on packs prepared from
  main's goldens (each DISCOVERY's 2026-10-31 section), with both recipes' drafter rows on the RTX 5090 goldens; its
  images are not published and wait on 17's promoted rows.
- **#1309** (merged 2026-11-01): the retired tuning plan's re-record — 180 rows of both recipe goldens re-measured on
  a rented x16 RTX 5090 at the tune standard after the compiler fixes (0.918x the stored number at the median; the
  prologue64 `k_linear_mean_reduce_374241#2` row 494 -> 786 us, steady across runs). Its hardware-golden promotion
  came out before it landed: the ledger's 2026-10-31 prior item is why.
- **#1310** (draft): the promotion — every row and decision of both recipe goldens into the RTX 5090 hardware golden
  except the five kernel trees of the 2026-10-31 ledger item, both priors refit on the promoted goldens, the gate
  green; the recipes keep `prior-pending` until those five trees can follow.

## Milestones

1. **Baseline and the missing splits, one session per model, on today's main.** Re-run the DISCOVERY protocol on
   current main (post #1281/#1282/#1288/#1289/#1295/#1303): every cell of the comparison tables, stock and the
   plugin beside native. Add what the sessions left open: an nsys split of Qwen3.6's captured one-row and verify
   steps between the Gated DeltaNet programs, the expert programs, the paging programs and the page copies; the 27B
   first-token controls at 256 / 257 / 268 tokens confirming the chunk-rule story above; and the concurrency
   columns nobody has taken — stock and the plugin at concurrency 8 and 32, both models, `--max-num-seqs` raised,
   the protocol otherwise unchanged (per-request TPOT, total output tokens a second, first token, device memory).
   The plugin's concurrency cells are the floor for retiring it, and they do not exist today; the stock cells fix
   the concurrency bar's numbers with the owner. Every later gate compares against this table. Gate: the tables in
   both DISCOVERYs, one session per model; the Qwen3.6 step split in milliseconds per program class; the
   concurrency columns. Needs nothing.

2. **The 27B output head spelled W4A4, as the trunk's linears.** The coded head's measured schedule reads its codes
   once per row: 3.1 ms a verify step (1.86 ms at three rows plus two one-row drafts), 0.62 ms a one-row step.
   NVIDIA's checkpoint stores `lm_head.input_scale` and stock vLLM runs the head W4A4; spelled as the trunk's
   linears it takes the e2m1 tensor-core tile, ~0.45 ms a pass (#1282's bound), ~1.8 ms off the verify step. This
   reverses the head-stays-coded numerics choice of 2026-10-23 (#1247: logits equal to the decoded head within f32
   rounding), so the gate re-decides it on evidence. Gate: verify step down ~1.5 ms in the captured profile;
   teacher-forced logprob deltas on the probes reported; GSM8K no more than one standard error below the plugin
   lane's; rows recorded in the recipe golden. Needs 1, and #1299 in.

   The off-card half is in a draft PR, checked on the RTX 4080. The head is now the checkpoint constant
   `lm_head.weight` under the trunk's two spellers, so NVIDIA's stored `lm_head.input_scale` (0.02055, in a static
   4-bit group that names `lm_head`) makes it W4A4; its logits stay f32. At sm_120 lowering the head is two kernels, the
   rows' 4-bit quantize and the product, and the product reads as a block-scaled pair offered only the e2m1 tile.
   The native decode, prefill and verify programs build and run with it on surrogates. The 27B golden's `head-sym`
   program is the new trace, its two kernels stored with no rows, and the old head's two rows are gone; the hardware
   golden keeps its old head program and rows.

   Recorded and gated on a rented x16 RTX 5090 on 2026-11-05. The spellers had keyed the product at 512 rows (the
   coded rows lost the head's one-row hint), where the evidence picks a tile that runs 7 ms at one row; the head
   program now takes its hint again after spelling. At one row the product takes the e2m1 tile with its warps across
   the vocabulary (`w1x4`, `f1x8`, 433 us whole), a schedule a 24-row tune did not reach (scalar only, 964 us). Same
   card, main's pack against this one, both exported without strict evidence: verify step 51.3 -> 49.3 ms, its head
   3.3 -> 1.3 ms; one-row head 625 -> 448 us; plugin TPOT 11.1 -> 9.9 ms. Teacher-forced on main's greedy tokens the
   forced token's logprob moves 0.26 at most (median 0.0015), 250 of 256 picks agree; GSM8K on native 0.720 / 0.760.
   The strict audit deploys 51 of 62 twins: the 11 that do not are 3's, 4's and 5's native rows, not the head's.
   Without them a pack's decode attention takes the prior's uncut picks, 23-27 ms a step, so both steps above are
   about twice #1282's.

3. **The rotary cache store takes a grid.** The store names the whole cache (a scatter into a windowed buffer
   leaves its store no grid) and runs on one CTA: rope64 ~9 ms of a 64-row chunk (0.58 ms a layer), rope3 36-43 us
   a layer (0.6 ms a verify step), M-RoPE +122 us a layer and chunk. A lowering fix — the chunk's store spreads
   over the rows and heads it writes — so kernels re-key: restamp, re-record the rope rows, both recipes. Gate:
   the 27B chunk 50 -> ~41 ms measured in the step; the verify step down ~0.5 ms; corpus and goldens current.
   Needs 1.

   #1318 landed the lowering fix, checked on the RTX 4080. The one block did not come from the cache's size: the
   keys' and values' store reads its row from a term of its own, the ownership rule then refused the output-owning
   cut, and every recorded route ended in a copy kernel over two sibling sweeps on one block (rope64 495 us a layer,
   rope3 38-41 us). The row now rides with the store, and at sm_120 lowering every rope program of both recipes,
   M-RoPE included, gives each kernel a grid over the rows and heads it writes. Tokens are unchanged on the native
   surrogates; the corpus needed nothing. The restamp touched three goldens, all at the rope programs: the RTX 5090
   hardware golden (22 kernels re-keyed, 11 decisions and 19 rows dropped, 9 rows demoted), the 27B's (14, 6, 12, 6)
   and Qwen3.6's (8, 5, 8, 3); the one-row programs kept theirs. The dropped decisions are the cuts that left the copy
   kernel. Both priors are refit on the restamped goldens. #1324 recorded the fresh rope kernel sets of both recipes
   on the dev-box 5090; the hardware golden's rope rows are left to 17's promotion.

   Gated on a rented x16 RTX 5090 on 2026-11-06 (both DISCOVERYs), met. In the captured 27B steps the rotary store
   takes 0.09 ms of a 64-row chunk against 11.9 ms on 2026-11-01, and the chunk 38.6 ms at up to 4,096 positions
   against 54.1 ms. The verify step's three-row store takes 0.08 ms of the step against 0.6 ms. The packs before and
   after 3 and 4 give the same probe tokens on both models.

4. **Prefill ends at the prompt's last token (#1313).** After #1281 a 256-token prompt still runs 15 single steps
   on the 27B (3 on Qwen3.6): a chunk takes only prompt tokens *before the last*, because only the decode program
   runs the head. A drafted pack's chunks already run their last layer whole and the final norm; let the final chunk
   include the last prompt token and run the head and greedy selection over its last normalized row (a row pick,
   as the verify step's pick program does). 256 tokens then cost four chunks — the 257-token control's 246 ms.
   Gate: 27B first token at 256 tokens within one chunk's cost of the 257-token control; tokens unchanged on the
   probes; both models. Needs nothing.

   #1313 (merged 2026-11-02) landed the mechanics, checked on the native surrogates: every chunk now ends at its last
   row's logits and greedy token, and 256 tokens dispatch as four 64-row chunks on both models. #1324 recorded the
   row pick and the drafter-token program at each chunk width, so a strict-evidence bake of either recipe exports.

   Gated on a rented x16 RTX 5090 on 2026-11-06 (both DISCOVERYs), met. Same card, packs from the trees before and
   after #1313: the 27B's first token at 256 tokens went from 0.70 to 0.17 s, against 0.19 s for the 257-token
   control (0.15 against 0.17 s on main); Qwen3.6's went from 16.3 to 6.7 s, the control 6.7 s (6.1 against 6.2 s on
   main). Both trees give the same 64 greedy tokens on all four probes, on both models.

5. **Long-window prefill attention folds chunk by chunk.** The 64-row attention's recorded route is four pieces —
   the score GEMM to memory, the online statistics, the probabilities to memory, the P·V GEMM — and runs the value
   expectation far below bandwidth: 6.7 ms a layer at 65,536 positions, the 544 s attention term of the 698 s first
   token at 197,632 (the 2026-11-01 numbers). The fold is the softmax twist's expectation channel on tensor cores,
   FlashAttention's shape, which the tower's attention already takes as one kernel. The text attention never
   reached it, for three reasons found on 2026-11-04 by pinning the tower's schedule on the twin off the card, all
   three closed by #1321 (the attention twins of both recipes re-key; their rows record with this milestone's):
   - the twin rounded the normalized probabilities to the model dtype before the value product, so the expectation
     never joined the twist — the twin hands the FP32 probabilities to the product;
   - the causal mask compared the key coordinate against `position + arange(rows)`, a constant the trace lifts to an
     input, and loop normalization hoists that per-row term, with the fill constants, into a pointwise operand over
     the row axis, which the chunk tier refused twice (slab operands only, a mask only as a coordinate `Select`) —
     the twin takes both indices from the window's own coordinate and compares `key − row` against the position,
     the tier reads a leaf of coordinate aliases and uniform values as uniform (`Fold.uniform_leaf`), spells the
     `where` as the coordinate `Select` it lands with the position a uniform value in the predicate
     (`ir/schedule/mask.py`), and bounds the stream at the block end plus the position at runtime;
   - the chunk tier's multiplicand width followed the streamed value, so an FP8 cache asked for an fp8 fragment the
     computed weight cannot be demoted into — a 1-byte value now takes the 16-bit cell, converting per element in
     its gmem-direct fragment load (its slab declines, so an FP8 cache stages nothing).

   The twin lowers to one tensor-core kernel at the symbolic window with either cache and matches its torch twin at
   every position and window, on a one-wave launch and on a wide one
   (`tests/compiler/passes/test_chunk_position_mask.py`). It reverses a numerics choice, as 2 does for the head:
   the probabilities reach the value product in FP32 and the tensor-core cell rounds them once to bf16 or f16,
   where the old route rounded them to the model dtype in memory; the gate takes 2's probe-token and GSM8K check.
   What is left is the card, and two speed risks the fold alone does not answer:
   - **One wave.** The 64-row fold at 24 query heads is 24 CTAs on a 170-SM card. A layer at 65,536 positions is
     ~100 GFLOP, about 1 ms on the whole card and near today's 6.7 ms on a seventh of it; and the tier keeps the
     stream whole on a one-wave launch, so the causal half is not skipped either. A `REDUCE=g<n>k` split across the
     keys is the answer, and on 2026-11-04 it refused twice, probed off the card: the split declines a twisted
     carrier over a symbolic stream (its last slice overhangs the window, and the split masks an overhang by
     seeding every lift result, which breaks the tier's reading of the carrier); and the chunk tier refuses every
     split piece's causal mask, static or not, because the partition coordinate the sliced body reads is not
     uniform to its gate — so no causal attention has ever folded split on tensor cores. The fix: a twisted
     carrier masks its overhang as the additive coordinate mask the tier lands (the score takes the pivot's
     identity past the window, through the same `where` selects the twin spells, the sliced lift reading the absolute
     key unclamped), and the tier's mask gate reads a kernel's per-CTA coordinates — the contraction's batch axes
     and the split's partition — and its symbolic extents as uniform, so the causal stop lands per slice (block
     end plus position minus the slice base) and a slice past the diagonal folds nothing. Gate: the twin folds
     under `g4k` and `g8k` at both caches and matches at every position and window, one wave and wide; the
     static causal split lands the tier too. Landed and recorded on the dev-box 5090 (2026-11-04, #1324): four
     compiler bugs, two more than the probe found (a sliced load's clamp hid its row stride from the gmem-direct
     fragment loaders, a wrong answer; the partition coordinate's underscore flipped a sliced score's
     orientation, which left the FP8 piece no row). At 512 cached tokens the 64-row fold splits four ways at
     f1x16 to 29.5 us (27B) and 26.6 us (Qwen3.6), on par with the old four-piece rows (28.5 / 26.6); width 16
     folds whole at 5.1 us (old 173.7); the 27B's width 3 splits eight ways (12.5 us); width 1 has no tile fork
     and keeps the old shape, a score cut plus the key split on the remainder (7.1 / 7.4 us, old 7.3 / 6.9), which
     Qwen3.6's widths 3 and 4 take too (12.2 / 14.8 us). The unsplit fold at width 64 spills at f1x32/k4 (222
     us). Qwen3.6's rows are `FAST_MATH=0`, where the f16-accumulate cell is not offered: a pinned record on it is
     invisible to every compile, so its rows stay on the f16/f32 cell. Every root compiles strictly from its file.
     The strict serving audit of both goldens passes (2026-11-05, dev-box 5090): 62 of 62 twins (27B) and 66 of 66
     (Qwen3.6) deploy from the golden rows alone. The first round failed seven twins per file, none attention: the
     rope twins (#1318's restamp demoted their rows; its record run rode this one, 2-5 us a program, 3.4-4.7 us at
     64 rows against 500 us before) and the pick/next twins #1313 added without rows (0.6-0.9 us). A record compiles
     the family's narrower twins first from the file, so the wide rope roots record narrow to wide.
   - **The FP8 cache runs unstaged.** Its keys and values are read gmem-direct, a convert per element, through no
     shared memory and no cp.async; only the bf16 cache stages. If the unstaged form misses the gate, a staged FP8
     slab is compiler work this milestone owns, since no other does.

   Record the route in both recipes (the attention twins at every width, the split arm among the offers, the FP8
   cache unstaged), then measure. Stage it without TMA: the batching stretch pages this cache, and a launch that
   reads a paged buffer through a descriptor refuses to export. cp.async stays legal only under the page grain 19
   recommends (Decisions). Gate: the attention term of the 197,632-token first token <= 117 s, its share of the
   two-term budget — today 544 s, so ~4.6x per layer at 65,536 positions (a 3x fold leaves ~181 s and misses); the
   full-window prompt's first token <= 450 s before 9 widens the chunk; the 4,096-window cells unchanged; the
   probe-token logprob deltas and GSM8K as 2's gate. Needs 1.

   Gated on a rented x16 RTX 5090 on 2026-11-06 (both DISCOVERYs), missed. The attention term of the 197,632-token
   first token is 300 s of GPU time against 117 s, and that first token 429 s; the full window's first token is 687 s
   against 450 s. A layer at 65,536 positions takes 3.66 ms against 6.7 ms: 1.8x, where the budget needs 4.6x. The
   one-wave risk above is what happened. Every row of the route was measured at 512 cached tokens, where the 4-way key
   split wins, so a chunk runs that split in 192 blocks at every window, each block streaming about 49,000 keys at
   197,632; whether a wider split wins there is not measured (the ledger's 2026-11-06 item). The cells within 4,096
   positions did not get slower: at 256 tokens TPOT 8.7 ms, first token 0.15 s. The fold frees 2.8 GiB of device
   memory at rest on the 27B and 1.5 GiB on Qwen3.6, the old route's scores and probabilities. Native returns no
   log-probabilities and the plugin runs vLLM's attention, so 2's logprob deltas cannot see this change; the
   numerics check was greedy tokens and GSM8K. Against packs from the tree before 5, the probe tokens part within 2-62
   tokens on both models (on Qwen3.6 only the attention differs), with both continuations reading well. GSM8K holds:
   0.730 / 0.750 on the 27B, inside one standard error of the plugin lane, and 0.455 / 0.460 on Qwen3.6 against
   0.460 / 0.460. Decode attention, priced at 512 too, got slower at long windows, which 6 owns: the verify step at
   197,632 positions takes 95.6 ms, 75 ms of it attention, so TPOT there went from 26.5 to 42.9 ms.

   Gated again on a rented x16 RTX 5090 on 2026-11-07 with attention priced per window range (#1352; both
   DISCOVERYs), missed. The attention term is 200 s against 117 s, the 197,632-token first token 318 s (TPOT 23.7
   ms), the full window's 505 s against 450 s; the cells within 4,096 positions are unchanged. What is left is the
   kernel: every attention fold runs at 255 registers with local-memory spills and 17% occupancy, and the 64-row chunk
   takes 5.1 ms at 131,072 positions where one cache read per query head at bandwidth is under 1 ms. The unstaged
   FP8 cache is the second risk above; staging it is #1366.

   Gated again on 2026-11-07 with the FP8 cache staged into byte slabs on cp.async (#1366; both DISCOVERYs), met.
   The attention term is 69.9 s against 117 s, the 197,632-token first token 188 s (TPOT 14.7 ms), the full window's
   277 s against 450 s; the cells within 4,096 positions got faster. The unstaged cache was the limit: one byte load
   per element, about 1,150 a thread per 64-key chunk, each holding a register. At 131,072 positions the 64-row chunk
   takes 1.59 ms (5.1 before) and the one-row decode reads its cache at about 1.4 TB/s. GSM8K holds on both models.

6. **Long-window decode attention: one cache read per key-value group, a combine that does not rescan the
   window.** The 27B step grows +48 ms from 7,680 to 197,632 positions; stock grows +4. Two named causes: the
   attention program runs per query head, so each key-value head's cache is read six times, and the partial
   scaling after the 32-way split grows with the window. Re-spell native's attention module per key-value head
   (the group's query heads share the read) and make the split's combine run over the partials, not the window.
   The module is shared, so this also owns Qwen3.6's window TPOT cell (33.1 ms against a 13.7 bar; 16 confirms):
   new programs, recorded at one and three rows for both models, staged as 5 is. No attention row reads the cache
   through TMA today on either model, so nothing has to move off it. Gate: the captured 27B step at
   197,632 positions within ~8 ms of the 4,096-window step (about one cache read at bandwidth, ~4 ms, plus
   margin; today +48);
   Qwen3.6's window step bounded the same way at its own cache's read time, the number fixed from 1's split;
   short cells unchanged. Needs 1, 5.

   The off-card half is in a draft PR, checked on the RTX 4080. Before #1324 the decode route cut the score
   out, scanned the window again for the statistics and again for the probabilities, and split only the value
   product, every query head reading its key-value head's values. #1324 already splits the twisted fold across the
   window, so a finalize combines the slices' partial states. What it kept is the per-head spelling: its remainder ran
   per query head and per output column, re-reading the values six times and repeating the softmax rescale for every
   column. A decode or verify step now spells attention per key-value head, `[rows, kv_heads, group, ...]`, the output
   the bytes of `[rows, heads * head_dim]`. A kernel's axes follow its output's storage order, so the group (6 on the
   27B, 8 on Qwen3.6) is the axis the chunk tier folds as its rows, and no read of a key or value depends on it. The
   step's rows stay on the grid: a verify step reads each slice once per row, from CTAs launched side by side; whether
   the L2 serves those repeats is the card's question. The prefill chunks keep the per-head spelling, so 5's rows at 16
   and 64 (27B) and 4 and 64 (Qwen3.6) stand. The four new twins (`attend1`, `attend3` of both recipes) lower at
   sm_120, and on the 4080 they match the per-head twin at every position and window, whole and split four ways, with
   either cache, at one CTA per row, key-value head and slice (`f1x32` covers the 256-wide head in one warp). Both
   recipe goldens carry the new programs and their target kernels with no rows; #1324's decode routes for those
   programs went with them (19 and 18 measured rows). The hardware golden keeps its old traces, as 2's head did.
   The record waits for the per-window-range pricing (Decisions; #1352): on the 4080, under one pinned fold at one
   row, the fastest key split is 8 slices at 512 positions, 32 at 4,096 and 128 at 131,072, and the grouped spelling
   has a sixth (27B) or an eighth (Qwen3.6) of the per-head spelling's CTAs per split width, so one pick at the
   512-token hint underfills the card at 197,632. The four programs record at both window prices.

   Recorded at both prices and gated on 2026-11-07 (#1352), missed. The 27B's verify step takes 60.7 ms at 197,632
   positions, 39.6 ms of it attention, against 21.9 ms at the 4,096 window: +38.9 ms against ~8 (+73.7 before). At
   131,072 the one-row twin splits 64 ways in 581 us (27B) and 413 us (Qwen3.6), reading its cache at about a quarter
   of bandwidth; a 128-way split measured faster on every decode and verify twin, and no compile offers it (the
   ledger's 2026-11-07 item). Qwen3.6's window step was not served: a prompt that reaches the long range prefills for
   over an hour.

   Gated again on 2026-11-07 with the FP8 cache staged (#1366), missed. The verify step takes 35.5 ms at 197,632
   positions, 14.3 ms of it attention, against 21.1 ms at the 4,096 window: +14.4 ms against ~8. The step's three rows
   each read every slice: at 131,072 the three-row twin takes 487 us against the one-row twin's 205. What is left is
   one cache read per step, the step's rows folded into the fold's rows beside the group, so a slice is read once.

   Gated again on 2026-11-12 with the verify step's rows folded beside the group (#1392), met for the 27B. The
   captured verify step takes 26.4 ms at 197,632 positions, 4.5 ms of it the target's attention, against 21.6 ms at a
   window of up to 8,192: +4.8 ms against ~8. At 131,072 the three-row twin takes 183 us against 487. TPOT at
   197,632 tokens is 11.4 ms, inside the bar. Qwen3.6's twins are recorded (120 us at 131,072 against 274); its
   window step is still not served, and 16 confirms it.

7. **The width-3 Gated DeltaNet step toward its floor.** gdn3rows is 14.3 ms against a 6.9 ms floor after #1282:
   the weight readers run 1.0-1.4 TB/s, the same readers the one-row program runs 5-10 us faster (qkv 38.4 us for
   52 MB, gate_up 70 for 94.7 MB), and the recurrence keeps two ideas #1288 left (the seed read on the step's
   branch, ~12%; `coop-t` for a nested column reduce). Tune and re-record on the card, in the step, cold-checked
   (the gotchas' hot-bench trap). Gate: the verify step <= 20 ms captured; the 9.2 ms TPOT cell itself is decided
   at 10, on the protocol. Needs 2, 3.

8. **The 64-row chunk profiled kernel by kernel.** The chunk costs 50-55 ms and its 41 ms trunk has no per-kernel
   profile — the plan's largest unexplained number, and the widening's floor depends on it. Profile one captured
   chunk under nsys and write the table into the DISCOVERY: which kernels carry the 41 ms, which are weight-read
   bound and which row-bound, and the implied per-chunk floor at 256 and 512 rows. Gate: the per-kernel table,
   its kernels summing to within 10% of the measured chunk, and the named floor per candidate width. Needs 1
   (shares its session).

9. **A wider 27B prefill chunk.** Trace the trunk and native programs at 256 and 512 rows (the prefill bucket is
   an env the twins already trace under; the pack takes a width list since format 14), tune, record; keep 64 and
   the decode width for tails, and pad a prompt's last chunk to the smallest width that holds it rather than
   running a train of narrow chunks. Gate, against 8's floor, no escape: first token at 7,680 tokens <= 1.28 s
   (2x stock); the chunk term at 197,632 <= 20 s ((197,632 / W) x the measured per-chunk cost); device memory at
   rest within the standing condition at the widest kept width (native sits at 30.1 GiB against stock's 30.4, so
   the wide chunk's activations get ~0.3 GiB); the full window still serves; goldens current. Needs 3, 4, 5, 8.

   #1392 landed the pack's half: a pack holds a chunk wider than the plugin's and keeps the plugin's chunk and the
   decode width for a prompt's tail (`--prefill-size`, `SERVE_NATIVE_PREFILL`). No recipe uses it. What is left is two
   pieces of work (the 2026-11-12 section has the arithmetic):

   - **The 256-row chunk loads.** Traced at 256 rows the Gated DeltaNet layer has twelve root kernels where the
     64-row one has four: the recurrence across its four 64-token chunks adds eight. No row covers them. The
     compile's own cuts leave four FP32 workspaces of `[4, 64, 64, 48, 48, 128]` a layer, 18 GiB each, so the pack
     runs out of device memory at load, and under the 64-row kernel's recorded route one piece does not finish in
     80 s. This is a cut problem and reproduces off the card at sm_120 lowering. Done when the 256-row program
     compiles to a kernel set whose workspaces fit the standing memory condition and every piece finishes; its rows
     are then recorded on the card. The compile half is done (#1398); the records are not.
   - **The row cost of the Gated DeltaNet layers falls about 2.4x.** Width alone meets the 197,632-token cell and
     not the 7,680-token one. The layers are 27.7 ms of a 35.9 ms chunk; the in projections and the input norm, the
     state and convolution pieces and `k_slice_unsqueeze_reduce` are the row-bound ones (8's table). A tune on the
     card, at the wide width once it loads.

   The first piece loads since #1398 (2026-11-13): a program wider than one chunk traces the delta rule with the
   scan carrying only the state, and the 256-row NVFP4 layer lowers at sm_120 with no workspace above 0.18 GiB (the
   stored steps of the triangular solve, which exist once a program because scratch is packed by liveness). A
   second fix for the same fault, a tracer that clamps only the written axis of a slice write, was built and
   dropped: on top of #1398 it changes no workspace, and it re-keys the Gated DeltaNet kernels of 16 goldens on
   seven cards. Keeping only the last step of the solve was tried and reverted too: the shared-memory schedule of
   the solve needs every step stored at its own index, and without it the 16-row solve went from 59 to 214 us.

   What a rented RTX 5090 measured on 2026-11-14, on the trace before #1398, so no row of it is in a golden. The
   256-row layer's slow picks are a search problem, not a width problem: the main output kernel is 22.6 ms as
   the priors pick it and 0.84 ms after a 60-schedule tune of each of its fourteen heavy cut pieces (0.4-4 ms
   each before, 8-160 us after); the solve is 21 ms as picked and 0.14 ms tuned; `k_matmul` at 256 rows 1.9 ms
   and 13 us. Every heavy piece refuses a plain `--tune` (it is cut again) and tunes under `PLACE=fuse`. The
   pieces to record again on #1398's trace are the same ones, and the same steps apply: bench the root so its
   routing rows land in the tune DB, record the kernel set through a seed row on the root, tune each piece above
   about 25 us by name, record again. Each `emmy run` on the 79-program working golden spends about 13 minutes
   on one core before it benches, so the rows go in parallel streams. Not recorded: the two 256-row attention
   targets (7.2 ms a layer as picked; their strict record stops at a second cut fork), and no first token was
   timed at 256 rows.

   Recorded on #1398's trace the same day (second rental, the recipe golden): 25 of the 28 targets a 256-row
   chunk adds. The Gated DeltaNet layer's twelve kernels sum to about 1.06 ms at 256 rows, about 4.1 us a row,
   against about 9 us a row in the 64-row chunk of 2026-11-12. As the priors picked them the solve was 21.7 ms
   (0.14 ms recorded), triangle-times-values 1.16 ms (63 us) and the main output kernel 0.73 ms (0.30 ms). A
   record of a wide twin compiles its narrower twins first under strict evidence, so the targets are recorded
   inside a working copy of the recipe golden, never in a bare trace. Left: the two 256-row attention targets
   (they need the per-window records the 64-row ones have), one `post` kernel whose pick hangs, and then the
   strict export and the first token at 256 rows.

   Recorded and timed on a rented RTX 5090 on 2026-11-15 (the 27B DISCOVERY's section of that date has the table).
   The last three targets are in the golden, a native pack exports at 256 rows under strict evidence from the golden
   alone, and the strict serving audit passes at both widths (67 of 67 twins; 80 of 80 with the 256-row chunk). The
   first token, 64-row pack against 256-row pack in one session: 0.147 -> 0.068 s at 256 tokens, 4.46 -> 2.44 s at
   7,680, 172 -> 113 s at 197,632; TPOT and memory at rest do not move (8.6-8.7 ms, 11.5 ms at 197,632; 28.9 GiB
   against 28.6). The 197,632-token first token is inside the bar (136 s); the 7,680-token one is not (1.51 s, and
   this milestone's 1.28 s). GSM8K is 0.675 / 0.695 at 256 rows against 0.690 / 0.735 for the 64-row pack of the same
   build (standard error 0.033): strict inside one standard error, flexible 1.2 below. No recipe uses the width yet.

   What the session found:

   - **The `post` kernel that hung does not hang on main.** Its gate and up projection piece takes 191 us under the
     64-row row's schedule and 150 us tuned (`f4x4/k4`, `smem-async`); the root is 184 us.
   - **Attention at 256 rows was a search problem too.** As the priors pick it the 256-row fold takes 3.8 ms at a
     4,096 window and 117 ms at 131,072. Under the 64-row rows' tiles it takes 207 us (a 2-way key split) and 4.96 ms
     (16-way): 2.6x and 3.1x the 64-row cost for four times the rows. The split's fold costs about 4.8 ms at 131,072
     whatever the split (8- to 64-way), so a wider split buys nothing there.
   - **Timings taken while other benches run are wrong.** The same kernel under the same schedule read 9.4 ms beside
     parallel streams and 4.8 ms alone. Tunes can run in parallel; every record is made alone.
   - **Three faults on main, fixed in the same PR.** No native pack exported since the PTX compiler replaced nvcc:
     token selection carries an i64 through a warp shuffle and through an f32 slab, and the compiler had a rule for
     neither. And a record of one named twin matched its family on the rows' pins as written, so a seed row that
     spells only `FAST_MATH` found no narrower twin among rows that spell every gate; the 256-row drafter programs were
     recorded with no layout settled, as kernels an export never builds, and are recorded again.
   - **The plugin's any-width `pre` program is recorded,** the one twin the strict audit failed on when the session
     began.

   Where an 81 ms chunk goes, read again from the golden's rows on 2026-11-16 (the split written here first counted
   the MLP twice and used times from before the tune). A Gated DeltaNet layer is 0.86 ms: its FP8 projections
   0.40 ms (in qkv 149 us, in z 106, out 108, two small ones 35), its MLP 0.29 ms, the recurrence's fourteen
   kernels 0.16 ms, the rest 0.04 ms. An attention layer is 0.90 ms at a 4,096 window: projections 0.40 ms, MLP
   0.28 ms, the fold 0.21 ms. Over 48 and 16 layers that is about 55.5 ms of recorded kernel time: FP8 projections
   25.5 ms, MLPs 18.6 ms, the recurrence 7.4 ms, the fold 3.3 ms. So about 25 ms of the chunk is in no row. The
   rows are benched alone with their weights already in the card's cache; a served chunk makes about 2,700 launches
   and reads each layer's weights cold. Which of the two it is has not been measured.

   The 7,680-token cell needs about 45 ms a chunk, so three things are left, largest first:

   - **The 25 ms outside the rows.** One profile of a served 7,680-token prefill on the 256-row pack, kernel by
     kernel, as 8 did at 64 rows. No fix can be chosen before it.
   - **The FP8 projections.** #1418 writes every FP8 product through the block-scaled instruction, 1.2 to 1.5 times
     faster on its tiles; the pack of 2026-11-15 was built before it and these rows keep their old times. At 1.3
     times that is about 6 ms a chunk for a record run alone.
   - **The recurrence.** The kernel-gap plan owns it (its R0 to R4). At the reference's 87 us a layer it returns
     about 3.3 ms a chunk, so at 256 rows it is the smallest of the three; in the verify step it is the largest.

   With all three the recorded kernels come to about 46 ms. The MLP's two products already run near 500 TFLOP/s
   and have no named lever.

   2026-11-16, second rental (the recipe's DISCOVERY has the table): #1411 made the FP8 projections W8A8 and left
   this golden without the new programs' rows, so no strict export worked on main and the profile above could not
   be taken. All 19 roots the fresh trace adds are recorded: a 256-row Gated DeltaNet layer's two new roots take
   114 and 204 us (216 and 296 as W8A16), attention's `pre` 128 us (290) and its out projection 76 us (108), the
   verify step's three-row roots 61 and 38 us. Not done: five small recurrence roots that #1411 left as proposals
   are benched and not recorded (a strict record stops at a piece two routes disagree on), so the export still
   stops at the 256-row prefill program, and no cell was timed. Next on a card, in this order: record those five
   with a fresh tune DB, export strictly, time the cells with stock in the same session, then take the profile.

   2026-11-17, third rental: done, all four. Main's golden already held the 256-row Gated DeltaNet program as
   #1420 traces it, so four roots were left (three of the 16-row program, one of the 64-row one) and are recorded.
   The 256-row pack exports strictly from the golden alone and the audit passes (80 of 80). Native against stock
   vLLM 0.32.0 in one session, first token: 0.054 against 0.160 s at 256 tokens, 1.61 against 0.670 s at 7,680,
   82.4 against 68.3 s at 197,632; TPOT 7.74 / 8.89 / 10.1 ms against 7.34 / 7.96 / 10.05. Every cell is inside
   the bar but the 7,680-token first token (2.4x stock, the bar 2x: 1.34 s, about 44 ms a chunk). The profile: a
   chunk is about 53 ms and all of it is kernel time, 40.8 ms in the Gated DeltaNet layers and 11.1 ms in the
   attention layers, so the three items above reduce to one, the Gated DeltaNet layer at 256 rows (0.85 ms, needs
   about 0.66). The same trace says the verify step's largest term is the three-row Gated DeltaNet programs,
   13.2 ms of kernel time a step. GSM8K was not scored on this pack.

   2026-11-18, fourth rental: the 256-row Gated DeltaNet layer tuned (the recipe's DISCOVERY has the table). #1425's
   matrix-product arm is not offered on this program: the recurrence across chunks also writes a per-step output
   that reads the state off its own coordinates, so the step is not affine as `Fold.affine` reads it, and #1425's
   measurements say so wide a step loses anyway. The real lever was the tune #1429 skipped: twenty pieces tuned by
   name, the MLP's two NVFP4 products over 250 schedules, nine roots recorded alone. The layer's rows sum to 569 us
   (734 before). Served, strict export, audit 80 of 80: first token 0.044 / 1.344 / 79.9 s at 256 / 7,680 /
   197,632 tokens. The 7,680-token cell misses the 1.34 s bar by 4 ms (timed twice). The rows promised more than
   the chunk got: the MLP tune was 58 us a layer in its hot-cache rows and 25 ms of first token, because a served
   chunk reads each layer's weights cold. Left, for the last 4 ms or more: an MLP schedule ranked cold (nsys over
   a served chunk, as the decode matmul rows are), the two 6144-wide FP8 products (about 390 TFLOP/s against 515
   for the qkv one, no faster schedule in 150), and the 24 us recurrence across chunks.

   Fifth rental, the same day: the 7,680-token first token is under the bar (the recipe's DISCOVERY has the
   tables). The two 6144-wide FP8 products lost to the qkv one on the grid: at 256 rows a 5120- or 6144-wide
   output gives the qkv product's 128 x 128 block only 80 or 96 blocks on 170 SMs, and per block it runs as fast
   as the qkv one. The K split `030_cut` already offers fills the card, but a tune by name never measures a
   kernel-set arm, so no card had timed it. `--ab` rows on the split arms, then a record of the readout root
   alone: both products take a 4-way split (43.4 -> 34.1 and 43.5 -> 40.7 us), the root 158.8 -> 152.6 us.
   Served from a strict export, audit 80 of 80, timed alternately with main's pack on one card: first token
   0.047 / 1.32 / 77.0 s against 0.047 / 1.36 / 78.1 s at 256 / 7,680 / 197,632 tokens. 1.32 s is 1.97x stock,
   inside 2x. TPOT 8.6 / 8.5 / 9.0 ms, inside the bar; it moves with the tokens greedy decoding takes. GSM8K and
   draft acceptance were not read on this pack. The gate below (10) re-runs the protocol in one session with
   stock.

   The rotary term of 8's floor is gone since 3 (0.09 ms a chunk), so its "512 rows still leaves 3.85 s" no longer
   holds as written; the row cost above is what replaces it.

10. **Gate: the 27B at the bar.** The protocol re-run, all columns, one session; the DISCOVERY updated. The
    197,632 first-token cell reads as its two terms — chunk <= 20 s (9), attention <= 117 s (5) — so a miss names
    its term. Gate: every 27B bar cell green, or each miss named with its measured kernel-level floor — the owner
    decides the cell's fate here, not at the switch. Needs 2-9.

    Met on 2026-11-19, one rented RTX 5090, native, plugin and stock vLLM 0.32.0 in one session (the 27B
    DISCOVERY's section of that date has the tables). Every bar cell is green: TPOT 1.07x / 1.12x / 1.14x stock at
    256 / 7,680 / 197,632 tokens (1.19x on the worst 7,680-token pair), first token 0.23x / 1.83x / 1.22x. Native
    beats the plugin in every cell. The full window serves (261,632 tokens, 141 s, 9.8 ms), memory at rest is 28.2
    GiB against stock's 30.5, GSM8K is 0.580 / 0.645 against the plugin's 0.545 / 0.570, and every probe difference
    is at a top-two near tie. Two things are open. By estimate the chunk term at 197,632 tokens is about 36 s,
    above the 20 s above, while attention is about 54 s; the cell is inside 2x stock all the same. And both Emmy
    lanes score about 0.15 lower on GSM8K than on 2026-11-12, level with stock, which did not move. An A/B on one
    build the same day puts the whole drop on the W8A8 projections (#1411): 0.552 against 0.697 strict on all
    1,319 questions, W8A8 against W8A16. The concurrency cells are milestones 19-25's.

11. **Qwen3.6: the paging programs' cost out of the decode step.** Milestone 1's split sizes it; the dev-box
    figure is 7.8 ms a step of pager table programs, the decision kernel on one CTA times ~160 paging runs (40
    layers x four paged buffers: gate-up and down codes and their scales). By measurement, in order of least
    design: a parallel schedule offered for the decision program (at 256 pages it builds a single one-CTA
    schedule, so no row could change it); the per-expert scale pages folded into their codes' paging run; one
    paging run per layer over its buffers' joint list. Gate: paging overhead <= 2 ms a captured one-row step;
    tokens unchanged. Needs 1.
    **2026-11-20, #1454, gate not yet measured.** The four buffers are read by one expert launch, so the second
    and third levers are one change: buffers of a program with the same pages and slots share one page list, one
    run per launch. The first lever does not work by schedule (no offered schedule parallelizes the pairwise
    count); the miss rank became a running count instead. RTX 4080 surrogate: paging 33 us a layer against 122,
    about 1.3 ms a step; 5090 estimate 1.3-2.0 ms. Left for the card: the captured one-row step under nsys, tokens
    against main, and the paging programs' new traces and rows in the 5090 golden (the scan's parallel schedule
    needs a row to be picked).
    **2026-11-21, one card.** The 5090 golden holds the new paging programs, recorded (scan 1.24 us parallel against
    4.7 serial). The gate is still open: strict export refuses on main and the branch alike (four twins' cut
    decisions have no row), and a drafter-off pack's first `emmy generate` wedged the GPU before either tree's
    tokens came back. **Second card, same day:** main's pack hangs too. The stall is the 4-row chunk's first Gated
    DeltaNet tail, one launch of one block (the uncovered `gdn4-sparse-linear` twin's unsplit fallback), not paging.
    Next card: the same chain with prompts of exactly 64 tokens, which never reach the 4-row chunk. The real fix is
    rows for the four uncovered twins' cuts (a follow-up, also what strict export needs).
    **Third card, same day:** with 64-token prompts both trees serve, tokens the same. Paging programs per one-row
    step: 6.29 ms on main, 2.60 ms on the branch; the step 19.3 → 15.5 ms. The gate missed because each layer paged
    twice (one run per expert launch, the second moving nothing). Now one run covers both launches.
    **Fourth card, 2026-11-22: gate met.** Paging programs 1.36 ms per one-row step, tokens the same as main's.
    The page copies (10.9 ms on this host's 25.6 GB/s link) are expert reads over the link, 12's question.
    **2026-11-25, #1476: the pack exports strictly.** The follow-up above is done, and it was 12 twins, not 4: the
    four cut roots, the attention rows #1467 demoted, and the 3-row attention, which #1451 re-traced (a golden check
    never re-traces, so only a fresh serving trace shows it). All 71 twins deploy from the golden rows; the 4-row
    tail is 72 us; the 3-row attention takes a split (5.26 ms → 180 us at 131,072 cached tokens). The strict pack
    serves a 256-token prompt: first token 9.87 s, TPOT 25.5 ms (16 owns the bar).

12. **Qwen3.6: slots sized to the verify step's picks.** A verify step's three rows route past the 8 slots, so
    the drafter buys almost nothing (a 44-52 ms drafted step against a 19.6-19.8 ms one-row step). The pager's
    split takes `min(budget, L)` slots with L the largest page list one decode launch names — today the one-row
    launch's 8 picks; make L the verify launch's 24. Same device memory: 16 resident pages become slots. If 1's
    split puts the verify step's time in the GDN programs instead, this milestone tunes those the way #1282 tuned
    the 27B's width-3 program. Gate: every page list a verify launch names fits the slots, and the captured
    verify step spends <= 2 ms in paging programs and in-place expert reads together (11's bound held at the
    verify width); the TPOT cell itself is decided at 16. Needs 1, 11.
    **2026-11-25, #1478, one card: gate met.** With a drafter, every decode launch keeps `k x (drafts + 1)` = 24
    slots, 104 pages resident. The strict export needs no new row. Verify step under nsys: 42.6 → 22.7 ms. Expert
    programs 19.2 → 3.0 ms (no in-place reads left), page copies 11.5 → 7.0 ms, paging programs 1.51 ms. Tokens the
    same as main's. At 256 tokens: TPOT 16.17 → 8.99 ms (the bar's 13.2), first token 5.34 → 2.94 s. The GDN
    programs are 5.3 ms of the verify step and are not the bottleneck.

13. **The paged gate-up piece takes a tensor-core tile.** Once its weight is paged the 64-row expert program's
    gate-up piece is offered no tensor-core tile. This is a compiler change, not a wider offer: at one expert a page
    the weight is several pages, so TMA and cp.async are both off it (Decisions), and the masked N #1261 gave
    cp.async does not help. What remains is the plain compute fill, as the paged experts' `d2/smem` rows use. So
    either that fill learns to spell this piece, or the renderer lets a cp.async copy resolve a page per chunk; the
    second would also open cp.async to a cache of several pages (19). Size it before committing to 14's date, then
    re-record the expert rows at the schedules the paged export offers. Gate: the gate-up piece
    offered and recorded on a staged tensor-core schedule, and its per-layer time at 64 rows at most twice the
    down piece's 10 ms — it moves twice the bytes — from 24 ms today; goldens current. Needs nothing; lands
    before 14.

14. **Qwen3.6: wider prefill chunks.** The copies per chunk are nearly width-free — a 64-row chunk already
    reaches ~220 of 256 experts — so a 256/512/1,024-row chunk divides the per-token copy cost by 4/8/16, the
    same amortization stock gets from 2,048-token chunks over its offload; the copy-floor arithmetic in State
    says the 7,680 and window cells need ~1,024 rows. Trace, tune and record the wide twins (trunk, experts,
    native's programs); pad the last chunk wide rather than running 64-row tails, since every full-coverage chunk
    costs the same ~0.3 s of copies. Gate, no escape: prefill at 7,680 tokens >= 1,000 tokens a second (today
    50); first token at 7,680 <= 4.4 s (2x stock); the captured chunk's split between page copies and compute
    written beside the kept width (15's reference); activation memory on the card and the 23 GB host checked at
    every kept width. Needs 11, 13.
    *Measured 2026-11-26 (PR #1480, one RTX 5090, H2D 57.0 GB/s), gate missed.* The plugin's fixed-slot form reads
    one expert per pick, so width alone does not pay; the PR adds a grouped prefill expert program (each reached
    expert read once) and tail widths 1,024 + 256 (+ 64 + 4). Against main on the same card: first token 2.63 ->
    0.40 s at 256 tokens, 83.1 -> 7.31 s at 7,680 (prefill ~1,050 tokens a second; bar 4.4 s); TPOT 8.56 -> 8.23 /
    7.77 -> 7.60 ms. Card 23.5 -> 30.5 GB of 32, host 19 GB. The 1,024-row chunk is 802 ms: expert programs 676,
    page copies 6, Gated DeltaNet 90, the rest 30. The expert programs time 1.8 ms a layer on resident pages, so
    ~15 ms a layer is in-place reads of the non-resident half of the experts over the link: that is the copy term
    15 must hide, and it is not width-free, since each chunk reads it again. The numbers above come from a
    non-strict export.
    *Strict, 2026-11-27 (PR #1484, one RTX 5090, H2D 56.8 GB/s), gate missed.* The strict refusal was a compiler
    bug: a rehint that changed only a loop's hint was dropped, so the cut's pieces were filed at 131,072 cached
    tokens, not the 4,096 they ran at. A second bug kept the strict pack from starting: scratch is sized at the
    whole context, and the short-window cut keeps its scores there (16 GB at 1,024 rows); scratch that only ranged
    launches use is now sized at their last window. The strict pack exports, the audit deploys 102 of 102 twins
    from the golden alone, and the recipe serves 1,024-row chunks. Strict pack against main's 64-row pack, same
    card: first token 1.84 -> 0.72 s at 256 tokens (bar 0.58), 52.9 -> 12.8 s at 7,680 (bar 4.4); TPOT 8.42 ->
    9.04 ms at 256 (bar 13.2), 7.86 -> 8.56 at 7,680. Card 23.0 -> 30.7 GiB of 31.8 at rest, host 19 GB. The
    strict pack is slower than the non-strict one above (0.40 s, 7.31 s). Tokens: real text agrees on 3 of 7 prompts'
    first words and parts after 0 to ~15 tokens on 4.
    *The slowdown is the host, 2026-11-29 (two RTX 5090s).* The strict pack of #1484's tree measured 0.417 / 7.21 s on
    a one-node host (EPYC 9555) and 0.72 / 12.1 s on #1484's own host (two sockets, EPYC 9J14): the non-strict number
    on one, #1484's on the other, with H2D copies of 57.0 and 56.8 GB/s. Both exports' expert rows are the same rows.
    Every part of the chunk but the expert programs takes the same time on both. The copy rate does not measure an
    in-place read of mapped host memory: a kernel reads it in order at 18.9 GB/s on the first host, 12.5 on the second
    with the pages on the card's NUMA node, 10.4 with them on the other socket, where the server had put them. The
    server started on the card's node (`taskset`) measured 0.62 / 10.3 s. One 1,024-row chunk under nsys, ms, and the
    256-row chunk in brackets:

    | | #1480 | one-node host | 9J14, card's node | 9J14, other socket |
    | --- | --- | --- | --- | --- |
    | expert programs | 676 (320) | 631 (308) | 980 (477) | 1,166 (561) |
    | Gated DeltaNet | 90 (34) | 91 (34) | 89 (34) | 89 (34) |
    | attention and rotary | 6 (6) | 8 (4) | 7 (4) | 7 (4) |
    | routers | 7 (2) | 7 (2) | 7 (2) | 7 (2) |
    | page copies | 6 (12) | 5 (16) | 5 (16) | 5 (16) |
    | paging programs | 2 (2) | 2 (2) | 1 (1) | 1 (1) |
    | the rest | 9 (3) | 9 (3) | 8 (3) | 8 (3) |
    | the chunk | 802 (378) | 755 (365) | 1,105 (534) | 1,292 (617) |

    The programs time 1.82 ms a layer on resident pages, 73 ms a chunk, so the in-place reads are 558, 907 and 1,093
    ms of those chunks, and the rest of the chunk is ~197 ms everywhere, those 73 in it. Times the host's in-place
    rate, the three agree within 8%. The experts read in place are at most 16 GB (128 a layer), 0.28 s at 57 GB/s:
    copied in bulk and not overlapped, a chunk would be ~0.48 s, 3.6 s at 7,680. Not measured. The card at rest holds
    30.7 GiB on both. Main at c19443d06 with the two rows re-recorded exports strictly, deploys 102 of 102 twins and
    measures 0.424 / 7.27 s and TPOT 9.15 / 8.15 ms on the one-node host.
    *Tokens.* Arithmetic order on near-ties, not a bug. The 1,024-row pack repeats its tokens on both hosts. At the
    first token the packs part on, eager float32 separates the two tokens by 0.04, 0.04, 0.09 and 0.03 logits (prompts
    of 300, 2,100, 7,232 and 7,424 tokens). Against eager float32 the packs' logits are off by 0.14-0.24 rms, eager
    BF16's by 0.12-0.23, and the packs' from each other by 0.16-0.22; a pack picks eager float32's token on 22 to 24
    of 24. At 2,100 tokens the packs' gaps are 1.0 apart; eager with the KV cache rounded to FP8, as native stores it,
    moves by 0.6 there. TPOT does not differ either: the p90 step is 23.6 ms and 23.8 on #1484's card, and the rest is
    the drafts accepted on different text.

15. **Qwen3.6: the chunk's copies overlap its compute.** Prefill knows each layer's picks after its router, one
    layer ahead of the expert launches; a second stream listing the next layer's pages (the two-slot form the
    follow-ups list holds for the tower's block copies) hides link time behind compute. An earlier dev-box
    measurement had prefetch losing at decode on a link-bound box; a wide prefill chunk computes long enough per
    layer for the overlap to pay. Capture must keep the paging programs ordered against the launches they serve.
    Gate, no escape: at 14's kept width, the captured chunk <= 1.15x the larger of its copy term and its compute
    term, the terms from 14's split. Needs 14. The terms, from 14's 2026-11-29 split of a 1,024-row chunk: compute is
    ~197 ms (the expert programs on resident pages, 73, and the rest of the chunk, 124); the link term is today's
    in-place reads, 558 ms on a one-node host and 907-1,093 on a two-socket one, and 0.28 s as bulk copies at H2D
    57 GB/s (an estimate from ~16 GB, not a measurement). The page copies' own 5 ms are not the copy term. So the gain
    is to copy a chunk's experts in bulk where the pager reads them in place; the overlap comes after. Measure on a
    fixed host, and record its in-place rate beside H2D: the same pack differs 1.7x between hosts.
    *Design.* A bulk copy must be a copy-engine copy: the pager's page copies are kernels, and a kernel reads host
    memory at the in-place rate. A captured graph fixes a copy's addresses, so it cannot follow picks. It need not: a
    grouped chunk reaches nearly every expert, so the list is fixed, every expert of the layer off the device. A grouped
    chunk runs no paging program. Its copies go to staging memory in two halves that its launches take in turns, one
    layer's experts off the device in all, out of the experts budget: 104 resident and 24 slots a layer become 100
    resident, 24 slots and 156 staged experts, once. The copies run on a second stream that joins the captured graph
    through events. The two rows #1486 re-recorded were already back (#1489), so this needs no record run.
    *Measured 2026-11-30 (PR #1492), gate met.* One rented RTX 5090 on a two-socket EPYC 9V74, the server's pages on
    the card's NUMA node, H2D 56.8 GB/s, in place 12.1 GB/s (10.1 from the other socket). Bulk copies alone, before
    building: 128 experts a layer take 284 ms a chunk and 156 take 345 ms, from either socket. Strict packs of main
    (bf3de6d9b) and of the PR, the PR's also with its copies on the launches' own stream (no overlap):

    | | main | copies, no overlap | copies overlapped | bar |
    | --- | --- | --- | --- | --- |
    | first token, 256 tokens | 0.634 s | 0.428 s | 0.353 s | 0.58 s |
    | first token, 7,680 tokens | 10.80 s | 4.53 s | 3.16 s | 4.4 s |
    | TPOT, 256 / 7,680 tokens | 9.01 / 8.56 ms | 9.11 / 8.14 ms | 9.13 / 8.12 ms | 13.2 / 14.6 ms |
    | 1,024-row chunk, captured | 1,129 ms | 518 ms | 347 ms | |
    | its kernels / its bulk copies | 1,129 / 0 ms | 172 / 345 ms | 173 / 346 ms | |
    | 256-row chunk, captured | 544 ms | 426 ms | 347 ms | |
    | card at rest / peak in the 7,680 cell, MiB | 31,446 / 31,502 | 31,438 / 31,482 | 31,440 / 31,484 | |

    The chunk is 1.006x the larger of its terms, the copies: 19.6 GB, 156 experts a layer. Against the 284 ms that the
    128 experts of the estimate take it is 1.22x: the fixed list also copies the 24 a slot may hold and the 4 the
    staging memory cost. How many of them a chunk reaches was not measured. Tokens and every logit are bit-identical
    to main's on 7 real-text prompts of 300 to 7,424 tokens. The 64-row chunk stages too: first token 0.581 -> 0.352 s
    at 64 tokens and 1.39 -> 1.04 s at 192, three 64-row chunks. A chunk now costs its copies whatever its width,
    ~0.35 s, so a tail of narrow chunks is what is slow now. On a one-node host only main is measured (0.42 / 7.2 s).

16. **Gate: Qwen3.6 at the bar, or the fallback named.** The protocol re-run, all columns, one session; the
    DISCOVERY updated. If the first-token cells hold above the bar at the measured copy floor, the fallback goes
    to the owner as a recipe decision: a checkpoint whose experts fit the card whole — the model line publishes an
    NVFP4 quant, and NInfer fits with integer experts at 20.4 GiB — re-gated on GSM8K against the FP8 recipe.
    Gate: every Qwen3.6 bar cell green, or each miss named with its floor and the fallback question put. Needs 6,
    11-15. Status 2026-12-14: measured on milestone 15's commit (`da2046011`), not main, whose golden has lost the
    rows a strict export needs until the subroutine-form plan records. Every speed cell and GSM8K meet the bar, the
    full window included (first token 121.7 s against stock's 127.9, TPOT 13.80 ms against 11.99). Device memory at
    rest is a tie: 31,440 MiB against stock's 30,528 on one boot and about 31,469 on three, and 848 MiB above the
    plugin. One of six probes parts from stock outside its top two. The owner accepted the tie on 2026-12-17, so the
    gate is closed as measured on `da2046011`. Main then needs its record and a short confirmation run. The DISCOVERY
    has the table.

17. **Hardware golden promotion and both prior refits, once.** Every row this plan and the retired tuning plan
    recorded on the RTX 5090 promotes with the record-and-promote flow; re-record what the restamps re-keyed and
    what #1298/#1299 changed the measurement of; refit both priors in one pass; drop the `prior-pending` tags.
    Every compiler change of milestones 2-15 and the follow-ups list's compiler correctness items (the wrong FP4
    code and the wrong-answer threshold, the recurrence roll, the unmeasured `SHARED_CARRY`) land before this, so
    the re-record measures the fixed
    kernels; the other cards' open record runs (the V100/A100/H100/4090 GDN routes) stay follow-ups, not this
    plan's scope. Gate: the prior reproduction gate green with no `prior-pending` left on these recipes; the
    weights committed. Needs 2-16, and the prior gap the ledger dates 2026-10-31: the retired plan's promotion
    (#1309, in its first form) put every recipe row into the RTX 5090 hardware golden and turned 20 gate nodes red
    on seven kernels that no refit reproduces; the PR landed its re-records without the promotion, and #1310 lands
    the promotion of everything the gate reproduces, less the five RTX 5090 kernel trees of that ledger item, with
    both priors refit. What remains of 17 is those five trees and the tag drop, which wait on the ledger item's
    feature and export work.

18. **The native lane in the recipes and the deploy path (#1302).** A recipe names the native server as its
    engine; the image carries `emmy-server`, the worker and the pack prepared from the recipe golden, so a deploy
    compiles nothing; `emmy bench` drives it at concurrency one. The plugin lane's unbuilt vLLM 0.25.1 image is
    built only if milestone 26 keeps that lane. Gate: `emmy deploy local` boots each recipe natively from its
    image with no compile; the benchmark runs; each DISCOVERY records native against the plugin lane on the same
    card. Needs 17.

19. **Continuous batching: the design.** What native lacks today, from its architecture doc: one active request (busy
    responses above it), the KV cache one request's buffer allocated at load (per-request allocation and reclamation and
    prefix reuse "not implemented"), one set of carried Gated DeltaNet state buffers, one position scalar a step, greedy
    selection over one row, host sampling as one vocabulary sort per token. The design to write: per-request cache
    regions through the pager's pages along positions, under the window-sized budget and the per-request context split
    the bar names; per-request state blocks (the plugin's slot layout); batched decode at the trunk's existing bucket
    widths (4/16/64 — already priced rows), rows padded as the plugin pads; per-row positions (rotary and attention
    already read the position from device memory); a scheduler in `emmy-server` admitting and retiring requests between
    steps and interleaving prefill chunks with decode rows; per-row selection and sampling, and where the one-core
    sampling sort stops scaling (23 owns the fix); prefix reuse and preemption stay out. The page grain is the design's
    first decision, because it decides what stays schedulable (Decisions). The recommendation is one page per request. A
    launch then reads one base address, which the renderer addresses as the flat buffer it replaces, so today's rows
    keep their transports and their vector loads. A region's size is then runtime bookkeeping, which is how the full
    window can still serve at concurrency one; the design confirms that. Several pages per request would load element by
    element and leave only gmem-direct reads and the plain compute fill. Lands as architecture text first, as the
    paged-experts design did. Gate: the owner approves; the design names the page grain, which programs survive
    unchanged, which widen, and which rows are new. Needs 1, for the concurrency columns its budget rests on. The first
    draft's order put the design after 10; it moved up because nothing in it has to wait for single-request parity.
    Revise it once 10 lands.

    #1392 wrote the design into `emmy/serving/native/ARCHITECTURE.md`: a region of the window-sized cache per
    request, reached through a one-entry page table; a state block per request; what a batched step runs and which
    programs are new; the scheduler. Nothing of it is built.

    **Revised 2026-12-14 and 2026-12-15, after 10 and 16.** Checked against the code and the measurements since
    #1392. What held: one page per request, the window cap as the one compiler change, TMA off the cache (no attention
    row of either golden uses it), the scheduler between steps, prefix reuse and preemption out. What changed:
    - **One allocation for the cache and the state.** The window-sized cache and a separate set of state blocks do not
      fit: a drafting 27B request owns 591 MiB of state blocks, so 8 of them need 4.6 GiB beside the window against 2.4
      GiB of room under stock's memory. In one allocation, regions sized to their own prompts, 8 fit with room to spare
      and 15 of 32 run at once at 256 tokens. Qwen3.6 has no room at all: it is already 1.5 GiB above stock's peak at 8
      and 32 requests.
    - **No carry.** A request owns a state block more than its widest step's rows; the programs read one block and write
      the next, and the host picks the current one. The carry programs and the verify step's per-row scratch go,
      single-request steps included. The old design kept the carry for single-request programs.
    - **The trunk's widths are reused.** A batched step pads into the `pre` and `post` widths the pack already holds (16
      and 64 on the 27B, 4 and 64 on Qwen3.6). New per batch width (8 and 16 to start, not 4/8/16/32): a Gated DeltaNet
      layer over a batch, which the plugin does not have (it loops over requests), rotary and attention over a batch,
      and native's row-wise programs. The launch-per-row attention form is dropped.
    - **A prompt's tail rides the batched step,** where today each tail token is a step of its own.
    - **Requests beyond what fits wait,** in arrival order, inside `--max-num-seqs`; busy only above it.
    - **Qwen3.6's experts:** a batched step stages like a wide chunk where it reaches more experts than the slots hold;
      per width, measured in 21. A staging step costs about 0.35 s whatever it computes.
    - **Drafting is expected to pay at concurrency** on both models, by estimate, so 24 batches verify steps.
    - **A chunk's rows share a step with verify rows,** after the scheduler (24). Prefill runs one request at a time, so
      every request costs its whole prompt, and at 1.42 s a 7,680-token prompt caps the 27B at 180 output tokens a
      second against the bar's 184 and 187.
    - **Widths 8 and 16, not 32** (review, 2026-12-15). A padded request costs about what a real one does, at most 15
      drafting requests run at once on the 27B and about 10 on Qwen3.6, and 32 drafting requests' 96 verify rows pass
      the 64-row `pre` and `post`. Width 32 waits for a measured need for undrafted requests.
    - **A region is zeroed at admission.** Cache and state share the allocation, an FP32 state's bytes read as FP8 are
      NaN about one byte in 200, and attention's additive mask passes a NaN key or value into the row.
    - **A batched row clamps its cache reads to its own position.** The step's window is its widest row's, so a short
      request's region can end inside it.
    - **One mixed step** when some requests draft and others sample: a sampling request fills one of its `K + 1` rows.
    - **Batches are held to agreement, not identity:** log-probabilities within a bound and token differences only at
      top-two near ties, since a batched step runs other kernels.
    The design's estimates, all eight cells a model (TPOT and output, 256 and 7,680 tokens, 8 and 32 requests), now
    stepped through the scheduler with padded requests counted: on the 27B both 256-token cells at 8 met, at 32 the
    output met and TPOT at the bar (15.2 ms), the 7,680-token TPOT at the bar (28.1 ms at 8) and met at 32, and both
    7,680-token output cells missed (104 and 109 a second against 184 and 187), since a step follows every chunk. Shared
    steps bring them to 142 and 153, and only a first token near 1.0 s at 7,680 tokens (1.42 s at 10's gate) meets them.
    On Qwen3.6 the 8-request cells turn on an unmeasured step, the 32-request 7,680-token cells are met, since requests
    past the memory wait instead of prefilling, and the 32-request 256-token cells miss, TPOT with every lever. The
    decisions it puts to the owner: the page grain, the one allocation and its size, blocks without a carry, the waiting
    rule, the batch widths (8 and 16), where Qwen3.6's memory at concurrency comes from, and shared steps in scope.

    **Gate closed 2026-12-15: the owner approved the design** with the recommended option at each decision: one page per
    request; one allocation for the cache and the state, today's footprint at one request and up to
    `--gpu-memory-utilization` above it; state blocks with no carry; requests waiting in arrival order inside
    `--max-num-seqs`; batch widths 8 and 16; on Qwen3.6, admit what fits, measure, and accept the 32-request misses at
    25; shared chunk and verify steps in scope (24). One point stays open: the log-probability bound the batched gates
    use. The proposed 0.01 nats at the median and 0.1 at the 99th percentile may be too tight beside native against the
    plugin on the 27B (0.002 and 0.54), so 21 measures how far a batched step parts from the solo run first, and the
    owner sets the bound from it before 21, 22 and 24 gate on it.

20. **Per-request regions, state blocks and reclamation, at one request.** Build the design's request memory: one
    allocation at load holding the cache of every attention layer, the drafter's cache and the state blocks; a region
    per admitted request (first fit, coalesced on return, in steps of 4,096 positions); every cache and state buffer of
    every program a one-page buffer whose table the host writes with the step's inputs; a request's `rows + 1` state
    blocks, the programs reading one and writing the next, so the carry programs and a verify step's per-row scratch
    leave the export; the `Generator` split into what is one per pack and a request record. The allocation at
    `--max-num-seqs 1` is today's footprint. A region is zeroed at admission, cache and blocks: its memory may hold
    another request's FP32 state, whose bytes can read as FP8 NaN past the mask. The compiler change: a paged extent
    counts as one page when the bound the runtime caps it at fits the page, so the windowed cache keeps cp.async. Paging
    re-keys nothing; the carry programs' rows go unused and leave the golden at its next record. Gate: one request
    through a region is bit-identical to today (tokens and log-probabilities) and holds today's memory at rest; every
    attention and Gated DeltaNet row of both goldens still realizes with the cache and state paged; a request admitted
    into a region that held another request's state gives its solo tokens and log-probabilities; a scripted
    admit-and-retire sequence over several regions returns device memory to its baseline; the full window serves at
    concurrency one; capture replays. Needs 19.

    **What can start now, and what waits.** On the CPU and the local RTX 4080, with no card and no golden: the compiler
    change, with a lowering at `--target sm_120` of both recipes' traced attention and Gated DeltaNet programs showing
    the offered schedules are the same paged and flat, and naming any GDN row that reads the state through TMA; the
    allocation, the regions, the tables and the state blocks in the runtime, and the carry's removal from the export;
    the zeroing; bit-identity, the reused-region test, the leak check and capture on the tiny Qwen3.5 and Qwen3.5-MoE
    surrogates and their drafter, which hold every feature of both models. What waits: the strict export and the
    bit-identity gate on the two recipes need goldens with the rows a strict export reads, which main lacks until the
    subroutine-form plan's last PR records them, and the memory and bit-identity gate is the RTX 5090's.

    **Built (PR #1568), with no card.** The request memory, its regions (first fit, coalesced, zeroed at admission), the
    one-page tables the host writes with each step's inputs, the state blocks with no carry, the request record, and the
    one-page bound for a symbolic extent. On the RTX 4080, against main with the same splice fix: 72 runs of the tiny
    Qwen3.5 (Gated DeltaNet with its drafter's cache, and with an FP8 cache), a drafted attention-only one and a drafted
    Qwen3.5-MoE with experts paged at seven of eight give bit-identical tokens and logits, captured and not, at
    temperature zero and 0.8; device memory at rest is the same. The reused-region and admit-and-retire tests pass. At
    `--target sm_120` with no card, every attention and rotary program of both recipes keeps its kernels and every
    schedule with the cache paged as the export pages it. The Gated DeltaNet programs keep their kernels and lose only
    TMA schedules on the kernels that read the state: one kernel of the 27B's decode step (3,450 of its 7,703), two of
    each recipe's 64-row chunk (23,683), none in the 2- and 3-row verify steps; the wider chunks were not enumerated.
    None of those kernels has a recorded row, and every recorded row that touches the cache or the state and realizes
    flat realizes paged (14 of the 27B's, 13 of Qwen3.6's). Left: (1) the drafted Gated DeltaNet verify step on any card
    but the RTX 5090: since #1562 its tiny program runs its recurrence in one thread block with no evidence and passes
    the worker's deadline, so the multi-row state writes into blocks are untested on a card here; (2) the strict export
    and bit-identity of both recipes, after their goldens are re-recorded (the carry programs' rows go unused until
    then); (3) the memory and bit-identity gate on the RTX 5090, and the full window at concurrency one; (4) main's
    4-row GDN chunk of the tiny Qwen3.5 does not compile (`optimize_body` does not settle in eight rounds), so prefill
    chunks with state were tested at one row only.

21. **Batched decode at fixed widths.** One row each for up to 8 and up to 16 requests, each row over its own region and
    blocks from 20, at its own position, padded rows on a reserved region and block; width 32 only if this milestone or
    23 measures a need for undrafted requests (about 27 fit on the 27B at 256 tokens, 18 on Qwen3.6). The trunk's `pre`
    and `post` run at the widths the pack holds (16 and 64 on the 27B, 4 and 64 on Qwen3.6) and keep their rows. New at
    each width, as native twins with rows recorded here and promoted at 25:
    - **A Gated DeltaNet layer over a batch,** whole, each row reading and writing its own blocks. The plugin has none:
      it runs its layer once per request.
    - **Rotary and attention over a batch,** the cache read as one page a row, so gmem-direct with no cp.async, each
      row's key and value index clamped to its own position so no read leaves the row's region. The compiler change that
      resolves a page once per CTA is made only if this milestone measures these reads, or the batched state reads, as
      the gap.
    - **Native's row-wise programs:** final norm, head, greedy selection; on Qwen3.6 the router, the expert program and
      the combine.
    - **Qwen3.6's expert regime per width:** paging through the slots or staging like a wide chunk, measured on the card
      at each width and fixed in the pack. The router gives a padded row the first row's experts, a request's, so
      padding adds no copies.
    A step runs at the narrowest width that holds its rows; a step of one row is today's. Local: the programs, the
    padding, the clamp and agreement on the surrogates. Card: the rows and the timings. Gate, over batches of mixed
    prompt lengths: each request teacher-forced on its solo run's tokens within the log-probability bound the owner sets
    from this milestone's measurement of it, and a generated token differing only at a top-two near tie; TPOT per
    request at 8 rows beside 8 solo runs; the cost of a padded request at each width; capture replays; the copies per
    step at each Qwen3.6 width written down. Needs 20.

    **Built (PR #1579), with no RTX 5090.** The batched steps at the widths `SERVE_NATIVE_BATCH` names (8 and 16), their
    native twins (`gdn8-batch-native`, `attend16-batch-long-native`), the padding region and the router's padded rows,
    the clamp, the regime per width (`staged_widths` at export; paged through the slots otherwise), and the runtime's
    and worker's batched step. A batched row embeds a text token, so a pack with images takes batched steps for every
    row past the prompt. On the RTX 4080, the tiny Qwen3.5 (Gated DeltaNet and full attention, 8,192 context) and the
    tiny Qwen3.5-MoE (32 experts, 16 resident, staged at 16, paged at 8) over 11 prompts of 1 to 19 tokens and 8 tokens
    each: teacher-forced on the solo run's tokens, a row's log-probabilities part from solo by a median of 2.8e-4, p99
    4.4e-4 and max 5.1e-4 nats (Gated DeltaNet) and 3.2e-8, 2.6e-4 and 1.1e-3 (MoE); no generated token differs;
    captured and uncaptured batched steps are bit-identical. A 24-token request beside two different requests past 4,097
    positions gives bit-identical rows beside either, within 5.0e-4 of solo; with the clamp taken out the same test
    fails, the short row nonfinite. A one-row step is bit-identical to main in tokens and logits, captured and not, at
    temperature zero and 0.8 (16 runs a pack); device memory at rest at one request is main's without batch widths (240
    MiB) and 4 MiB more with them on the Gated DeltaNet surrogate. At `--target sm_120` with no card, both recipes'
    batched twins lower with the cache and the state paged as the export pages them, and every kernel has schedules
    offered: the 27B's 19 kernels at 8 rows and 18 at 16 (Gated DeltaNet 13, attention 3, rotary, greedy, and the final
    norm at 8; its norm at 16 is a program the pack has, and its head the plugin's coded head at any width), Qwen3.6's
    34 and 35 (Gated DeltaNet 20, router 4 and 5, attention 3, the expert program 2, rotary, combine, norm, head,
    greedy), with experts paged; the staged expert programs were not traced. The long range's attention twins are the
    same kernels. None has a row. Waits for the RTX 5090: every row of those kernels, the regime per Qwen3.6 width and
    its copies a step, TPOT at 8 rows beside 8 solo runs, the cost of a padded request, the bound from the agreement
    above on the two recipes, and a batched step of an image request's text rows on a card. A generator that drafts
    loads no batched step until 24. Main's 4-row Gated DeltaNet chunk of the tiny Qwen3.5 no longer fails to settle;
    with no evidence its program now sits over 14 minutes in the kernel-set pick (the greedy policy's routing arms), so
    the drafted verify step still does not run on the RTX 4080.

22. **Continuous batching proper.** The scheduler in `emmy-server`: up to `--max-num-seqs` accepted, busy above it; of
    those, as many run as the request memory holds, admitted in arrival order with no skipping; a step is one request's
    prefill chunk or a batched step of every other running request, prompt tails included, alternating while both wait;
    streaming per request; retirement frees the region and blocks; one image request's prompt runs to its end before the
    next tower. Gate: the benchmark client at concurrency 8 and 32 completes on both models with every request in the
    design's agreement with its solo run, also with prompt lengths mixed; device memory at rest at each `--max-num-seqs`
    beside stock's column; the single-request bar cells re-checked at concurrency one, unregressed. Needs 21.

    **Built (PR #1586), with no RTX 5090.** The scheduler in `emmy-server`'s worker thread, `--max-num-seqs` (one by
    default), and the request memory above one request: what `--gpu-memory-utilization` leaves after the programs load,
    or `--kv-cache-memory-bytes`, the server refusing to start below one region of the window. Three cases the design
    left open: a batched turn over more running requests than the widest program holds runs one batched step per group
    of that width; a generator that drafts has no batched program until 24, so its requests take their own verify steps
    one after another; a batched step samples its positive-temperature rows on one host core (23). A request whose output
    channel is full sits out the turns, so a slow client stops only its own work. The tower's rows are freed at the end
    of the image prompt, not at retirement. Checked on the RTX 4080 through the HTTP server, on the tiny Qwen3.5 (Gated
    DeltaNet and attention, 8,192 context, no prefill chunks) and Qwen3.5-MoE (64 context, 4-row chunks, experts paged
    at 8 and staged at 16): at 8 requests with room for three regions and at 32, prompts of 1 to 1,500 tokens, every
    fifth sampled at 0.8, each request's 16 tokens equal its solo run's; four requests above `--max-num-seqs 8` are
    answered busy; cancelled requests free their regions (with room for one region, the next request still runs); the
    server's device memory after four mixed rounds with cancellations equals its baseline; a short request that would
    fit beside a running one waits behind an older long one. At concurrency one the server's tokens equal main's (20
    runs a pack, greedy and 0.8) and memory at rest is main's (244 and 240 MiB); logits are not exposed over HTTP, and
    the runtime calls at one request are main's. The batched rows' log-probabilities part from solo by a median 3.0e-4,
    p99 4.7e-4, max 5.6e-4 nats (Gated DeltaNet) and 3.2e-8, 9.9e-4, 1.4e-3 (MoE), as milestone 21 measured; through
    the server no generated token differed. Timings on the surrogates are a sanity check only: 32 requests took 4.0 s
    (Gated DeltaNet, prompts to 1,500 tokens one row a step) and 0.16 s (MoE). Waits for the RTX 5090: the benchmark
    client at 8 and 32 on both recipes, device memory at rest per `--max-num-seqs` beside stock, and the single-request
    cells at concurrency one. `vllm bench serve` is not in the development environment; `emmy serve --bench` takes the
    client's `--random-range-ratio` since 23.

23. **Sampling above temperature zero at concurrency.** Native's sampler is one host-core vocabulary sort per token per
    request; at concurrency 32 that is 32 sorts a step on one core, and retiring the plugin lane means serving positive
    temperature, not only greedy. Per 19's design: the host sorts the rows on its cores in parallel first, and a
    compiled sampler beside greedy selection comes only if that is measured short; a seeded request reproduces itself.
    Gate: at temperature 1, concurrency 8 and 32, per-request TPOT within 1.1x the same cell's greedy run on both
    models; a fixed seed repeats its tokens; any new program's rows recorded. Needs 22.

    **Built (PR #1718), with no RTX 5090.** A batched step's sampled rows run on as many host threads as the process
    may run at once (its affinity and container quota), each thread taking a run of the rows, each row drawn from its
    own request's seed and token index and the tokens joined in request order; no flag, no new program. A step of one
    request and a batched step with one sampled row sample on the calling thread, as before. `emmy serve --bench` takes
    `--random-range-ratio` (mixed prompt and output lengths, vLLM's bench flag) and `--temperature`, which the gate's
    temperature-1 cells need; the bench is greedy without it. Measured on the RTX 4080 through `emmy serve --native
    --bench` on a tiny two-layer attention-only Qwen3.5 with the recipes' 248,320-token vocabulary (64 prompt tokens,
    128 output, top-p 1), TPOT greedy / temperature 1, main then this PR:

    | concurrency | greedy | temperature 1, main | temperature 1, this PR |
    | --- | --- | --- | --- |
    | 8 | 5.70 ms | 21.21 ms (sampling 73% of TPOT) | 9.89 ms (42%) |
    | 32 | 23.67 ms | 58.47 ms (60%) | 35.58 ms (33%) |

    The share counts the logits download with the sort. It is a tiny-model number: the tiny step is a few milliseconds
    where the recipes' is 15-30 ms, so the share on the RTX 5090 is smaller and unmeasured. At one request the server's
    tokens equal main's (32 prompts, greedy, 0.8, top-p 0.9 and 1). On the test packs (Gated DeltaNet, MoE, Gated
    DeltaNet drafted): sixteen requests sampled at 0.8, each from its own seed, half under top-p 0.9, give the same
    tokens and logits bit for bit in batched steps with the worker on every core and pinned to one; through the server
    at 8 and 32 requests, every fifth sampled beside greedy and drafting ones, every request's tokens equal its solo
    run's on the Gated DeltaNet packs, a second run at 32 repeats them, and device memory returns to its baseline. On
    the MoE pack one greedy request's last token at 32 requests differs from its solo run (51 against 52), with main's
    server and main's test as here: the server test holds batches to exact tokens, which the design does not promise (a
    token may differ at a near tie), and that test is red on main for this pack. With half the requests sampled under
    top-p 0.9, one sampled request also drew other tokens than its solo run, the same tokens with main's server: the
    nucleus cut moves with a batched row's rounding. The drafted MoE pack was not checked: its export fails on main in
    the compiler ("a term reads ['acc0'], which no enclosing level defines"). Waits for the RTX 5090: the gate's TPOT
    cells on both recipes, at temperature 1 against greedy, and whether a compiled sampler is needed. Not verified: a
    container with a CPU quota (the thread count is the standard library's reading of it).

24. **The drafter at concurrency.** By 19's estimates drafting pays at concurrency on both models: on the 27B the
    per-row cost of a step is small beside its weight read, and on Qwen3.6 a step's copies cost the same whatever it
    computes. So the batched verify step is the expected form: `B (K + 1)` rows, the attention fold per request beside
    its group, accept and pick per request, the drafter's later steps one row a request; `K + 2` state blocks per
    request; Qwen3.6's expert regime at each verify width (its picks pass the budget at 8 requests). Requests that
    sample share the step: each fills one of its `K + 1` rows, pads the rest, and keeps two blocks. The scheduler turns
    drafting off above a concurrency only if the measurement says so. Then a prefill chunk shares its step with the
    running requests' verify rows: one program a layer over both, at each chunk width and batch width, so a layer's
    weights and Qwen3.6's staged experts are read once for both; the scheduler takes it while a prompt waits. 19's
    estimates need it for the 27B's 7,680-token cells, and Qwen3.6's 8-request ones if its step is over 0.2 s. Gate:
    drafted throughput at concurrency 8 and 32 at or above undrafted, or the concurrency above which the drafter stays
    off written into the recipes; with shared steps, the 7,680-token output at 8 and 32 requests above the alternating
    schedule's on both models, and each request in the design's agreement with its solo run, drafting and sampling
    requests mixed. Needs 22.

    **Built locally (PR #1603), with no RTX 5090: the batched verify step and sampling requests in it; the shared chunk
    and verify step is not built.** A pack that drafts holds `verify<B>` at widths 8 and 16 (`B (K + 1)` rows, 24 and 48
    at two drafts) in place of `batch<B>`, at the narrowest trunk width that holds them; `--no-draft` loads neither.
    Rows are request-major: rotary positions and the attention fold per request over its own one-page cache, the Gated
    DeltaNet layer over `B` requests of `K + 1` tokens writing its per-token states token-major into each request's
    blocks after its current one, accept and pick per request, the drafter's first pass over every row (a row's next
    token is its prompt token, or its own pick) and its later passes one row a request; Qwen3.6's router counts live
    requests, padded ones taking row 0's experts, and the experts stage at the widths the export names (`staged_widths`;
    which regime per width is the card's call, unchanged from 21). A request that samples, or whose next row is still a
    prompt token, fills its first row; its other rows pad, their states written into the padding region's block, and it
    keeps two blocks. Its region holds the verify reach too, since its padded rows write cache past its position. A
    request whose reach no longer fits its region runs alone. One running request still takes its own verify step. The
    drafting switch above a concurrency is not added: nothing measured asks for it. Generation format 19.

    Checked on the RTX 4080 (tiny Qwen3.5 with a Gated DeltaNet layer, one-row prefill; tiny Qwen3.5-MoE, 4-row chunks,
    experts paged at 8 and staged at 16; both with a two-draft head that drafts the target's own pick): eleven requests
    of 1 to 19 prompt tokens, every fourth sampled at 0.8, from their first position in batched verify steps: every
    token equals the target's own (solo with drafting off), captured steps replay uncaptured ones bit for bit, a
    request's rows are the same bit for bit beside a drafting neighbour, a sampling one or two, and drafts are accepted
    (up to three tokens a step). Log-probabilities part from solo by median 2.6e-4, p99 4.2e-4, max 4.9e-4 nats (Gated
    DeltaNet) and 0, 1.8e-3, 1.3e-2 (MoE); no bound is set. A short verifying request beside a long one past the window
    step reads only its own region. Through the server, at 8 requests with room for three regions and at 32, prompts
    mixed and every fifth sampled, every request's tokens equal its solo run's and memory after a long mixed run equals
    its baseline. The solo reference decodes with drafting off because the Gated DeltaNet surrogate's one-request verify
    program has one kernel, picked by the prior with no evidence (the whole layer in one thread block), at 15 s a step
    on the RTX 4080; the batched verify steps over the same layer take 18 ms. Main's drafted Gated DeltaNet test still
    does not finish: its 4-row chunk program prices every cut seam for over 40 minutes. Main's drafted image case fails
    at export (the tile lift: "Loop IR effects cannot be represented as output specifications", on the image pack's
    prefill attention).

    What the shared step needs, not built: a program a layer over one request's chunk rows and the running requests'
    verify rows together, at each chunk width and batch width. On the 27B that is 256 + 24 or 256 + 48 rows a step,
    trunk widths no plugin twin holds, so new trunk twins and their records; a Gated DeltaNet program that runs the
    chunk's rows under the chunked rule and the verify rows under the per-token one, writing the chunk's last state and
    every verify row's; attention with one request's chunk fold beside the others' verify folds; and the scheduler
    taking it while a prompt waits, in place of alternating. Waits for the RTX 5090: records of the new programs at 8
    and 16 (below), which expert regime each verify width takes on Qwen3.6, and the gate's throughput cells.

    The new programs at `--target sm_120`, traced from both recipes' checkpoints with no card: every one lowers and
    every kernel is offered schedules. The 27B adds 32 twins (28 besides the long-window attention, which shares their
    kernels), 86 distinct kernels: at 24 and 48 rows the verify step's own (the Gated DeltaNet layer, 29 kernels a
    width, rotary, attention, unfold, norm, greedy, accept, the drafter's next tokens and pick), at 8 and 16 the
    drafter's later passes (prologue, rotary, attention, norm, greedy). Qwen3.6 adds 52 twins, 84 distinct kernels: the
    same, its Gated DeltaNet layer 6 kernels a width, with router, experts (paged and staged), combine and head at every
    width. Each lowered in at most 78 s here; the Gated DeltaNet twins are the slowest, so the record run is bounded by
    them.

25. **The concurrency bar met, and the batching rows promoted.** The bar's numbers were fixed with the owner from
    milestone 1's stock and plugin concurrency columns; this milestone closes the named gaps, promotes the batching
    programs' rows and refits — the second, smaller promotion: the stretch adds new programs, so nothing from 17
    re-records. It runs after 17 because 17's compiler fixes can re-key rows 21-24 already recorded: a restamp keeps
    such a row's schedule and drops its microseconds, and this milestone re-measures those once. Gate: the concurrency
    bar met or each miss named with its reason, and native at or above the plugin lane's measured concurrency cells; the
    DISCOVERY tables carry native's concurrency columns; reproduction gate green. Needs 17, 23, 24. By 19's estimates,
    with 24's shared steps: the 27B's 7,680-token output cells also need its first token at 7,680 near 1.0 s (1.42 s at
    10's gate), which only a faster chunk gives; Qwen3.6's 32-request cells at 256 tokens miss (about 10 requests fit
    its memory and a staging step costs about 0.35 s). Its levers are memory (experts off the card, one scratch slab for
    all programs) and staging only the experts not resident; with both, output is met and TPOT stays about 7% over.
    Which to take is the owner's.

26. **The switch.** What must be true: milestones 10 and 16 green (or their misses accepted by the owner), 25
    green, `emmy eval golden` clean on both recipes, the strict exports and the GDN GPU tests #1290 unblocks
    green, the native images published through the release flow. Then both recipes name the native lane as their
    deploy default, the plugin lane's engine blocks leave the two recipes, and the unbuilt vLLM 0.25.1 plugin
    image is never built. vLLM remains the serving integration for models the native runtime does not serve
    (Gemma 4, the V100 fork models, the embedding recipes): "completely" is bounded by native's model coverage —
    dense Qwen3/3.5-family text and vision-language, Qwen3.5-MoE — and widening that coverage is its own plan.
    Fallback if a bar cell stands missed: native becomes the default wherever it beats the plugin lane, the
    plugin lane stays deployable from its last published image for the cells it still wins, and the DISCOVERY
    records the stock gap the owner accepted. Gate: `emmy deploy` of each recipe boots native from its image; the
    plugin lane removed from both recipes or the fallback recorded; the serving docs name the native server as
    these models' path. Needs 18, 25.

Milestone 1 needs nothing; #1299 lands before 2, the first record milestone. The 27B stretch: 2 and 3
need 1; 4 needs nothing; 5 needs 1; 6 needs 1 and 5; 7 needs 2 and 3; 8 needs 1 and shares its session; 9 needs 3,
4, 5 and 8; 10 needs 2-9. The Qwen3.6 stretch runs beside it (the owner's gate order holds: 10 is decided before
16): 11 needs 1; 12 needs 1 and 11; 13 needs nothing and lands before 14; 14 needs 11 and 13; 15 needs 14; 16
needs 6 and 11-15. 17 needs 2-16 and the follow-ups list's compiler correctness items; 18 needs 17. The batching
stretch runs beside the parity work up to its promotion: 19 needs 1; 20 needs 19; 21 needs 20; 22 needs 21; 23 and
24 need 22; 25 needs 17, 23 and 24. 26 is last and needs 18 and 25.

The longest chain is eight milestones, and two paths tie at it: batching (1, 19, 20, 21, 22, 23, 25, 26) and parity
(1, 11, 14, 15, 16, 17, 18, 26). It was twelve while the whole stretch waited on the promotion. 5 and 6 do not wait
for 19's approval: they avoid TMA, which holds under any page grain, and re-record only if 19 lands on several
pages per request.

## Card time

The record and measurement milestones share rented x16 RTX 5090 sessions instead of renting one each:

- Milestone 1's two protocol sessions (one per model) also take the nsys splits, the 27B first-token controls and
  8's per-kernel chunk profile.
- 2, 3 and 5 record in one rental, and it comes first: #1321 re-keys every attention twin of both recipes (the 27B's
  attend 1/3/16/64, Qwen3.6's attend 1/3/4/64) on top of #1313's chunk kernels, so strict native export refuses
  until that rental records attention at every width — before 4's gate and before any native measurement. It
  records the head rows, both recipes' rope rows (3 re-keys Qwen3.6's rope too) and the folded prefill attention
  route with its split arm. 6's per-key-value-head re-spell re-keyed the decode attention #1324 recorded, so decode
  attention records twice. Done: 2's head rows on a rented card (#1322), 3's, 4's and 5's rows on the dev-box 5090
  (#1324), and the gates of 3, 4 and 5 on a rented x16 card on 2026-11-06. 6 and 7 share a second: decode attention
  at one and three rows for both models, at both window prices (6's PR lists what to measure), then the width-3 GDN
  tune in the step. 6's half is done (#1392, 2026-11-12); 7's tune is not. 9's wide-width records are a third, once
  the 256-row chunk loads, and 7's tune can share that rental.
- Qwen3.6's 13 and 14 share one rental; 15's overlap check rides it when the runtime lands in time, else it takes a
  short rental of its own before 16's gate session.
- 10 and 16 are each a fresh protocol session per model (the bar requires one session, all columns).
- 17 rents once per card; the batching stretch records only new programs and promotes once, at 25, after 17.

Rented 23.5 GiB hosts have known traps; the `onboard-model` skill lists them. So do containers whose CPU quota is
smaller than the CPUs they show.

## Working in parallel

Four lanes, which meet at the goldens. The parity phase absorbs four people, the batching stretch two, as long as
the changes that write a shared golden take turns.

| Lane | Milestones | Card | Golden written |
| --- | --- | --- | --- |
| 27B | 2, 3, 5, 6, 7, 8, 9 → 10 | most milestones | 27B; 3, 5 and 6 also Qwen3.6's |
| Qwen3.6 | 11, 12, 13, 14, 15 → 16 | most milestones | Qwen3.6; 11's pager rows the 5090 hardware golden |
| Compiler, off the card | the correctness items that block 17; 4 landed (#1313) | at the gates only | any lowering fix restamps all of them |
| Batching | 19, then 20-25 | 21 onward | none before 21, then new programs in both recipes |

Milestone 1 is two sessions, one per model, so two people take one model each from the start. One of the three
correctness items that block 17 reproduces off the card: the recurrence roll. The wrong FP4 code and
`SHARED_CARRY` need one. That still makes this lane the one to staff
first: 17 is on the parity path and those items are its unowned prerequisite. The `fold.lower` assert and the
`[N, 2]` loads also reproduce off the card, though neither blocks 17. 13 moved to the Qwen3.6 lane because it writes
that recipe's golden.

**One golden-writing change in flight per golden.** A record milestone ends by writing measured rows into a golden,
and a restamp re-keys kernels across the file. Two such changes in flight against one golden conflict, and the
second's rows may be re-keyed by the first. These changes therefore run one at a time, as repository-wide events: 3
(both recipes' rope rows), 5 and 6 (attention, shared by both models), and each lowering correctness fix (a restamp
of every golden). 13 runs alone against any other Qwen3.6 record. Everything else in a lane runs in parallel between
them.

The model lanes meet once at a gate: Qwen3.6's gate (16) needs the shared attention work (6) from the 27B lane.

## Developing without the rental

The owner's RTX 4080 has 16 GB and is sm_89. (The "dev box" elsewhere in this plan is a 5090 on an x1 link, not this
card.) Two rules follow, and they split the plan cleanly.

**Capability decides what builds and runs; the card's name decides what a number means.** For a program targeted
at sm_120 this card gives `realized` only — `built` and `correct` run where capability matches, so the kernels
that ship are not the kernels checked here. What it does check is the change: compile the same program for sm_89
and a lowering bug, a wrong index, a leaked region or a token mismatch shows up the same way. Measured rows never
transfer between cards, so nothing recorded here is evidence for a 5090 pick. Most correctness gates can run here,
apart from the FP4 ones below; every number on the target models is the rental.

**The surrogates already exist.** The native tests serve a tiny two-layer Qwen3.5 — one Gated DeltaNet layer and
one attention layer — a tiny Qwen3.5-MoE whose experts page against a slot budget, and a one-layer
multi-token-prediction head drafting two tokens: every architectural feature of both target models, at shapes
that fit anywhere. For real weights, native's cached generation was qualified on this card with Qwen3-0.6B, a dense
Qwen3, through `--native-checkpoint`. The 1.28x-stock figure for that model is the plugin lane's, on this card.

What each milestone can do here:

- **Local to its whole gate:** 19, 20, 21. These are token and log-probability checks, leak checks and capture, which
  is why the batching lane is the one to start from this card. 19 needs no card.
- **Local for lowering, offers and correctness, with the number left to the rental:** 3, 4, 5, 6, 11, 12, 13, 14,
  15, 22, 23, 24. 4, 22 and 23 name the target models in their gates, so their mechanics run here on a surrogate and
  their verdicts do not. An offer is computed, so whether the paged gate-up piece is offered a tensor-core tile (13)
  is answerable here.
- **Rental only:** 1, 7, 8, 10, 16, 17, 18, 25, 26 — a tune, a profile, a protocol session or a promotion. 18 is
  here only because its gate boots the two recipes, which do not fit 16 GB; the lane it builds can be exercised
  locally with any small checkpoint.

Three things this card cannot do:

- **No long window on the target models.** Their four long-window cells — the switch's hard blockers — belong to
  the rental alone. A surrogate is a different matter: a hybrid holds a key-value cache only in its
  full-attention layers, so Qwen3.5-9B's is 16 KiB a token at FP8, 18 with its drafter, and a 131,072-token window
  costs 2.25 GiB. If that surrogate ever serves here with usable rows, the long-window kernels of 5 and 6 can be
  exercised for correctness at a real window length; only their numbers are the rental's.
- **No FP4 tensor cores.** sm_89 has none, so the W4A4 head (2) lowers here at `--target sm_120` and runs
  nowhere; its numerics gate is the rental's.
- **No TMA, and no cp.async over several pages at any capability.** Ada has no descriptor, so a TMA schedule never
  runs here. The paging refusal is still computed: a lowering at `--target sm_120` shows which transports a paged
  read is offered, which is how 5, 6 and 20 check it from this card.

The one real gap is a real-weight Gated DeltaNet hybrid: local GDN coverage is synthetic, and no published member
of these families fits 16 GB unquantized. A published FP8 build of Qwen3.5-9B exists and is untested. Without
measured rows it may be too slow to use, and onboarding it is its own task, not this plan's.

## Decisions

- **The margins (1.2x / 1.5x / 2x) are this plan's definition of "comparable"** until the owner revises them. They
  come from the measured tables: the 27B's drafted TPOT is at 1.2x on #1282's probes (about 10.5 ms at the
  protocol's 68% acceptance — close, not made), the long-window TPOT floor is about one cache read above stock,
  and 2x first token is reachable on the 27B with the chunk work while staying honest about Qwen3.6 (see Risks).
- **NInfer is context, not the bar.** Different checkpoints and quantizations; its value is proving the card's
  headroom at each cell.
- **The 27B gates first** (owner's call); Qwen3.6 work runs beside it but its bar decision (16) comes after 10.
- **New twins trace under the compile pin's transformers (5.19), what the serving image has installed since #1234.**
  #1277 re-traced each serving config under it and got the stored programs but one, which it dropped. A venv on
  another version traces the GDN layer differently, so record and audit runs use the pin.
- **Slower measured rows stay beside the faster ones** in every golden, as the canonical goldens keep them; a
  strict compile picks the fastest matching row either way. Routing rows stay one per arm.
- **Decode matmul rows carry only schedules that also win with a cold cache** (the gotchas' hot-bench trap).
- **NVFP4 decode tables stay as they are.** Every deployed NVFP4 linear of the 5090 goldens runs W4A4 on the
  block-scaled fp4 MMA; no deployed kernel reads the 256x2 pair table, which is why #1298 is off the parity path.
  A table-free decode would matter only if a W4A16 schedule ever wins a pick.
- **A paged cache is the same kernel, but paging shrinks what can read it.** A kernel's identity is its hint-free
  shape, so paging the cache re-keys nothing. The schedule search does read the paged declaration, though, and it
  takes transports away. TMA is off any paged buffer: the descriptor is encoded once from a fixed address, and native
  refuses to export a launch that reads a page through one. cp.async is off a buffer of several pages too, because its
  per-thread addresses cannot resolve a page per element, and a symbolic extent always counts as several. What remains
  there is gmem-direct and the plain compute fill. Today this binds little: of the 27B's 23 attention rows 22 are
  unstaged and one is `d2/smem-async`, and Qwen3.6's 19 split the same way, 18 and one. It binds the folded attention
  of 5 over a bf16 cache, which stages through cp.async, so over several pages that form may lose its speed or have
  no legal schedule; since #1366 the fold over an FP8 cache stages through cp.async too, and over several pages it
  falls back to the gmem-direct read, 2-3x slower. So 19 recommends one page per request, 20
  makes the capped window count as one page, 5 and 6 stay off TMA, and batched attention over N regions is new work in
  21. If 13's renderer change lands, cp.async opens up over several pages as well.
- **Attention is priced per window range** (owner, 2026-11-06, after 5's gate). One pick, measured at the symbolic
  window's 512-token hint, ran at every window and missed at the long ones (the ledger's 2026-11-06 item), and no
  step runs a window below 4,096: the runtime rounds every window up to a multiple of 4,096. Native compiles each
  attention program at a short and at a long window price, and the runtime takes the range's program when it captures
  a window's graph, which it already does every 4,096 positions. A kernel's identity is hint-free, so a program keeps
  its kernels and gains rows at a second binding, and the long price benches through `emmy run --golden` directly,
  with no pinned pack. One price at a long window was rejected: on the 4080 the best one-row key split moves 4x
  between 4,096 and 131,072 positions (#1329), so the short cells would pay. Two ranges first; the boundary comes from
  the card's measurements. 5's prefill and 6's decode both take it. Landed with #1352: priced at 4,096 and 131,072,
  the long range from 16,384, where its picks stop losing in the 27B's verify step on the RTX 5090.
- **Prefix caching stays out** of every comparison and out of the batching scope, as the measured sessions ran
  (`--no-enable-prefix-caching` on stock).
- **Two promotions, not one.** The single-request promotion (17) does not wait for batching: the stretch's
  programs do not exist yet, and waiting would stall parity on months of scheduler work. Batching's rows are new
  programs, promoted once at 25; nothing from 17 is re-recorded by it. 25 comes after 17, because a batching row
  recorded before 17's compiler fixes can lose its microseconds to their restamps and is re-measured there.
- **The checkpoints stay the recipes' pinned ones.** A fallback to a checkpoint that fits the card whole is a
  recipe decision the owner takes at 16 or 26, never a silent swap.

## Follow-ups — the single ledger

Items no milestone owns, each with its dated verdict. The retired tuning plan's list folded in here; after its
deletion this list is the only record. The compiler correctness items below block 17; everything else is an idea
or an open item another effort walks.

Perf ideas:

- (2026-10-23) The decode weight readers stream DRAM at 1.66-1.73 TB/s while all CTAs run (cuBLAS 1.74); the loss
  is a launch-start ramp and an uneven tail, a few us per launch; no offered WORK/TILE/STAGE schedule closes it.
  Measured, no gain (#1219, closed): early weight staging under programmatic dependent launch — strict boot 55.4
  against 55.9 tok/s, the early release costing ~10 us per gdn1 program; dynamic work handout for the tail (~0.2
  ms a token) not prototyped. Measured, no gain (#1220, closed): the GDN in_proj sibling weights joined into one
  5120x16480 read — 112.9 us against 112.5 apart, the joined producer offered no MMA (guarded store, 16480 not a
  multiple of 64); cuBLAS bounds the gain at 8-12 us a layer. Left out: the 27B TPOT cell is already at the bar's
  edge without it.
- (2026-10-20) In-place GDN state read: with one kernel the only reader, read the old state from the cache block
  and drop the gather — ~0.22 ms a token. Needs its own legality rule (each CTA reads exactly what it writes, all
  reads before the first write, no cross-CTA split of `k`); history stays gathered for the conv shift. Taken only
  if 7 misses its gate.
- (2026-10-21) GDN serving copies that remain since #1215: the state gather above, and the verify step's scatter
  of 1+k states back with `index_copy_`.
- (2026-10-22) gdn64 recurrence target `02d4dd`: 122.8 us on #1230's golden against 120.8 before it (+2 us). Not
  investigated.
- (2026-10-22) Joined cuts are measured on gdn1 only; gdn16/gdn64 compute the recurrence chunked with other
  pieces, and nothing joins them. No joined cut puts the out_proj epilogue into its FP4 MMA piece; the out_proj
  join of the statistic reduce and the residual region measured 16.6 against 17.7 us (not recorded).
- (2026-10-20) Neighbouring schedules that passed strict, worth re-checking in a tune: gdn64
  `...5f1430.m64.8105a48e7b21` (`w1x8`, bf16 `f1x1/k8`, `d4/smem-tma`), pre16 `...a7efbb.m16.fm.83c0b7f74b51`,
  gdn16 `0e5142` `...8105a48e7b21` (`d3/smem-tma`).
- (2026-10-24) The plugin lane's MTP prologue has only an any-width program, 0.73 ms a draft step; native runs
  static twins since #1282. Lives only while the plugin lane does.
- (2026-10-24) The paged tower's first image at the narrow width takes 100.7 ms against 16.7 on the device, and
  vLLM's boot profile run 6.8 s against 0.45; the block copy runs on the compute stream, where a second stream
  listing the next block into a second slot would hide it (15 reuses the idea for experts).
- (2026-10-25) Native image costs: the 1,024-token tower attention at 840 us (the head padded 72 to 80 in a
  128-wide tile); a width's first image pays its graph capture (80 ms); the image export's peak RSS 1.7 GiB above
  the text pack's. Images must keep working through every gate, but no bar cell measures them.

Open items:

- (2026-11-29) A row a compiler change stops offering shows nowhere until a strict compile: `emmy golden check` stays
  current, as it did on the two FP8 rows #1479 cost Qwen3.6's golden. `emmy golden realize` over the recipe goldens,
  before and after, finds it without a card; the suite does not run it.
- (2026-11-29) The native server should put its pinned pages on the card's NUMA node itself: on a two-socket host
  they land where the loading thread runs, and the other socket costs 15% of a 7,680-token first token (12.1-12.6 ->
  10.3 s). `taskset` on the card's node does it by hand.
- (2026-11-27) Qwen3.6's long-window 1,024-row attention (131,072 cached tokens) is recorded uncut at 15.0 ms. Its
  greedy cut arm is no hang: neither piece has a row, so both take the plain scalar schedule, and the 16,384-block
  piece walks 131,072 positions per thread, far past the 2 s bench limit. The 7.9 ms "alone" time was taken while
  replays still rehinted only a kernel's buffers, not its loops (fixed in #1484), so it may have run at a smaller
  window; not checked. Ruled out: sanitizer errors. Next: tune the cut's two pieces at 131,072 on the card;
  until they have rows the cut arm cannot be priced and the uncut row decides.
- (2026-11-25) The 27B's verify-step attention may hold the program #1451 replaced, as Qwen3.6's did: `emmy golden
  check` cannot see it. Compare a fresh `emmy trace --serving-twins` with the golden's programs before its next gate.
- (2026-11-25) `emmy compile --help` still names `dolfstp`; with no stamp pass the string is read as one unknown
  pass name and nothing past tracing runs. `dolftp` is the spelling that stops after the cut.
- (2026-10-17) Needs a V100 record run: Qwen3.8 FP8's GDN rows (gdn16 `13e5d6`, gdn64 `353a47`) were restamped
  but not re-recorded or tuned after #1171.
- (2026-10-22) Needs a record run on each card, after #1230's restamp: Qwen3.8 FP8 dropped 11 decisions on A100,
  26 on H100, 16 on RTX 4090, 17 on V100; Gemma 4 RTX 5090 kept its decisions with 96 rows demoted to proposals.
  A strict boot of those recipes on those cards stops at a no-evidence fork until a record run measures it. 17
  promotes the 5090 only; these stay here.
- (2026-10-20) Standard lane: record the 8 missing twins only if serving ever needs `FAST_MATH=false`.
- (2026-10-25, #1282) Tooling: an isolated `--kernel REF --realization ROW` record replays the row's own
  schedule, so a tuned schedule is recorded through a seed row with no knobs and the schedule as `EMMY_KNOBS`.
  (The `--pin-route` half of that item was fixed by #1303.)
- (2026-10-25, #1282) The plugin lane's `gdn3rows` and `mtp-prologue-sym` rows, which that lane still runs.
- (2026-10-25, #1277) Qwen3.6's width-4 GDN program keeps slow recorded picks: 1.34 ms for its recurrence target
  (a 4x4096 contraction on a one-warp tile, 275 us three times), three reduces of 120, 120 and 60 us that offer
  no seam, in_proj pieces at 55 us. 12 picks this up only if 1's split blames the GDN programs.
- (2026-11-01, #1311) Qwen3.6's 4-row prefill chunk runs attention as one uncut kernel,
  `k_matmul_softmax_range_reduce_1b2f00`: 66.6 ms a layer, 131.7 ms past 4,096 positions, 88-93% of the chunk, 11.3 s of
  the 256-token first token. #1281 added the chunk, and the golden still holds only the uncut rows and no routing row
  for it at c497a0cc7; widths 1, 3 and 64 are cut. Needs a record run on the card. A cut in line with those widths would
  bring that first token near the 257-token control's 5.88 s, an estimate; no such program was built. Since #1313 a
  256-token prompt takes four 64-row chunks and never reaches this chunk; a tail past the last whole 64-row chunk
  still does. Closed by #1324: the re-keyed width-4 twin takes a score cut and a key split, 14.8 us at 512 cached
  tokens.
- (2026-11-01, #1311) Not measured: native at 8 and 32 rows, which 22 owns, and an nsys capture of Qwen3.6's longest
  prompt. The audit is green on main at `f33a86522` on an x16 5090 (2026-11-06): 62 of 62 and 66 of 66 twins.
- (2026-11-06) Every attention twin's rows are measured at 512 cached tokens, the symbolic window's hint, so a long
  window runs the pick made for 512. The 64-row fold keeps the 4-way key split in 192 blocks: 12.3 ms a layer at the
  last chunk of a 197,632-token prompt and 300 s of its first token, which is 5's miss. The verify step's three-row
  route, a score cut and a 16-way key split, takes 4.3 ms a layer at 197,632 positions, 75 ms of a 95.6 ms step. Not
  measured: whether a wider split or another route wins at long windows; `emmy run --golden --kernel` benches a
  kernel at its stored bindings only. 5 and 6 both need picks that hold at the windows their gates name. Decided:
  attention is priced per window range (Decisions). Closed by #1352, which also found that every prefill attention row
  before it was a position-zero time (a bench drew the chunk's position near zero) and that a compile ranked a kernel
  at one size by its rows at another.
- (2026-11-07, #1352) Key splits stop at 64 ways (`SPLITK_WIDTHS`). At 131,072 positions a 128-way split measured
  faster on every decode and verify twin (27B one row 475 against 581 us, Qwen3.6 286 against 413) and no compile can
  deploy it; offering it moves every split fork's ballot. Closed by #1366: with the FP8 cache staged, 128 ways
  against 64 measured +2% (one row) and +7% (three rows) on the 27B and -23% and +4% on Qwen3.6, so it is not offered.
- (2026-11-07, #1352) A split's finalize piece keeps its parent's axis table, whose cache-size axes carry the default
  hint, so its rows sit at 512 cached tokens whatever the window it was recorded at. On a stored kernel the re-hint
  never reaches those axes: a statement rebuild keeps an axis whose hint alone changed, since a hint takes no part in
  equality. Harmless to the picks, which compute the same 512, and to a golden walk, which counts a row at every size
  of its target when its kernel's buffers name none of the row's sizes. Not fixed.
- (2026-11-06) The 27B's native server leaves a median 2.6 ms between a prompt's 64-row chunk launches on an idle host
  (nsys at 7,680 tokens), about 8 s of the 197,632-token first token, and 3.7 ms while exports compiled on the host.
  Not investigated.

Open, compiler — the correctness items block 17:

- Correctness. The bf16 MMA schedule `WORK=w1x4, TILE=mma_m16n8k16_bf16_f32/f1x1/k8, STAGE=d4/smem-tma` on gdn16
  `db4f79` piece `place_6a3e623a98` gives one wrong FP4 code (flat index 86480: -6 vs -3) and its block scale;
  any single knob change is bit-identical to scalar. The golden pins `TILE=f1x2/k8` there. The non-strict
  wrong-answer check misses it: one bad element of 98304 stays under its mean-error threshold.
- Correctness. Rolling a recurrence misfires at small shapes: with 6 value heads and 8 or 12 tokens,
  `beta.transpose(1, 2).float()` is rolled by `005_roll_recurrence` into a 2-step "recurrence", leaving 3 extra
  kernels beside the fused conv parent; the real shape (48 heads, 64 tokens) is unaffected. Casting before the
  transpose avoids it. Not investigated.
- Correctness of the record flow. Tuning and recording never measure `SHARED_CARRY=1` for carried-loop kernels:
  `--tune` and `--record-greedy` left the 61-launch form of the GDN prefill triangular solve `3d261f` in a golden
  (572 against 46 us for one launch); its shared-carry rows are hand-recorded. Other carried loops may need the
  same check before 17's re-record.
- A cut arm that cannot be realized: the verify step's accept program with the later steps' M-RoPE positions as
  outputs fails in `030_cut`'s realization — `fold.lower` asserts "a store over ('v9',) writes values no one term
  defines". Native moved those outputs to the pick program; the region is a compiler bug to fix, not to route
  around again.
- `[N, 2]` pointwise loads stay 2 bytes wide because `(4a + 1) % 2` is not folded.
- The placement prior keeps a whole single-CTA remainder on the small Gated DeltaNet programs, and #1294 above is
  the attempt to price it. Measured on the dev Mac's CPU at sm_120 lowering, the tiny hybrid's one-row program: the
  prior cuts five small seams off the root and leaves the remainder at 8.6e9 serial trips per cell on one thread
  block, 736 s to rank the root fork's arms. #1303 (merged) changed what a bare `PLACE=cut` reaches — the pin cuts
  the remainder chain and only the pieces stay the prior's picks — and the 3-row verify program still keeps one
  piece of 1.3e8 trips per cell that way, so the pin alone does not close this. What moves the prior itself is a
  refit on measured cuts of such programs, or a feature that tells a piece's recompute from its size.
  (2026-11-02, #1290) Measured on main at #1310 with its refit priors, on a regenerated lane golden, each kernel
  replayed alone on an RTX 5090 (`emmy run --golden --kernel REF --realization ROW --bench`). #1294 and the refits
  closed the one-row programs (1.4 ms at most), and the 3-row verify program stays at 34 us. Six of the 11
  GDN programs held a kernel that hit the runtime's 62 s deadline, four of them on a single CTA: float32 width 4
  `k_linear_matmul_mean_reduce_b7f3d1__place_045f77378c__place_aef6553056` (grid 16 x 128); bf16 width 4
  `k_linear_matmul_mean_reduce_dcd742__place_668ca16ffb` (1 x 64) and width 16
  `k_linear_matmul_mean_reduce_0658d5__place_80fdaa9e9c` (1 x 512); float16 width 4
  `k_linear_matmul_mean_reduce_9a01eb__place_348985da70` (8 x 32), width 16
  `k_linear_matmul_mean_reduce_206776__place_463fccf612` (1 x 512) and width 2
  `k_linear_mean_reduce_0f91fc__place_08c61621a0#2` (1 x 256). So more CTAs alone do not close it.
  `S_ext_serial_cell_work` ranks the 3.46e13 and 2.71e11 kernels at the top, but the 1.34e8 one hangs while a 6.6e7
  one takes 205 ms.
  (2026-11-03, #1290) Closed by measured cuts, on a local RTX 5090 with a fresh tune DB. The replay of each kernel
  alone writes its `bench_fail` row; `EMMY_KNOBS=PLACE=cut run --golden --kernel REF --bench` repeated then cuts the
  piece that hung the round before (the failure rule takes keep-whole off it), two to three rounds each: the pieces'
  sets alone run in 34.3 ms (37), 4.4 ms (40), 60 us (41), 34.9 ms (43), 61 us (44) and 278 us (53). Program 44's
  chain needed one seam named by hand (`PLACE@place_4af66936f3=cut`): the piece it cuts runs 63 s, which the first
  launch's flat minute of watchdog grace lets through and the bench stage's 10 s budget then fails without naming
  a kernel. The whole targets, recorded strictly (`--realization SEED --bench --record-greedy`, seeded from a
  traced-only row on each root, which a record benches as no pinned comparison), run in 39.8 us (37), 39.2 ms (40),
  146 us (41), 69.8 ms (43), 145 us (44) and 265 us (53); the 35 ms single-CTA kernels left in 40 and 43 are the
  single-CTA item above. Program 37's whole-target compile does not take the chain its isolated piece measured (the
  piece sits under the file's `g16a` split, and in the program the cut recorded on its `c8670e0392` piece spells no
  offered arm), and once its descendants carried failure rows it kept re-hanging the split parent `045f77378c`; the
  isolated loop on that parent converged in two rounds, after which one more whole-target round found the 40 us set.
  Two tooling facts the records ran into: a strict record compiles the family's narrower twins unpinned from
  evidence, and the lane's rows are proposals, so the records ran on a working copy carrying the lane's own 1 us
  stand-in (`helpers.golden_document`) on every proposal, taken off again afterwards with the proposals of kernels a
  recorded set no longer runs (a stand-in would outprice the measured set in the tests); and `run --golden --program
  N --bench` segfaults in the bench worker on the width-4 chunk programs (the whole-layer Torch twin), where the
  realization path benches them. Each recorded row replays alone within its measurement. On the card the
  drafted-generation GDN test passes, the plugin's speculative engine test passes, and the plugin GDN engine test no
  longer stalls but its 5-token case generates wrong tokens with program 44's recorded set (the hand-named seam's
  chain, 145 us for a 16-row recurrence; the 1-token case, one real row, is right), so program 44's tree is back to
  its previous rows and that test stalls on it as before. The compiler lacks a numeric check of a recorded
  whole-layer set: a record's reference is the pick's own output, and the `--program` Torch twin segfaults; the
  repository's runner-shape accuracy cases (`test_gen_runner_gdn_gpu.py`, skipped for this hang) miss the same four
  cases on the previous golden as on this one, so they do not judge the cut sets. Next measured set for 44: the
  chain without the hand seam, its 63 s piece cut by the failure rule once `EMMY_KERNEL_TIMEOUT_MS` puts the
  first-launch grace under its run time. Merged with main at #1314 (59ae2eca1), the drafted GDN variant's last step
  generated one token where the test expects three. Not #1313's prefill rule: its nine-token prompt is the eight-token
  one and the attention model's first greedy token (3), and the hybrid's continuation of that prompt never repeats a
  token within 24, so no draft stands. The nine-token prompt is now the eight-token one and the model's own first
  greedy token (63 on the hybrid), whose tail repeats; the GDN variant's eight-token prompt is two whole 4-row chunks,
  so it covers the chunk that ends the prompt, as the attention variant's nine-token prompt does. Both variants pass
  on the card (33 min).
- (2026-10-31, #1309) The prior reproduction gate cannot go green on a promoted RTX 5090 hardware golden by a
  refit, so 17 needs prior and export work first. The promotion of every recipe row, with both priors refit at
  the shipped counts (schedule 400 iterations, placement 1,500, no folds), left 20 nodes red, all placement, all
  on seven kernels: `k_unsqueeze_3c3255`, `k_where_2_reduce` and `k_linear_matmul_mean_reduce_e63033__place_d476a18d79`
  (the prior picks fuse where the golden cuts), `k_linear_matmul_mean_reduce_29a8aa__place_2fe0da9b51` in three
  contexts and `k_conv1d_linear_mean_reduce_45cfea` in four (fuse or another cut set), and on the A100
  `k_linear_17ca5e` (split `g16k` where the golden records `g8k`, which main's weights reproduce). Two gaps. The
  placement dataset records both arms as golden on identical feature vectors — the same kernel fused in one
  program and cut in another (`k_where_2_reduce.001416a0cc19` fuse against `.aca2d3086a55` cut, likewise
  `k_unsqueeze_3c3255` and the `85bd73`/`e63033` place kernels), 72 such vectors in the dataset — so no fit
  reproduces both sides and the gate, which judges every program, misses one. And the export skips the conv1d
  `45cfea` pools as "recorded cut not reached", so the fit never sees pools the gate judges. Both recipe goldens
  hold these decisions on main under their `prior-pending` tags; a hardware golden's nodes the gate never skips.
  What 17 needs: a feature that separates the two programs' contexts (or one decision per kernel), and an export
  that reaches the recorded cut. The Llama 3.1 8B V100 SXM3 splits a default-count refit misses reproduce at the
  shipped counts; a refit at `emmy fit`'s defaults (200/500) underfits and reddens 28 nodes. #1310 promotes the
  rest. A piece's decisions cannot come out alone: the gate walks a root to the kernel set its recorded decisions
  leave, and without the piece's decisions the prior's own cut order carves pieces outside that set, so the five
  kernel trees come out whole (152 kernels, 78 decisions, 82 rows, 6 measured) and stay in the recipe goldens. The
  dataset a refit reads has to be exported after the goldens are final: weights fit before #1302's drafter rows
  reached the recipe goldens left four of their placement forks red once promoted, pools no fit had seen and the
  `prior-pending` tag had hidden from the gate; the re-export and refit closed them.
- (2026-10-31, #1302) The Qwen3.6 plugin lane decodes at about 0.3 tokens a second on the rented 5090s (202 ms a
  token on 2026-10-26): the card at 100% SM with no memory or PCIe traffic, py-spy in the routed-expert combine of
  the verify step. Not bisected.
- (2026-10-31, #1302) The Qwen3.6 plugin lane's first boot outlasts `emmy deploy`'s 3600 s health wait and needs
  more than 47 GiB of host memory or swap (7 compile workers beside 16.7 GiB of pinned expert pages).

## Record-run gotchas

Every record milestone above walks into the traps the `refresh-golden` skill lists under "Record-run traps". One is
this plan's own: the stored `gdn3rows` row stays whole until 17 re-records it (#1303).

## Risks

- **Qwen3.6's first-token cells may be copy-floor-bound.** The floor is the link, not a kernel: ~0.3 s of copies
  per full-coverage chunk (State), so the cells pass only at wide widths, and the window's longest prompt may stay
  above 2x stock however wide the chunk. If the floor holds, the options are the bar relaxed for those cells or
  the fallback checkpoint (16); neither blocks the switch, but the plugin floor does: native must first match the
  plugin's own first token (3.44 s at 256 tokens against native's 5.07 today), which 13 narrows and 14 is expected
  to pass, 15 holding it at the window.
- **The 27B's long-prompt first token needs the attention fold more than the widening.** The two-term budget in
  State: folding alone leaves ~271 s at 197,632, widening alone ~370 s, both ~136 s — the bar with no slack. If
  5's folded route misses its ~4.6x (the 2026-11-01 budget), the cell cannot be saved by width; if the wide-width
  kernels refuse to amortize
  (the paged gate-up precedent says schedules can refuse a new shape), the 256- and 7,680-token cells miss
  instead. 8 measures the chunk before 9 widens it, and 10 puts the result in front of the owner either way.
- **Long-window decode sits near the memory floor.** After the shared cache read (6), the budget between native
  and 1.5x stock at 197,632 tokens is a few milliseconds a step; a step today runs ~1,500-1,900 launches, and if
  per-launch overhead eats the budget, the cell misses. No milestone promises a launch-count rewrite; the risk is
  accepted and measured at 10.
- **The folded attention and the paged cache pull against each other.** 5 and 6 want tensor-core staging over the
  cache; 20 wants that cache paged, and paging takes TMA away and, over several pages, cp.async too (Decisions). One
  page per request keeps cp.async, at the cost of a compiler change in 20 that is unbuilt and of a batched attention
  in 21 that still reads several pages. No attention row of either golden uses TMA (checked 2026-12-14). If the
  batched attention's gmem-direct reads cost too much at concurrency 32, the fix is a page resolved once per CTA, a
  compiler change 21 makes only on that measurement.
- **Qwen3.6 at concurrency is bound by memory and the link.** Its card is full at one request, 1.5 GiB above stock's
  peak at 8 and 32 requests, and a step that reaches most experts costs about 0.35 s of copies. By 19's estimates its
  32-request cells at 256 tokens miss; 25 names the miss or the owner moves memory from the experts.
- **The 27B's 7,680-token output cells rest on prefill speed.** Prefill runs one request at a time, so output at
  that length is capped at 256 tokens over the first token: 180 a second at 10's 1.42 s, against 184 and 187. Even
  with 24's shared steps they need about 1.0 s, 30% under it, since the last requests still decode after the last
  prompt. Nothing in this plan owns that speedup; the subroutine-form kernel work on the Gated DeltaNet chunk is the
  candidate, unmeasured.
- **A batched step reads memory a request does not own.** The cache and state blocks share one allocation, so a region
  can hold another request's state, and the step's window can pass a short request's region. 20 zeroes a region at
  admission and 21 clamps each row's reads to its position; both need a gate with mixed prompt lengths, which the bar's
  uniform cells never exercise.
- **Continuous batching is the largest untested surface.** A scheduler in the Rust server, per-request cache and
  state, capture across varying widths, and sampling that sorts a vocabulary per token (on several cores since 23).
  The bar's concurrency numbers rest on milestone 1's stock columns and the owner's revision there. The switch
  cannot happen before this stretch lands — vLLM is what serves concurrent traffic today — so the whole goal's
  schedule risk concentrates here.
- **One promotion serializing on every compiler fix.** 17 waits for 2-16 and the follow-ups list's correctness
  items; a late fix re-opens it. The mitigation is AGENTS' own: recipes tag `prior-pending` where the gate needs
  it, and the promotion rents the cards once. Batching's second promotion (25) is deliberately scoped so 17 never
  re-records.
- **"Completely" is bounded by model coverage.** Retiring the plugin lane for these two recipes retires vLLM for
  them, not for the fleet; Gemma 4, the V100-fork models and the embedding recipes still serve through vLLM. If
  the owner's goal is the fleet, that is a model-coverage plan this one does not contain.
