"""Kernel-IR lowering passes: post-materialize codegen.

``lowering/materialize`` binds a scheduled :class:`~emmy.compiler.ir.tile.TileOp` to hardware first
(``010_materialize``), stamps dtypes (``030_stamp_types``) and moves a state to shared memory
(``035_shared_carry``): the rules that can splice. No rule here splices, so each visits a kernel once, in order.

The rules are ``KernelOp`` → ``KernelOp`` codegen-quality passes that
walk the materialized body of statements, which is optimized (every ``KernelOp`` takes the optimizing
steps of the normal form at construction and keeps its order and names):

- ``001_harvest_lowered`` — first: put each materialized single-kernel lowering in the session kernel cache, before
  any rewrite touches it. It never rewrites.
- ``036_keep_last_store`` — store what every launch of an ordered kernel stores over once, behind the last launch.
- ``040_split_invariant_divides`` — divide by a divisor that varies with fewer axes than its numerator once, as a
  reciprocal, where ``FAST_DIV`` permits the rounding change.
- ``045_merge_select_loads`` — compute a coordinate select's two isomorphic branches once, each
  load reading at the selected index (RoPE's rotate-half partner).
- ``047_reuse_lane_loads`` — unroll short lane-strided loops, so a cooperative row stays in
  registers from its reduce to its projection (the body's optimization loads each read-only cell once).
- ``050_vectorize_loads`` / ``080_vectorize_stores`` — fold consecutive scalar
  Loads / Writes into one wide vector access.
- ``083_share_rescale_exponential`` — compute an online softmax's two rescale factors with one exponential.
- ``090_guard_reductions`` — skip pure scalar reductions outside the coordinates that consume their results.
- ``095_interleave_loads`` — sink each Load to just before its first consumer.
- ``096_pair_ldmatrix_loads`` — pair adjacent staged fragment loads into one wide shared-memory instruction.
- ``097_widen_fragment_stores`` — store four adjacent ``wgmma`` accumulator cells as one
  16-byte row per lane.
- ``110_drop_redundant_syncs`` — collapse no-op Sync stmts at the Tile body level.
- ``115_spread_one_cell`` — spread a one-cell kernel's free loops over its CTA's threads.
- ``117_unroll_loops`` — every loop a lowering site flagged, written out as copies of its body.
- ``118_unroll_by_size`` — every other loop, by the work one trip does, as NVIDIA's compilers unrolled it.
- ``119_vectorize_copies`` — the vector widenings again, over the runs the copies line up.
- ``120_explicit_conversions`` — every operation at one dtype, every conversion a definition of its own.
- ``125_spell_composites`` — every composite function (``sigmoid``, ``relu``, …) as its primitive operations.
- ``130_approximate_math`` — last: the approximate form of each instruction class a precision knob turns on.
"""

#: No rule here splices, so the pass's scan runs once (:attr:`~emmy.compiler.pipeline.pipeline.Pass.splices`).
SPLICES = False
