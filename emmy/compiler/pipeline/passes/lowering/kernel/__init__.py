"""Kernel-IR lowering passes: post-materialize codegen.

``lowering/materialize`` binds a scheduled :class:`~emmy.compiler.ir.tile.TileOp` to hardware first
(``010_materialize``), stamps dtypes (``030_stamp_types``) and moves a carried state to shared memory
(``035_shared_carry``): the rules that can splice. No rule here splices, so each visits a kernel once, in order.

The rules are ``KernelOp`` → ``KernelOp`` codegen-quality passes that
walk the materialized body of statements, which is optimized (every ``KernelOp`` takes the optimizing
steps of the normal form at construction and keeps its order and names); they are independent of the tile IR
(they only read/rewrite the kernel-IR ``Load`` / ``Assign`` / ``Write`` / ``Sync``
vocabulary), so they were restored from the demolished pipeline ahead of the
tile-tier rebuild:

- ``045_merge_select_loads`` — compute a coordinate select's two isomorphic branches once, each
  load reading at the selected index (RoPE's rotate-half partner).
- ``047_reuse_lane_loads`` — unroll short lane-strided loops, so a cooperative row stays in
  registers from its reduce to its projection (the body's optimization loads each read-only cell once).
- ``050_vectorize_loads`` / ``080_vectorize_stores`` — fold consecutive scalar
  Loads / Writes into one wide vector access.
- ``095_interleave_loads`` — sink each Load to just before its first consumer.
- ``097_widen_fragment_stores`` — store four adjacent ``wgmma`` accumulator cells as one
  16-byte row per lane.
- ``110_drop_redundant_syncs`` — collapse no-op Sync stmts at the Tile body level.
- ``117_unroll_loops`` — every loop a lowering site flagged, written out as copies of its body.
- ``118_unroll_by_size`` — every other loop, by the work one trip does, as NVIDIA's compilers unrolled it.
- ``119_vectorize_copies`` — the vector widenings again, over the runs the copies line up.
- ``120_explicit_conversions`` — every operation at one dtype, every conversion a definition of its own.
- ``125_spell_composites`` — every composite function (``sigmoid``, ``relu``, …) as its primitive operations.
- ``130_approximate_math`` — last: the approximate form of each instruction class a precision knob turns on.

The tile-tier kernel passes (mma fragment lowering, register-tile split, smem
staging, fp16 K-window packing) stay demolished — they consume tile structures
the current materializer doesn't produce and belong to the tile rebuild.
"""

#: No rule here splices, so the pass's scan runs once (:attr:`~emmy.compiler.pipeline.pipeline.Pass.splices`).
SPLICES = False
