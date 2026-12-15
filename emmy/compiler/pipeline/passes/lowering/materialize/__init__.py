"""Kernel materialization: the rules of kernel lowering that can splice the graph.

``010_materialize`` binds a scheduled :class:`~emmy.compiler.ir.tile.TileOp` to threads, ``030_stamp_types`` stamps
the dtypes every later rule reads, and ``035_shared_carry`` moves a state to shared memory: a carried state, or each
buffer of its own of a kernel that runs its states itself. A kernel whose
ports nothing reads leaves either of the two through a fragment that drops them, a splice that restarts this pass's
scan. They run as a pass of their own so the kernel rewrites after them (``lowering/kernel``) run in a pass no rule
splices in: each visits a kernel once, in order. See ``lowering/kernel/ARCHITECTURE.md``.
"""
