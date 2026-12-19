"""Kernel materialization: the rules of kernel lowering that can splice the graph.

``010_materialize`` binds a scheduled :class:`~emmy.compiler.ir.tile.TileOp` to threads, ``030_stamp_types`` stamps
the dtypes every later rule reads, and ``035_shared_carry`` moves each buffer of a kernel's own to shared memory. A
kernel whose ports nothing reads leaves them through a fragment that drops them, a splice that restarts this pass's
scan. They run as a pass of their own so the kernel rewrites after them (``lowering/kernel``) run in a pass no rule
splices in: each visits a kernel once, in order. See ``lowering/kernel/ARCHITECTURE.md``.
"""
