"""Kernel materialization: the rules of kernel lowering that can splice the graph.

``010_materialize`` binds a scheduled :class:`~emmy.compiler.ir.tile.TileOp` to threads and keeps each buffer of a
kernel's own where its row says, and ``030_stamp_types`` stamps the dtypes every later rule reads. A
kernel whose ports nothing reads leaves them through a fragment that drops them, a splice that restarts this pass's
scan. They run as a pass of their own so the kernel rewrites after them (``lowering/kernel``) run in a pass no rule
splices in: each visits a kernel once, in order. See ``lowering/kernel/ARCHITECTURE.md``.
"""
