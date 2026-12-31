"""Shared statement primitives — the leaves and control flow used across every IR layer.

The statement types, ``Body``, the text form, normalization and identity are implemented in Rust (the ``emmy-ir``
crate, reached through the ``emmy.emmy_ir`` extension); this package is their one face to the rest of the compiler.
``__all__`` is the whole interface: the rest of the compiler imports these names and no submodule. The statement types
every layer shares are here; the Kernel IR's own are exported by ``emmy.compiler.ir.kernel.ir``. Rendering a
statement as host C++ for the Loop IR runner is not statement business and lives in :mod:`emmy.compiler.ir.loop.render`.

The boundary: Rust owns the data and Python reads it through accessors; a field read hands back a held object, so a
statement read twice from a body is one object; only strings, numbers, booleans, tuples of those and the module's own
classes cross it. The few members that take a Python function and keep its results (``rename`` by a function,
``rewrite``, ``Body.fold``) are written here over the Rust reads; ``Body.map`` and ``map_expressions`` call the function
from Rust through the fallible walks and hold nothing of it afterwards.
"""

from __future__ import annotations

import emmy.emmy_ir as _ir

Statement = _ir.Statement
Body = _ir.Body
Accum = _ir.Accum
Assign = _ir.Assign
Call = _ir.Call
Recur = _ir.Recur
Cond = _ir.Cond
Init = _ir.Init
Let = _ir.Let
Load = _ir.Load
Loop = _ir.Loop
Select = _ir.Select
SelectBranch = _ir.SelectBranch
Subroutine = _ir.Subroutine
Write = _ir.Write
ZeroPrologue = _ir.ZeroPrologue

parse_body = _ir.parse_body
pretty_body = _ir.pretty_body
normalize_body = _ir.normalize_body
expand_calls = _ir.expand_calls
reductions_outlined = _ir.reductions_outlined
stored_subroutine = _ir.stored_subroutine
written_out = _ir.written_out
steps_written_out = _ir.steps_written_out
stored_values_in_place = _ir.stored_values_in_place
loops_in_their_digits = _ir.loops_in_their_digits
loops_shared = _ir.loops_shared
in_store_order = _ir.in_store_order
state_step = _ir.state_step
read_where_used = _ir.read_where_used
NotTold = _ir.NotTold
NotBuilt = _ir.NotBuilt
canonical_subroutine = _ir.canonical_subroutine
optimize_body = _ir.optimize_body
check_types = _ir.check_types
check_input = _ir.check_input
normalize_lambda_body = _ir.normalize_lambda_body
simplify_body = _ir.simplify_body
free_names = _ir.free_names
exposed_defines = _ir.exposed_defines
ordering_constraints = _ir.ordering_constraints
dtype_promote = _ir.dtype_promote

from emmy.compiler.ir.stmt.glue import (  # noqa: E402 — the glue installs members on the classes above
    Identity,
    OutputSpec,
    canonicalize_identity,
    fields_of,
)

__all__ = [
    "Accum",
    "Assign",
    "Body",
    "Call",
    "Recur",
    "Cond",
    "Identity",
    "Init",
    "Let",
    "Load",
    "Loop",
    "OutputSpec",
    "Select",
    "SelectBranch",
    "Statement",
    "Subroutine",
    "Write",
    "ZeroPrologue",
    "canonicalize_identity",
    "dtype_promote",
    "exposed_defines",
    "fields_of",
    "free_names",
    "normalize_body",
    "expand_calls",
    "reductions_outlined",
    "stored_subroutine",
    "written_out",
    "steps_written_out",
    "stored_values_in_place",
    "loops_in_their_digits",
    "loops_shared",
    "in_store_order",
    "state_step",
    "read_where_used",
    "NotTold",
    "NotBuilt",
    "canonical_subroutine",
    "normalize_lambda_body",
    "optimize_body",
    "check_types",
    "check_input",
    "ordering_constraints",
    "parse_body",
    "pretty_body",
    "simplify_body",
]
