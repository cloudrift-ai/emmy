"""Skip pure scalar reductions outside the coordinates that consume their results or that any term adds to."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from emmy.compiler.graph import Node
from emmy.compiler.ir.expression import BinaryExpression, Expression, Literal, SimplifyCtx, TernaryExpression, Var
from emmy.compiler.ir.kernel import KernelOp
from emmy.compiler.ir.stmt import Accum, Assign, Body, Let, Load, Loop, Select, free_names
from emmy.compiler.pipeline import Pattern, RuleSkipped

PATTERN = [Pattern("root", KernelOp)]
_TRUE, _FALSE = Literal(1, "int"), Literal(0, "int")


def rewrite(root: Node) -> KernelOp:
    op: KernelOp = root.op
    body = _guard(op.body)
    if body == op.body:
        raise RuleSkipped("no reduction to guard")
    return replace(op, body=body)


def _boolean(op: str, left: Expression, right: Expression) -> Expression:
    if left == right and op in ("&&", "||"):
        return left
    try:
        return BinaryExpression(op, left, right).simplify(SimplifyCtx(ranges={}))
    except RecursionError:
        # A select of many branches nests its demand past what an expression holds. Every predicate here bounds a
        # demand from above, so the whole domain is a sound answer: the value is needed everywhere.
        return _TRUE


def _reached(accum: Accum, terms: Mapping[str, Select], constants: Mapping[str, object]) -> Expression:
    """Where a term of ``accum`` is other than its identity: a term selected against the identity adds nothing
    elsewhere, as every term of a product over a padded operand does outside what was padded."""
    select = terms.get(accum.value.name) if isinstance(accum.value, Var) else None
    if select is None or accum.op.identity not in (constants.get(branch.value, _TRUE) for branch in select.branches):
        return _TRUE
    reached, remaining = _FALSE, _TRUE
    for index, branch in enumerate(select.branches):
        here = remaining if index == len(select.branches) - 1 else _boolean("&&", remaining, branch.select)
        if constants.get(branch.value, _TRUE) != accum.op.identity:
            reached = _boolean("||", reached, here)
        remaining = _boolean("&&", remaining, _boolean("==", branch.select, _FALSE))
    return reached


def _guard(body: Body, axes: frozenset[str] = frozenset(), constants: Mapping[str, object] | None = None) -> Body:
    """Propagate each value's coordinate demand backward through flat pure computations.

    Unknown consumers demand the value everywhere. Only enclosing coordinates may bound a
    loop: a predicate computed after it, or by its own iterations, cannot guard its execution.
    Scalar-only bodies exclude stores, synchronization and warp operations. The reduction's
    identity seed stays outside the zero-trip loop, so every SSA name remains defined.
    A reduction whose every term is its identity (:func:`_reached`) is skipped the same way.
    """
    if constants is None:
        constants = {s.name: s.value.value for s in body.iter() if isinstance(s, Let) and isinstance(s.value, Literal)}
    demand: dict[str, Expression] = {}

    def need(name: str, predicate: Expression) -> None:
        demand[name] = _boolean("||", demand.get(name, _FALSE), predicate)

    rewritten = []
    for stmt in reversed(body):
        if stmt.nested():
            stmt = stmt.with_bodies(tuple(_guard(nested, axes | stmt.binds_axes(), constants) for nested in stmt.nested()))
        if isinstance(stmt, Select):
            remaining = demand.get(stmt.name, _TRUE)
            for index, branch in enumerate(stmt.branches):
                # Rendering treats the final branch as the unconditional fallback.
                if index == len(stmt.branches) - 1:
                    need(branch.value, remaining)
                else:
                    need(branch.value, _boolean("&&", remaining, branch.select))
                    remaining = _boolean("&&", remaining, _boolean("==", branch.select, _FALSE))
                    for name in branch.select.free_vars():
                        need(name, _TRUE)
        elif isinstance(stmt, (Assign, Load)):
            wanted = _FALSE
            for name in stmt.defines():
                wanted = _boolean("||", wanted, demand.get(name, _TRUE))
            for name in free_names(stmt):
                need(name, wanted)
        else:
            if isinstance(stmt, Loop) and stmt.seed:
                carriers = [s for s in stmt.body if isinstance(s, Accum)]
                terms = {s.name: s for s in stmt.body if isinstance(s, Select)}
                wanted = _FALSE
                for carrier in carriers:
                    here = _boolean("&&", demand.get(carrier.name, _TRUE), _reached(carrier, terms, constants))
                    wanted = _boolean("||", wanted, here)
                scalar = all(
                    isinstance(s, (Loop, Load, Assign, Accum, Select)) and (not isinstance(s, Loop) or s.seed) for s in stmt.body.iter()
                )
                if carriers and scalar and wanted != _TRUE and wanted.free_vars() <= axes:
                    start, end, step = stmt.walk()
                    stmt = stmt.replace(range=(start, TernaryExpression(wanted, end, _FALSE)), step=step)
            for name in free_names(stmt):
                need(name, _TRUE)
        rewritten.append(stmt)
    return Body(reversed(rewritten))
