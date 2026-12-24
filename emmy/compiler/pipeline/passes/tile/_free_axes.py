"""Re-fuse the axes a coordinate was split into: adjacent free axes a fused reshape split — the contraction-shape
canonicalization every kernel forms through — and the loops of one fold.

A reshape fused into a producer splits one of the producer's output axes into a nest of two (an attention
projection's ``view(batch, seq, heads, head_dim)`` carves N = 12288 into 24 × 512), so the kernel iterates the
CONSUMER's post-view axes while its operand loads still address the producer's single axis through a composite index
(``wt[k, h*512 + d]``). Downstream that split is a lockout, not a slowdown: contraction binding assigns ``(m, n)`` to
the trailing free-axis pair, so the split kernel binds the wrong row, the weight load carries a third grid axis, and
the warp/mma tier is never enumerated — the kernel stays a scalar reduce no amount of tuning can rescue.

This restores the canonical spelling: two free loops ``p`` (extent P) over ``q`` (extent Q) — perfectly nested, both
static — fuse into one axis of extent P·Q via the bijective reindexing ``p → f / Q``, ``q → f % Q``, with every
coordinate expression σ-substituted and re-simplified. The pair need not be adjacent: free loops are parallel by
definition, so a perfectly-nested run of free loops between them (the ``transpose(1, 2)`` every attention projection
fuses after its view puts ``seq`` between ``heads`` and ``head_dim``) interchanges outward and the fused axis takes
``q``'s place under it. The substitution is semantics-preserving unconditionally; whether it lands is checked after
the fact: every rewritten access must fold clean. A composite operand index collapses to the bare axis
(``(f/Q)·Q + f%Q → f``, the recomposition fold in ``Expression.simplify``); a store that indexes the pair as separate
buffer dims keeps the honest split-store spelling — ``[…, f/Q, f%Q]`` when the buffer's row-major flatten folds it
back to an affine address, or the permuted ``[…, f/Q, …, f%Q]`` of a transposed output, whose address is per-element
exact on every scalar tier and whose warp-tier addressability is the scheduler's legality question
(``ir.address.split_addressable``). Any access where a div/mod residue would otherwise survive — an axis used alone,
a predicate over the pair — declines the pair, and the nest stands.

The loops of one fold join by the same reindexing (:func:`one_loop_a_fold`), whatever reads them: a term's reduce has
one axis. A plain store of a fold's loop stands in a loop beside it (:func:`stores_beside_folds`).

First, a flattened coordinate operands read through its quotient and remainder is split into its factors: neither
operand owns the mixed coordinate, and restoring its factors makes each matrix role explicit.

It runs to fixpoint (a three-way split fuses pairwise) inside :func:`~._row.lift_kernel`, the one function every
kernel forms through — a fused region the lift pass takes, a piece a cut or split mints — so a kernel is the same
whether it formed inside its layer or from its own stored program. That is after fusion has settled which kernels
exist (canonicalizing a producer that still awaits a merge could re-spell the very indices the splicer composes
through), and before anything computes an identity, so split and unsplit spellings of one contraction converge to
one kernel identity. It is not a ``normalize_body`` step: it changes which axes a kernel has, and the Loop IR before
fusion must keep the spelling the splicer composes through.
"""

from __future__ import annotations

from emmy.compiler.ir.address import split_pair
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.expression import (
    BinaryExpression,
    CastExpression,
    Expression,
    FunctionCallExpression,
    Literal,
    QuasiAffine,
    SimplifyCtx,
    TernaryExpression,
    Var,
)
from emmy.compiler.ir.sigma import Sigma
from emmy.compiler.ir.stmt import Accum, Body, Load, Loop, Statement, Write, simplify_body


def _no_divmod_on(e: Expression, name: str) -> bool:
    """No ``/`` / ``%`` subterm of ``e`` has ``name`` in its dividend — the residue detector."""
    if isinstance(e, BinaryExpression):
        if e.op in ("/", "//", "%") and name in e.left.free_vars():
            return False
        return _no_divmod_on(e.left, name) and _no_divmod_on(e.right, name)
    if isinstance(e, TernaryExpression):
        return all(_no_divmod_on(x, name) for x in (e.cond, e.if_true, e.if_false))
    if isinstance(e, CastExpression):
        return _no_divmod_on(e.expression, name)
    if isinstance(e, FunctionCallExpression):
        return all(_no_divmod_on(a, name) for a in e.args)
    return True


def _access_ok(index: tuple, shape, fname: str, store: bool = False) -> bool:
    """A rewritten access folds clean when its index expressions carry no div/mod residue on the fused
    axis, or — the split-store spelling ``[…, f/Q, f%Q]`` — when the buffer's row-major flatten
    recomposes the residue to an affine address (needs the full static shape). A ``store`` may
    also keep the bare pair at permuted strides (``[…, f/Q, …, f%Q]``): every tier addresses an
    output element at its own coordinate, so the spelling is exact by construction."""
    if all(_no_divmod_on(e, fname) for e in index if fname in e.free_vars()):
        return True
    if store and split_pair(index, fname) is not None:
        return True
    if shape is None or len(shape) != len(index) or not all(getattr(d, "is_static", False) for d in shape):
        return False
    flat: Expression = Literal(0, "int")
    stride = 1
    for e, d in zip(reversed(index), reversed(list(shape)), strict=True):
        flat = BinaryExpression("+", flat, BinaryExpression("*", e, Literal(stride, "int")))
        stride *= d.as_static()
    return _no_divmod_on(flat.simplify(SimplifyCtx.empty()), fname)


def _folds_clean(fused: Loop, fname: str, shapes: dict) -> bool:
    for s in Body((fused,)).iter():
        if isinstance(s, Load):
            if not _access_ok(s.index, shapes.get(s.input), fname):
                return False
        elif isinstance(s, Write):
            if not _access_ok(s.index, shapes.get(s.output), fname, store=True):
                return False
        elif any(fname in e.free_vars() and not _no_divmod_on(e, fname) for e in s.expressions()):
            return False
    return True


def _one_axis(outer: Loop, inner: Loop, stmts: tuple[Statement, ...]) -> Loop:
    """One loop over the product of ``outer`` and ``inner``, ``outer`` the higher digit, around ``stmts``. It takes
    ``inner``'s name ``f``: every ``p`` reads ``f / Q`` and every ``q`` reads ``f % Q``, and what reads the pair
    together folds back to ``f``."""
    p, q = outer.axis, inner.axis
    f, below = Var(q.name), q.extent.expression
    sigma = Sigma({p.name: BinaryExpression("//", f, below), q.name: BinaryExpression("%", f, below)})
    axis = Axis(q.name, p.extent * q.extent)
    (fused,) = simplify_body((outer.replace(axis=axis, body=Body(tuple(stmt.substitute(sigma) for stmt in stmts))),))
    return fused


def one_loop_a_fold(body: Body) -> Body:
    """``body`` with every fold over several loops a fold over one, the flat coordinate of their product.

    The normal form cuts a loop some operand reads by a quotient into the loops of its digits, and a fold over the
    loop into one fold over all of them. The digits together take each value of the coordinate once, in order, so the
    fold over the coordinate is the same reduction, and the one a term has: one axis, whose extent and offers do not
    depend on where the coordinate was cut. What the fold reads between the loops is computed in every round, as what
    stands inside them is. The loop of a high digit may hold more: a fold over that digit alone, a store, a second
    fold with low digits of its own. Each stands in a loop apart, with what it reads."""

    def joined(stmt: Statement) -> tuple[Statement, ...]:
        if nested := stmt.nested():
            stmt = stmt.with_bodies(tuple(one_loop_a_fold(child) for child in nested))
        if not isinstance(stmt, Loop):
            return (stmt,)
        p = stmt.axis.name
        lower = [s for s in stmt.body if isinstance(s, Loop) and any(p in a.axes for a in s.body if isinstance(a, Accum))]
        if not lower:
            return (stmt,)
        digits = {id(s) for s in lower}
        rest = [s for s in stmt.body if id(s) not in digits and (isinstance(s, Accum) or Body((s,)).writes)]
        parts = [*([s] for s in lower), *([rest] if rest else [])]
        states = [name for part in parts for name in {a.name for a in Body(part).iter() if isinstance(a, Accum) and p in a.axes}]
        ends = {id(s) for part in parts for s in part}
        if len(parts) > 1 and stmt.reads_back:
            raise ValueError(f"the loop over {p!r} reads what it stored a round before, and holds more than one fold")
        out: list[Statement] = []
        for part in parts:
            reads = stmt.body.backward_cone(tuple(sorted(Body(part).free))).members
            if len(set(states)) < len(states) or any(id(s) in ends for s in reads):
                raise ValueError(f"a fold in the loop over {p!r} is read or updated apart from its last loop")
            inner = part[0]
            if id(inner) not in digits:
                own = {id(s) for s in (*reads, *part)}
                out.append(stmt.replace(body=Body(tuple(s for s in stmt.body if id(s) in own))))
                continue
            q = inner.axis.name
            if any(isinstance(s, Accum) and not {p, q} <= set(s.axes) for s in inner.body) or q in Body(tuple(reads)).axis_names:
                raise ValueError(f"the loops over {p!r} and {q!r} hold no fold over their product")
            folded = (s.replace(axes=tuple(axis for axis in s.axes if axis != p)) if isinstance(s, Accum) else s for s in inner.body)
            out.append(_one_axis(stmt, inner, (*reads, *folded)))
        return tuple(out)

    return Body(tuple(each for stmt in body for each in joined(stmt)))


def stores_beside_folds(body: Body) -> Body:
    """``body`` with the plain stores of a fold's loop in a loop of their own beside the fold, with what they read.

    A plain store reads none of the loop's running states, so no round of the fold bears on it: it is a map over the
    loop. The exact identity reads no difference between a fold and a map that share a loop and the two in loops of
    their own, so the lift forms one term from both, the one of two loops. A store that reads a running state stays
    with its fold, which makes that a scan. A loop whose rounds load the cell an earlier round stored
    (``Loop.reads_back``) stays whole: its stores are a recurrence through memory, and its rounds keep their order."""

    def apart(stmt: Statement) -> tuple[Statement, ...]:
        if nested := stmt.nested():
            stmt = stmt.with_bodies(tuple(stores_beside_folds(child) for child in nested))
        if not isinstance(stmt, Loop) or stmt.reads_back:
            return (stmt,)
        folds = [s for s in stmt.body if isinstance(s, Accum) and stmt.axis.name in s.axes]
        states = {fold.name for fold in folds}

        def computed(*ends: Statement) -> tuple[Statement, ...]:
            return (*stmt.body.backward_cone(tuple(sorted(Body(ends).free))).members, *ends)

        stores = [s for s in stmt.body if Body((s,)).writes]
        scans = [s for s in stores if any(states & set(read.deps()) for read in Body(computed(s)).iter())]
        plain = [s for s in stores if s not in scans]
        if not folds or not plain:
            return (stmt,)
        parts = [{id(s) for s in computed(*ends)} for ends in ((*folds, *scans), plain)]
        return tuple(stmt.replace(body=Body(tuple(s for s in stmt.body if id(s) in part))) for part in parts)

    return Body(tuple(each for stmt in body for each in apart(stmt)))


def _fuse_pair(outer: Loop, inner: Loop, shapes: dict, between: tuple[Loop, ...] = ()) -> Loop | None:
    """The fused nest for a perfectly-nested free pair, or ``None`` when the pair declines. The
    free loops ``between`` them (outermost first) interchange outward: the fused axis sits where
    ``inner`` was, under them."""
    p, q = outer.axis, inner.axis
    if p.name == q.name or p.window is not None or q.window is not None:
        return None
    if not (p.extent.is_static and q.extent.is_static):
        return None
    big, small = p.extent.as_static(), q.extent.as_static()
    if big <= 1 or small <= 1:
        return None  # a size-1 side is drop_size_one_free_axes' job
    for s in Body(tuple(inner.body)).iter():
        ax = getattr(s, "axis", None)
        if ax is not None and ax.name in (p.name, q.name):
            return None  # an inner loop shadows a pair name — substitution would capture
    fused = _one_axis(outer, inner, tuple(inner.body))
    if not _folds_clean(fused, q.name, shapes):
        return None
    for mid in reversed(between):
        fused = mid.replace(body=Body((fused,)))
    return fused


def _free_chain(loop: Loop) -> list[Loop]:
    """``loop`` and the perfectly-nested free loops under it, outermost first."""
    out = [loop]
    while len(out[-1].body) == 1 and isinstance(out[-1].body[0], Loop) and not out[-1].body[0].is_reduce:
        out.append(out[-1].body[0])
    return out


def _fuse_once(body: Body, shapes: dict) -> Body | None:
    """The body with ONE pair fused (outermost-first, depth-first, the nearest partner first), or
    ``None`` when no pair fuses. The caller iterates to fixpoint, so an outer pair exposed by an
    inner fusion is picked up on the next round."""
    for i, s in enumerate(body):
        if not isinstance(s, Loop) or s.is_reduce:
            continue
        chain = _free_chain(s)
        for j in range(1, len(chain)):
            fused = _fuse_pair(s, chain[j], shapes, tuple(chain[1:j]))
            if fused is not None:
                return Body((*body[:i], fused, *body[i + 1 :]))
        inner = _fuse_once(s.body, shapes)
        if inner is not None:
            return Body((*body[:i], s.replace(body=inner), *body[i + 1 :]))
    return None


def _reads_whole(e: Expression, name: str) -> bool:
    """Whether ``e`` reads ``name`` outside every ``/`` / ``%`` dividend."""
    if isinstance(e, Var):
        return e.name == name
    if isinstance(e, BinaryExpression):
        if e.op in ("/", "//", "%"):
            return _reads_whole(e.right, name)
        return _reads_whole(e.left, name) or _reads_whole(e.right, name)
    if isinstance(e, TernaryExpression):
        return any(_reads_whole(x, name) for x in (e.cond, e.if_true, e.if_false))
    if isinstance(e, CastExpression):
        return _reads_whole(e.expression, name)
    if isinstance(e, FunctionCallExpression):
        return any(_reads_whole(a, name) for a in e.args)
    return False


def _divisors(loads, name: str) -> dict[int, set[str]]:
    """The literal divisors ``name`` is read through, and whether as quotient, remainder or both. Each index is read
    as its quasi-affine sum, so a quotient and a remainder are those the sum is written with, however the index
    spelled them."""
    divisors: dict[int, set[str]] = {}
    alone = ([(1, name)], [], [], [], 0)

    def read(sum: QuasiAffine | None) -> None:
        if sum is None:
            return
        _, quotients, remainders, others, _ = sum.written()
        for kind, parts in (("/", quotients), ("%", remainders)):
            for _, of, by in parts:
                if of.written() == alone:
                    divisors.setdefault(by, set()).add(kind)
                else:
                    read(of)
        for _, other in others:
            for child in other.children():
                read(QuasiAffine.of(child))

    for load in loads:
        for index in load.index:
            read(QuasiAffine.of(index))
    return divisors


def _owned_whole(stmt: Loop, name: str, factor: int) -> bool:
    """Whether every reduction that reads ``name`` through ``factor`` also reads it whole — one
    operand owning the coordinate, not two operands sharing its factors. A packed int4 weight reads
    its channel whole beside the zero-point's ``n / 8`` and the shift's ``n % 8``; splitting that
    channel leaves the contraction two own axes on its channel side, of which the tile can take
    only the 8-wide one. A reduction reading only the factors (a head/dim pair) still needs the split."""
    sharing = [
        loads
        for loop in stmt.body.iter_of_type(Loop)
        if loop.is_reduce
        for loads in [list(loop.body.iter_of_type(Load))]
        if factor in _divisors(loads, name)
    ]
    return bool(sharing) and all(any(_reads_whole(i, name) for load in loads for i in load.index) for loads in sharing)


def _split_once(body: Body, names: frozenset[str]) -> Body | None:
    """Expose a free coordinate's quotient and remainder as separate operand axes.

    A flattened row/head coordinate reads A through ``i / H`` and B through ``i % H``.
    Neither operand owns that mixed axis. The exact inverse of the fusion above restores both
    coordinates; fusion cannot undo it because those separate operand reads do not fold clean.
    A reduction that also reads the coordinate whole owns it (:func:`_owned_whole`) and keeps it.
    """
    for i, stmt in enumerate(body):
        if not isinstance(stmt, Loop) or stmt.is_reduce:
            continue
        axis = stmt.axis
        if axis.extent.is_static and axis.window is None:
            extent = axis.extent.as_static()
            for factor, uses in sorted(_divisors(stmt.body.iter_of_type(Load), axis.name).items()):
                if uses != {"/", "%"} or factor >= extent or extent % factor or _owned_whole(stmt, axis.name, factor):
                    continue
                outer = axis.name + "_quotient"
                while outer in names:
                    outer += "_"
                sigma = Sigma({axis.name: Var(outer) * Literal(factor, "int") + Var(axis.name)})
                inner = stmt.replace(axis=Axis(axis.name, factor), body=Body(s.substitute(sigma) for s in stmt.body))
                split = Loop(Axis(outer, extent // factor), Body((inner,)), unroll=stmt.unroll, seed=stmt.seed)
                (split,) = simplify_body((split,))
                return Body((*body[:i], split, *body[i + 1 :]))
        inner = _split_once(stmt.body, names)
        if inner is not None:
            return Body((*body[:i], stmt.replace(body=inner), *body[i + 1 :]))
    return None


def canonical_free_axes(body: Body, shapes: dict) -> Body | None:
    """``body`` with its free coordinates canonical, or ``None`` when they already are. ``shapes`` holds the buffer
    shapes a flattened access needs to fold clean; a buffer missing from it declines that fold."""
    changed = False
    while (step := _split_once(body, body.axis_names)) is not None:
        body, changed = step, True
    while (step := _fuse_once(body, shapes)) is not None:
        body, changed = step, True
    return body if changed else None
