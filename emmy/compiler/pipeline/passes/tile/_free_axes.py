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
(``ir.address.split_addressable``).

An access may read one digit alone, a block scale's ``f / 16`` beside its weight. A free axis is a coordinate the
output shares with an operand, so the pair is one axis all the same where the output stores the fused coordinate whole
and each reduction has an operand that reads it whole (:func:`_held_whole`): the other operand is broadcast along it.
A tile is laid over one free axis of each side of a product, so the join is taken only where it leaves no side of a
product without a free axis of its own (:func:`_sides_alone`): a query head read whole beside its key's group, with no
row of the query's own, stays a group and a row. Otherwise the pair declines, and the nest stands.

The loops of one fold join by the same reindexing (:func:`one_loop_a_fold`), whatever reads them: a term's reduce has
one axis. A plain store of a fold's loop stands in a loop beside it (:func:`stores_beside_folds`).

First, a flattened coordinate operands read through its quotient and remainder, none of them whole, is split into its
factors: the output shares one with each operand, and restoring them makes each matrix role explicit.

It runs to fixpoint (a three-way split fuses pairwise) inside :func:`~._row.lift_kernel`, the one function every
kernel forms through — a fused region the lift pass takes, a piece a cut or split mints — so a kernel is the same
whether it formed inside its layer or from its own stored program. That is after fusion has settled which kernels
exist (canonicalizing a producer that still awaits a merge could re-spell the very indices the splicer composes
through), and before anything computes an identity, so split and unsplit spellings of one contraction converge to
one kernel identity. It is not a ``normalize_body`` step: it changes which axes a kernel has, and the Loop IR before
fusion must keep the spelling the splicer composes through.
"""

from __future__ import annotations

from emmy.compiler.dim import Dim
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
from emmy.compiler.ir.stmt import Accum, Assign, Body, Load, Loop, Statement, Write, simplify_body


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
    """Whether every access of ``fused`` reads or stores ``fname`` whole."""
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


def _held_whole(body: Body, name: str, shapes: dict) -> bool:
    """Whether each reduction of ``body`` that reads ``name`` has an operand that reads it whole, or, where none reads
    it, the map does. What a reduction gives is an operand of the map, and holds every coordinate the reduction reads.

    A free axis is a coordinate the output shares with an operand. Where an operand holds the output's coordinate whole,
    that is the axis, and an operand that reads a digit of it is broadcast along it: a packed weight reads its channel
    whole beside the block scale's ``n / 16``. Where none does, the output shares with each operand the digit that one
    reads, and the digits are the axes: the rows and the columns of a product stored flat."""

    def reads(stmts: Body) -> list[Load]:
        return [load for load in stmts.iter_of_type(Load) if any(name in e.free_vars() for e in load.index)]

    reductions = [loads for loop in body.iter_of_type(Loop) if loop.is_reduce and (loads := reads(loop.body))]
    return all(any(_access_ok(load.index, shapes.get(load.input), name) for load in loads) for loads in reductions or [reads(body)])


def _sides_alone(body: Body) -> int:
    """How many products of ``body`` have a side with no free axis of its own.

    A tile is laid over one free axis of each side of a product, so a side needs a coordinate the other side does not
    read: what the product is tiled over. A side reads every coordinate its operands' indices reach, through the values
    they are computed from, and what a reduction gives reads every coordinate the reduction reads."""
    free = {
        loop.axis.name
        for loop in body.iter_of_type(Loop)
        if not loop.is_reduce and not (loop.axis.extent.is_static and loop.axis.extent.as_static() <= 1)
    }
    reach: dict[str, frozenset[str]] = {}
    assigned: dict[str, Expression] = {}
    alone = 0
    for stmt in body.iter():
        if isinstance(stmt, Loop):
            continue
        reached = frozenset(name for dep in stmt.deps() for name in ({dep} & free) | reach.get(dep, frozenset()))
        if isinstance(stmt, Assign):
            assigned[stmt.name] = stmt.value
        product = assigned.get(stmt.value.name, stmt.value) if isinstance(stmt, Accum) and isinstance(stmt.value, Var) else None
        if isinstance(product, BinaryExpression) and product.op == "*":
            left, right = (
                {name for var in side.free_vars() for name in ({var} & free) | reach.get(var, frozenset())}
                for side in (product.left, product.right)
            )
            alone += not (left - right) or not (right - left)
        for name in stmt.defines():
            reach[name] = reached
    return alone


def _stored_whole(body: Body, name: str) -> bool:
    """Whether ``body`` stores at ``name``, and at all of it as one coordinate."""
    stored = [e for write in body.iter_of_type(Write) for e in write.index if name in e.free_vars()]
    return bool(stored) and all(_no_divmod_on(e, name) for e in stored)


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


def parts_over_their_trips(body: Body, around: frozenset[str] = frozenset()) -> Body:
    """``body`` with every part of a loop a loop over its own trips: ``for a in 3..7`` of a loop of seven is ``for a
    in 0..4``, and what read ``a`` reads ``a + 3``.

    The normal form cuts a loop where a choice in an index of its body turns, and each part runs over its range of the
    loop's coordinate. A term has one axis a coordinate, from zero over its whole extent, so the lift reads a part as
    a loop of its own, and the kernel as one that stores a buffer from several loops, as a concatenation does. A fold
    keeps its range, which a term's reduce has. A part whose range reads a loop ``around`` it takes another count of
    trips in each round of that loop, and is no axis: it stands as it is."""
    out: list[Statement] = []
    for stmt in body:
        inner = around | {stmt.axis.name} if isinstance(stmt, Loop) else around
        if nested := stmt.nested():
            stmt = stmt.with_bodies(tuple(parts_over_their_trips(child, inner) for child in nested))
        if isinstance(stmt, Loop) and stmt.range is not None and not stmt.is_reduce and stmt.axis.window is None:
            start, end = stmt.range
            if not (start.free_vars() | end.free_vars()) & around:
                axis = Var(stmt.axis.name)
                sigma = Sigma({stmt.axis.name: BinaryExpression("+", axis, start)})
                trips = Axis(stmt.axis.name, Dim(end) - Dim(start))
                (stmt,) = simplify_body((stmt.replace(axis=trips, range=None, body=Body(tuple(s.substitute(sigma) for s in stmt.body))),))
        out.append(stmt)
    return Body(tuple(out))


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


def _fuse_pair(outer: Loop, inner: Loop, shapes: dict, between: tuple[Loop, ...] = ()) -> tuple[Loop, bool] | None:
    """The fused nest for a perfectly-nested free pair, and whether every access reads the joined axis whole, or
    ``None`` when the pair declines. The free loops ``between`` them (outermost first) interchange outward: the fused
    axis sits where ``inner`` was, under them."""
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
    joined = Body((fused,))
    clean = _folds_clean(fused, q.name, shapes)
    if not clean and not (_stored_whole(joined, q.name) and _held_whole(joined, q.name, shapes)):
        return None
    for mid in reversed(between):
        fused = mid.replace(body=Body((fused,)))
    return fused, clean


def _free_chain(loop: Loop) -> list[Loop]:
    """``loop`` and the perfectly-nested free loops under it, outermost first. A value computed between two of them is
    computed in the inner one, as what stands inside it is."""
    out = [loop]
    while (body := out[-1].body) and isinstance(inner := body[-1], Loop) and not inner.is_reduce:
        if any(s.nested() or isinstance(s, (Accum, Write)) for s in body[:-1]):
            break
        out.append(inner.replace(body=Body((*body[:-1], *inner.body))))
    return out


def _fuse_once(body: Body, shapes: dict, whole=lambda body: body) -> Body | None:
    """The body with ONE pair fused (outermost-first, depth-first, the nearest partner first), or
    ``None`` when no pair fuses. The caller iterates to fixpoint, so an outer pair exposed by an
    inner fusion is picked up on the next round. ``whole`` gives the kernel's body around ``body``: a pair an operand
    reads a digit of joins only where no product of the kernel is left with a side that owns no free axis."""
    for i, s in enumerate(body):
        if not isinstance(s, Loop) or s.is_reduce:
            continue
        chain = _free_chain(s)
        for j in range(1, len(chain)):
            if (pair := _fuse_pair(s, chain[j], shapes, tuple(chain[1:j]))) is not None:
                fused = Body((*body[:i], pair[0], *body[i + 1 :]))
                if pair[1] or _sides_alone(whole(fused)) <= _sides_alone(whole(body)):
                    return fused
        inner = _fuse_once(s.body, shapes, lambda b, i=i, s=s: whole(Body((*body[:i], s.replace(body=b), *body[i + 1 :]))))
        if inner is not None:
            return Body((*body[:i], s.replace(body=inner), *body[i + 1 :]))
    return None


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


def _split_once(body: Body, names: frozenset[str], shapes: dict, whole=lambda body: body) -> Body | None:
    """Expose a free coordinate's quotient and remainder as separate operand axes.

    A flattened row/head coordinate reads A through ``i / H`` and B through ``i % H``.
    Neither operand owns that mixed axis. The exact inverse of the fusion above restores both
    coordinates; fusion cannot undo it because those separate operand reads do not fold clean.
    A coordinate an operand holds whole is an axis as it is (:func:`_held_whole`), unless a product has a side that
    owns no free axis and the split gives it one: a query head read whole beside the key's group ``h / G``, with no
    row of the query's own, is a group and a row.
    """
    for i, stmt in enumerate(body):
        if not isinstance(stmt, Loop) or stmt.is_reduce:
            continue
        axis = stmt.axis
        if axis.extent.is_static and axis.window is None:
            extent = axis.extent.as_static()
            held = _held_whole(stmt.body, axis.name, shapes)
            for factor, uses in sorted(_divisors(stmt.body.iter_of_type(Load), axis.name).items()):
                if (not held and uses != {"/", "%"}) or factor >= extent or extent % factor:
                    continue
                outer = axis.name + "_quotient"
                while outer in names:
                    outer += "_"
                sigma = Sigma({axis.name: Var(outer) * Literal(factor, "int") + Var(axis.name)})
                inner = stmt.replace(axis=Axis(axis.name, factor), body=Body(s.substitute(sigma) for s in stmt.body))
                split = Loop(Axis(outer, extent // factor), Body((inner,)), unroll=stmt.unroll, seed=stmt.seed)
                (split,) = simplify_body((split,))
                out = Body((*body[:i], split, *body[i + 1 :]))
                if held and _sides_alone(whole(out)) >= _sides_alone(whole(body)):
                    continue
                return out
        inner = _split_once(
            stmt.body, names, shapes, lambda b, i=i, stmt=stmt: whole(Body((*body[:i], stmt.replace(body=b), *body[i + 1 :])))
        )
        if inner is not None:
            return Body((*body[:i], stmt.replace(body=inner), *body[i + 1 :]))
    return None


def canonical_free_axes(body: Body, shapes: dict) -> Body | None:
    """``body`` with its free coordinates canonical, or ``None`` when they already are. ``shapes`` holds the buffer
    shapes a flattened access needs to fold clean; a buffer missing from it declines that fold."""
    changed = False
    while (step := _split_once(body, body.axis_names, shapes)) is not None:
        body, changed = step, True
    while (step := _fuse_once(body, shapes)) is not None:
        body, changed = step, True
    return body if changed else None
