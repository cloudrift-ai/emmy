"""The kernel's effect boundary: how the boundary stores an extraction took off a Tile kernel rejoin its pure
statement stream.

:func:`apply_output_specs` is the ONE reconstitution rule — the scheduler's tail gates, the materializer's
zero-axis ``Fold`` peel and ``030_cut`` all spell their effectful stmt stream through it, so the lowered kernels
stay byte-identical to the stored-``Write`` era. It reads only statements, which is what lets both the Tile IR and
the tile ops read it without reading each other.
"""

from __future__ import annotations

from collections.abc import Collection

from emmy.compiler.ir.stmt import Body, Loop, Write, exposed_defines, free_names, in_store_order


def _sweep_start(stmts, axis_name: str) -> int:
    """The first index of the trailing projection run a ``sweep`` store's output ``Loop``
    wraps — the earliest stmt reading the sweep axis. The trailing-RUN rule (everything from that
    stmt on is swept) is deliberately simple; the :func:`extract_output_specs` round-trip gate is
    what proves it reproduces the captured loop."""
    for i, s in enumerate(stmts):
        if axis_name in free_names(s):
            return i
    return len(stmts)


def _swept(out: list, start: int, axis, writes: tuple = (), *, holding: Collection[int] = ()) -> tuple[list, int]:
    """``out`` with the run from ``start`` wrapped in ``axis``'s output ``Loop`` around ``writes``, and the loop's
    position.

    The run is trailing, and the loop holds what its cells compute: every stmt of it reading the axis, the ones at
    ``holding`` (the stores and inner loops of the same path), and their dependence cone with that of ``writes``. A stmt outside
    all of them is a sibling's, a second sweep on another axis or a store with no sweep, and follows the loop rather
    than repeating per cell inside it: the pair packing and the block maximum of one row, each over its own sweep,
    are two loops, not one nested in the other. Should such a stmt read a value the loop's cells define, the whole
    run stays inside, as it always did."""
    run = out[start:]
    seeds = [stmt for position, stmt in enumerate(run, start) if axis.name in free_names(stmt) or position in holding]
    roots = {name for stmt in (*seeds, *writes) for name in free_names(stmt)}
    held = {id(stmt) for stmt in (*seeds, *Body(tuple(run)).backward_cone(roots).members)}
    inside = [stmt for stmt in run if id(stmt) in held]
    rest = [stmt for stmt in run if id(stmt) not in held]
    defined = set().union(*(exposed_defines(stmt) for stmt in inside))
    if any(free_names(stmt) & defined for stmt in rest):
        inside, rest = run, []
    return [*out[:start], Loop(axis=axis, body=Body((*inside, *writes))), *rest], start


def _splice_streamed(stmts: list, write: Write) -> bool:
    """Splice a streamed store into the (deepest) reduce ``Loop`` whose body defines its observed
    values — at the body end, after the observer stmts the derived step placed last. ``False``
    when no such loop is present (a term-level stream, where the store stays at its post-node
    position)."""
    values = set(write.values)
    for i, stmt in enumerate(stmts):
        if not isinstance(stmt, Loop):
            continue
        inner = list(stmt.body)
        if _splice_streamed(inner, write):
            stmts[i] = stmt.with_bodies((Body(tuple(inner)),))
            return True
        if stmt.is_reduce and values <= set().union(*(exposed_defines(s) for s in inner)):
            stmts[i] = stmt.with_bodies((Body((*inner, write)),))
            return True
    return False


def apply_output_specs(stmts, specs, *, observed: frozenset = frozenset(), outside=None) -> Body:
    """Reassemble the EFFECTFUL stmt stream from a pure statement STREAM + the kernel-boundary
    output specifications — the materializer's spelling, where the grid binds every free axis
    and nothing is a term: a store appends as the kernel tail, consecutive ``sweep`` stores on one
    axis path wrap the trailing run of stmts reading that path's axes (:func:`_sweep_start`) into
    a per-cell output ``Loop`` nest, and a store over OBSERVED values streams into its reduce loop
    when that loop is present. A group's loops open innermost-out along its path, stopping at the
    deepest PREFIX a later spec's path also carries — the last group carrying a shared prefix
    opens those loops, each wrapping every store and nest already built inside its trailing run —
    so one source loop is opened exactly once however many specs rode it. (Prefixes, not names:
    sibling nests legitimately reuse inner axis names, and only an identical prefix is the same
    source loop.) The ONE reconstitution rule the scheduler's tail gates, the materializer's
    zero-axis ``Fold`` peel and ``030_cut`` share, so the lowered kernels stay byte-identical to
    the stored-``Write`` era. A value that loads a buffer the kernel stores itself stands behind that store
    (``in_store_order``), one that reads such a load through a value computed outside the stream too: ``outside`` maps
    each such value to the buffers it loads. A TERM places its stores itself (:meth:`Fold.lower`), in that order too."""
    out = list(stmts)
    stores = list(specs)
    # Where the first store or loop stands that rides a loop a group left open for a later one with the same prefix.
    opened: dict[tuple, int] = {}

    def riding(path: tuple, built: int) -> tuple[int, range]:
        """Where the run of the loop ``path`` ends in starts at the latest, and the stores and loops of ``out`` up to
        ``built`` that ride it: an earlier group left them for this loop whether or not they spell its axis (a
        cache slot computed from the row). Every group between rides it too: the stores of one loop are consecutive."""
        first = opened.pop(path, built)
        return first, range(first, built + 1)

    def leave_open(path: tuple, depth: int, at: int) -> None:
        for length in range(1, depth + 1):
            opened.setdefault(path[:length], at)

    def moved(start: int) -> None:
        """A loop now stands at ``start`` around the run that followed it, a later position's statement among them."""
        for path, at in opened.items():
            opened[path] = min(at, start)

    index = 0
    while index < len(stores):
        st = stores[index]
        if not st.sweep:
            # At term level — the fold not yet a ``Loop`` — an observed store keeps its post-node
            # position, which is also where extraction's round-trip gate expects it.
            if not (observed and set(st.write.values) <= observed and _splice_streamed(out, st.write)):
                out.append(st.stmt())
            index += 1
            continue
        end = index + 1
        while end < len(stores) and stores[end].sweep == st.sweep:
            end += 1
        later = stores[end:]
        writes = tuple(store.stmt() for store in stores[index:end])
        if _shares_prefix(later, st.sweep, len(st.sweep)):
            leave_open(st.sweep, len(st.sweep), len(out))
            out.extend(writes)  # the last group with this path opens the loop and collects these
        else:
            first, held = riding(st.sweep, len(out))
            start = min(_sweep_start(out, st.sweep[-1].name), first)
            out, built = _swept(out, start, st.sweep[-1], writes, holding=[at for at in held if at < len(out) and not out[at].pure])
            moved(start)
            for depth in range(len(st.sweep) - 1, 0, -1):
                if _shares_prefix(later, st.sweep, depth):
                    leave_open(st.sweep, depth, built)
                    break  # a shared prefix stays open for its last carrier (sharing is monotone)
                axis = st.sweep[depth - 1]
                # The loop just built rides this path too, whether or not its stores spell the axis (a scatter's
                # row is a value computed over it), so the run reaches at least to it, and to what an earlier group
                # left open for it.
                first, held = riding(st.sweep[:depth], built)
                start = min(_sweep_start(out, axis.name), first)
                out, built = _swept(out, start, axis, holding=[at for at in held if not out[at].pure])
                moved(start)
        index = end
    return in_store_order(out, [spec.write for spec in specs], outside)


def _shares_prefix(later, path: tuple, length: int) -> bool:
    """Whether a spec in ``later`` rides the same source loops as ``path``'s first ``length``."""
    return any(spec.sweep[:length] == path[:length] for spec in later)
