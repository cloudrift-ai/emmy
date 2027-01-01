"""The arm a stored decision is, read off its pieces.

A stored decision names its seams, and the pieces it minted are kernels. A piece stores values, each a function of what
the decision's parent reads, and such a value has the name the parent's own fork gives the cut of it (``_cut_name``). So
the pieces say which arm they are, whatever names the decision was stored with.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from itertools import islice, product

from emmy.compiler.graph import Node
from emmy.compiler.ir.expression import Var
from emmy.compiler.ir.loop.assembly import NotSupported, stored_value
from emmy.compiler.ir.stmt import Body, Call, Load, Subroutine, expand_calls, written_out
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline.knob import family_of
from emmy.compiler.pipeline.passes.tile._cut_name import Buffers, Named, buffer_labels, value_name
from emmy.compiler.pipeline.passes.tile._subroutine import JOIN, Seam, arm, kernel_seams, region_name, region_seams
from emmy.compiler.pipeline.search.dataset.kernel import KernelKey

#: The readings of one stored value tried at most, where a piece names a buffer its decision does not.
READINGS = 64

#: The values put together at most to read the pieces of one decision, each of those readings of several.
JOINED = 8192

#: The cuts tried at most where a parent holds several values of one name.
CHOICES = 24

_VALUE = "__piece_v"


class Unnamed(Exception):
    """The pieces of a stored decision do not say which cut it is, and why not."""


def arm_of_pieces(tile, decision: Mapping[str, str], pieces: Sequence) -> dict[str, str]:
    """The kernel-set decision ``decision`` stored on the kernel ``tile``, spelled as the forks of ``tile`` spell it: its
    ``PLACE`` keys named from ``pieces``, the kernels it minted, any other key as it stands. Raises :class:`Unnamed`
    where the pieces do not say which cut it is.

    What ``decision`` says beside the names is how many values and how many output regions it cuts, which tells a value cut
    from an output that holds the same value."""
    placed = {key: value for key, value in decision.items() if family_of(key) == "PLACE"}
    if not placed:
        return dict(decision)
    if getattr(tile, "loop", None) is None or set(placed.values()) != {"cut"}:
        raise Unnamed("a kernel of no Loop body, or a value the kernel keeps, which no piece stores for another")
    try:
        keys = _keys(tile, placed, pieces)
    except (NotSupported, RuntimeError, ValueError) as refused:
        raise Unnamed(f"a piece no value is read off: {refused}") from refused
    if not keys:
        raise Unnamed("no piece stores a value of the parent, or a part of its outputs")
    return {**{key: value for key, value in decision.items() if key not in placed}, **dict.fromkeys(keys, "cut")}


def _keys(tile, placed: Mapping[str, str], pieces: Sequence) -> list[str]:
    offered: dict[str, list[tuple[Named, Seam]]] = {}
    for seam in kernel_seams(tile):
        if seam.target is not None and not seam.outputs and seam.named is not None:
            offered.setdefault(seam.named.name, []).append((seam.named, seam))
    outputs: dict[str, list[tuple[Named, str]]] = {}
    for name in tile.outputs:
        try:
            made = next(stored_values((tile,), tile.inputs)[name])
        except NotSupported:
            continue  # an output that is no value of its cells is found by its name alone
        if (named := _name(made)) is not None:
            outputs.setdefault(named.name, []).append((named, name))

    # A kernel the cut leaves twice is stored once, under the names of one of the two.
    apart = _apart(pieces)
    halves = {half for key in placed for half in key.partition("@")[2].split(JOIN)}
    regions = sum(half.startswith("store.") for half in halves)
    cuts, owned = _parted(tile, apart, offered, outputs, len(halves) - regions)
    chosen = list(islice(_chosen(cuts, offered), CHOICES))
    # Where the pieces alone do not say which value or which output is whose, the cut has to leave them.
    alike = Counter(named.name for _, named in owned if not isinstance(named, str))
    told = len(chosen) == 1 and apart is pieces and max(alike.values(), default=0) < 2
    fits: list[tuple[bool, bool, list[str]]] = []
    for values in chosen:
        keys = _spelled(tile, values, owned, outputs, regions)
        if told:
            return keys
        left = _left(tile, keys)
        if Counter(map(_told, left)) == Counter(map(_told, pieces)):
            # Cuts of alike values can leave one kernel, each in an order of its own: the exact identities say which was
            # stored, and where they say nothing either, the names it was stored with.
            other = Counter(op.identity_key(with_io=True) for op in left) != Counter(op.identity_key(with_io=True) for op in pieces)
            fits.append((other, set(keys) != set(placed), keys))
    if fits:
        return min(fits, key=lambda fit: fit[:2])[2]
    raise Unnamed("several values of the parent have the name of one a piece stores, and no cut of one mints these pieces")


def _apart(pieces: Sequence) -> Sequence:
    """``pieces`` with each that stores what one ahead of it does under names of its own, which no other piece and not the
    parent has: a value it stores, or reads, may be any of its type and size."""
    held: set[str] = set()
    out = []
    for at, piece in enumerate(pieces):
        if not held.isdisjoint(piece.outputs):
            if getattr(piece, "loop", None) is None:
                raise NotSupported("a kernel the cut leaves twice has no Loop body to name apart")
            names = {name: f"{name}__{at}" for name in (*piece.inputs, *piece.outputs)}
            sides = {side: {names[name]: tensor for name, tensor in getattr(piece, side).items()} for side in ("inputs", "outputs")}
            piece = replace(piece, loop=piece.loop.rename_buffers(names), **sides)
        held.update(piece.outputs)
        out.append(piece)
    return out if any(mine is not given for mine, given in zip(out, pieces, strict=True)) else pieces


def _spelled(tile, values: list[tuple[int, str, Subroutine | None]], owned, outputs: Mapping, regions: int) -> list[str]:
    """The keys of the cut whose pieces store ``values``, each with its piece's place, and the outputs ``owned``, of
    which it cuts ``regions`` regions."""
    keys: dict[int, list[str]] = {}
    for at, key, _ in values:
        keys.setdefault(at, []).append(key)
    if not regions:
        return [key for found in keys.values() for key in found]
    held = _held(owned, outputs)
    labels = buffer_labels(tile)
    names = {at: region_name(stored, labels) for at, stored in held.items()}
    if None in names.values():
        raise Unnamed("a parent with no key has no name for an output region")
    joined = {at for at in held if at in keys}
    alone = [at for at in held if at not in joined]
    if regions - len(joined) == len(alone) - 1:
        # The kernel that keeps the rest is no cut of its own: the one of several regions, else the last in order.
        targets = tuple(dict.fromkeys(target for _, _, target in values if target is not None))
        parted = [set(region.outputs) for region in region_seams(tile, targets)]
        several = [at for at in alone if sum(region <= held[at] for region in parted) > 1]
        alone.remove(several[0] if several else max(alone, key=lambda at: min(labels[name] for name in held[at])))
    elif regions - len(joined) != len(alone):
        raise Unnamed(f"{regions} regions cut, and {len(held)} pieces that store outputs")
    return [
        *(key for at, found in keys.items() if at not in joined for key in found),
        *(f"{key}{JOIN}{names[at]}" for at in sorted(joined) for key in keys[at]),
        *(f"PLACE@{names[at]}" for at in alone),
    ]


def _parted(tile, pieces: Sequence, offered: Mapping, outputs: Mapping, count: int):
    """What each piece stores, parted: the values cut, ``count`` of them, and the outputs of the parent. Each with the
    piece's place; an output by its name in the parent, or by its value's name where the piece names it otherwise."""
    cuts: list[tuple[int, Named]] = []
    owned: list[tuple[int, str | Named]] = []
    either: list[tuple[int, Named]] = []
    owner = {name: at for at, piece in enumerate(pieces) for name in piece.outputs}
    for name, readings in stored_values(pieces, tile.inputs).items():
        if name in tile.outputs:
            owned.append((owner[name], name))
            continue
        told = [(made, named) for made in islice(readings, READINGS) if (named := _name(made)) is not None]
        known = [named for _, named in told if named.name in offered or named.name in outputs]
        # Of several readings the first whose value no piece ahead of it stores, as often as the parent has it.
        taken = Counter(named.name for _, named in (*cuts, *either))
        free = (named for named in known if named.name in outputs or taken[named.name] < len(offered[named.name]))
        found = next(free, known[0] if known else None)
        # A value the parent does not offer has its name all the same: another body of the parent may offer it.
        found = found or next((named for made, named in told if not made.guessed), None)
        if found is None:
            raise Unnamed(f"no value of the parent is what a piece stores in {name}" if told else f"the value stored in {name} has no key")
        if found.name not in outputs:
            cuts.append((owner[name], found))
        elif found.name not in offered:
            owned.append((owner[name], found))
        else:
            either.append((owner[name], found))
    if either and len(cuts) + len(either) != count and len(cuts) != count:
        raise Unnamed("a value the parent both stores and computes in passing")
    (owned if len(cuts) == count else cuts).extend(either)
    if (found := len(cuts) + sum(not isinstance(named, str) for _, named in owned)) < count:
        raise Unnamed(f"{count} values cut, and the pieces store {found}")
    return cuts, owned


def _chosen(cuts: list[tuple[int, Named]], offered: Mapping) -> Iterator[list[tuple[int, str, Subroutine | None]]]:
    """Which seam of the parent each value of ``cuts`` is, as its piece's place, its key and its subroutine, in every
    way the names leave open. Of several alike values of the parent a piece's is the one that reads its buffers, which
    goes first; a piece with the names of another decision may be any of them."""
    settled: list[tuple[int, str, Subroutine | None]] = []
    ways: list[list[list[tuple[int, str, Subroutine | None]]]] = []
    for name in dict.fromkeys(named.name for _, named in cuts):
        places = [(at, named) for at, named in cuts if named.name == name]
        group = offered.get(name, [])
        if not group:
            settled.extend((at, f"PLACE@{name}", None) for at, _ in places)
        elif len(places) >= len(group):  # every one of them is cut, and a value stored twice is cut once
            settled.extend((places[at][0], seam.spelling, seam.target) for at, (_, seam) in enumerate(group))
        else:
            ways.append(
                [
                    [(at, seam.spelling, seam.target) for (at, _), (_, seam) in zip(places, taken, strict=True)]
                    for taken in islice(_arranged([named for _, named in places], group), CHOICES)
                ]
            )
    for way in product(*ways):
        yield [*settled, *(each for part in way for each in part)]


def _arranged(places: Sequence[Named], group: Sequence) -> Iterator[tuple]:
    """Each way to give every one of ``places`` another entry of ``group``, one that reads the buffers of its place ahead of the
    others. One way at a time: a dozen places among two dozen alike values have more ways than can be listed."""
    if not places:
        yield ()
        return
    first, *rest = places
    for taken in sorted(group, key=lambda entry: set(entry[0].buffers) != set(first.buffers)):
        for others in _arranged(rest, [entry for entry in group if entry is not taken]):
            yield (taken, *others)


def _left(tile, keys: list[str]) -> list[TileOp]:
    """The kernels the cut ``keys`` of ``tile`` leaves; none where it is no cut of it."""
    root = Node(id=next(iter(tile.outputs)), op=tile, inputs=list(tile.inputs), outputs=tuple(tile.outputs.values()))
    if (taken := arm(root, dict.fromkeys(keys, "cut"))) is None:
        return []
    [fragment] = taken.expand()
    return [node.op.with_io(fragment, node) for node in fragment.nodes.values() if isinstance(node.op, TileOp)]


def _told(op) -> str:
    """What tells a kernel from another: its key, or its exact identity where it has none."""
    return KernelKey.of(op).key or op.identity_key(with_io=True)


def _held(owned: list[tuple[int, str | Named]], outputs: Mapping) -> dict[int, set[str]]:
    """The outputs of the parent each piece stores."""
    out: dict[int, set[str]] = {}
    for at, name in owned:
        if isinstance(name, str):
            out.setdefault(at, set()).add(name)
    taken = {name for names in out.values() for name in names}
    waiting = Counter(named.name for _, named in owned if not isinstance(named, str))
    for at, named in owned:
        if isinstance(named, str):
            continue
        group = [(own, output) for own, output in outputs[named.name] if output not in taken]
        alike = group if len(group) == 1 else [each for each in group if set(each[0].buffers) == set(named.buffers)]
        waiting -= Counter([named.name])
        if len(alike) != 1 and waiting[named.name] + 1 == len(group):
            alike = group[:1]  # each of the alike outputs is stored by a piece, so which is which says nothing
        if len(alike) != 1:
            raise Unnamed(f"{len(group)} outputs of the parent are {named.name}, and nothing says which a piece stores")
        out.setdefault(at, set()).add(alike[0][1])
        taken.add(alike[0][1])
    return out


def _name(made: _Made) -> Named | None:
    return value_name(made.value, made.buffers)


@dataclass(frozen=True)
class _Made:
    """A value a piece stores, as a function of what the decision's parent reads."""

    value: Subroutine
    buffers: Buffers
    #: Whether it was read with a buffer whose name the decision does not hold.
    guessed: bool = False


def stored_values(pieces: Sequence, inputs) -> dict[str, Iterator[_Made]]:
    """What each buffer the kernels ``pieces`` of one cut store holds, as readings of it: a piece that loads what
    another piece stores computes with that value.

    A stored kernel that several decisions mint has the names of one of them. So a buffer that neither another piece
    stores nor the parent reads (``inputs``) by its name may be any buffer of its type and size that another piece
    stores, or one of the parent's under a name of another. Each is a reading."""
    owner = {name: piece for piece in pieces for name in piece.outputs}
    alone: dict[str, tuple[Subroutine, tuple]] = {}
    left = iter(range(JOINED))

    def held(tensor) -> tuple:
        return str(tensor.dtype), tuple(str(dim) for dim in tensor.shape)

    def reading(name: str, around: tuple[str, ...]) -> Iterator[_Made]:
        piece = owner[name]
        if name not in alone:
            # A stored value stands written out, and the loop body is the one the piece was formed from.
            alone[name] = stored_value(written_out(piece.loop.body if getattr(piece, "loop", None) is not None else piece.body), name)
        value, last = alone[name]
        if last:
            cells = value.axes[: len(value.axes) - len(last)]
            at = (*(Var(axis.name) for axis in cells), *last)
            value = Subroutine(value.name, cells, expand_calls(Body((Call(_VALUE, value, at),))), _VALUE)
        loads = dict.fromkeys(load.input for load in expand_calls(value.body).loads)

        def over(names: list[str], taken: dict[str, _Made], guessed: bool) -> Iterator[_Made]:
            if not names:
                if next(left, None) is None:
                    raise RuntimeError(f"the pieces fit together in too many ways: over {JOINED} values put together")
                yield _joined(value, Buffers.of(piece), taken, guessed)
                return
            read, *rest = names
            if read in owner and owner[read] is not piece:
                for made in reading(read, (*around, name)) if read not in around else ():
                    yield from over(rest, {**taken, read: made}, guessed or made.guessed)
                return
            if read in inputs:
                yield from over(rest, taken, guessed)
                return
            for other, tensor in ((other, owner[other].outputs[other]) for other in owner):
                if owner[other] is piece or other in (*around, name) or held(tensor) != held(piece.inputs[read]):
                    continue
                with suppress(NotSupported):  # an output that is no value of its cells is not what the piece reads
                    for made in reading(other, (*around, name)):
                        yield from over(rest, {**taken, read: made}, True)
            yield from over(rest, taken, True)

        yield from over(list(loads), {}, False)

    return {name: reading(name, ()) for name in owner}


def _joined(value: Subroutine, buffers: Buffers, taken: Mapping[str, _Made], guessed: bool) -> _Made:
    """``value`` with each load of a buffer of ``taken`` the value stored there."""
    if not taken:
        return _Made(value, buffers, guessed)

    def read(stmt):
        return Call(stmt.names[0], taken[stmt.input].value, stmt.index) if isinstance(stmt, Load) and stmt.input in taken else stmt

    body = expand_calls(expand_calls(value.body).map(read))
    return _Made(
        Subroutine(value.name, value.axes, body, value.result), buffers.with_those_of([made.buffers for made in taken.values()]), guessed
    )
