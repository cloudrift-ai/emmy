"""The arm a stored decision is, read off its pieces.

A stored decision names its seams, and the pieces it minted are kernels. A piece stores values, each a function of what
the decision's parent reads, and such a value has the name the parent's own fork gives the cut of it (``_cut_name``). So
the pieces say which arm they are, whatever names the decision was stored with.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice

from emmy.compiler.ir.expression import Var
from emmy.compiler.ir.loop.assembly import NotSupported, stored_value
from emmy.compiler.ir.stmt import Body, Call, Load, Subroutine, expand_calls, written_out
from emmy.compiler.pipeline.knob import family_of
from emmy.compiler.pipeline.passes.tile._cut_name import Buffers, Named, buffer_labels, value_name
from emmy.compiler.pipeline.passes.tile._subroutine import JOIN, Seam, kernel_seams, region_name, region_seams

#: The readings of one stored value tried at most, where a piece names a buffer its decision does not.
READINGS = 64

_VALUE = "__piece_v"


class Unnamed(Exception):
    """The pieces of a stored decision do not say which cut it is, and why not."""


def arm_of_pieces(tile, arm: Mapping[str, str], pieces: Sequence) -> dict[str, str]:
    """The kernel-set decision ``arm`` stored on the kernel ``tile``, spelled as the forks of ``tile`` spell it: its
    ``PLACE`` keys named from ``pieces``, the kernels it minted, any other key as it stands. Raises :class:`Unnamed`
    where the pieces do not say which cut it is.

    What ``arm`` says beside the names is how many values and how many output regions it cuts, which tells a value cut
    from an output that holds the same value."""
    placed = {key: value for key, value in arm.items() if family_of(key) == "PLACE"}
    if not placed:
        return dict(arm)
    if tile.loop is None or set(placed.values()) != {"cut"}:
        raise Unnamed("a kernel of no Loop body, or a value the kernel keeps, which no piece stores for another")
    try:
        keys = _keys(tile, placed, pieces)
    except (NotSupported, RuntimeError, ValueError) as refused:
        raise Unnamed(f"a piece no value is read off: {refused}") from refused
    return {**{key: value for key, value in arm.items() if key not in placed}, **dict.fromkeys(keys, "cut")}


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

    halves = {half for key in placed for half in key.partition("@")[2].split(JOIN)}
    regions = sum(half.startswith("store.") for half in halves)
    cuts, owned = _parted(tile, pieces, offered, outputs, len(halves) - regions)
    keys, targets = _values(cuts, offered)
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
        parted = [set(region.outputs) for region in region_seams(tile, tuple(dict.fromkeys(targets)))]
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
        found = next((named for _, named in told if named.name in offered or named.name in outputs), None)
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
    return cuts, owned


def _values(cuts: list[tuple[int, Named]], offered: Mapping) -> tuple[dict[int, list[str]], list[Subroutine]]:
    """The keys of the values each piece stores, and the parent's subroutines among them. Of several alike values of
    the parent a piece's is the one that reads its buffers."""
    keys: dict[int, list[str]] = {}
    targets: list[Subroutine] = []
    for name, count in Counter(named.name for _, named in cuts).items():
        group = offered.get(name, [])
        for at, named in ((at, named) for at, named in cuts if named.name == name):
            alike = [seam for own, seam in group if len(group) == 1 or set(own.buffers) == set(named.buffers)]
            if len(alike) != 1 and group:
                if count < len(group):
                    raise Unnamed(f"{len(group)} values of the parent are {name}, and nothing says which was cut")
                alike = [seam for _, seam in group]  # every one of them is cut
            keys.setdefault(at, []).extend([seam.spelling for seam in alike] or [f"PLACE@{name}"])
            targets.extend(seam.target for seam in alike)
    return keys, targets


def _held(owned: list[tuple[int, str | Named]], outputs: Mapping) -> dict[int, set[str]]:
    """The outputs of the parent each piece stores."""
    out: dict[int, set[str]] = {}
    for at, name in owned:
        if isinstance(name, str):
            out.setdefault(at, set()).add(name)
    taken = {name for names in out.values() for name in names}
    for at, named in owned:
        if isinstance(named, str):
            continue
        group = [(own, output) for own, output in outputs[named.name] if output not in taken]
        alike = group if len(group) == 1 else [each for each in group if set(each[0].buffers) == set(named.buffers)]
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

    def held(tensor) -> tuple:
        return str(tensor.dtype), tuple(sorted(str(dim) for dim in tensor.shape if dim != 1))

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
