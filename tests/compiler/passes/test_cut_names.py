"""The name of a cut is the key of the value it cuts at. It follows what the value computes, never how the kernel that
holds it is written, so a stored decision is found by the pieces it minted."""

from dataclasses import replace
from itertools import combinations, permutations

import pytest

from emmy.compiler.graph import Node
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import stored_value
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline.passes.tile._cut_name import Buffers, value_name
from emmy.compiler.pipeline.passes.tile._piece_arm import Unnamed, arm_of_pieces, stored_values
from emmy.compiler.pipeline.passes.tile._row import lift_kernel
from emmy.compiler.pipeline.passes.tile._subroutine import arm, cuttable_seams, kernel_seams
from emmy.compiler.tensor import Tensor

#: Two products over one operand, the first read by a row statistic too, and an output for each.
_KERNEL = """
for i in 0..4:
    for j in 0..6:
        for k in 0..5:
            f32 xv = load x[i, k]
            f32 wv = load w[j, k]
            p = xv * wv
            s <- add(s, p) over k
        sq = s * s
        m <- add(m, sq) over j
    for c in 0..6:
        for k in 0..5:
            f32 xc = load x[i, k]
            f32 wc = load w[c, k]
            q = xc * wc
            t <- add(t, q) over k
        o = t / m
        y[i, c] = o
for i in 0..4:
    for j in 0..6:
        for k in 0..5:
            f32 xu = load x[i, k]
            f32 uv = load u[j, k]
            r = xu * uv
            n <- add(n, r) over k
        e = exp(n)
        z[i, j] = e
"""

#: The kernel with its outputs stored in the other order and the operands of its products the other way round.
_OTHER_ORDER = """
for i in 0..4:
    for j in 0..6:
        for k in 0..5:
            f32 uv = load u[j, k]
            f32 xu = load x[i, k]
            r = uv * xu
            n <- add(n, r) over k
        e = exp(n)
        z[i, j] = e
for a in 0..4:
    for b in 0..6:
        for k in 0..5:
            f32 wv = load w[b, k]
            f32 xv = load x[a, k]
            p = wv * xv
            s <- add(s, p) over k
        sq = s * s
        m <- add(m, sq) over b
    for c in 0..6:
        for k in 0..5:
            f32 wc = load w[c, k]
            f32 xc = load x[a, k]
            q = wc * xc
            t <- add(t, q) over k
        o = t / m
        y[a, c] = o
"""

_SHAPES = {"x": (4, 5), "w": (6, 5), "u": (6, 5), "y": (4, 6), "z": (4, 6)}


def _tile(text: str, names: dict[str, str] | None = None, shapes: dict = _SHAPES) -> TileOp:
    """The kernel of the Loop IR ``text``, its buffers called by ``names``, as the cut pass sees it."""
    kernel = LoopOp(body=parse_body(text))

    def tensors(held) -> dict[str, Tensor]:
        return {name: Tensor(name, shapes[name], "f32") for name in held}

    return _named(replace(kernel, inputs=tensors(kernel.inputs), outputs=tensors(kernel.outputs)), names or {})


def _named(kernel: LoopOp, names: dict[str, str]) -> TileOp:
    """The kernel ``kernel`` with its buffers called by ``names``, lifted."""
    held = {side: {names.get(name, name): tensor for name, tensor in getattr(kernel, side).items()} for side in ("inputs", "outputs")}
    held = {side: {name: replace(tensor, name=name) for name, tensor in tensors.items()} for side, tensors in held.items()}
    kernel = replace(kernel.rename_buffers(names), **held)
    return replace(lift_kernel(kernel), loop=kernel, inputs=dict(kernel.inputs), outputs=dict(kernel.outputs))


def _root(tile: TileOp) -> Node:
    return Node(id=next(iter(tile.outputs)), op=tile, inputs=list(tile.inputs), outputs=tuple(tile.outputs.values()))


def _cut(tile: TileOp, *keys: str) -> list[TileOp]:
    [fragment] = arm(_root(tile), dict.fromkeys(keys, "cut")).expand()
    return [node.op.with_io(fragment, node) for node in fragment.nodes.values() if isinstance(node.op, TileOp)]


def _reads(tile: TileOp) -> dict[str, tuple]:
    """The seams of ``tile`` by name: the buffers each value reads, or the outputs of a region."""
    return {seam.spelling: tuple(sorted(seam.target.buffers)) if seam.target is not None else seam.outputs for seam in cuttable_seams(tile)}


def test_a_kernel_offers_one_set_of_names_however_it_is_written() -> None:
    """The kernel under other buffer names, and with its statements and operands in another order, offers the same
    names, and each stands for the same value or the same output."""
    seams = _reads(_tile(_KERNEL))
    assert len(seams) == 5 and sum(name.startswith("PLACE@store.b") for name in seams) == 2
    assert all(name.startswith(("PLACE@v_", "PLACE@store.b")) for name in seams)
    assert _reads(_tile(_OTHER_ORDER)) == seams
    names = {"x": "tokens", "w": "a_weight", "u": "b_weight", "y": "second", "z": "first"}
    renamed = _reads(_tile(_OTHER_ORDER, names))
    assert renamed == {key: tuple(sorted(names[name] for name in read)) for key, read in seams.items()}


def test_a_decision_of_several_cuts_leaves_the_same_pieces_whatever_order_names_them() -> None:
    """A decision is a set of cuts. A pin names them alphabetically, the compiler in the kernel's own order: a stored row
    is read in the order of its kernel's statements, so the pieces may not follow the order of the names."""
    tile = _tile(_KERNEL)
    for cuts in (chosen for count in range(2, 6) for chosen in combinations(_reads(tile), count)):
        pieces = {tuple(piece.name for piece in _cut(tile, *named)) for named in permutations(cuts)}
        assert len(pieces) == 1, cuts


def test_two_alike_values_have_one_name_and_a_number_by_what_the_key_calls_their_buffers() -> None:
    """The two products compute one thing over two weights: one name, and a number that follows neither the weights'
    names nor the order they are read in."""
    products = {key: read for key, read in _reads(_tile(_KERNEL)).items() if len(read) == 2 and "x" in read and "." in key}
    assert {key.partition(".")[2] for key in products} == {"1", "2"} and len({key.partition(".")[0] for key in products}) == 1
    swapped = _reads(_tile(_KERNEL, {"w": "u", "u": "w"}))
    assert {key: read for key, read in swapped.items() if key in products} == {
        key: tuple({"w": "u", "u": "w"}.get(name, name) for name in read) if read == ("w", "x") else ("w", "x")
        for key, read in products.items()
    }


@pytest.mark.parametrize(
    "other",
    (
        ("r = xu * uv", "r = xu + uv"),
        ("n <- add(n, r) over k", "n <- maximum(n, r) over k"),
        ("f32 uv = load u[j, k]", "f32 uv = load u[j, 4 - k]"),
    ),
)
def test_two_values_have_two_names(other: tuple[str, str]) -> None:
    """Another operation, another reduction or another place read is another value and another name; the names of the
    values it is no part of stand."""
    seams, moved = (set(_values(_tile(text))) for text in (_KERNEL, _KERNEL.replace(*other)))
    assert "u" in {name for read in _values(_tile(_KERNEL.replace(*other))).values() for name in read}
    assert len(moved - seams) == 1


def _values(tile: TileOp) -> dict[str, tuple[str, ...]]:
    """The values of ``tile`` that are seams, by the name of each with no number, with the buffers they read."""
    out: dict[str, tuple[str, ...]] = {}
    for seam in cuttable_seams(tile):
        if seam.target is not None:
            out[seam.named.name] = (*out.get(seam.named.name, ()), *seam.target.buffers)
    return out


def test_the_spelling_of_another_part_of_the_kernel_moves_no_name() -> None:
    """What is done with the third product is written another way. No cut's name moves, an output region's among them,
    though the kernel's text is another."""
    text = _KERNEL.replace("        e = exp(n)\n", "        d = n - 1.0\n        e = exp(d)\n")
    other = _KERNEL.replace("        e = exp(n)\n", "        d1 = -1.0 * n\n        d2 = 1.0 + d1\n        d3 = -d2\n        e = exp(d3)\n")
    one, two = _tile(text), _tile(other)
    assert one.identity_key(with_io=True) != two.identity_key(with_io=True)
    assert _reads(one) == _reads(two)


def test_the_piece_a_cut_mints_has_the_key_its_name_says() -> None:
    """The piece that stores a cut's value is a kernel of that value: its own key gives the name of the cut."""
    tile = _tile(_KERNEL)
    seams = [seam for seam in cuttable_seams(tile) if seam.target is not None]
    assert len(seams) == 3
    for seam in seams:
        pieces = _cut(tile, seam.spelling)
        [workspace] = [name for piece in pieces for name in piece.outputs if "__place_" in name]
        [piece] = [piece for piece in pieces if workspace in piece.outputs]
        made = next(stored_values((piece,), piece.inputs)[workspace])
        assert value_name(made.value, made.buffers).name == seam.named.name


_AB = "for a in 0..4:\n  for b in 0..6:\n    v = load x[{}]\n    s[{}] = v"
_DIGITS = "{}:\n  u = load x[{}]\n  t = load y[{}]\n  r = load z[{}]\n  p = u * t\n  v = p - r\n  s[{}] = v"
_BA = "for b in 0..6:\n  for a in 0..4:\n    v = load x[{}]\n    s[{}] = v"


@pytest.mark.parametrize(
    ("one", "other"),
    (
        # The order of the cell's coordinates.
        (_AB.format("a, b", "a, b"), _BA.format("a, b", "b, a")),
        # A coordinate read as the digits of a flat place, and the flat place.
        (_AB.format("6 * a + b", "a, b"), "for a in 0..24:\n  v = load x[a]\n  s[a] = v"),
        # A coordinate read by its quotient and its remainder, and the nest of the two.
        ("for a in 0..24:\n  v = load x[a / 6, a % 6]\n  s[a] = v", _BA.format("a, b", "b, a")),
        # A coordinate read by two quotients and a remainder, and the nest of two whose first is read by a quotient too.
        (
            _DIGITS.format("for a in 0..24", "a / 2", "a % 2", "a / 6", "a"),
            _DIGITS.format("for b in 0..2:\n for a in 0..12", "a", "b", "a / 3", "b, a"),
        ),
        # An axis of one cell.
        ("for a in 0..1:\n  for b in 0..6:\n    v = load x[a, b]\n    s[a, b] = v", "for b in 0..6:\n  v = load x[0, b]\n  s[b] = v"),
    ),
)
def test_a_value_has_one_name_whatever_coordinates_it_is_stored_at(one: str, other: str) -> None:
    read = Buffers((("x", "f32"), ("y", "f32"), ("z", "f32")), ())
    names = [value_name(stored_value(parse_body(text), "s")[0], read).name for text in (one, other)]
    assert names[0] == names[1]


def test_values_of_two_lengths_have_two_names() -> None:
    read = Buffers((("x", "f32"),), ())
    names = {value_name(stored_value(parse_body(f"for a in 0..{n}:\n  v = load x[a]\n  s[a] = v"), "s")[0], read).name for n in (4, 8)}
    assert len(names) == 2


@pytest.mark.parametrize("renamed", (False, True))
def test_a_stored_decision_is_named_by_its_pieces(renamed: bool) -> None:
    """Every cut of the kernel, taken, is named again from the kernels it left, whatever names it is stored under: a
    value, a value read by a piece that is itself cut, and an output region. A stored piece another decision minted
    too has that decision's buffer names, which say nothing here."""
    tile = _tile(_KERNEL)
    keys = [seam.spelling for seam in kernel_seams(tile)]
    values = [key for key in keys if "store." not in key]
    statistic = next(seam.spelling for seam in cuttable_seams(tile) if seam.target is not None and "." not in seam.spelling)
    product = next(
        seam.spelling
        for seam in cuttable_seams(tile)
        if seam.target is not None and seam.target.buffers == ("x", "w") and seam.spelling != statistic
    )
    for cut in (*([key] for key in keys[:4]), values, [statistic, product]):
        pieces = _cut(tile, *cut)
        if renamed:
            pieces = [_elsewhere(piece, at) for at, piece in enumerate(pieces)]
        stored = {f"PLACE@{'store.' if 'store.' in key else 's_00000000000'}{at}": "cut" for at, key in enumerate(cut)}
        named = arm_of_pieces(tile, {**stored, "LAYOUT@w": "source"}, pieces)
        assert named.pop("LAYOUT@w") == "source"
        minted = sorted(piece.identity_key(with_io=True) for piece in _cut(tile, *named))
        assert minted == sorted(piece.identity_key(with_io=True) for piece in pieces), (cut, named)
        if not renamed:
            assert named == dict.fromkeys(cut, "cut")


#: Two products, each of a value the kernel computes and of a buffer: cut with those two values they are one kernel, twice.
_TWINS = """
for i in 0..4:
    for j in 0..6:
        for k in 0..5:
            f32 xv = load x[i, k]
            xe = exp(xv)
            f32 wv = load w[j, k]
            p = xe * wv
            s <- add(s, p) over k
        for k in 0..5:
            f32 vv = load v[i, k]
            vq = {other}
            f32 uv = load u[j, k]
            r = vq * uv
            n <- add(n, r) over k
        o = s / n
        y[i, j] = o
"""


#: Two sums over a row, of one kind and of two buffers, and a cell that tells them apart.
_ALIKE = """
for i in 0..4:
    for k in 0..5:
        f32 xv = load x[i, k]
        xe = exp(xv)
        s <- add(s, xe) over k
    for k in 0..5:
        f32 vv = load v[i, k]
        ve = exp(vv)
        n <- add(n, ve) over k
    for j in 0..6:
        f32 uv = load z[i, j]
        o = s / n
        q = o * uv
        y[i, j] = q
"""


@pytest.mark.parametrize("other", ("exp(vv)", "vv * vv"), ids=("alike", "apart"))
def test_a_kernel_a_decision_leaves_twice_is_a_value_at_each_place(other: str) -> None:
    """A cut can leave one kernel twice, and a file stores it once, under the names of one of the two. The decision cuts
    both values all the same, whether they are one computation of other buffers or two. One whose pieces hold fewer
    values than it cuts is refused: it would be another cut."""
    tile = _tile(_TWINS.format(other=other), shapes={**_SHAPES, "v": _SHAPES["x"]})
    keys = [seam.spelling for seam in cuttable_seams(tile)]
    pieces, stored = _cut(tile, *keys), {}
    kept = [stored.setdefault(piece.identity_key(with_io=True), piece) for piece in pieces]
    assert len(kept) > len(stored)
    decision = {f"PLACE@s_00000000000{at}": "cut" for at in range(len(keys))}
    assert arm_of_pieces(tile, decision, kept) == dict.fromkeys(keys, "cut")
    with pytest.raises(Unnamed):
        arm_of_pieces(tile, decision, list(stored.values()))


def test_a_decision_on_one_of_two_alike_values_is_told_by_the_kernels_it_leaves() -> None:
    """Two decisions each cut one of two alike values, and the piece of either is one kernel, which a file stores once with the
    buffers of the first. So the buffers say only which value to try first, and the kernel left over says which it is."""
    tile = _tile(_ALIKE, shapes={**_SHAPES, "v": _SHAPES["x"]})
    first, second = (seam.spelling for seam in cuttable_seams(tile) if seam.spelling.partition(".")[2] in ("1", "2"))
    (piece, _), (_, rest) = _cut(tile, first), _cut(tile, second)
    rest = _named(rest.loop, {"y__placed": "y"})  # a file names a parent's output as the parent does
    assert arm_of_pieces(tile, {"PLACE@s_000000000000": "cut"}, [piece, rest]) == {second: "cut"}


@pytest.mark.parametrize("cut", ["1", "2"])
def test_where_either_cut_leaves_one_kernel_the_order_it_was_stored_in_tells_them_apart(cut: str) -> None:
    """Two alike values, each stored by an output of its own: the kernel left over is one kernel in two orders, so the keys of
    the pieces fit both cuts. Whatever buffers the piece was stored with, the exact identities fit one."""
    alike = _ALIKE.replace(
        "o = s / n\n        q = o * uv\n        y[i, j] = q", "o = s * uv\n        y[i, j] = o\n        q = n * uv\n        w[i, j] = q"
    )
    tile = _tile(alike, shapes={**_SHAPES, "v": _SHAPES["x"], "w": _SHAPES["y"]})
    (key,) = (seam.spelling for seam in cuttable_seams(tile) if seam.spelling.endswith(f".{cut}"))
    (other,) = (seam.spelling for seam in cuttable_seams(tile) if seam.spelling.endswith(f".{3 - int(cut)}"))
    piece, rest = _cut(tile, key)
    for stored in (piece, _cut(tile, other)[0]):
        for name in (key, other, "PLACE@s_000000000000"):
            assert arm_of_pieces(tile, {name: "cut"}, [stored, rest]) == {key: "cut"}


def _elsewhere(piece: TileOp, at: int) -> TileOp:
    """``piece`` as it is stored where another parent minted it first: each workspace under a name of that cut."""
    return _named(piece.loop, {name: f"{name}__{at}" for name in (*piece.loop.inputs, *piece.loop.outputs) if "__place_" in name})


def test_a_decision_whose_pieces_say_nothing_is_refused_with_the_reason() -> None:
    """Pieces of another kernel store no value of this one, and a kept value is stored by no piece for another."""
    tile = _tile(_KERNEL)
    [first, *_] = [seam.spelling for seam in cuttable_seams(tile)]
    pieces = _cut(tile, first)
    with pytest.raises(Unnamed, match="keeps"):
        arm_of_pieces(tile, {"PLACE@s_000000000000": "keep"}, pieces)
    with pytest.raises(Unnamed):
        arm_of_pieces(tile, {"PLACE@s_000000000000": "cut"}, [_elsewhere(piece, at) for at, piece in enumerate(_cut(tile, first))][1:])


def test_a_value_with_no_key_keeps_the_name_of_its_text() -> None:
    """The key refuses a quotient by a trip that may be nought. A value that holds one keeps its subroutine's name, and
    the regions of its kernel are numbered by the roles of their buffers. Neither name is one a key gives, so no
    decision named by key is taken for one of these."""
    tile = _tile(_KERNEL.replace("            r = xu * uv\n", "            let i32 at = k\n            r = uv / at\n"))
    seams = cuttable_seams(tile)
    [unnamed] = [seam for seam in seams if seam.target is not None and seam.named is None]
    assert unnamed.spelling == f"PLACE@{unnamed.target.name}" and unnamed.spelling.startswith("PLACE@s_")
    assert [seam.spelling for seam in seams if seam.outputs] == ["PLACE@store.1", "PLACE@store.2"]
    assert len([seam for seam in seams if seam.named is not None]) == 2
