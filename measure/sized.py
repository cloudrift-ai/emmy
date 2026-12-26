"""Kernels with a loop whose range is not its extent: those of the form, settle and answer tests, and more made of them.

`given()` yields every kernel of the three sets, `made(text)` the kernels one of them gives with the size of a loop a
name: each loop in turn, and all the loops of one extent together, the name bound by the old number (`0..size of 8`) or
the extent itself (`0..size`), which is how a real kernel spells a length known only when it runs."""

# ruff: noqa: E501 - a kernel of `WRITTEN` is one line
import re
from collections import Counter

from tests.compiler.forms import test_answers, test_forms, test_settles
from tests.compiler.forms.kernels import Made, both_orders

SIZE = "size"
_LOOP = re.compile(r"^(?P<head> *for \w+ in 0\.\.)(?P<extent>\d+)(?P<tail>(?: seed=false)?:)$", re.MULTILINE)
_RANGED = re.compile(r"^ *for \w+ in (?P<start>.+?)\.\.(?P<end>[^:]*?)(?: of (?P<extent>[^:]+?))?(?: seed=false)?:$", re.MULTILINE)


def _value(name, at):
    return f"f32 x{name} = load X[{at}]\n    e{name} = exp(x{name})\n    f32 y{name} = load Y[{at}]\n    v{name} = e{name} * y{name}"


#: Kernels whose parts meet, touch or fall apart as the size moves: `(name, bound, text)`.
WRITTEN = [
    (
        "stores of 0..n beside 4..n + 4",
        4,
        f"for i in 0..size of 4:\n    {_value('a', 'i')}\n    O[i] = va\nfor k in 4..size + 4 of 8:\n    {_value('b', 'k')}\n    O[k] = vb",
    ),
    (
        "stores of 0..n beside a loop of n moved by 4",
        4,
        f"for i in 0..size:\n    {_value('a', 'i')}\n    O[i] = va\nfor k in 0..size:\n    {_value('b', 'k + 4')}\n    O[k + 4] = vb",
    ),
    (
        "stores of 0..n beside n..8",
        8,
        f"for i in 0..size of 8:\n    {_value('a', 'i')}\n    O[i] = va\nfor k in size..8 of 8:\n    {_value('b', 'k')}\n    O[k] = vb",
    ),
    (
        "a value at i and at i + 4",
        8,
        f"for i in 0..size of 8:\n    {_value('a', 'i')}\n    {_value('b', 'i + 4')}\n    w = va + vb\n    O[i] = w",
    ),
    (
        "a value at i and at i + 4, the extent",
        8,
        f"for i in 0..size:\n    {_value('a', 'i')}\n    {_value('b', 'i + 4')}\n    w = va + vb\n    O[i] = w",
    ),
    (
        "a value at 2 i and at 2 i + 1",
        8,
        f"for i in 0..size of 8:\n    {_value('a', '2 * i')}\n    {_value('b', '2 * i + 1')}\n    w = va * vb\n    O[i] = w",
    ),
    (
        "a value at i and at i + n",
        8,
        f"for i in 0..size of 8:\n    {_value('a', 'i')}\n    {_value('b', 'i + size')}\n    w = va * vb\n    O[i] = w",
    ),
    (
        "sums of 0..n and of n..8",
        8,
        f"for r in 0..3:\n  for i in 0..size of 8:\n    {_value('a', 'i')}\n    s <- add(s, va) over i\n  for k in size..8 of 8:\n    {_value('b', 'k')}\n    t <- add(t, vb) over k\n  f32 z = load Z[r]\n  u = s + t\n  w = u * z\n  O[r] = w",
    ),
    (
        "sums of 0..n and of 4..n + 4",
        8,
        f"for r in 0..3:\n  for i in 0..size of 8:\n    {_value('a', 'i')}\n    s <- add(s, va) over i\n  for k in 4..size + 4 of 12:\n    {_value('b', 'k')}\n    t <- add(t, vb) over k\n  f32 z = load Z[r]\n  u = s + t\n  w = u * z\n  O[r] = w",
    ),
    (
        "the two sides of a square of n",
        6,
        f"for i in 0..size of 6:\n  for j in 0..i + 1 of 6:\n    {_value('a', '6 * i + j')}\n    s <- add(s, va) over j\n  for k in i + 1..size of 6:\n    {_value('b', '6 * i + k')}\n    t <- add(t, vb) over k\n  w = s * t\n  O[i] = w",
    ),
    (
        "maxima of 0..n and of 0..n + 1",
        7,
        f"for r in 0..3:\n  for i in 0..size of 8:\n    {_value('a', 'i')}\n    s <- maximum(s, va) over i\n  for k in 0..size + 1 of 8:\n    {_value('b', 'k')}\n    t <- maximum(t, vb) over k\n  f32 z = load Z[r]\n  u = s + t\n  w = u * z\n  O[r] = w",
    ),
]


def given():
    """`(set, name, level, text)` of every kernel: `level` says whether kernel fusion or the normal form reads it."""
    for path in sorted(test_forms.CASES.glob("*.loop")):
        for number, section in enumerate(test_forms._sections(path)[:-1], 1):
            for level in section.levels:
                yield "forms", f"{path.stem}/{number}", level, section.text
    for held in test_settles._cases():
        yield "settles", held.id, "body", held.values[0]
    for path in sorted(test_answers.ANSWERS.glob("*.loop")):
        for held in test_answers._kernels(path.stem):
            text = held.values[0]
            if text.count("{part}\n") == 3:
                text = both_orders(text)[0]
            yield "answers", held.id, "body", text.replace("{part}\n", "")
    for seed in range(120):
        yield "answers", f"kernel seed {seed}", "body", Made.kernel(seed)
    for seed in range(400):
        yield "answers", f"test seed {seed}", "body", Made.test(seed)


def ranged(text):
    """Whether a loop of `text` walks a range that is not numbers: it reads a coordinate around it."""
    return any(re.search(r"[a-zA-Z_]", held["start"] + held["end"]) for held in _RANGED.finditer(text))


def made(text):
    """`(how, bound, text)` of each kernel made of `text`."""
    loops = list(_LOOP.finditer(text))
    sets = [(f"loop {at}", [held]) for at, held in enumerate(loops, 1)]
    counts = Counter(held["extent"] for held in loops)
    sets += [(f"loops of {extent}", [held for held in loops if held["extent"] == extent]) for extent in counts if counts[extent] > 1]
    for named, taken in sets:
        bound = taken[0]["extent"]
        for how, spelled in (("bounded", f"{SIZE} of {bound}"), ("extent", SIZE)):
            out, at = [], 0
            for held in taken:
                out += [text[at : held.start()], held["head"], spelled, held["tail"]]
                at = held.end()
            yield f"{named} {how}", int(bound), "".join(out) + text[at:]


def at_size(text, size):
    """`text` with the name the number `size`."""
    return re.sub(rf"\b{SIZE}\b", str(size), text)
