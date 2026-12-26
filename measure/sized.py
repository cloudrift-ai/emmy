"""Kernels with a loop whose range is not its extent: those of the form, settle and answer tests, and more made of them.

`given()` yields every kernel of the three sets, `made(text)` the kernels one of them gives with the size of a loop a
name: each loop in turn, and all the loops of one extent together, the name bound by the old number (`0..size of 8`) or
the extent itself (`0..size`), which is how a real kernel spells a length known only when it runs."""

import re
from collections import Counter

from tests.compiler.forms import test_answers, test_forms, test_settles
from tests.compiler.forms.kernels import Made, both_orders

SIZE = "size"
_LOOP = re.compile(r"^(?P<head> *for \w+ in 0\.\.)(?P<extent>\d+)(?P<tail>(?: seed=false)?:)$", re.MULTILINE)
_RANGED = re.compile(r"^ *for \w+ in (?P<start>.+?)\.\.(?P<end>[^:]*?)(?: of (?P<extent>[^:]+?))?(?: seed=false)?:$", re.MULTILINE)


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
