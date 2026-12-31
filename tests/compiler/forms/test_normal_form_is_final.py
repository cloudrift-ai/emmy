"""A kernel has one normal form, and the form is final.

Normalization repeats its rounds until one leaves the body alone, so a form read back from its text is itself. Written
out and formed again, a kernel is itself: it has one form, whatever it was joined from. No order a hash gives decides
the form, and no size of the program: one computation is one kernel in every process, and at another size the same
kernel with other extents.

The gates hold every kernel a fresh lowering of the repository goldens' traced programs writes. They read no stored
kernel, so they say the same of a golden that waits for a restamp. The default lane holds the RTX 5090's programs to one
final form; the ``goldens`` lane holds every program, and lowers each under five hash seeds and at two sizes. The
realization corpus is held by its stored kernels on the default lane, each written again to its own computation."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest
from emmy.emmy_ir import NotTold, fingerprint

from emmy.compiler.graph import Graph
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.search.golden import GoldenFile
from emmy.compiler.pipeline.search.golden.repository import _RECORDS_DIR, document_of, repository_golden_paths
from emmy.compiler.specialize import specialize_program
from tests.compiler.helpers import afresh, golden_lane, one_form
from tests.compiler.realization import helpers as corpus


def _kernels(program: Graph) -> dict[str, str]:
    """The text of each kernel ``program`` fuses into, by its node."""
    fused = Pipeline.build(LOOP_PASSES).run(program)
    return {node_id: str(node.op.body) for node_id, node in fused.nodes.items() if isinstance(node.op, LoopOp)}


def _programs(every: bool = True) -> dict[str, tuple[Path, int]]:
    """Every traced program the repository goldens store, or those of the files the default lane reads, by its text: the
    first file that holds it, and its index."""
    programs: dict[str, tuple[Path, int]] = {}
    with repository_golden_paths() as paths:
        for path in paths:
            if not every and golden_lane(path):
                continue
            for index, program in enumerate(GoldenFile.load(path).programs):
                programs.setdefault(json.dumps(program, sort_keys=True), (path, index))
    return programs


def _label(path: Path, index: int) -> str:
    name = path.stem if path.parent == _RECORDS_DIR else f"{path.parent.parent.name}/{path.stem}"
    return f"{name}/program-{index}"


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """One node per program: every one where the ``goldens`` marker is selected, else those of the files the default lane
    reads."""
    if "index" not in metafunc.fixturenames:
        return
    selected = "goldens" in (metafunc.config.getoption("-m") or "")
    marks = (pytest.mark.goldens,) if selected else ()
    programs = _programs(every=selected).values()
    metafunc.parametrize(("path", "index"), [pytest.param(*at, id=_label(*at), marks=marks) for at in programs])


@pytest.mark.known_gap(
    "Qwen3.6-35B-A3B-FP8/rtx5090_sm120/program-78",
    reason=(
        "known gap (#1710, roll-not-found): fusion refuses the program: the body written out passes 256 statements "
        "for each and the roll finds no chain (UnfusableStmt, splice_loops); main fuses it"
    ),
)
def test_every_kernel_of_a_golden_program_has_one_final_form(path: Path, index: int) -> None:
    kernels = _kernels(document_of(path).program(index))
    assert kernels
    assert [name for name, text in kernels.items() if not one_form(text)] == []


_LOWER = """
import json, sys
from pathlib import Path
from tests.compiler.forms.test_normal_form_is_final import _kernels, document_of
print(json.dumps(_kernels(document_of(Path(sys.argv[1])).program(int(sys.argv[2])))))
"""


@pytest.mark.goldens
def test_a_golden_program_lowers_alike_under_every_hash_seed(path: Path, index: int) -> None:
    """The program lowers to the same kernels, by their text, in five interpreters with five hash seeds."""
    lowered = []
    for seed in range(1, 6):
        env = {**os.environ, "PYTHONHASHSEED": str(seed)}
        run = subprocess.run([sys.executable, "-c", _LOWER, str(path), str(index)], capture_output=True, text=True, env=env)
        assert run.returncode == 0, run.stderr[-2000:]
        lowered.append(json.loads(run.stdout))
    names = set().union(*lowered)
    assert [name for name in sorted(names) if len({kernels.get(name) for kernels in lowered}) > 1] == []


_NUMBER = re.compile(r"(?<!\w)\d+(?:\.\d+)?(?:e[+-]?\d+)?")
_SUBROUTINE = re.compile(r"\bs_[0-9a-f]{12}\b")


def _sizeless(text: str) -> str:
    """A kernel's text with each number a blank, and each subroutine, which is named by its content and so by its
    extents, named by its place."""
    places: dict[str, str] = {}
    return _NUMBER.sub("#", _SUBROUTINE.sub(lambda name: places.setdefault(name[0], f"s{len(places)}"), text))


def _at_two_sizes():
    """The repository goldens' traced programs at two sizes, each a label and the program twice. A program with
    symbolic dimensions is bound at 13 and at 26 times its hints, which is the size of no tensor: where the tokens are
    as many as a weight's rows, one subroutine can read both. A static one is paired with a program of the same layer
    traced at another width: the two texts differ in their numbers alone, each by one power of two. At another ratio
    the operations may differ with the size: a divisor is its reciprocal only where that is exact."""
    layers: dict[str, list[tuple[str, list[int]]]] = defaultdict(list)
    programs = _programs()
    for text, (path, index) in programs.items():
        program = document_of(path).program(index)
        if hints := program.symbolic_hints():
            yield _label(path, index), *(specialize_program(program, {name: by * hint for name, hint in hints.items()}) for by in (13, 26))
            continue
        numbers = [int(number) for number in re.findall(r"(?<![\w.])\d+(?![\w.])", text)]
        layer = layers[re.sub(r"(?<![\w.])\d+(?![\w.])", "#", text)]
        for other, held in layer:
            # Every number that moves moves one way: a pair that trades one width for another is two shapes.
            moved = {(min(pair), max(pair), pair[0] < pair[1]) for pair in zip(numbers, held, strict=True) if pair[0] != pair[1]}
            ratios = {(large / small if small > 1 else 0, grows) for small, large, grows in moved}
            if len(ratios) == 1 and (ratio := ratios.pop()[0]).is_integer() and ratio and int(ratio).bit_count() == 1:
                yield (
                    f"{_label(path, index)} and {_label(*programs[other])}",
                    program,
                    document_of(programs[other][0]).program(programs[other][1]),
                )
                break
        layer.append((text, numbers))


@pytest.mark.goldens
def test_a_kernel_has_the_same_form_at_two_sizes() -> None:
    """Between two sizes of a program, only the numbers of its kernels move."""
    pairs = list(_at_two_sizes())
    if not pairs:
        raise ValueError("no golden program stands at two sizes")
    moved = []
    for label, small, large in pairs:
        ours, theirs = ({name: _sizeless(text) for name, text in _kernels(program).items()} for program in (small, large))
        moved += [f"{label}: {name}" for name in ours.keys() | theirs.keys() if ours.get(name) != theirs.get(name)]
    assert not moved, f"{len(moved)} kernels of {len(pairs)} programs take another form at another size:\n  " + "\n  ".join(sorted(moved))


#: The statements one run of a fingerprint may take.
_LIMIT = 2_000_000
#: How many stored kernels neither the key nor the run over every cell reads. It only goes down.
_NOT_READ = 33


def _reads(one, other) -> bool | str:
    """Whether two bodies store the same into the same buffers: by the key, else by the run over every cell. Why
    neither tells, where both refuse them."""
    refused = ""
    for cells in ((), ("every",)):
        try:
            return fingerprint(one, _LIMIT, True, *cells) == fingerprint(other, _LIMIT, True, *cells)
        except NotTold as untold:
            refused = str(untold)
    return refused


def test_every_corpus_kernel_is_written_again_to_its_own_computation() -> None:
    """The writer owes no particular body, so a stored kernel written again may be another text; it is the same
    computation. The text is read first: an older file may indent it another way. A kernel neither reading tells is
    counted by the reason, and there are no more of them than there were."""
    wrong, unread = [], Counter()
    for path in corpus.case_files():
        for kernel in GoldenFile.load(path).kernels:
            stored = [(node.get("attrs") or {}).get("body") for node in kernel.loop_ir["nodes"]]
            texts = ["\n".join(body) if isinstance(body, list) else body for body in stored if body is not None]
            assert texts, path.name
            for body in map(parse_body, texts):
                told = _reads(body, afresh(str(body)))
                if isinstance(told, str):
                    unread[told] += 1
                elif not told:
                    wrong.append((path.name, kernel.ref))
    assert wrong == []
    assert unread.total() <= _NOT_READ, dict(unread)
