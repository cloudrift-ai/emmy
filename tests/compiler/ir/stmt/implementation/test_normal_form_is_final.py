"""A kernel has one normal form, and the form is final.

Normalization repeats its rounds until one leaves the body alone, so a form read back from its text is itself. Written
out and formed again, a kernel is itself: it has one form, whatever it was joined from. No order a hash gives decides
the form, and no size of the program: one computation is one kernel in every process, and at another size the same
kernel with other extents.

The gates hold every kernel a fresh lowering of the repository goldens' traced programs writes. They read no stored
kernel, so they say the same of a golden that waits for a restamp. They carry the ``goldens`` marker: every program is
lowered under five hash seeds. The realization corpus, which every change keeps current, is held by its stored kernels
on the default lane."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest

from emmy.compiler.graph import Graph
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import normalize_body, parse_body, written_out
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.search.golden import GoldenFile
from emmy.compiler.pipeline.search.golden.repository import _RECORDS_DIR, document_of, repository_golden_paths
from emmy.compiler.specialize import specialize_program
from tests.compiler.realization import helpers as corpus


def _one_form(text: str) -> bool:
    """Whether ``text`` spells a normal form that is final, and the kernel has no other: read and formed it is
    itself, and so it is written out and formed again."""
    body = normalize_body(parse_body(text))
    whole = written_out(body)
    again = normalize_body(whole)
    return str(body) == str(again) == text and str(written_out(again)) == str(whole)


def _kernels(program: Graph) -> dict[str, str]:
    """The text of each kernel ``program`` fuses into, by its node."""
    fused = Pipeline.build(LOOP_PASSES).run(program)
    return {node_id: str(node.op.body) for node_id, node in fused.nodes.items() if isinstance(node.op, LoopOp)}


def _programs() -> dict[str, tuple[Path, int]]:
    """Every traced program the repository goldens store, by its text: the first file that holds it, and its index."""
    programs: dict[str, tuple[Path, int]] = {}
    with repository_golden_paths() as paths:
        for path in paths:
            for index, program in enumerate(GoldenFile.load(path).programs):
                programs.setdefault(json.dumps(program, sort_keys=True), (path, index))
    return programs


def _label(path: Path, index: int) -> str:
    name = path.stem if path.parent == _RECORDS_DIR else f"{path.parent.parent.name}/{path.stem}"
    return f"{name}/program-{index}"


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """One node per program where the ``goldens`` marker is selected; elsewhere one node the root ``conftest.py``
    skips, so a collection of the default lane reads no golden here."""
    if "index" not in metafunc.fixturenames:
        return
    selected = "goldens" in (metafunc.config.getoption("-m") or "")
    programs = _programs().values() if selected else [(None, None)]
    metafunc.parametrize(("path", "index"), [pytest.param(*at, id=_label(*at) if selected else "every-program") for at in programs])


_LOWER = """
import json, sys
from pathlib import Path
from tests.compiler.ir.stmt.implementation.test_normal_form_is_final import _kernels, document_of
print(json.dumps(_kernels(document_of(Path(sys.argv[1])).program(int(sys.argv[2])))))
"""


@pytest.mark.goldens
def test_every_kernel_of_a_golden_program_has_one_final_form(path: Path, index: int) -> None:
    """The program lowers to the same kernels, by their text, in five interpreters with five hash seeds, and each is
    final and the kernel's one form."""
    lowered = []
    for seed in range(1, 6):
        env = {**os.environ, "PYTHONHASHSEED": str(seed)}
        run = subprocess.run([sys.executable, "-c", _LOWER, str(path), str(index)], capture_output=True, text=True, env=env)
        assert run.returncode == 0, run.stderr[-2000:]
        lowered.append(json.loads(run.stdout))
    kernels = lowered[0]
    assert kernels
    assert [name for name, text in kernels.items() if any(other.get(name) != text for other in lowered[1:])] == []
    assert all(other.keys() == kernels.keys() for other in lowered[1:])
    assert [name for name, text in kernels.items() if not _one_form(text)] == []


_NUMBER = re.compile(r"(?<!\w)\d+(?:\.\d+)?(?:e[+-]?\d+)?")
_SUBROUTINE = re.compile(r"\bs_[0-9a-f]{12}\b")


def _sizeless(text: str) -> str:
    """A kernel's text with each number a blank, and each subroutine, which is named by its content and so by its
    extents, named by its place."""
    places: dict[str, str] = {}
    return _NUMBER.sub("#", _SUBROUTINE.sub(lambda name: places.setdefault(name[0], f"s{len(places)}"), text))


def _at_two_sizes():
    """The repository goldens' traced programs at two sizes, each a label and the program twice. A program with
    symbolic dimensions is bound at twice and at four times its hints. A static one is paired with a program of the
    same layer traced at another width: the two texts differ in their numbers alone, each by one power of two. At
    another ratio the operations may differ with the size: a divisor is its reciprocal only where that is exact."""
    layers: dict[str, list[tuple[str, list[int]]]] = defaultdict(list)
    programs = _programs()
    for text, (path, index) in programs.items():
        program = document_of(path).program(index)
        if hints := program.symbolic_hints():
            yield _label(path, index), *(specialize_program(program, {name: by * hint for name, hint in hints.items()}) for by in (2, 4))
            continue
        numbers = [int(number) for number in re.findall(r"(?<![\w.])\d+(?![\w.])", text)]
        layer = layers[re.sub(r"(?<![\w.])\d+(?![\w.])", "#", text)]
        for other, held in layer:
            moved = {(min(pair), max(pair)) for pair in zip(numbers, held, strict=True) if len(set(pair)) == 2}
            ratios = {large / small if small > 1 else 0 for small, large in moved}
            if len(ratios) == 1 and (ratio := ratios.pop()).is_integer() and ratio and int(ratio).bit_count() == 1:
                yield (
                    f"{_label(path, index)} and {_label(*programs[other])}",
                    program,
                    document_of(programs[other][0]).program(programs[other][1]),
                )
                break
        layer.append((text, numbers))


@pytest.mark.goldens
@pytest.mark.xfail(
    strict=True,
    reason="the normal form reads sizes: at another size many kernels order their statements, operands or parameters another "
    "way, and a few keep another value as a subroutine",
)
def test_a_kernel_has_the_same_form_at_two_sizes() -> None:
    """Between two sizes of a program, only the numbers of its kernels move."""
    pairs = 0
    moved = []
    for label, small, large in _at_two_sizes():
        pairs += 1
        ours, theirs = ({name: _sizeless(text) for name, text in _kernels(program).items()} for program in (small, large))
        moved += [f"{label}: {name}" for name in ours.keys() | theirs.keys() if ours.get(name) != theirs.get(name)]
    assert pairs
    assert not moved, f"{len(moved)} kernels of {pairs} programs take another form at another size:\n  " + "\n  ".join(sorted(moved))


def test_every_corpus_kernel_is_stored_in_its_one_final_form() -> None:
    """The text is read first: an older file may indent it another way."""
    wrong = []
    for path in corpus.case_files():
        for kernel in GoldenFile.load(path).kernels:
            stored = [(node.get("attrs") or {}).get("body") for node in kernel.loop_ir["nodes"]]
            texts = ["\n".join(body) if isinstance(body, list) else body for body in stored if body is not None]
            assert texts, path.name
            wrong += [(path.name, kernel.ref) for text in texts if not _one_form(str(parse_body(text)))]
    assert wrong == []
