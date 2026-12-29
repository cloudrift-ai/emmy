"""The computations loop fusion and the writer of the normal form must keep, replayed from the case files under
``cases/``.

Each case is a computation: one or more spellings of it in Loop IR, and the one form every spelling must give. A body is
read as one kernel and takes its normal form; a set of kernels is one kernel per top-level statement, joined by kernel
fusion. Every node asks two things of what was written. That it is the case's computation: it has the key of the
case's form, and a body written from one kernel has that kernel's own fingerprint. And that its text is the form and
final, unless the node is on the list ``texts_not_the_form.txt``: the writer gives the form of a spelling only as its
steps are built, and the list holds the nodes it does not give yet. A node comes off the list in the change that
makes its text the form, and none is added to make a red node green. ``ARCHITECTURE.md`` beside this file owns the
case format and the rule for the marks."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from emmy.emmy_ir import NotTold, clear_memos, fingerprint, fingerprints_alike

from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import Body, Cond, Load, Loop, parse_body, written_out
from emmy.compiler.pipeline import Pipeline
from tests.compiler.helpers import afresh, one_form

CASES = Path(__file__).parent / "cases"
NOT_THE_FORM = Path(__file__).parent / "texts_not_the_form.txt"

#: The statements one run of a fingerprint may take.
_LIMIT = 2_000_000

_log = logging.getLogger(__name__)

_HEADER = re.compile(r"# (?P<levels>body, kernels|body|kernels|form)(?: xfail: (?P<why>.+))?")
_SUBROUTINE = re.compile(r"\bs_[0-9a-f]{12}\b")


@dataclass(frozen=True)
class _Section:
    levels: tuple[str, ...]
    text: str
    xfail: str | None


def _sections(path: Path) -> list[_Section]:
    """The sections of a case file, each a header line and the Loop IR under it. Lines above the first header say what
    the case holds."""
    found: list[_Section] = []
    for chunk in re.split(r"^(?=# (?:body|kernels|form)\b)", path.read_text(), flags=re.MULTILINE)[1:]:
        header, _, text = chunk.partition("\n")
        match = _HEADER.fullmatch(header)
        assert match, f"{path.name}: {header!r} is no header"
        found.append(_Section(tuple(match["levels"].split(", ")), text.rstrip("\n"), match["why"]))
    assert [section.levels for section in found].count(("form",)) == 1 and found[-1].levels == ("form",), path.name
    return found


def _by_place(text: str) -> str:
    """``text`` with each subroutine, named by its content, named by its place."""
    places: dict[str, str] = {}
    return _SUBROUTINE.sub(lambda name: places.setdefault(name[0], f"s{len(places)}"), text)


def _read_shapes(body, axes=None, shapes=None) -> dict[str, tuple[int, ...]]:
    """The shape of each buffer ``body`` loads: one past the largest index it loads at, over its loops' ranges."""
    axes, shapes = axes or {}, {} if shapes is None else shapes
    for stmt in body:
        if isinstance(stmt, Loop):
            _read_shapes(stmt.body, {**axes, stmt.axis.name: stmt.axis.extent.as_static()}, shapes)
        elif isinstance(stmt, Cond):
            _read_shapes(stmt.body, axes, shapes)
            _read_shapes(stmt.else_body, axes, shapes)
        elif isinstance(stmt, Load):
            grid = dict(zip(axes, np.meshgrid(*map(np.arange, axes.values()), indexing="ij"), strict=True))
            dims = tuple(int(np.max(index.eval(grid))) + 1 for index in stmt.index)
            shapes[stmt.input] = tuple(map(max, zip(shapes.get(stmt.input, dims), dims, strict=True)))
    return shapes


def fused(text: str) -> str:
    """The one kernel kernel fusion makes of the kernels ``text`` spells, one per top-level statement. A buffer no kernel
    stores is an input, and one no kernel loads is an output."""
    clear_memos()
    kernels = [LoopOp(body=Body((stmt,))) for stmt in parse_body(text)]
    # A kernel loads inside the subroutines it calls too, so its loads are read off the kernel written out.
    reads = [_read_shapes(written_out(kernel.body)) for kernel in kernels]
    stored: dict[str, tuple[int, ...]] = {}
    for kernel in kernels:
        ((name, shape),) = kernel._infer_write_shapes().items()
        stored[name] = shape
    inputs: dict[str, tuple[int, ...]] = {}
    for read in reads:
        for name, shape in read.items():
            if name not in stored:
                inputs[name] = tuple(map(max, zip(inputs.get(name, shape), shape, strict=True)))
    graph = Graph()
    for name, shape in inputs.items():
        graph.add_node(InputOp(), [], Tensor(name, shape), node_id=name)
    for kernel, read, (name, shape) in zip(kernels, reads, stored.items(), strict=True):
        graph.add_node(kernel, list(read), Tensor(name, shape), node_id=name)
    graph.inputs = list(inputs)
    graph.outputs = [name for name in stored if not any(name in read for read in reads)]
    (kernel,) = [node.op for node in Pipeline.build(["loop/fusion"]).run(graph).nodes.values() if isinstance(node.op, LoopOp)]
    return str(kernel.body)


def _nodes():
    for path in sorted(CASES.glob("*.loop")):
        found = _sections(path)
        for number, section in enumerate(found, 1):
            marks = (pytest.mark.xfail(reason=section.xfail, strict=True),) if section.xfail else ()
            for level in section.levels:
                label = f"{path.stem}/{level}" if level == "form" else f"{path.stem}/{level}-{number}"
                yield pytest.param(level, section.text, found[-1].text, marks=marks, id=label)


def _one_table(one, other, *, named: bool) -> bool:
    """Whether two kernels have one fingerprint, both taken over the same cells: by the names of their buffers
    (``named``), or by their keys, which follow no name.

    A case's kernels are small enough to run whole, and that run is the exact answer, so both are asked over every
    cell under the case's own limit: the caller's choice of cells. The key of the kept cells, which a lookup takes for
    a kernel of more than a few thousand statements, gives one key to kernels that differ, so a case reads it only
    where a run over every cell is longer than the limit."""
    try:
        first, second = (fingerprint(kernel, _LIMIT, named, "every") for kernel in (one, other))
    except NotTold as refused:
        if not str(refused).endswith("a run longer than its limit of statements"):
            raise
        _log.info("asked as a lookup asks: %s", refused)
        first, second = fingerprints_alike([one, other], _LIMIT, named)
    return first == second


@pytest.mark.parametrize(("level", "given", "form"), list(_nodes()))
def test_a_case_gives_its_one_final_form(level: str, given: str, form: str, request) -> None:
    """Every node holds what was written to the computation of the case; its text to the case's form, and that form
    final, unless the node is listed as one the writer does not give yet."""
    stored = parse_body(form)
    if level == "kernels":
        got = parse_body(fused(given))
    else:
        got = afresh(given)
        assert _one_table(got, parse_body(given), named=True), f"the writer changed what it stores:\n{got}"
    assert _one_table(got, stored, named=False), f"the spelling is not the computation of the form; written, it is:\n{got}"
    is_the_form = _by_place(str(got)) == _by_place(str(stored)) and one_form(str(got))
    listed = request.node.callspec.id in NOT_THE_FORM.read_text().split()
    if request.node.get_closest_marker("xfail"):
        assert is_the_form, f"the spelling gives:\n{got}"
    assert is_the_form != listed, f"the text is {'the form: take the node off the list' if listed else 'not the form'}:\n{got}"
