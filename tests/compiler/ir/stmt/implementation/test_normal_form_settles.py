"""Every valid body has a normal form: formed without an error, final, and with the values of the body as written.

The cases under ``settles/`` are bodies the normal form was seen to refuse, crash on or leave not final, and whose form
nobody has decided, so they are no case of the forms set (``tests/compiler/forms/``). Each is a few lines of prose, then
``# body`` and one body. Whatever form the body takes, it owes these three things. A header ``# body xfail: <reason>``
is a strict expected failure under the forms set's rule for marks: never added to make a red node green, and taken off
in the PR that makes the node pass."""

from __future__ import annotations

import itertools
import re
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from emmy.compiler.ir.stmt import Cond, Load, Loop, parse_body
from tests.compiler.helpers import afresh, one_form

CASES = Path(__file__).parent / "settles"

_HEADER = re.compile(r"^# body(?: xfail: (?P<why>.+))?$", re.MULTILINE)


def _cases():
    for path in sorted(CASES.glob("*.loop")):
        text = path.read_text()
        (header,) = _HEADER.finditer(text)
        marks = (pytest.mark.xfail(reason=header["why"], strict=True),) if header["why"] else ()
        yield pytest.param(text[header.end() :].strip("\n"), marks=marks, id=path.stem)


def _reads(body, at: dict[str, int], found: dict[str, set[tuple[int, ...]]]) -> dict[str, set[tuple[int, ...]]]:
    """Every place ``body`` loads, each buffer's, walking each loop over its own range at the values around it, which
    stays inside the loop's extent."""
    for stmt in body:
        if isinstance(stmt, Loop):
            start, end, step = (int(bound.eval(at)) for bound in stmt.walk())
            assert 0 <= start and end <= stmt.axis.extent.as_static(), f"the case's {stmt.axis.name} walks past its extent"
            for value in range(start, end, step):
                _reads(stmt.body, {**at, stmt.axis.name: value}, found)
        elif isinstance(stmt, Cond):
            _reads(stmt.body, at, found)
            _reads(stmt.else_body, at, found)
        elif isinstance(stmt, Load):
            found.setdefault(stmt.input, set()).add(tuple(int(index.eval(at)) for index in stmt.index))
    return found


def _stored(op: LoopOp, inputs: dict[str, np.ndarray], shapes: dict[str, tuple[int, ...]]) -> dict[str, np.ndarray]:
    got = execute_loop_op_cpp(op, {name: inputs[name] for name in op.inputs}, {name: shapes[name] for name in op.outputs})
    return dict(zip(op.outputs, got if isinstance(got, tuple) else (got,), strict=True))


@pytest.mark.parametrize("given", list(_cases()))
def test_a_valid_body_has_one_final_form_with_its_values(given: str) -> None:
    """The body takes a form that formed again is itself, and that stores what the body as written stores."""
    form = str(afresh(given))
    assert one_form(form), f"the form is not final; formed again it is:\n{afresh(form)}\nformed first:\n{form}"
    with mock.patch.object(LoopOp, "_formed", staticmethod(lambda body: body)):
        source = LoopOp(body=parse_body(given))
    reads = _reads(source.body, {}, {})
    assert all(min(itertools.chain(*places)) >= 0 for places in reads.values()), "the case reads a buffer below 0"
    rng = np.random.default_rng(0)
    # Every buffer the body loads has a shape, also one a loop of no trip never reads: the cells its loads read at its
    # largest rank, and one cell along a position none of them reads. A load of fewer positions reads the buffer
    # flat, as the host runner renders it, so the first dimension grows until it holds that place too.
    ranks: dict[str, int] = {}
    for load in source.body.iter_of_type(Load):
        ranks[load.input] = max(ranks.get(load.input, 0), len(load.index))
    shape: dict[str, tuple[int, ...]] = {}
    for name, rank in ranks.items():
        places = reads.get(name, set())
        dims = np.max([*(place for place in places if len(place) == rank), (0,) * rank], axis=0) + 1
        assert all(len(place) in (1, rank) for place in places), f"{name} is read at ranks the host runner cannot hold"
        flat = max((place[0] + 1 for place in places if len(place) < rank), default=0)
        dims[0] = max(dims[0], -(-flat // int(np.prod(dims[1:]))))
        shape[name] = tuple(int(dim) for dim in dims)
    inputs = {name: rng.standard_normal(dims).astype(np.float32) for name, dims in shape.items()}
    # The same inputs with some cells infinite, either sign: a maximum or a minimum the two readings start apart shows
    # there. An infinity is compared exactly, and NaN with NaN.
    infinite = {name: np.where(rng.random(x.shape) < 0.3, np.sign(rng.random(x.shape) - 0.5) * np.inf, x) for name, x in inputs.items()}
    shapes = source._infer_write_shapes()
    for given_inputs in (inputs, {name: x.astype(np.float32) for name, x in infinite.items()}):
        want, got = _stored(source, given_inputs, shapes), _stored(LoopOp(body=parse_body(form)), given_inputs, shapes)
        assert want.keys() == got.keys()
        for name, values in want.items():
            np.testing.assert_allclose(got[name], values, rtol=1e-5, atol=1e-5, err_msg=f"{name} differs; the form:\n{form}")
