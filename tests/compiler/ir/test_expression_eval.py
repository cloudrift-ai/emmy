"""The Python evaluator of an expression takes every comparison Loop IR spells, over a scalar and over an array."""

from __future__ import annotations

import operator

import numpy as np
import pytest

from emmy.compiler.ir.expression import BinaryExpression, Literal, Var


@pytest.mark.parametrize(
    "op, apply",
    [("<", operator.lt), ("<=", operator.le), (">", operator.gt), (">=", operator.ge), ("==", operator.eq), ("!=", operator.ne)],
)
def test_a_comparison_evaluates_as_numpy_does(op: str, apply) -> None:
    test = BinaryExpression(op, Var("i"), Literal(2, "int"))
    rows = np.arange(5)
    np.testing.assert_array_equal(test.eval({"i": rows}), apply(rows, 2))
    assert test.eval({"i": 3}) == apply(3, 2)
