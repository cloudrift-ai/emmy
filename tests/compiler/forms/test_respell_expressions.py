"""The respellers of expressions and statements (``respell/expressions.py``) keep the table of a kernel.

Each is held to it on every seed of the layer it applies to. Whether the normal form gives a respelling the form of its
seed is no question of this file."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from pathlib import Path
from random import Random

import pytest

from emmy.compiler.ir.stmt import Body, parse_body
from tests.compiler.forms.kernels import checked
from tests.compiler.forms.respell import expressions as respell
from tests.compiler.forms.unroll import Term, table

SEEDS = {path.stem: parse_body(path.read_text().split("# body\n")[1]) for path in sorted((Path(__file__).parent / "layer").glob("*.loop"))}

#: How many spellings of a seed a respeller is held to. The table of the MLP takes seconds.
SPELLINGS = dict.fromkeys(SEEDS, 5) | {"gated_mlp": 1}

APPLIES = [
    pytest.param(respeller, seed, id=f"{respeller.__name__}-{seed}")
    for respeller in respell.RESPELLERS
    for seed, body in SEEDS.items()
    if respeller(body, Random(0)) is not None
]


@cache
def _table(seed: str) -> dict[tuple[str, tuple[int, ...]], Term]:
    return table(SEEDS[seed])


def test_every_respeller_applies_to_a_seed() -> None:
    assert {node.values[0] for node in APPLIES} == set(respell.RESPELLERS)


@pytest.mark.parametrize(("respeller", "seed"), APPLIES)
def test_a_respelling_of_a_seed_keeps_its_table(respeller: Callable, seed: str) -> None:
    """Another text with the same table, and the same one for the same seed number. The text reads back as the body. The
    normal form of the first respelling stores what the respelling stores."""
    given = SEEDS[seed]
    for number in range(SPELLINGS[seed]):
        respelled = respeller(given, Random(number))
        assert str(respelled) != str(given)
        assert respelled == respeller(given, Random(number)) == parse_body(str(respelled))
        assert table(respelled) == _table(seed), respelled
        if number == 0:
            checked(str(respelled))


@pytest.mark.parametrize("seed", SEEDS)
def test_a_renaming_of_buffers_keeps_the_table_up_to_the_names(seed: str) -> None:
    given = SEEDS[seed]
    respelled, names = respell.rename_buffers(given, Random(0))
    assert not set(names) & set(names.values()) and set(names) == {name for buffers in given.buffers for name in buffers}
    assert {buffer for buffer, _ in table(respelled)} == {names[buffer] for buffer, _ in _table(seed)}
    assert table(respelled.rename_buffers({new: old for old, new in names.items()})) == _table(seed)


def _kernel(value: str, ahead: str = "") -> Body:
    """A kernel that stores ``value`` of the cells ``x``, ``y`` and ``z``, with the statement ``ahead`` before it."""
    loads = "".join(f"  f32 {name} = load {name.upper()}[i]\n" for name in "xyz")
    return parse_body(f"for i in 0..2:\n{loads}{f'  {ahead}\n' if ahead else ''}  v = {value}\n  out[i] = v")


#: What no seed holds: a respeller, a value, and a spelling of the value it gives.
SPELLED = [
    (respell.swap_two_operands, "maximum(x, y)", "maximum(y, x)"),
    (respell.nest_an_operation_the_other_way, "(x + y) + z", "x + (y + z)"),
    (respell.nest_an_operation_the_other_way, "maximum(x, maximum(y, z))", "maximum(maximum(x, y), z)"),
    (respell.move_a_scale_between_a_sum_and_its_terms, "3.0 * (x + y)", "3.0 * x + 3.0 * y"),
    (respell.move_a_scale_between_a_sum_and_its_terms, "3.0 * x - 3.0 * y", "3.0 * (x - y)"),
    (respell.move_a_sign_between_a_sum_and_its_terms, "-(x - y)", "y - x"),
    (respell.move_a_sign_between_a_sum_and_its_terms, "-(x + y)", "-x - y"),
    (respell.move_a_scale_in_a_product, "3.0 * (x * y)", "x * (3.0 * y)"),
    (respell.move_a_scale_in_a_product, "(3.0 * x) * y", "3.0 * (x * y)"),
    (respell.move_a_sign_in_a_product, "-(x * y)", "-x * y"),
    (respell.move_a_sign_in_a_product, "-x * y", "-(x * y)"),
    (respell.write_a_difference_as_a_sum, "x + -y", "x - y"),
    (respell.write_a_sign_as_a_scale, "-1.0 * x", "-x"),
    (respell.write_a_whole_number_with_or_without_a_point, "2.0 * x", "2 * x"),
    (respell.write_a_whole_number_with_or_without_a_point, "2 * x", "2.0 * x"),
    (respell.split_a_value_into_like_terms, "x + x", "2.0 * x"),
]


@pytest.mark.parametrize(("respeller", "given", "other"), SPELLED, ids=lambda value: getattr(value, "__name__", value))
def test_a_respeller_reads_its_law_both_ways(respeller: Callable, given: str, other: str) -> None:
    body = _kernel(given)
    spellings = {respeller(body, Random(number)) for number in range(60)}
    assert _kernel(other) in spellings
    assert all(table(spelling) == table(body) for spelling in spellings)


def test_a_rewrite_reads_through_a_name() -> None:
    """The nesting of a product changes across the name of a part of it, and the name goes where nothing reads it."""
    body = _kernel("p * z", ahead="p = x * y")
    assert respell.nest_an_operation_the_other_way(body, Random(0)) == _kernel("x * (y * z)")


def test_an_infinity_is_never_scaled() -> None:
    body = _kernel("maximum(x, maximum(-inf, -inf))")
    for number in range(60):
        table(respell.split_a_value_into_like_terms(body, Random(number)))
