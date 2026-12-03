"""The integer polyhedron as Python reads it: what a condition says, whatever way it is spelled. The type and its
incremental normal form are tested in the ``emmy-ir`` crate; this is the binding the lowering passes call."""

from __future__ import annotations

from emmy.compiler.ir.expression import IntegerPolyhedron, parse


def test_a_condition_is_its_affine_comparisons_and_the_tests_that_are_none() -> None:
    held, rest = IntegerPolyhedron.of(parse("s + 2 == i && j < s + 2 && x > 0.5 && 0 <= j"), {"s", "i", "j"})

    assert [str(conjunct) for conjunct in rest] == ["x > 0.5"]
    assert not held.is_empty
    assert tuple(map(str, held.range_of("i", {"s"}))) == ("s + 2", "s + 3")
    assert tuple(map(str, held.range_of("j", {"s"}))) == ("0", "s + 2")
    assert held.pinned_to("s") == [("i", 2)]
    assert held.implies(parse("j < i")) and not held.implies(parse("j < s"))


def test_two_bounds_that_cross_leave_no_point() -> None:
    assert IntegerPolyhedron.of(parse("i < s && s < i"), {"s", "i"})[0].is_empty


def test_a_test_of_a_name_that_is_no_coordinate_is_no_constraint() -> None:
    # ``k`` and ``y`` are loaded, so they may be floats: ``y <= k < y + 1`` holds at ``k = y + 0.5``.
    held, rest = IntegerPolyhedron.of(parse("k < y + 1 && y <= k && i < 4"), {"i"})

    assert [str(conjunct) for conjunct in rest] == ["k < y + 1", "y <= k"]
    assert held.pinned_to("y") == [] and not held.implies(parse("y == k"))
    assert tuple(map(str, held.range_of("i", set()))) == ("None", "4")
