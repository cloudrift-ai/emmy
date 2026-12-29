"""A kernel and its normal form give one answer: the kernels under ``answers/``, and kernels made from seeds.

Each file under ``answers/`` is one list of kernels: written to break a rule of the normal form, or found by a random
search that the form was wrong on. Lines of prose say what the list holds, then each kernel stands under a header
line, ``# kernel`` or ``# kernel: <name>``, with lines of prose of its own under the header where it has any. A kernel
with ``{part}`` lines is several spellings: the parts between the marks, in other orders.

A node runs a kernel as it is given and in its normal form (``kernels.py``): the normal form stores what the kernel
stores, reads no buffer outside what the kernel reads, and is the same computation formed again. No form is stored here: a form somebody decided
is a case of ``test_forms.py``.
"""

from __future__ import annotations

import re
from itertools import permutations
from pathlib import Path

import pytest

from emmy.compiler.ir.stmt import normalize_body, optimize_body, parse_body
from tests.compiler.forms.kernels import Made, Run, both_orders, checked
from tests.compiler.helpers import afresh, same_computation

ANSWERS = Path(__file__).parent / "answers"

_HEADER = re.compile(r"# kernel(?:: (?P<name>.+))?")
_replayed: set[str] = set()


def _kernels(*lists: str) -> list:
    """A node for each kernel of the files ``lists``, by its file, its number in the file and its name."""
    nodes = []
    for held in lists:
        _replayed.add(held)
        chunks = re.split(r"^(?=# kernel(?:: .*)?$)", (ANSWERS / f"{held}.loop").read_text(), flags=re.MULTILINE)[1:]
        for number, chunk in enumerate(chunks, 1):
            header, *lines = chunk.rstrip("\n").split("\n")
            name = _HEADER.fullmatch(header)["name"]
            text = "\n".join(line for line in lines if not line.startswith("#"))
            nodes.append(pytest.param(text, id=f"{held}/{number}: {name}" if name else f"{held}/{number}"))
    return nodes


def _final(given: str) -> str:
    """The normal form of ``given``, checked, and held to itself where it is formed again from its text."""
    normal = checked(given)
    assert str(afresh(normal)) == normal, given
    return normal


def _near(want: dict, got: dict) -> bool:
    return want.keys() == got.keys() and all(abs(value - got[cell]) <= 1e-4 * max(abs(value), 1.0) for cell, value in want.items())


@pytest.mark.parametrize("seed", range(120))
def test_a_kernel_and_its_normal_form_give_one_answer(seed: int) -> None:
    checked(Made.kernel(seed))


def test_the_kernels_made_hold_chains_choices_and_reductions() -> None:
    """What the seeds above run is worth running: they walk a state (``S``) from row to row, choose and take maxima."""
    spelled = [Made.kernel(seed) for seed in range(120)]
    for part in ("load S[", " = select:", " <- maximum("):
        assert any(part in text for text in spelled), part


@pytest.mark.parametrize("kernel", _kernels("reviewed"))
def test_the_reviewed_kernels_give_one_answer(kernel: str) -> None:
    checked(kernel)


@pytest.mark.parametrize("kernel", _kernels("two_updates"))
def test_two_updates_of_one_fold_give_one_answer_in_either_order(kernel: str) -> None:
    """With its two parts in either order, the kernel computes what it says, in a form that is final."""
    for given in both_orders(kernel):
        _final(given)


@pytest.mark.parametrize("seed", range(400))
def test_a_test_of_sums_quotients_and_remainders_holds_where_it_held(seed: int) -> None:
    checked(Made.test(seed))


@pytest.mark.parametrize("kernel", _kernels("folded_by_a_loop_and_beside_it"))
def test_a_fold_updated_by_a_loop_and_beside_it_gives_one_answer(kernel: str) -> None:
    """The same, for a kernel with two parts and for one with none."""
    for given in both_orders(kernel) if "{part}" in kernel else (kernel,):
        _final(given)


@pytest.mark.parametrize("kernel", _kernels("commuting_runs"))
def test_a_run_of_commuting_updates_is_one_computation_in_any_order(kernel: str) -> None:
    """With its parts in any order, the kernel computes what it says, and every order is one computation."""
    head, *parts, tail = kernel.split("{part}\n")
    first, *others = (parse_body(_final(f"{head}{''.join(order)}{tail}")) for order in permutations(parts))
    for other in others:
        assert same_computation(first, other), f"{first}\n\n{other}"


@pytest.mark.parametrize("kernel", _kernels("reads_of_a_running_sum"))
def test_two_reads_of_a_running_sum_are_two_values(kernel: str) -> None:
    """The normal form of the kernel, and the kernel after the optimizing steps alone, store what it stores."""
    given = parse_body(kernel)
    want = Run(given).stored
    for step, form in (("normal", normalize_body(given)), ("optimized", optimize_body(given))):
        got = Run(form).stored
        assert _near(want, got), f"{step}: {want}, {got}\n\n{form}"


@pytest.mark.parametrize("kernel", _kernels("quotients_in_a_test"))
def test_a_quotient_in_a_test_floors_at_a_number(kernel: str) -> None:
    """The kernel after the optimizing steps alone stores the very numbers it stores: its tests compare integers."""
    checked(kernel)
    optimized = optimize_body(parse_body(kernel))
    want, got = Run(parse_body(kernel)).stored, Run(optimized).stored
    assert want.keys() == got.keys() and all(value == got[cell] for cell, value in want.items()), f"{want}, {got}\n\n{optimized}"


@pytest.mark.parametrize("kernel", _kernels("started_and_continued", "loops_of_one_reduction"))
def test_a_loop_starts_its_sums_or_goes_on_with_them(kernel: str) -> None:
    checked(kernel)


@pytest.mark.parametrize(
    "kernel", _kernels("read_under_demand", "one_trip_under_a_range", "way_waits_on_a_loop_inside", "both_ways_outer_first")
)
def test_the_two_ways_of_a_reduction_are_read_as_the_round_leaves_them(kernel: str) -> None:
    checked(kernel)


@pytest.mark.parametrize("kernel", _kernels("moved_by_an_inner_axis"))
def test_a_range_moves_by_no_inner_axis(kernel: str) -> None:
    checked(kernel)


@pytest.mark.parametrize("kernel", _kernels("parameter_reads_an_axis"))
def test_no_parameter_reads_the_axis_of_a_loop_of_its_subroutine(kernel: str) -> None:
    checked(kernel)


@pytest.mark.parametrize("kernel", _kernels("loop_given_in_parts", "sum_given_in_parts"))
def test_the_parts_of_a_loop_or_a_sum_give_one_answer(kernel: str) -> None:
    _final(kernel)


def test_every_list_is_replayed() -> None:
    assert _replayed == {path.stem for path in ANSWERS.glob("*.loop")}
