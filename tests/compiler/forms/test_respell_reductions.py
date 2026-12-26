"""The respellers of reductions (``respell/reductions.py``) change how a kernel is spelled and keep what it computes.

Each is held to the table of the kernel it is given, over every seed under ``layer/`` it applies to. Whether the normal
form gives the two spellings one form is no question of this file."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from random import Random

import pytest

from emmy.compiler.ir.stmt import Body, parse_body
from tests.compiler.forms.kernels import checked
from tests.compiler.forms.respell import reductions
from tests.compiler.forms.respell.reductions import RESPELLERS
from tests.compiler.forms.unroll import table

LAYER = Path(__file__).parent / "layer"

#: The seeds that reduce, and those of them with a reduction that no range bounds.
REDUCING = {"attention", "attention_scores", "gated_mlp", "linear", "masked_softmax", "rmsnorm", "weighted_sum"}
WHOLE = REDUCING - {"masked_softmax", "weighted_sum"}
SCALED = {"attention", "attention_scores", "rmsnorm"}

#: The seeds each respeller applies to. One that undoes another needs a kernel no seed is: a second entry names the
#: respellers that make one of a seed.
APPLIES: dict[str, tuple[set[str], tuple[str, ...]]] = {
    "unroll_a_reduction": (WHOLE, ()),
    "peel_first_trips": (REDUCING, ()),
    "split_a_reduction": (REDUCING, ()),
    "walk_a_reduction_backwards": (REDUCING, ()),
    "start_a_reduction_at_another_trip": (WHOLE, ()),
    "fold_several_trips_at_once": (WHOLE, ()),
    "fold_a_total_over_one_trip": (REDUCING, ()),
    "cut_a_reduction_into_digits": (WHOLE, ()),
    "join_the_digits_of_a_reduction": (WHOLE, ("cut_a_reduction_into_digits",)),
    "swap_the_loops_of_a_reduction": (WHOLE, ("cut_a_reduction_into_digits",)),
    "fold_an_inner_loop_first": (WHOLE, ("cut_a_reduction_into_digits",)),
    "fold_an_inner_loop_at_once": (WHOLE, ("cut_a_reduction_into_digits", "fold_an_inner_loop_first")),
    "put_two_reductions_in_two_loops": (WHOLE, ("fold_several_trips_at_once", "fold_the_parts_of_a_term_apart")),
    "put_two_reductions_in_one_loop": ({"gated_mlp"}, ()),
    "fold_the_parts_of_a_term_apart": (WHOLE, ("fold_several_trips_at_once",)),
    "fold_two_totals_as_one": (WHOLE, ("fold_several_trips_at_once", "fold_the_parts_of_a_term_apart")),
    "move_a_factor_into_a_sum": (SCALED, ()),
    "move_a_factor_out_of_a_sum": (SCALED, ("move_a_factor_into_a_sum",)),
}

#: The seeds whose spellings are run on numbers too, against their normal forms.
CHECKED = {"masked_softmax", "rmsnorm", "weighted_sum"}
#: The seed whose table takes the longest by far. It is held for fewer seed numbers.
LARGEST = "gated_mlp"


@cache
def _seed(name: str) -> Body:
    return parse_body((LAYER / f"{name}.loop").read_text().split("# body\n")[1])


@cache
def _table(name: str) -> dict:
    return table(_seed(name))


def _spelled(respeller: str, seed: str, number: int) -> tuple[Body | None, Body | None]:
    """The kernel ``respeller`` is given for ``seed``, and what it makes of it."""
    rng, given = Random(number), _seed(seed)
    for ahead in APPLIES[respeller][1]:
        given = given and getattr(reductions, ahead)(given, rng)
    return given, given and getattr(reductions, respeller)(given, rng)


def test_the_seeds_each_respeller_applies_to() -> None:
    assert [respeller.__name__ for respeller in RESPELLERS] == list(APPLIES)
    seeds = sorted(path.stem for path in LAYER.glob("*.loop"))
    applied = {name: {seed for seed in seeds if _spelled(name, seed, 0)[1] is not None} for name in APPLIES}
    assert applied == {name: reached for name, (reached, _) in APPLIES.items()}


@pytest.mark.parametrize(("respeller", "seed"), [(name, seed) for name, (seeds, _) in APPLIES.items() for seed in sorted(seeds)])
def test_a_respelling_keeps_the_table(respeller: str, seed: str) -> None:
    for number in range(2 if seed == LARGEST else 3):
        given, respelled = _spelled(respeller, seed, number)
        told = f"{given}\n\n{respelled}"
        assert respelled != given and parse_body(str(respelled)) == respelled, told
        assert respelled == _spelled(respeller, seed, number)[1], "one seed number gives one spelling"
        assert table(respelled) == _table(seed), told
        if seed in CHECKED:
            checked(str(respelled))
