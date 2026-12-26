"""The respellers of loops (``respell/loops.py``) keep what a kernel computes: the respelled kernel has the given
kernel's table.

Whether the normal form gives the two one form is no question of this file."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from random import Random

import pytest

from emmy.compiler.ir.stmt import Body, parse_body
from tests.compiler.forms.kernels import checked
from tests.compiler.forms.respell.loops import RESPELLERS, Respeller
from tests.compiler.forms.unroll import table

LAYER = {path.stem: parse_body(path.read_text().split("# body\n")[1]) for path in sorted((Path(__file__).parent / "layer").glob("*.loop"))}

RNG_SEEDS = range(4)

_APPLIES = [
    pytest.param(respell, seed, id=f"{respell.__name__}-{seed}")
    for respell in RESPELLERS
    for seed, body in LAYER.items()
    if respell(body, Random(0)) is not None
]


@cache
def _table(seed: str) -> dict:
    return table(LAYER[seed])


def _hold(respelled: Body, seed: str) -> None:
    assert parse_body(str(respelled)) == respelled, f"its text is another kernel\n{respelled}"
    assert table(respelled) == _table(seed), f"it computes something else\n{respelled}"


@pytest.mark.parametrize("respell", RESPELLERS, ids=lambda respell: respell.__name__)
def test_a_respeller_applies_to_a_seed(respell: Respeller) -> None:
    assert any(respell in param.values for param in _APPLIES)


@pytest.mark.parametrize(("respell", "seed"), _APPLIES)
def test_a_respelled_seed_keeps_its_table(respell: Respeller, seed: str) -> None:
    spellings = [{str(spelled): spelled for spelled in (respell(LAYER[seed], Random(number)) for number in RNG_SEEDS)} for _ in range(2)]
    assert spellings[0] == spellings[1], "one seed number gives one spelling"
    for respelled in spellings[0].values():
        assert respelled != LAYER[seed]
        _hold(respelled, seed)


@pytest.mark.parametrize(("respell", "seed"), _APPLIES)
def test_a_respelled_seed_and_its_normal_form_give_one_answer(respell: Respeller, seed: str) -> None:
    checked(str(respell(LAYER[seed], Random(0))))


@pytest.mark.parametrize("seed", LAYER)
def test_a_chain_of_respellers_keeps_the_table(seed: str) -> None:
    """A respeller takes what the others write, where two loops side by side store and a name stands in two loops."""
    for number in RNG_SEEDS:
        rng, respelled = Random(number), LAYER[seed]
        for _ in range(6):
            respelled = rng.choice(RESPELLERS)(respelled, rng) or respelled
        _hold(respelled, seed)
