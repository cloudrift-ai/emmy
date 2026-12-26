"""Lean's table of a kernel is the table of ``unroll.py``: the proof and the test mean one thing by "one computation".

The program ``check`` of ``proofs/`` reads a kernel and prints its ``table`` as ``proofs/NormalForm/Meaning.lean`` defines
it. ``lean_kernel.py`` writes the kernel and spells the terms of both sides one way, and the two are compared cell by
cell. It is held on every seed of the layer and on a few respellings of each.

One law is accounted for, and no other. The proof leaves out that a ``maximum`` of one operand is that operand. So where a
term holds such a maximum, the program also prints the term by that law, and that one is compared. A term that holds none
is compared as ``table`` gives it.

The two tables also differ on an operation on literals whose value is no rational number: ``exp(1.0)`` is the ``f32`` it
computes in ``unroll.py`` and stays ``exp(1)`` in Lean. No seed and no respelling holds one.

The tests skip where the program is not built. ``lake build check`` in ``proofs/`` builds it, after ``make proofs``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from random import Random

import pytest

from emmy.compiler.ir.stmt import Body, parse_body
from tests.compiler.forms.lean_kernel import NoLeanWord, has_maximum_of_one, lean_kernel, of_lean, of_python
from tests.compiler.forms.respell import expressions, loops, reductions
from tests.compiler.forms.unroll import table

PROOFS = Path(__file__).parents[3] / "proofs"
PROGRAM = PROOFS / ".lake/build/bin/check"

SEEDS = {path.stem: parse_body(path.read_text().split("# body\n")[1]) for path in sorted((Path(__file__).parent / "layer").glob("*.loop"))}
RESPELLERS = [*expressions.RESPELLERS, *loops.RESPELLERS, *reductions.RESPELLERS]

#: The chains of respellers each seed is taken through, by seed number. The table of the MLP takes seconds.
CHAINS = [pytest.param(seed, number, id=f"{seed}-{number}") for seed in SEEDS for number in range(1 if seed == "gated_mlp" else 3)]

# One worker holds these tests, so the program is brought up to date once.
pytestmark = pytest.mark.xdist_group("lean")


@pytest.fixture(scope="session")
def program() -> Path:
    lake = shutil.which("lake")
    if lake is None:
        pytest.skip("Lean is not installed: no lake on PATH")
    if not PROGRAM.exists():
        pytest.skip("the program that prints Lean's table is not built: `lake build check` in proofs/")
    built = subprocess.run([lake, "build", "check"], cwd=PROOFS, capture_output=True, text=True)
    assert built.returncode == 0, built.stdout + built.stderr
    return PROGRAM


def _asked(program: Path, kernel: str) -> subprocess.CompletedProcess:
    return subprocess.run([program], input=kernel, capture_output=True, text=True)


def _hold(program: Path, body: Body) -> None:
    kernel, buffers = lean_kernel(body)
    answer = _asked(program, json.dumps(kernel))
    assert answer.returncode == 0, f"{answer.stderr}\n{body}"
    lean = {}
    for record in map(json.loads, answer.stdout.splitlines()):
        assert ("joined" in record) == has_maximum_of_one(record["term"]), record
        cell = buffers[record["cell"]["buffer"]], tuple(record["cell"]["place"])
        lean[cell] = of_lean(record.get("joined", record["term"]), buffers)
    python = {cell: of_python(term) for cell, term in table(body).items()}
    assert lean.keys() == python.keys(), body
    for cell, term in python.items():
        assert lean[cell] == term, f"{cell} of\n{body}"


@pytest.mark.parametrize("seed", SEEDS)
def test_a_seed_has_one_table(program: Path, seed: str) -> None:
    _hold(program, SEEDS[seed])


@pytest.mark.parametrize(("seed", "number"), CHAINS)
def test_a_respelled_seed_has_one_table(program: Path, seed: str, number: int) -> None:
    """Six respellers that apply, one after the other. A step to a kernel Lean has no word for is not taken."""
    rng, respelled, steps = Random(number), SEEDS[seed], 0
    for respeller in rng.sample(RESPELLERS, k=len(RESPELLERS)):
        if steps == 6:
            break
        given = respeller(respelled, rng)
        if given is None:
            continue
        try:
            lean_kernel(given)
        except NoLeanWord:
            continue
        respelled, steps = given, steps + 1
    assert steps == 6
    _hold(program, respelled)


_ROW = "for i in 0..2:\n  for k in 0..{end}:\n    f32 x = load X[i, k]\n{folds}  out[i] = s"

#: What ``table`` reads and the Lean opset has no word for.
REFUSED = {
    "an infinity": ("f32 x = load X[0]\ny = maximum(x, -inf)\nout[0] = y", "is no infinity"),
    "a loop of no trip": (_ROW.format(end="i of 2", folds="    s <- add(s, x) over k\n"), "takes no trip"),
    "a reduction by two statements": (_ROW.format(end="2", folds="    s <- add(s, x) over k\n" * 2), "goes on with a reduction"),
}


@pytest.mark.parametrize(("given", "why"), REFUSED.values(), ids=REFUSED)
def test_a_kernel_lean_has_no_word_for_is_refused(given: str, why: str) -> None:
    body = parse_body(given)
    assert table(body)
    with pytest.raises(NoLeanWord, match=why):
        lean_kernel(body)


def test_the_program_says_what_it_cannot_take(program: Path) -> None:
    kernel, _ = lean_kernel(SEEDS["residual"])
    # An output with a row more than the kernel stores.
    kernel["outputs"][0][1][0] += 1
    answer = _asked(program, json.dumps(kernel))
    assert (answer.returncode, answer.stdout) == (1, "") and "not well formed" in answer.stderr
    answer = _asked(program, '{"inputs": []}')
    assert (answer.returncode, answer.stdout) == (1, "") and "cannot be read" in answer.stderr
