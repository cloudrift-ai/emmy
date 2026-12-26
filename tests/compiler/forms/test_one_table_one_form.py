"""One table, one form: kernels that compute the same thing have the same normal form.

``unroll.py`` says what a kernel computes, its table, and what its normal form is. For a kernel ``K``:

- **right answer**: ``table(form(K)) == table(K)``;
- **final**: ``form(form(K)) == form(K)``;
- **one form**: two kernels with one table have one ``form``.

Two random kernels almost never share a table, so the kernels come from two sources. A chain of respellers (``respell/``)
writes a part of a transformer layer (``layer/``) in other ways, step by step; each step is held to the form of the step
ahead of it, so a failure names the one respeller that made it. And the enumeration (``enumerate.py``) lists every small
kernel, which this file groups by table.

The claim does not hold yet. The gaps found are findings with a list of their own, and none is marked here as an expected
failure. The suite runs the respellers no gap was met through, and the small sizes with the known gaps set aside
(``gaps.py``). :func:`test_wide` runs everything and says how often it met each gap. It is for another machine than a
laptop, and is asked for by ``FORMS_WIDE``, for example ``FORMS_WIDE="chains=40 steps=10 size=6 workers=16"``.
"""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from functools import cache
from hashlib import blake2b
from itertools import batched
from multiprocessing import get_context
from pathlib import Path
from random import Random
from time import monotonic

import pytest

from emmy.compiler.ir.stmt import Body, parse_body
from tests.compiler.forms.enumerate import kernels
from tests.compiler.forms.gaps import Refused, formed, law_of, loses_a_start, smallest, told_apart_by
from tests.compiler.forms.respell import expressions, loops, reductions
from tests.compiler.forms.unroll import Applied, OutsideOpset, Term, form, table

SEEDS = {path.stem: parse_body(path.read_text().split("# body\n")[1]) for path in sorted((Path(__file__).parent / "layer").glob("*.loop"))}

Respeller = Callable[[Body, Random], Body | None]
RESPELLERS: dict[str, Respeller] = {
    respell.__name__: respell for family in (loops, reductions, expressions) for respell in family.RESPELLERS
}


def _keeps(respelled: Body, want: dict) -> bool:
    try:
        return table(respelled) == want
    except OutsideOpset:
        return False


def _where_it_keeps_the_table(respell: Respeller) -> Respeller:
    def respelled(body: Body, rng: Random) -> Body | None:
        other = respell(body, rng)
        return other if other is not None and _keeps(other, table(body)) else None

    return respelled


#: Two respellers make another kernel in a corner. One takes ``1 * (2.0 * s - m)`` for a scale of ``s`` alone. The other
#: writes ``x`` as ``2.0 * x - x``, which is no number where ``x`` is the maximum of no trips.
RESPELLERS |= {
    respell.__name__: _where_it_keeps_the_table(respell)
    for respell in (reductions.move_a_factor_into_a_sum, expressions.split_a_value_into_like_terms)
}

#: The respellers a gap was met through. They run in :func:`test_wide` alone.
MEETS_A_GAP = {
    "cut_a_loop_into_digits",
    "cut_a_reduction_into_digits",
    "join_two_nested_loops",
    "split_a_loop_in_two",
    "give_the_stores_of_a_loop_two_loops",
    "run_a_loop_backwards",
    "run_a_reduction_backwards",
    "unroll_a_reduction",
    "peel_first_trips",
    "split_a_reduction",
    "walk_a_reduction_backwards",
    "start_a_reduction_at_another_trip",
    "fold_several_trips_at_once",
    "fold_an_inner_loop_first",
    "fold_an_inner_loop_at_once",
    "fold_a_total_over_one_trip",
    "swap_the_loops_of_a_reduction",
    "fold_the_parts_of_a_term_apart",
    "move_a_factor_into_a_sum",
    "move_a_factor_out_of_a_sum",
    "nest_an_operation_the_other_way",
    "move_a_scale_in_a_product",
    "write_a_whole_number_with_or_without_a_point",
    "move_a_statement",
}


# --- the checks ------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Failure:
    """A check that does not hold, on one kernel or on two of one table."""

    check: str
    #: What is known to make it fail, or ``None`` for a new cause.
    cause: str | None
    given: str
    other: str = ""
    #: The respellers that lead from a seed to ``other``, the last one from ``given``.
    chain: tuple[str, ...] = ()
    seed: str = ""

    def __str__(self) -> str:
        given, other = parse_body(self.given), self.other and parse_body(self.other)
        parts = [f"{self.check}: {self.cause or 'a new cause'}", f"given\n{given}"]
        if other:
            parts.append(f"other\n{other}")
        parts.append("table\n" + "\n".join(f"{buffer}{[*place]} = {_short(term)}" for (buffer, place), term in [*table(given).items()][:6]))
        parts += [f"form of {name}\n{_form(kernel)}" for name, kernel in (("given", given), ("other", other)) if kernel]
        if self.chain:
            parts.append(f"chain from {self.seed}: {', '.join(self.chain)}")
        return "\n\n".join(parts)


def _short(term: Term) -> str:
    """``term`` as text. Its operations share their operands, so a text of all of it may have no end."""

    @cache
    def size(term: Term) -> int:
        return 1 + sum(size(operand) for atom in term.atoms if isinstance(atom, Applied) for operand in atom.operands)

    return str(term) if size(term) < 60 else f"a term of {size(term)} operations"


def _form(kernel: Body) -> str:
    try:
        return formed(kernel)
    except Refused as error:
        return str(error)


def alone(kernel: Body, want: dict) -> Failure | None:
    """What fails of a kernel by itself: its form has its table, ``want``, and is final."""
    try:
        text = formed(kernel)
    except Refused as error:
        return Failure("no form", str(error), str(kernel))
    normal = parse_body(text)
    if (again := formed(normal)) != text:
        # The form of the form has a form of its own, and that is the first one.
        return Failure("final", "two forms in turn" if formed(parse_body(again)) == text else None, str(kernel))
    try:
        if table(normal) == want:
            return None
    except OutsideOpset:
        cause = "a recurrence" if " = call " in text else "a lost start" if loses_a_start(normal) else None
        return Failure("right answer", cause, str(kernel))
    return Failure("right answer", law_of(kernel, normal), str(kernel))


def apart(given: Body, other: Body) -> Failure | None:
    """What fails of two kernels of one table: they have one form."""
    try:
        gaps = () if formed(given) == formed(other) else told_apart_by(given, other)
    except Refused as error:  # one of the two, or one of them with a gap set aside
        return Failure("no form", str(error), error.kernel)
    if gaps == ():
        return None
    return Failure("one form", gaps and " and ".join(gaps), str(given), str(other))


# --- the two sources -------------------------------------------------------------------------------------------------


def chain(seed: Body, number: int, names: Iterable[str], steps: int) -> Iterator[tuple[str, Body]]:
    """``seed`` respelled ``steps`` times, each time by one of the respellers ``names``, and the name of each."""
    rng, names = Random(number), sorted(names)
    while steps:
        name = rng.choice(names)
        if (respelled := RESPELLERS[name](seed, rng)) is not None:
            yield name, respelled
            seed, steps = respelled, steps - 1


def _shrunk(failure: Failure) -> Failure:
    """``failure`` on the smallest kernel it shows on, with the same check, the same cause and the same last respeller."""

    def again(kernel: Body) -> Failure | None:
        if failure.check != "one form":
            found = alone(kernel, table(kernel))
            return found if found and (found.check, found.cause) == (failure.check, failure.cause) else None
        for number in range(6):
            other = RESPELLERS[failure.chain[-1]](kernel, Random(number))
            found = other and table(other) == table(kernel) and apart(kernel, other)
            if found and found.cause == failure.cause:
                return found
        return None

    kernel = smallest(parse_body(failure.given), lambda body: again(body) is not None)
    found = again(kernel)
    return replace(failure, given=str(kernel), other=found.other) if found else failure


# --- the suite -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_a_seed_has_one_form(seed: str) -> None:
    """A seed and its respellings, over chains of the respellers no gap was met through."""
    given, want = SEEDS[seed], table(SEEDS[seed])
    failed = alone(given, want)
    assert failed is None, str(failed)
    for number in range(6):
        ahead, names = given, []
        for name, respelled in chain(given, number, RESPELLERS.keys() - MEETS_A_GAP, 6):
            names.append(name)
            failed = apart(ahead, respelled)
            assert failed is None, str(_shrunk(replace(failed, chain=tuple(names), seed=seed)))
            ahead = respelled
        # One form is one table, so the last spelling speaks for the chain.
        failed = alone(ahead, want)
        assert failed is None, str(_shrunk(replace(failed, chain=tuple(names), seed=seed)))


def test_a_small_kernel_has_one_form() -> None:
    """Every kernel up to size 5: its form is final and has its table, and the kernels of a table have one form, but for
    what a known gap explains."""
    met = [failure for failures in map(_of_a_table, _by_table(map(_read, kernels(5)))) for failure in failures]
    new = [failure for failure in met if failure.cause is None or failure.check in ("no form", "final")]
    assert not new, f"{len(new)} failures\n\n{new[0]}"


# --- the wide run ----------------------------------------------------------------------------------------------------

#: What the wide run covers: the chains of a seed and their steps, the size of the enumeration, and the processes.
WIDE = {"chains": 8, "steps": 10, "size": 5, "workers": 8} | {
    name: int(value) for name, value in (setting.split("=") for setting in os.environ.get("FORMS_WIDE", "").split())
}

#: Seeds at smaller sizes, for the wide run: it takes the table of every step, and writes loops as their trips.
SMALLER = {
    "attention": {"0..6": "0..2", "6 * h": "2 * h"},
    "attention_scores": {"0..6": "0..4", "0..3": "0..2"},
    "gated_mlp": {"0..24": "0..4", "0..5": "0..2", "0..3": "0..2"},
    "linear": {"0..24": "0..6", "0..12": "0..4"},
    "residual": {"0..24": "0..6"},
}


@cache
def _small(seed: str) -> Body:
    text = str(SEEDS[seed])
    for size, smaller in SMALLER.get(seed, {}).items():
        text = text.replace(size, smaller)
    return parse_body(text)


def _walk(job: tuple[str, int]) -> tuple[Counter, list[Failure]]:
    """One chain of all respellers from a seed: the steps each took, and the failures. A kernel that grew long ends it."""
    seed, number = job
    ahead, names, failures, steps = _small(seed), [], [], Counter()
    want, failed = table(ahead), None
    for name, respelled in chain(ahead, number, RESPELLERS, WIDE["steps"]):
        if len(str(respelled)) > 4000:
            break
        steps[name] += 1
        names.append(name)
        assert _keeps(respelled, want), f"{name} makes another kernel\n{ahead}\n\n{respelled}"
        before, failed = failed, alone(respelled, want)
        if failed and (before is None or failed.cause != before.cause):
            failures.append(replace(failed, chain=tuple(names), seed=seed))
        if failed and failed.check == "no form":
            break
        if two := apart(ahead, respelled):
            failures.append(replace(two, chain=tuple(names), seed=seed))
        ahead = respelled
    return steps, failures


def _read(kernel: Body) -> tuple[str, str, str, Failure | None]:
    """A digest of the table of ``kernel``, its form, its text, and what fails of it by itself."""
    want = table(kernel)
    failed = alone(kernel, want)
    digest = blake2b("".join(sorted(f"{cell}{term.digest}" for cell, term in want.items())).encode()).hexdigest()
    return digest, "" if failed and failed.check == "no form" else form(kernel), str(kernel), failed


def _read_all(texts: tuple[str, ...]) -> list[tuple[str, str, str, Failure | None]]:
    return [_read(parse_body(text)) for text in texts]


def _by_table(read: Iterable[tuple[str, str, str, Failure | None]]) -> list[tuple[list[str], list[Failure]]]:
    """For each table the first kernel of each form it has, and what failed of its kernels by themselves."""
    tables: dict[str, tuple[dict[str, str], list[Failure]]] = defaultdict(lambda: ({}, []))
    for digest, text, kernel, failed in read:
        forms, failures = tables[digest]
        if text:
            forms.setdefault(text, kernel)
        if failed:
            failures.append(failed)
    return [([*forms.values()], failures) for forms, failures in tables.values()]


def _of_a_table(met: tuple[list[str], list[Failure]]) -> list[Failure]:
    """Every failure of the kernels of one table: each form of it is compared with the first."""
    kernels, failures = met
    first, *others = map(parse_body, kernels or [""])
    return [*failures, *(failure for other in others if (failure := apart(first, other)))]


def _tell(failures: list[Failure], pool) -> None:
    """Print the failures by cause, the most frequent first: how often, where, and the smallest example of each respeller."""
    causes: dict[tuple[str, str | None], list[Failure]] = defaultdict(list)
    for failure in sorted(failures, key=lambda failure: len(failure.given + failure.other)):
        causes[failure.check, failure.cause].append(failure)
    causes = dict(sorted(causes.items(), key=lambda item: -len(item[1])))
    for (check, cause), met in causes.items():
        print(f"{len(met)} x {check}: {cause or 'a new cause'}", flush=True)
    for (check, cause), met in causes.items():
        print(f"\n=== {len(met)} x {check}: {cause or 'a new cause'}")
        for places in (
            Counter(name for failure in met for name in failure.chain[-1:]),
            Counter(failure.seed for failure in met if failure.seed),
        ):
            print(", ".join(f"{name} {count}" for name, count in places.most_common()))
        # Of a new cause every failure is worth a look, up to a number a person reads.
        examples = list({failure.chain[-1:]: failure for failure in reversed(met)}.values()) if cause else met[:12]
        examples = pool.map(_shrunk, examples, chunksize=1) if met[0].chain else examples
        for failure in sorted(examples, key=lambda failure: len(failure.given + failure.other)):
            print(f"\n{failure}", flush=True)


@pytest.mark.skipif("FORMS_WIDE" not in os.environ, reason="runs on another machine, where FORMS_WIDE asks for it")
@pytest.mark.parametrize("source", ["chains", "enumeration"])
def test_wide(source: str) -> None:
    """Every respeller and a large size, over many processes. It prints how often each gap was met (``-s`` shows it), and
    fails where a failure has no known cause."""
    began = monotonic()
    with get_context("fork").Pool(WIDE["workers"], maxtasksperchild=4) as pool:
        if source == "chains":
            jobs = [(seed, number) for number in range(WIDE["chains"]) for seed in SEEDS]
            steps, failures = Counter(), []
            for taken, failed in pool.imap_unordered(_walk, jobs):
                steps += taken
                failures += failed
            covered = f"{len(jobs)} chains, {steps.total()} steps\n{', '.join(f'{name} {count}' for name, count in steps.most_common())}"
        else:
            texts = batched(map(str, kernels(WIDE["size"])), 200)
            tables = _by_table(kernel for read in pool.imap(_read_all, texts) for kernel in read)
            failures = [failure for failed in pool.imap_unordered(_of_a_table, tables, chunksize=20) for failure in failed]
            shared = sum(len(met) > 1 for met, _ in tables)
            covered = f"size {WIDE['size']}: {len(tables)} tables, {shared} with more than one form"
        print(f"\n{covered}\nin {monotonic() - began:.0f} s\n", flush=True)
        _tell(failures, pool)
    assert all(failure.cause for failure in failures), "a failure has no known cause"
