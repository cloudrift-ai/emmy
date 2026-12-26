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
from tests.compiler.forms.gaps import law_of, smallest, told_apart_by
from tests.compiler.forms.respell import expressions, loops, reductions
from tests.compiler.forms.unroll import OutsideOpset, form, table

SEEDS = {path.stem: parse_body(path.read_text().split("# body\n")[1]) for path in sorted((Path(__file__).parent / "layer").glob("*.loop"))}

Respeller = Callable[[Body, Random], Body | None]
RESPELLERS: dict[str, Respeller] = {
    respell.__name__: respell for family in (loops, reductions, expressions) for respell in family.RESPELLERS
}


def _move_a_factor_into_a_sum(body: Body, rng: Random) -> Body | None:
    """The respeller where it keeps the table. It takes ``1 * (2.0 * s - m)`` for a scale of ``s`` alone, and drops the
    rest."""
    respelled = reductions.move_a_factor_into_a_sum(body, rng)
    return respelled if respelled is not None and table(respelled) == table(body) else None


RESPELLERS["move_a_factor_into_a_sum"] = _move_a_factor_into_a_sum

#: The respellers a gap was met through. They run in :func:`test_wide` alone.
MEETS_A_GAP = {
    "cut_a_loop_into_digits",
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
    "fold_a_total_over_one_trip",
    "swap_the_loops_of_a_reduction",
    "fold_the_parts_of_a_term_apart",
    "fold_two_totals_as_one",
    "move_a_factor_into_a_sum",
    "move_a_factor_out_of_a_sum",
    "nest_an_operation_the_other_way",
    "move_a_scale_in_a_product",
    "move_a_sign_in_a_product",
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
        parts.append("table\n" + "\n".join(f"{buffer}{[*place]} = {str(term)[:200]}" for (buffer, place), term in [*table(given).items()][:6]))
        parts += [f"form of {name}\n{_form(kernel)}" for name, kernel in (("given", given), ("other", other)) if kernel]
        if self.chain:
            parts.append(f"chain from {self.seed}: {', '.join(self.chain)}")
        return "\n\n".join(parts)


def _form(kernel: Body) -> str:
    try:
        return form(kernel)
    except BaseException as error:  # a panic of the extension is no Exception
        return f"{type(error).__name__}: {error}"


def alone(kernel: Body, want: dict) -> Failure | None:
    """What fails of a kernel by itself: its form has its table, ``want``, and is final."""
    try:
        text = form(kernel)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as error:  # a panic of the extension is no Exception
        return Failure("no form", f"{type(error).__name__}: {str(error)[:60]}", str(kernel))
    normal = parse_body(text)
    if form(normal) != text:
        return Failure("final", None, str(kernel))
    try:
        if table(normal) == want:
            return None
    except OutsideOpset as error:
        return Failure("right answer", "a recurrence" if " = call " in text else str(error).rpartition(": ")[2], str(kernel))
    return Failure("right answer", law_of(kernel, normal), str(kernel))


def apart(given: Body, other: Body) -> Failure | None:
    """What fails of two kernels of one table: they have one form."""
    forms = form(given), form(other)
    if forms[0] == forms[1]:
        return None
    try:
        gaps = told_apart_by(*forms)
    except OutsideOpset:
        gaps = None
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
    new = [failure for failures in map(_of_a_table, _by_table(map(_read, kernels(5)))) for failure in failures if failure.cause is None]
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
        assert table(respelled) == want, f"{name} makes another kernel\n{ahead}\n\n{respelled}"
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


def _told(failures: list[Failure], pool, where: Callable[[Failure], str]) -> str:
    """The failures by cause, the most frequent first: how often, where, and the smallest example."""
    causes: dict[tuple[str, str | None], list[Failure]] = defaultdict(list)
    for failure in failures:
        causes[failure.check, failure.cause].append(failure)
    ordered = sorted(causes.values(), key=len, reverse=True)
    # The shortest failures of each cause, made smaller; every one of a new cause is worth a look.
    shortest = [sorted(met, key=lambda failure: len(failure.given + failure.other))[: 3 if met[0].cause else 12] for met in ordered]
    if ordered and failures[0].chain:
        shrunk = iter(pool.map(_shrunk, [failure for met in shortest for failure in met], chunksize=1))
        shortest = [sorted((next(shrunk) for _ in met), key=lambda failure: len(failure.given + failure.other)) for met in shortest]
    lines = []
    for met, examples in zip(ordered, shortest, strict=True):
        spread = ", ".join(f"{place} {count}" for place, count in Counter(map(where, met)).most_common())
        lines.append(f"=== {len(met)} x {met[0].check}: {met[0].cause or 'a new cause'}\n    {spread}")
        lines += map(str, examples[: 1 if met[0].cause else 12])
    return "\n\n".join(lines)


@pytest.mark.skipif("FORMS_WIDE" not in os.environ, reason="runs on another machine, where FORMS_WIDE asks for it")
@pytest.mark.parametrize("source", ["chains", "enumeration"])
def test_wide(source: str) -> None:
    """Every respeller and a large size, over many processes. It prints how often each gap was met (``-s`` shows it), and
    fails where a failure has no known cause."""
    began = monotonic()
    with get_context("fork").Pool(WIDE["workers"], maxtasksperchild=20) as pool:
        if source == "chains":
            jobs = [(seed, number) for number in range(WIDE["chains"]) for seed in SEEDS]
            steps, failures = Counter(), []
            for taken, failed in pool.imap_unordered(_walk, jobs):
                steps += taken
                failures += failed
            covered = f"{len(jobs)} chains, {steps.total()} steps\n{', '.join(f'{name} {count}' for name, count in steps.most_common())}"
            told = _told(failures, pool, lambda failure: f"{failure.chain[-1]}/{failure.seed}")
        else:
            texts = batched(map(str, kernels(WIDE["size"])), 200)
            tables = _by_table(kernel for read in pool.imap(_read_all, texts) for kernel in read)
            failures = [failure for failed in pool.imap_unordered(_of_a_table, tables, chunksize=20) for failure in failed]
            shared = sum(len(met) > 1 for met, _ in tables)
            covered = f"size {WIDE['size']}: {len(tables)} tables, {shared} with more than one form"
            told = _told(failures, pool, lambda failure: f"{len(failure.given.splitlines())} lines")
    print(f"\n{covered}\nin {monotonic() - began:.0f} s\n\n{told}")
    assert all(failure.cause for failure in failures), "a failure has no known cause"
