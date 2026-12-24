"""Flat-address algebra: what a vector copy's source alignment proof (``copies_aligned``) admits."""

from __future__ import annotations

import pytest

from emmy.compiler.dim import Dim
from emmy.compiler.dtype import BF16
from emmy.compiler.graph import Tensor
from emmy.compiler.ir.address import copies_aligned, digits_of, split_pair
from emmy.compiler.ir.expression import parse
from emmy.compiler.ir.stmt import parse_body

# --- copies_aligned --------------------------------------------------------------------------------------------------
# A copy of ``chunk`` elements starts wherever ``k`` is a multiple of ``chunk · per``; the whole flat address there must
# be a multiple of ``chunk``. Each case is one load over one buffer, with the copy running along ``k``.


@pytest.mark.parametrize(
    ("index", "shape", "chunk", "per", "aligned"),
    [
        ("x[m, k]", (64, 256), 8, 1, True),
        ("w[n, k + 1]", (256, 272), 8, 1, False),
        ("w[n, k + 8]", (256, 272), 8, 1, True),
        ("w[n, k]", (256, 260), 8, 1, False),
        ("x[m, k]", ("M", 256), 8, 1, True),
        ("x[m, k]", (64, "K"), 8, 1, False),
        ("x[0, m, k]", (1, 64, 256), 8, 1, True),
        ("x[m, k / 128, k % 128]", (64, 8, 128), 8, 1, True),
        ("x[m, k / 16, k % 16]", (64, 16, 17), 8, 1, False),
        ("x[(m * 256 + k) / 15, (m * 256 + k) % 15]", (1024, 15), 8, 1, True),
        ("w[n, (n * 4096 + k) / 2 % 2048]", (4096, 2048), 16, 2, True),
        ("w[n, (n * 4096 + k + 8) / 2 % 2048]", (4096, 2048), 16, 2, False),
        ("s[n, (n * 4096 + k) / 16 % 256]", (4096, 256), 16, 16, True),
    ],
    ids=[
        "dense",
        "2B-slice-offset",
        "16B-slice-offset",
        "520B-row-pitch",
        "symbolic-rows",
        "symbolic-row-pitch",
        "leading-unit-dim",
        "heads-flattened",
        "slice-reshaped-flat",
        "dense-reshape-across-rows",
        "packed-bits",
        "packed-bits-4B-offset",
        "block-scales",
    ],
)
def test_a_copy_is_aligned_only_when_its_whole_address_is(index, shape, chunk, per, aligned) -> None:
    (load,) = parse_body(f"bf16 a = load {index}")
    inputs = {load.input: Tensor(load.input, tuple(Dim(d) for d in shape), BF16)}
    assert copies_aligned(load, "k", chunk, inputs, per=per) is aligned


def test_an_unknown_buffer_is_not_proven() -> None:
    (load,) = parse_body("bf16 a = load x[m, k]")
    assert not copies_aligned(load, "k", 8, {})


@pytest.mark.parametrize(
    ("entry", "extents", "digits"),
    [
        ("a + 16 * b", {"a": 16, "b": 2}, ("b", "a")),
        ("16 * b + a", {"a": 16, "b": 2}, ("b", "a")),
        ("a + 4 * b + 32 * c", {"a": 4, "b": 8, "c": 3}, ("c", "b", "a")),
        ("3 * h + g + 128", {"h": 16, "g": 3}, ("h", "g")),
        ("a + 16 * b + 2048 * x", {"a": 16, "b": 8}, ("b", "a")),
        ("a + 8 * b", {"a": 16, "b": 2}, None),
        ("a + 32 * b", {"a": 16, "b": 2}, None),
        ("2 * a + 32 * b", {"a": 16, "b": 2}, None),
        ("a * b", {"a": 16, "b": 2}, None),
        ("16 * a0 + 4 * a1 + a2", {"a0": 3, "a1": 4, "a2": 4}, ("a0", "a1", "a2")),
        ("4 * a0 + a1 + 3", {"a0": 2, "a1": 4}, ("a0", "a1")),
    ],
    ids=[
        "two",
        "either-order",
        "three",
        "plus-a-constant",
        "plus-another-loop",
        "overlap",
        "gap",
        "no-unit-digit",
        "not-affine",
        "split-spelling",
        "split-spelling-plus-a-constant",
    ],
)
def test_digits_of_reads_loops_in_full_range_as_one_coordinate(entry: str, extents: dict, digits) -> None:
    """Loops are the digits of one coordinate where each multiple is the product of the extents below it, whatever
    order the sum spells them in; an overlap, a gap or a missing unit digit is not. The last two are the spelling the
    split of a coordinate writes: the highest multiple first, the lowest digit bare, other terms after it."""
    assert digits_of(parse(entry), extents) == digits


# --- split_pair ------------------------------------------------------------------------------------------------------
# A re-fused axis reaches a buffer through its quotient in one dim and its remainder in another.


@pytest.mark.parametrize(
    ("index", "pair"),
    [
        (("f / 8", "f % 8"), 8),
        (("f % 8", "s", "f / 8"), 8),
        (("f / 8", "f - 8 * (f / 8)"), 8),
        (("f / 4 / 2", "f % 8"), 8),
        (("f / 8", "f % 4"), None),
        (("f / 8", "f % 8 + 1"), None),
        (("f / 8", "f"), None),
        (("f / 8",), None),
    ],
    ids=["pair", "pair-across-a-dim", "remainder-spelled-out", "quotient-in-two-steps", "two-divisors", "offset", "whole", "one-read"],
)
def test_a_split_store_is_one_quotient_and_its_remainder_however_spelled(index: tuple, pair: int | None) -> None:
    """The two dims are read as their quasi-affine sums, so the pair is one whether the remainder is written with
    ``%`` or as the value less its quotient, and whether the quotient is taken in one step or two."""
    assert split_pair(tuple(parse(entry) for entry in index), "f") == pair
