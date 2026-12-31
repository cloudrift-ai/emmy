"""Flat-address algebra: what a vector copy's source alignment proof (``copies_aligned``) admits."""

from __future__ import annotations

import pytest

from emmy.compiler.dim import Dim
from emmy.compiler.dtype import BF16
from emmy.compiler.graph import Tensor
from emmy.compiler.ir.address import copies_aligned, digits_of, gmem_axis_step, split_pair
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


# --- gmem_axis_step --------------------------------------------------------------------------------------------------
# How the flat address of a load moves along an axis: ``(delta, run)``, the step and the window it holds over (0 for
# the whole extent), or ``None`` where the read is no step.


@pytest.mark.parametrize(
    ("index", "shape", "axis", "step"),
    [
        ("x[m, k]", (64, 256), "k", (1, 0)),
        ("x[m, k]", (64, 256), "m", (256, 0)),
        ("x[m, 2 * k + 1]", (64, 256), "k", (2, 0)),
        ("x[m + 3, k]", (64, 256), "m", (256, 0)),
        ("x[k / 64, s, k % 64]", (8, 16, 64), "k", (1, 64)),
        ("x[k / 64, k % 64]", (8, 64), "k", (1, 64)),
        ("x[h, k % 64]", (8, 64), "k", (1, 64)),
        ("x[k / 64, h]", (8, 64), "k", (0, 64)),
        ("x[(64 * h + k) / 64, (64 * h + k) % 64]", (8, 64), "k", (1, 64)),
        ("x[(64 * h + k) / 64, (64 * h + k) % 64]", (8, 64), "h", (64, 0)),
        ("x[(3 * k + n) / 16, (3 * k + n) % 16]", (8, 16), "k", (3, 0)),
        ("x[(3 * k + n) / 16, (3 * k + n) % 16]", (8, 16), "n", (1, 0)),
        ("s[(n * 4096 + k) / 4096, (n * 4096 + k) / 16 % 256, (n * 4096 + k) % 16]", (4, 256, 16), "k", (1, 16)),
        ("s[(n * 4096 + k) / 4096, (n * 4096 + k) / 16 % 256, (n * 4096 + k) % 16]", (4, 256, 16), "n", (4096, 0)),
        ("s[(3 * k + n) / 64, (3 * k + n) / 8 % 8, (3 * k + n) % 8]", (4, 8, 8), "k", (3, 0)),
        ("s[0, (3 * k + n) / 8, (3 * k + n) % 8]", (1, 8, 8), "k", (3, 0)),
        ("x[minimum(k, 3), 0]", (8, 4), "k", None),
        ("x[k * m, 0]", (8, 4), "k", None),
        ("x[3 * k / 4, k]", (8, 16), "k", None),
        ("x[(3 * k + n) / 16, (3 * k + n) % 8]", (8, 16), "k", None),
        ("x[k / 4, k % 8]", (8, 8), "k", (1, 4)),
        ("x[m, k]", (64, 256), "j", None),
        ("x[k, m]", (64, "seq"), "k", None),
        ("x[m, k]", ("seq", 256), "k", (1, 0)),
        ("x[k / 8, m, k % 8]", (4, "seq", 8), "k", (1, 8)),
        ("x[k / 8, k % 8, m]", (4, 8, "seq"), "k", None),
    ],
)
def test_the_flat_address_of_a_load_steps_along_an_axis(index: str, shape: tuple, axis: str, step) -> None:
    """A plain coordinate steps by the stride of its dim. A blocked read, a quotient in one dim and a remainder in
    another, steps by one inside a block. A reshape, whose dims re-read one flat coordinate by its strides, steps as
    that coordinate does, whichever dims it leaves at one value. A clamp, a product of two coordinates and a
    quotient that crosses blocks are no step, and neither is a read through a dim of unknown size beneath it."""
    (load,) = parse_body(f"bf16 a = load {index}")
    inputs = {load.input: Tensor(load.input, tuple(Dim(d) for d in shape), BF16)}
    assert gmem_axis_step(load, axis, inputs) == step
