"""One computation is one kernel, whatever way its source spells it.

The computation is a causal depthwise convolution over a history and the tokens after it, the first stage of a gated
delta-net layer: each token reads its own row and the three before it, one weight per channel and tap. The ways below
are those a model's source can write it in, whole, by taps, by tokens, by channels, or with the window carried from one
token to the next. Each lowers to one Loop kernel, at any number of tokens, and that kernel is right. The kernels may be
written in different ways. They store the same value in every cell, and they have one key, so a lookup of one finds the
others.

The second computation is causal attention: the mask filled in, added, or built into the operation.
"""

from functools import cache

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from emmy.compiler.backend.loop.backend import LoopBackend
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import Body
from emmy.compiler.trace.torch import trace_module
from tests.compiler.helpers import key, told

CHANNELS, TAPS, WIDTH = 8, 4, 16


def _tokens(new):
    return new.shape[1]


def _rows(held, new):
    """The rows the windows read: the history, and the tokens after it."""
    return torch.cat([held, new], 1)


def _slid(rows, tap):
    """Per token, the row ``tap`` of its window."""
    return rows[:, tap : tap + rows.shape[1] - TAPS + 1]


def _windows(held, new):
    return torch.stack([_slid(_rows(held, new), tap) for tap in range(TAPS)], -1)


def _conv(rows, weight, **kwargs):
    return F.conv1d(rows[None], weight[:, None], groups=weight.shape[0], **kwargs)[0]


def _by_taps(order):
    def spelled(held, new, weight):
        rows = _rows(held, new)
        first, *others = (_slid(rows, tap) * weight[:, tap : tap + 1] for tap in order)
        for term in others:
            first = first + term
        return first

    return spelled


def _taps_balanced(held, new, weight):
    rows = _rows(held, new)
    a, b, c, d = (_slid(rows, tap) * weight[:, tap : tap + 1] for tap in range(TAPS))
    return (a + b) + (c + d)


def _taps_from_zero(held, new, weight):
    rows, total = _rows(held, new), torch.zeros(CHANNELS, _tokens(new))
    for tap in range(TAPS):
        total = total + _slid(rows, tap) * weight[:, tap : tap + 1]
    return total


def _taps_in_pairs(held, new, weight):
    windows = _windows(held, new)
    one, other = ((windows[..., at : at + 2] * weight[:, None, at : at + 2]).sum(-1) for at in (0, 2))
    return one + other


def _last_tap_apart(held, new, weight):
    windows = _windows(held, new)
    return (windows[..., :3] * weight[:, None, :3]).sum(-1) + windows[..., 3] * weight[:, 3:4]


def _by_tokens(held, new, weight):
    rows = _rows(held, new)
    return torch.stack([(rows[:, at : at + TAPS] * weight).sum(1) for at in range(_tokens(new))], 1)


def _by_tokens_and_taps(held, new, weight):
    rows = _rows(held, new)
    return torch.stack([sum(rows[:, at + tap] * weight[:, tap] for tap in range(TAPS)) for at in range(_tokens(new))], 1)


def _carried_window(held, new, weight):
    window, out = held, []
    for at in range(_tokens(new)):
        full = torch.cat([window, new[:, at : at + 1]], 1)
        out.append((full * weight).sum(1))
        window = full[:, 1:]
    return torch.stack(out, 1)


def _history_apart(held, new, weight):
    """The tokens whose window reaches into the history, beside those that read new tokens alone."""
    return torch.cat([_conv(_rows(held, new)[:, : 2 * TAPS - 2], weight), _conv(new, weight)], 1)


def _channels_in_halves(held, new, weight):
    rows, half = _rows(held, new), CHANNELS // 2
    return torch.cat([_conv(rows[at : at + half], weight[at : at + half]) for at in (0, half)], 0)


def _both_flipped(held, new, weight):
    flipped = torch.stack([weight[:, TAPS - 1 - tap] for tap in range(TAPS)], -1)
    windows = torch.stack([_slid(_rows(held, new), TAPS - 1 - tap) for tap in range(TAPS)], -1)
    return (windows * flipped[:, None]).sum(-1)


def _tokens_first(held, new, weight):
    rows = torch.cat([held.T, new.T], 0)
    windows = torch.stack([rows[tap : tap + _tokens(new)] for tap in range(TAPS)], 0)
    return (windows * weight.T[:, None]).sum(0).T


def _products_stacked(held, new, weight):
    rows = _rows(held, new)
    return torch.stack([_slid(rows, tap) * weight[:, tap : tap + 1] for tap in range(TAPS)], 0).sum(0)


SPELLINGS = {
    "conv": lambda held, new, weight: _conv(_rows(held, new), weight),
    "conv padded, then cut": lambda held, new, weight: _conv(_rows(held, new), weight, padding=3)[:, 3 : 3 + _tokens(new)],
    "rows padded, then cut": lambda held, new, weight: _conv(F.pad(_rows(held, new), (2, 0)), weight)[:, 2:],
    "windows": lambda held, new, weight: (_windows(held, new) * weight[:, None]).sum(-1),
    "weight first": lambda held, new, weight: (weight[:, None] * _windows(held, new)).sum(-1),
    "matmul": lambda held, new, weight: (_windows(held, new) @ weight[:, :, None])[:, :, 0],
    "both flipped": _both_flipped,
    "tokens first": _tokens_first,
    "products stacked": _products_stacked,
    "by tokens": _by_tokens,
    "history apart": _history_apart,
    "channels in halves": _channels_in_halves,
    "by taps": _by_taps(range(TAPS)),
    "taps reversed": _by_taps((3, 2, 1, 0)),
    "taps shuffled": _by_taps((2, 0, 3, 1)),
    "taps balanced": _taps_balanced,
    "taps from zero": _taps_from_zero,
    "taps in pairs": _taps_in_pairs,
    "last tap apart": _last_tap_apart,
    "by tokens and taps": _by_tokens_and_taps,
    "carried window": _carried_window,
}


class _Layer(torch.nn.Module):
    """The convolution of a projection of the input, and after it a gate and a norm over heads where ``read`` says so."""

    def __init__(self, spelled, read: bool):
        super().__init__()
        self.spelled, self.read = spelled, read

    def forward(self, x, held, projection, weight):
        out = self.spelled(held, projection @ x.T, weight)
        if not self.read:
            return out
        heads = (out * torch.sigmoid(out)).view(2, CHANNELS // 2, x.shape[0])
        return heads * torch.rsqrt((heads * heads).sum(1, keepdim=True) + 1e-6)


def _kernel(layer, args) -> Body:
    """The one Loop kernel of ``layer``, its output under one name, after it gave what eager PyTorch does."""
    backend = LoopBackend()
    compiled = backend.compile(trace_module(layer, args))
    feeds = {name: value.numpy() for name, value in zip(compiled.inputs, args, strict=True)}
    (got,) = backend.run(compiled, input_data=feeds)[0].outputs.values()
    np.testing.assert_allclose(got, layer(*args).numpy(), rtol=1e-4, atol=1e-5)
    (op,) = (node.op for node in compiled.nodes.values() if isinstance(node.op, LoopOp))
    (output,) = op.outputs
    return op.body.rename_buffers({output: "out"})


@cache
def _convolutions(tokens: int, read: bool) -> dict[str, Body]:
    """The kernel of each spelling of the convolution."""
    torch.manual_seed(0)
    args = (
        torch.randn(tokens, WIDTH),
        torch.randn(CHANNELS, TAPS - 1),
        torch.randn(CHANNELS, WIDTH) * 0.4,
        torch.randn(CHANNELS, TAPS),
    )
    # A walk of fewer tokens than taps has no token that reads new tokens alone.
    spellings = {name: spelled for name, spelled in SPELLINGS.items() if name != "history apart" or tokens >= TAPS}
    return {name: _kernel(_Layer(spelled, read), args) for name, spelled in spellings.items()}


@pytest.mark.parametrize("read", [False, True], ids=["alone", "read"])
@pytest.mark.parametrize("tokens", [2, 3, 4, 5, 9])
def test_every_spelling_of_the_convolution_is_one_computation(tokens, read):
    numbers = {name: told(kernel) for name, kernel in _convolutions(tokens, read).items()}
    assert {name for name, number in numbers.items() if number != numbers["conv"]} == set()


@pytest.mark.known_gap(
    "9-alone",
    "9-read",
    raises=AssertionError,
    reason=("known gap (#1710, key-lost-match): four spellings of the convolution over a history: one computation, two keys"),
)
@pytest.mark.parametrize("read", [False, True], ids=["alone", "read"])
@pytest.mark.parametrize("tokens", [2, 3, 4, 5, 9])
def test_every_spelling_of_the_convolution_has_one_key(tokens, read):
    keys = {name: key(kernel) for name, kernel in _convolutions(tokens, read).items()}
    assert {name for name, each in keys.items() if each != keys["conv"]} == set()


def _scores(query, key):
    return query @ key.transpose(-1, -2)


def _past(query):
    """The keys each row must not read."""
    return torch.ones(query.shape[-2], query.shape[-2], dtype=torch.bool).triu(1)


ATTENTIONS = {
    "filled": lambda q, k, v: _scores(q, k).masked_fill(_past(q), float("-inf")).softmax(-1) @ v,
    "added": lambda q, k, v: (_scores(q, k) + torch.full((q.shape[-2],) * 2, float("-inf")).triu(1)).softmax(-1) @ v,
    "built in": lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0),
}


class _Attention(torch.nn.Module):
    def __init__(self, spelled):
        super().__init__()
        self.spelled = spelled

    def forward(self, query, key, value):
        return self.spelled(query, key, value)


@cache
def _attentions(rows: int) -> dict[str, Body]:
    """The kernel of each spelling of the attention."""
    torch.manual_seed(0)
    args = tuple(torch.randn(1, 2, rows, 8) for _ in range(3))
    return {name: _kernel(_Attention(spelled), args) for name, spelled in ATTENTIONS.items()}


@pytest.mark.parametrize("rows", [1, 2, 3, 5, 16])
def test_every_spelling_of_the_causal_mask_is_one_right_kernel(rows):
    assert _attentions(rows).keys() == ATTENTIONS.keys()


@pytest.mark.known_gap(
    "16",
    raises=AssertionError,
    reason=("known gap (#1710, key-lost-match): the causal mask built in or added against the filled one: one computation, two keys"),
)
@pytest.mark.parametrize("rows", [1, 2, 3, 5, 16])
def test_every_spelling_of_the_causal_mask_has_one_key(rows):
    keys = {name: key(kernel) for name, kernel in _attentions(rows).items()}
    assert {name for name, each in keys.items() if each != keys["filled"]} == set()
