"""Elementwise op metadata — named scalar operations with numpy backing.

Used as the ``op`` field on Tensor IR / Loop IR op classes
(``ElementwiseOp``, ``ReduceOp``, ``ScanOp``, ``Assign``, ``Accum``).
Carries the op's name (for codegen and serialization) plus its numpy
callable (for the interpreter backend) and — when meaningful — reducer
metadata (``commutative``, ``identity``).

Construction resolves the callable from the op's ``name`` via
``_NAME_TO_FN`` (for non-numpy intrinsics like ``rsqrt`` / ``relu``) or
``getattr(np, name)`` otherwise. Unknown names raise. Arity is read
from the callable's ufunc ``nin`` or the explicit table for non-ufunc multi-input intrinsics.

This module intentionally doesn't depend on the ``Expression`` AST in
``ir/expression.py`` — that's the coordinate / predicate sublanguage for
indices, a separate layer.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from emmy.compiler.dtype import DataType, decode_f4, decode_f8, encode_f4, encode_f8, held
from emmy.compiler.wire import Wire
from emmy.emmy_ir import ASSOCIATIVE_OPS, COMMUTATIVE_OPS, LOOP_OPS, OP_ALIASES, OP_IDENTITY, SELECTING_OPS


# Names whose callable isn't a plain ``getattr(np, name)`` — non-numpy
# intrinsics. Every other op name matches a numpy attribute, and ``__init__``
# falls through to ``getattr(np, name)`` for them.
def _erf(x):  # numpy lacks an erf ufunc; scipy ships one and is a torch dep.
    from scipy.special import erf

    return erf(x)


_NAME_TO_FN: dict[str, object] = {
    # The approximate forms a kernel pass picks under the precision knobs (``lowering/kernel/130``): on a host each is
    # the exact operation; only a device spells the approximate instruction.
    "exp_fast": np.exp,
    "divide_fast": np.divide,
    "reciprocal_fast": np.reciprocal,
    "sqrt_fast": np.sqrt,
    "log_fast": np.log,
    "sin_fast": np.sin,
    "cos_fast": np.cos,
    "tanh_fast": np.tanh,
    "pow_fast": np.power,
    # What the card computes where an operand is a NaN: the other operand.
    "maximum": np.fmax,
    "minimum": np.fmin,
    "divide_rn_f32": np.divide,  # f32 reference division; CUDA keeps round-to-nearest under fast math
    "rsqrt": lambda x: 1.0 / np.sqrt(x),
    "relu": lambda x: np.fmax(0, x),
    "trunc_divide": lambda x, y: (x - np.fmod(x, y)) // y,  # exact over integers of any size
    "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
    "silu": lambda x: x / (1.0 + np.exp(-x)),
    "softplus": lambda x: np.logaddexp(0.0, x),
    "erf": _erf,
    "gelu": lambda x: 0.5 * x * (1.0 + _erf(x / np.sqrt(2.0))),
    "gelu_tanh": lambda x: 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3))),
    "copy": lambda x: x,
    "where": np.where,
    # Generic scalar same-width bit reinterpretation. The destination dtype lives on the
    # enclosing Assign/Tensor; source renderers spell the bitcast from both SSA dtypes.
    "bitcast": lambda x: x,
    # fp8 decode casts. The dtype-boundary cast out of an fp8 tensor cannot be
    # a plain ``copy``: the numpy carrier is uint8 BITS, so copying would move
    # the bit patterns, not the values — the decode IS the cast's semantics.
    # Host-side these read the one LUT in ``dtype.py``; the CUDA render
    # converts by dtype (the fragment-path ``cvt``).
    "from_f8e4m3": lambda x: decode_f8(x, "f8e4m3"),
    "from_f8e5m2": lambda x: decode_f8(x, "f8e5m2"),
    # e2m1 code decode — codes on an integer carrier in [0, 16), not the packed
    # f4e2m1x2 byte (whose graph-level decode is a pair-table gather; the table's
    # source graph is where this op appears).
    "from_f4e2m1": decode_f4,
    # fp8 encode casts — the decode twins (M3: activation storage ahead of the native fp8 mma).
    # Host-side: round-to-nearest-even onto the representable set, saturate-to-finite, producing
    # the uint8 bits carrier; the CUDA render spells the <cuda_fp8.h> constructor (same rounding).
    "to_f8e4m3": lambda x: encode_f8(x, "f8e4m3"),
    "to_f8e5m2": lambda x: encode_f8(x, "f8e5m2"),
    # e2m1 encode — ``from_f4e2m1``'s twin, producing codes in [0, 16) on an integer carrier.
    # Unlike the fp8 encodes it cannot ride on the conversion to its result dtype: those convert
    # to an fp8 type whose constructor rounds, while an integer carrier would simply truncate the
    # value. So the render spells the rounding itself (``emmy_to_f4e2m1``).
    "to_f4e2m1": encode_f4,
}

# Second names of an operation (``sum`` is ``add``, ``amax`` is ``maximum``). Read at construction, so an op holds
# the one name of its operation and no table below names a second one.
_ALIASES: dict[str, str] = dict(OP_ALIASES)

_ARITY: dict[str, int] = {
    # ``np.where`` is a regular function rather than a ufunc, so it has no ``nin`` metadata.
    "where": 3,
}


def is_elementwise(name: str) -> bool:
    """Whether ``name`` is an elementwise function: registered above, or a numpy ufunc. It is asked of the name as
    it is given, ahead of the second names: a traced ``prod`` or ``sum`` is a reduction, and no product or sum of two
    operands, though its combine is that operation."""
    return name in _NAME_TO_FN or isinstance(getattr(np, name, None), np.ufunc)


class ElementwiseImpl(Wire):
    """Named scalar op — name + numpy callable + arity + reducer metadata.

    Construction resolves the callable from ``_NAME_TO_FN`` (non-numpy
    intrinsics) or ``getattr(np, name)`` for numpy-aligned names, and
    reads arity from the ufunc's ``nin`` or the explicit non-ufunc table.
    Unknown names raise. ``commutative`` / ``associative`` /
    ``identity`` / ``has_identity`` are computed properties reading from
    class-level tables keyed by name — the algebraic traits reassociation
    gates (split-K, cooperative tree-combine) query instead of matching op
    names.
    """

    wire_tag = "elementwise"

    def to_wire(self) -> str:
        return self.name

    @classmethod
    def from_wire(cls, value: object, where: str = "elementwise") -> ElementwiseImpl:
        if not isinstance(value, str):
            raise ValueError(f"{where} must be an op name")
        return cls(value)

    # Commutative ops — binary combines where ``op(a, b) == op(b, a)``.
    _COMMUTATIVE: frozenset[str] = COMMUTATIVE_OPS
    # Associative ops — binary combines where ``op(op(a, b), c) == op(a, op(b, c))``.
    # The reassociable reduce combines: a reduction over one of these may be
    # split / reordered (split-K, cooperative tree-combine) without changing
    # the result. ``subtract`` / ``divide`` are deliberately absent.
    _ASSOCIATIVE: frozenset[str] = ASSOCIATIVE_OPS
    # Reducer neutral elements — only meaningful when used as an Accum
    # combine or a ReduceOp.
    _IDENTITY: dict[str, float] = dict(OP_IDENTITY)
    # Selecting ops *choose* an existing input value (max/min family) rather
    # than accumulate magnitude — so an Accum over one may stay in the input
    # dtype, and the flash recognizer's rowmax keys off it.
    _SELECTING: frozenset[str] = SELECTING_OPS
    # semiring pairing — a reduce combine ``⊕`` mapped to the products ``⊗``
    # that distribute over it (``a·(b⊕c) == a·b ⊕ a·c``), so a contraction
    # ``Σ_k a⊗b`` is a matmul over ``⊕``. Only ``(+, ×)`` is exercised today;
    # the table is *data* so tropical ``(min, +)`` etc. is a one-line add when a
    # consumer exists — but DO NOT add unused semirings (simplicity-first).
    _SEMIRING: dict[str, frozenset[str]] = {"add": frozenset({"multiply"})}
    # Storage-decode ops — op name → the bits-carrier storage dtype token the op is
    # the decode cast for. This is the trait storage lowering keys on instead of op-name lists: a new storage
    # format registers its decode op here (one ``_NAME_TO_FN`` entry + one row)
    # and the binding arm covers it without change.
    _DECODES: dict[str, str] = {"from_f8e4m3": "f8e4m3", "from_f8e5m2": "f8e5m2"}
    # The operations a value of a loop kernel may hold: those of the crate's table, and the conversions of the packed
    # float types, which have no row there.
    _IN_LOOP: frozenset[str] = LOOP_OPS | _DECODES.keys() | {"to_f8e4m3", "to_f8e5m2", "from_f4e2m1", "to_f4e2m1"}

    def __init__(self, name: str) -> None:
        name = _ALIASES.get(name, name)
        fn = _NAME_TO_FN.get(name)
        if fn is None:
            fn = getattr(np, name, None)
        if fn is None:
            raise ValueError(f"unknown elementwise op name: {name!r} (not in numpy or _NAME_TO_FN)")
        self.name = name
        self._fn = fn
        self.arity = _ARITY.get(name, getattr(fn, "nin", 1))

    def __call__(self, *args):
        return self._fn(*args)

    def __reduce__(self):
        # The resolved ``_fn`` is a numpy ufunc or one of the lambdas in
        # ``_NAME_TO_FN`` — neither pickles cleanly. Serialize the name
        # and re-resolve on unpickle by going through ``__init__``.
        return (self.__class__, (self.name,))

    @property
    def commutative(self) -> bool:
        return self.name in self._COMMUTATIVE

    @property
    def associative(self) -> bool:
        return self.name in self._ASSOCIATIVE

    @property
    def identity(self) -> float | None:
        return self._IDENTITY.get(self.name)

    def seed(self, dtype: DataType) -> float | int | None:
        """What a fold by this op starts from at ``dtype``: its identity as the type holds it."""
        return None if self.identity is None else held(self.identity, dtype)

    @property
    def has_identity(self) -> bool:
        """True iff this op has a neutral element — i.e. it can seed an
        accumulator. The reassociation gates pair this with ``associative``
        / ``commutative`` to admit a reduce for split-K / tree-combine."""
        return self.identity is not None

    @property
    def selecting(self) -> bool:
        """True for ops that *select* an existing input value (the max/min
        family) instead of accumulating magnitude — an Accum over one may keep
        the input dtype rather than promote to the accumulating dtype."""
        return self.name in self._SELECTING

    @property
    def in_loop(self) -> bool:
        """Whether a value of a loop kernel may hold this operation. The frontend writes the text of any other one."""
        return self.name in self._IN_LOOP

    @property
    def decodes(self) -> str | None:
        """The storage dtype token this op is the decode cast for (``from_f8e4m3`` →
        ``"f8e4m3"``), else ``None``. The trait behind the dtype-directed decode rule: a
        bits-carrier element consumed at a value dtype converts by dtype, so the graph's
        decode op is absorbed wherever the consumer already converts (the render's promote,
        the mma fragment load) — and the tile binding arm asks THIS trait, never an op-name
        list, to recognize a decode cone's leaf."""
        return self._DECODES.get(self.name)

    @property
    def semiring_product(self) -> bool:
        """True iff this op is a ``⊗`` in some semiring (today only
        ``multiply``) — the op-name-free 'is this a matmul / square product'
        query. The unary counterpart of the binary ``distributes_over``."""
        return any(self.name in prods for prods in self._SEMIRING.values())

    def distributes_over(self, reduce: ElementwiseImpl) -> bool:
        """True iff this op (``⊗``) distributes over the reduce combine
        ``reduce`` (``⊕``) — i.e. ``Σ_k a⊗b`` is a contraction / matmul over
        ``⊕``."""
        return self.name in self._SEMIRING.get(reduce.name, frozenset())

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ElementwiseImpl) and self.name == other.name

    def __hash__(self) -> int:
        return hash(self.name)

    def __repr__(self) -> str:
        return f"ElementwiseImpl({self.name!r})"


# ---------------------------------------------------------------------------
# Algebraic-role queries — the op-name-free helpers the partition planner,
# atom-cell matchers, and flash recognizer ask instead of string-matching
# ``"multiply"`` / ``"add"`` / ``"maximum"``.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Reduce spelling registry — the single op-keyed table behind the sites that
# switch on the reduce op name: ``Accum``'s host C++ render (``+=`` / ``*=`` /
# ``std::fmax`` / ``std::fmin``) and ``ReduceOp.forward`` / ``ScanOp.forward`` (the numpy
# interpreter reductions).
# ---------------------------------------------------------------------------


class ReduceSpelling(NamedTuple):
    infix: str | None  # binary-expression operator (``a + b``), or None for a call form
    compound: str | None  # compound assignment (``name += rhs``), or None
    intrinsic: str | None  # C++ function (``std::fmax`` / ``std::fmin``), or None
    np_reduce: Callable  # numpy axis reduction (keepdims)
    np_scan: Callable | None  # numpy cumulative (scan), or None if scan is undefined


_REDUCE_SPELLING: dict[str, ReduceSpelling] = {
    "add": ReduceSpelling("+", "+=", None, np.sum, np.cumsum),
    "multiply": ReduceSpelling("*", "*=", None, np.prod, np.cumprod),
    "maximum": ReduceSpelling(None, None, "std::fmax", np.fmax.reduce, np.fmax.accumulate),
    "minimum": ReduceSpelling(None, None, "std::fmin", np.fmin.reduce, np.fmin.accumulate),
}


def reduce_spelling(op: ElementwiseImpl) -> ReduceSpelling:
    """The render data for a reduce combine, defaulting to additive (``+=``)
    for non-reduce / unknown ops — matches ``Accum``'s render's legacy fallback."""
    return _REDUCE_SPELLING.get(op.name, _REDUCE_SPELLING["add"])
