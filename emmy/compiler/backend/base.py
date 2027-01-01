"""Backend abstraction for compiling and running a ``Graph``.

A Backend lowers a ``Graph`` to a backend-specific runnable artifact and
executes it. Each backend (NumPy, Loop, CUDA, ...) implements this
interface; all backends share the same call surface:

    compiled = backend.compile(graph)
    result, pre = backend.run(compiled, input_data={...})
    outputs    = result.outputs   # dict[name, ndarray]
    elapsed    = result.time_ms

``run()`` always returns a 2-tuple ``(RunResult, T | None)``. ``T`` is
whatever the optional ``pre_run`` callback returned; with no callback
it is ``None``. ``pre_run`` runs once before the backend executes the
graph and inside whatever serialization the backend uses
(``gpu_lock()`` on the CUDA backend) — accuracy tests use this to
compute a torch eager reference on the same GPU window the emmy
launches will see, so peer-worker CUDA activity can't interleave
between the eager forward and the emmy comparison.

Individual backends may do different internal lowerings: the CUDA backend
calls ``run_pipeline`` through the full chain (decomposition →
optimization → fusion → tile → lowering/cuda), the Loop
backend stops after fusion, and the numpy backend walks the graph
directly. From the caller's perspective the interface is identical.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from emmy import config
from emmy.compiler.dtype import BF16, DataType, decode_bf16, encode_bf16
from emmy.compiler.ir.base import ConstantOp, InputOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.tensor.ir import BitcastOp, CastOp, ElementwiseOp
from emmy.compiler.loader.binder import record_value

if TYPE_CHECKING:
    from emmy.compiler.graph import Graph


def resolve_tune_db(value: Path | str | None) -> Path | None:
    """Resolve the ``tune_db=`` constructor argument.

    - ``None`` → ``None`` (no DB; test-isolation default).
    - ``"auto"`` → ``EMMY_TUNE_DB`` env → ``~/.cache/emmy/autotune.db``
      (shared resolution in :func:`emmy.config.tune_db_path`). The result
      is returned regardless of whether the file exists; ``compile()`` skips
      opening it when missing.
    - Explicit ``Path`` / ``str`` → that path (no env lookup).
    """
    if value is None:
        return None
    if value == "auto":
        return config.tune_db_path()
    return Path(value)


@dataclass
class RunResult:
    """Result of running a program: outputs as ndarrays + optional wall-time. ``taps`` holds the intermediate buffers
    the caller named in ``Backend.run``'s ``taps``, as the program computed them."""

    outputs: dict[str, Any]  # actually dict[str, np.ndarray] at runtime
    time_ms: float | None = None
    taps: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class LaunchTime:
    """Per-launch GPU-event timing inside a benchmark run.

    ``time_ms`` is the median over ``samples`` (the canonical selection
    statistic — robust to single-iter outliers from host framing
    jitter). ``samples`` carries every measured per-iter latency in
    ms so callers downstream (e.g. ``search.bench_record``) can
    compute min/max/mean/variance without re-running the bench."""

    idx: int
    kernel_name: str
    time_ms: float
    samples: tuple[float, ...] | None = None


@dataclass
class BenchmarkResult:
    """Result of benchmarking a program."""

    time_ms: float
    min_ms: float | None = None
    max_ms: float | None = None
    num_launches: int = 0
    per_launch: list[LaunchTime] | None = None
    # Timings came from CUDA-graph-captured launch windows (pure GPU time, no
    # per-launch dispatch gaps). False when capture was disabled or failed and
    # the bench fell back to plain launches — callers that pair this result
    # with peer torch timings use the flag to keep one table single-semantics.
    captured: bool = False
    # Why a graph asked for could not be captured, the launches' or the whole program's: the headline time then holds
    # host launches, or sums kernels replayed alone, and stands beside no captured one.
    capture_error: str | None = None
    # Whole-program time per iteration, measured as replays of ONE CUDA graph
    # holding every launch in program order (median / min over measured iters).
    # ``time_ms``/``min_ms`` sum per-launch windows that each replay a single
    # kernel back-to-back — accurate per-kernel, but the sum is not an
    # end-to-end number (no cross-kernel cache effects, no inter-kernel gaps).
    # Populated automatically for multi-launch programs when capture held;
    # ``None`` for single-launch programs (the solo window IS the program
    # time) and when capture was off or fell back.
    e2e_ms: float | None = None
    e2e_min_ms: float | None = None

    @property
    def launch_sum_us(self) -> float:
        """The per-launch windows summed, in microseconds, each launch at its fastest sample."""
        return (self.min_ms if self.min_ms is not None else self.time_ms) * 1000

    @property
    def total_us(self) -> float:
        """The program's headline microseconds: its fastest whole-program replay when the bench captured one, else
        :attr:`launch_sum_us`. A stored latency and a reported one are this number."""
        return self.e2e_min_ms * 1000 if self.e2e_min_ms is not None else self.launch_sum_us

    @property
    def timing_semantics(self) -> str:
        """What :attr:`total_us` timed."""
        if self.e2e_min_ms is not None:
            return "whole_program_e2e"
        return "single_launch" if (self.num_launches or len(self.per_launch or [])) <= 1 else "per_launch_sum"

    def launch_us(self) -> dict[int, float]:
        """Each launch's fastest sample in microseconds, by launch index."""
        return {lt.idx: (min(lt.samples) if lt.samples else lt.time_ms) * 1000 for lt in self.per_launch or []}


class Backend(ABC):
    """Abstract backend: Graph → compiled artifact → run."""

    # Short identifier used by the autotune ``perf`` table to partition
    # measurements by which backend produced them (so e.g. the CUDA
    # backend and the loop interpreter can share a DB without clobber).
    # Subclasses override.
    name: str = "stub"

    # Bench budgets. The underscored attributes hold each caller's own policy value
    # (constructor argument on ``CudaBackend``; class default elsewhere); the public
    # properties read the paired ``EMMY_BENCH_*`` env var live through ``emmy.config``
    # (the env owner) with that value as the default, so one env override reaches every
    # bench path uniformly — including the bench-worker subprocess, which inherits the
    # env. Never cache a property read at import.
    #
    # Wall-clock cap on the NVRTC-compile stage of a single
    # ``benchmark()`` call. Enforced at the C-call boundary after compile
    # finishes so the worker raises cleanly and no daemon thread is ever
    # left holding the CUDA context. Autotune cache pins ``bench_fail``
    # latency to (this + ``bench_run_timeout_s``). Default 30 s gives the
    # whole-graph compile/run commands headroom for a large kernel's ptxas
    # assembly; the ``tune`` sweep overrides it (single kernels) — see ``commands/tune.py``.
    _bench_compile_timeout_s: float = 30.0
    # Cumulative GPU-time cap on the iter loop. Enforced *after* each
    # iter completes — checked against the running sum of per-launch
    # event-measured ms. Catches the case where every iter is just
    # under the per-launch ``_KERNEL_TIMEOUT_MS`` watchdog (e.g. 999 ms
    # × 20 iters = 20 s of GPU time) which the watchdog by design lets
    # through. Distinct from a wall-clock cap so host framing
    # overhead doesn't artificially shrink the budget for tiny ops.
    _bench_run_timeout_s: float = 10.0

    @property
    def bench_compile_timeout_s(self) -> float:
        return config.bench_compile_timeout_s(self._bench_compile_timeout_s)

    @property
    def bench_run_timeout_s(self) -> float:
        return config.bench_run_timeout_s(self._bench_run_timeout_s)

    @abstractmethod
    def compile(self, graph: Graph) -> Any:
        """Lower a ``Graph`` to a backend-specific runnable artifact."""

    def run(
        self,
        compiled: Any,
        *,
        input_data: dict[str, np.ndarray] | None = None,
        pre_run: Callable[[], Any] | None = None,
        taps: tuple[str, ...] = (),
    ) -> tuple[RunResult, Any]:
        """Execute; return ``(RunResult, pre_run_result)``, plus the intermediate buffers named in ``taps``.

        ``pre_run`` runs once before the backend executes the graph and
        inside whatever serialization the backend uses (the GPU lock on
        :class:`~emmy.compiler.backend.cuda.backend.CudaBackend`).
        Its return value flows through as the tuple's second element.
        With no callback the second element is ``None``.

        Default implementation walks ``compiled`` (a ``Graph``) in topological
        order and dispatches every compute node through ``op.forward``. Inputs
        and externally bound ``ConstantOp``s (``value=None``) come from
        ``input_data``. A ``ConstantOp.value`` is fixed at compile time; changing
        it requires recompilation, since lowering may already have consumed it.
        ``LoopOp.forward`` plugs into this same walk, so post-fusion
        graphs interpret identically — used by ``NumpyBackend`` and
        ``LoopBackend``. Backends with native runtimes (e.g. CUDA) override.
        """
        pre_result = pre_run() if pre_run is not None else None
        input_data = input_data or {}
        input_set = set(compiled.inputs)
        values: dict[str, np.ndarray] = {}

        # Symbolic dims bind from the supplied input array shapes (mirrors
        # ``CudaBackend.run``): each atomic symbolic input dim records its
        # runtime size; downstream node shapes — possibly composite Dim
        # expressions — resolve via ``expression.eval(sym_env)``.
        sym_env = compiled.symbolic_env(input_data)

        def _shape_of(t) -> tuple[int, ...]:  # noqa: ANN001
            return tuple(d.as_static() if d.is_static else int(d.expression.eval(sym_env)) for d in t.shape)

        t0 = time.perf_counter()
        for nid in compiled.topological_order():
            node = compiled.nodes[nid]
            shape = _shape_of(node.output)

            dtype_np = node.output.dtype.np

            if nid in input_set:
                # Every buffer of an input node binds from input_data by name
                # (a synthetic MIMO boundary exposes its aux buffers as inputs).
                for buf, t in zip(node.buffer_names(), node.outputs, strict=True):
                    if buf not in input_data:
                        raise KeyError(f"Missing input for node {nid!r}")
                    values[buf] = _coerce(input_data[buf], _shape_of(t), t.dtype)
                continue

            if isinstance(node.op, ConstantOp):
                if nid in input_data:
                    values[nid] = _coerce(input_data[nid], shape, node.output.dtype)
                elif node.op.value is not None:
                    values[nid] = _coerce([node.op.value], shape, node.output.dtype)
                elif (generated := record_value(node.op, {})) is not None:
                    # A self-contained constant — a table the program built from literals — is its own source.
                    values[nid] = _coerce(generated, shape, node.output.dtype)
                else:
                    raise KeyError(f"ConstantOp {nid!r} has no value and was not supplied in input_data")
                continue

            if isinstance(node.op, InputOp):
                continue

            # A body op's ``forward`` zips its arrays with its own input order, which a bare op derives from its body;
            # the node's edge order is the same set, so bind by name. A buffer an output is stored over
            # (``Tensor.alias``) is an edge the body never loads: it seeds the output instead.
            aliased = {t.name: values[t.alias] for t in node.outputs if t.alias is not None}
            op_inputs = set(getattr(node.op, "inputs", ()))
            # An elementwise op takes its operands by position, one buffer twice in ``x * x``.
            by_name = not isinstance(node.op, ElementwiseOp) and op_inputs == set(node.inputs) - {t.alias for t in node.outputs}
            order = list(node.op.inputs) if by_name else list(node.inputs)
            args = [
                decode_bf16(values[inp]) if not isinstance(node.op, BitcastOp) and compiled.buffer(inp).dtype == BF16 else values[inp]
                for inp in order
            ]
            if isinstance(node.op, ElementwiseOp) and dtype_np.kind == "f":
                args = [a.astype(np.promote_types(a.dtype, dtype_np), copy=False) if a.dtype.kind == "f" else a for a in args]
            # CastOp.forward sees BF16's uint16 carrier; numeric conversion belongs here.
            if isinstance(node.op, CastOp) and node.op.dtype == "bf16":
                result = args[0]
            elif aliased and isinstance(node.op, LoopOp):
                result = node.op.forward(*args, aliased=aliased)
            else:
                result = node.op.forward(*args)
            # A multi-output node's ``forward`` returns a tuple matched
            # positionally to ``node.outputs``; values store per BUFFER.
            results = result if isinstance(result, tuple) else (result,)
            bufs = node.buffer_names()
            if len(results) != len(bufs):
                raise ValueError(f"node {nid!r}: forward returned {len(results)} values for {len(bufs)} outputs")
            # An op that names its outputs returns them in its own order, which a body's canonical order may have
            # moved away from the node's: match them by name.
            op_outputs = tuple(getattr(node.op, "outputs", ()))
            if set(op_outputs) == {t.name for t in node.outputs} and len(op_outputs) == len(bufs):
                by_name = dict(zip(op_outputs, results, strict=True))
                results = tuple(by_name[t.name] for t in node.outputs)
            for buf, t, r in zip(bufs, node.outputs, results, strict=True):
                values[buf] = _coerce(r, _shape_of(t), t.dtype, preserve_bits=isinstance(node.op, BitcastOp))

        elapsed = (time.perf_counter() - t0) * 1000
        outputs = {name: values[name] for name in compiled.outputs}
        return RunResult(outputs=outputs, time_ms=elapsed, taps={name: values[name] for name in taps}), pre_result


def _coerce(data, shape: tuple[int, ...], dtype: DataType | None = None, *, preserve_bits: bool = True) -> np.ndarray:
    if dtype == BF16:
        source = np.asarray(data)
        arr = source if preserve_bits and source.dtype == np.uint16 else encode_bf16(source)
    else:
        arr = np.asarray(data, dtype=dtype.np if dtype is not None else np.float32)
    if shape and arr.shape != shape:
        arr = arr.reshape(shape)
    return arr
