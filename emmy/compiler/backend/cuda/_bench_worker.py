"""Persistent benchmark worker — runs bench / comparison jobs (:func:`_run_job`) in
an isolated subprocess so the parent can SIGKILL on wall-timeout and
the dirty CUDA stream (or a non-terminating kernel) dies with the child.

Protocol (length-prefixed pickle on stdin/stdout):

- Parent writes ``<8-byte little-endian length><pickled request>``.
- One request shape, handled by :func:`_run_job`: ``{"graph": Graph, "torch_spec": None | (...), ...}``.
  ``torch_spec`` selects the work — ``None`` is a pure emmy bench (``run --bench``'s pinned golden / ``--ab`` /
  ``--tune`` rows; ``kwargs`` carries warmup / num_iters / timeouts, an optional ``run_inputs`` ndarray dict adds one
  pre-bench execution on those inputs with the outputs returned — the wrong-answer gate's
  measurement side), otherwise the deployable eager / torch.compile / emmy comparison
  (``run --bench``'s greedy row), rebuilt and run *here* so a hung kernel
  hangs this child (SIGKILL-recoverable). A ``trace_args`` comparison honors two extra flags:
  ``accuracy`` (bind the rebuilt module's real inputs, run the emmy program on them, compare vs
  eager — the verdict rides back as ``accuracy_error``, and a numeric failure skips the bench)
  and ``want_ref`` (return that run's ``(input_data, outputs)`` as ``run_io`` — the reference
  the parent feeds each pinned row's wrong-answer check; under ``strict_accuracy`` the outputs are
  eager's, which a strict pinned row is held to).
- Response: ``{"ok": True, "result": BenchmarkResult, "results": dict|None, "torch_available": bool,
  "captured": bool, "run_outputs": dict|None, "accuracy_error": str|None, "run_io": tuple|None,
  "greedy_error": str|None, "reference_run_us": float|None}``
  or ``{"ok": False, "error": str, "traceback": str, "cache_miss": bool, "compile_budget": bool,
  "_retire_worker": bool}`` on exception — the two kind flags rebuild parent-side the exception
  kinds a pickled string loses; ``_retire_worker`` is the child's own verdict that its context is
  done for (both response shapes carry it).
- Ahead of its response the worker sends ``{"waiting": True}`` when it starts to wait for the GPU lock and
  ``{"waiting": False}`` once it holds it: the parent's time limit stands still in between.
- Worker imports the runtime / torch lazily on first request, writes ``<8-byte length><pickled response>``.
- EOF on stdin (or parent SIGKILL) terminates the worker.

Errors raised inside ``benchmark_program`` (bench_compile_timeout_s,
bench_run_timeout_s, per-launch ``_KERNEL_TIMEOUT_MS``) propagate back
as ``ok: False`` and the parent surfaces them as ``RuntimeError``. A
``bench_compile_timeout_s`` overrun is the one kind the caller must tell apart — it measured
no latency — so it rides back as ``compile_budget: True`` and the parent re-raises it as such.

A failing bench may have left the CUDA context in a sticky-error state: an
illegal / misaligned memory access corrupts the context so that *every*
subsequent CUDA call returns the same error until the context is destroyed.
Reusing the worker would then cascade identical false bench_fails across all
later configs. So after any error we probe the context (:func:`_context_dirty`)
and, if it's poisoned — or a hung kernel holds it, which no probe can tell —
answer with ``_retire_worker: True`` and stop serving. The parent SIGKILLs and
reaps the child on that flag (``program.py`` ``_AsyncBenchWorker.run_job``)
rather than waiting for an exit of its own: a hung kernel stays resident until
its context dies, and the interpreter's CUDA teardown blocks behind it, so a
child left to exit by itself is a zombie that still holds the GPU and wedges
the next request before its first launch. Benign failures (NVRTC compile
errors, OOM that's cleaned up) leave the context healthy and keep the worker
alive, so they don't pay the respawn cost.
"""

from __future__ import annotations

import asyncio
import os
import pickle
import sys
import traceback


def _read_n(fd: int, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        chunk = os.read(fd, n - len(out))
        if not chunk:
            return bytes(out)  # short read → caller treats as EOF
        out.extend(chunk)
    return bytes(out)


class InputsCacheMissError(RuntimeError):
    """A job referenced ``run_inputs_key`` but this worker holds no cached inputs for it —
    the worker respawned since the inputs were shipped. The parent retries once with the
    inputs included (``benchmark_pinned_isolated_async``)."""


# Reference inputs cached across jobs of one run session (the pinned-row wrong-answer
# gate re-executes every row on the SAME greedy inputs — ~hundreds of MB on the big
# --code shapes, shipped once instead of per row). One entry: a new key evicts the old.
_RUN_INPUTS_CACHE: dict[str, dict] = {}


def _hung(exc: BaseException) -> bool:
    """``True`` iff ``exc`` is the per-launch hung-kernel watchdog. A hung kernel is still
    resident on the device, so :func:`_context_dirty`'s ``deviceSynchronize`` probe would block
    on it forever — treat it as dirty without probing, so the worker answers promptly and the
    parent's SIGKILL (``_retire_worker``) ends the context that holds the kernel."""
    from emmy.compiler.backend.cuda.program import HungKernelError

    return isinstance(exc, HungKernelError) or isinstance(exc.__cause__, HungKernelError)


async def _run_job(req: dict) -> dict:
    """Run one bench job; return ``{"result": BenchmarkResult, "results": dict|None,
    "torch_available": bool, "captured": bool}`` (``captured``: Emmy's timing came from
    CUDA-graph-captured windows; a side without one has its reason in ``results``).

    ``req["torch_spec"]`` picks the work — a pure emmy bench is just the comparison with a
    no-op torch request:

    - ``None`` → the emmy-only autotune bench (``benchmark_program``), no torch comparison.
    - ``("trace_args", {code/input/adapter/layer/seq_len/dynamic})`` → ``load_or_trace`` rebuilds the real
      module here (HF model id or ``--code`` expression) → ``bench_full_model_real``.
    - ``("frontend_graph", Graph | None)`` → ``bench_lowered_vs_torch`` (per-kernel reproducer).

    Rebuilding the torch side **here** (not pickling a live module) means a hung emmy kernel
    hangs *this* child, which the parent SIGKILLs — recovering the device."""
    from emmy.compiler.backend.correctness import reference_precision
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    with pinned_knobs({**req.get("precision", {}), "COLD_CACHE": req.get("cold_cache", False)}):
        spec = req.get("torch_spec")
        if spec is None:
            from emmy.compiler.backend.cuda.program import benchmark_program

            run_outputs = None
            run_inputs, key = req.get("run_inputs"), req.get("run_inputs_key")
            if key is not None and run_inputs is not None:
                for array in run_inputs.values():
                    if hasattr(array, "setflags"):
                        array.setflags(write=False)  # every row reads the same values: its bytes are made once
                _RUN_INPUTS_CACHE.clear()
                _RUN_INPUTS_CACHE[key] = run_inputs
            elif key is not None:
                run_inputs = _RUN_INPUTS_CACHE.get(key)
                if run_inputs is None:
                    raise InputsCacheMissError(f"run_inputs {key!r} not cached in this worker (respawned?) — resend with the inputs")
            if run_inputs is not None:
                # One pre-bench execution on the caller's inputs — the pinned-row
                # wrong-answer gate's measurement side (outputs cross back as ndarrays;
                # ``CudaBackend.run`` resolves symbolic output shapes from the inputs).
                # The inputs are the greedy lowering's: a weight this row reads in the
                # other layout is bound from them, never left unbound.
                from emmy.compiler.backend.cuda.backend import CudaBackend
                from emmy.compiler.pipeline.passes.tile._layout import layout_inputs

                run_inputs = layout_inputs(req["graph"], run_inputs)

                run_result, _ = CudaBackend(bench_compile_timeout_s=60.0, bench_run_timeout_s=60.0).run(req["graph"], input_data=run_inputs)
                run_outputs = run_result.outputs
            # Timed on the reference inputs when the row has them, so the pinned row, the
            # greedy row and the torch table all read the same values.
            result = benchmark_program(req["graph"], input_data=run_inputs, **req["kwargs"])
            return {"result": result, "results": None, "torch_available": False, "captured": result.captured, "run_outputs": run_outputs}

        from emmy.compiler.backend.cuda.backend import CudaBackend

        # In-process within this child — the parent's SIGKILL is the wall-timeout backstop.
        backend = CudaBackend(bench_compile_timeout_s=60.0, bench_run_timeout_s=60.0)
        kind, payload = spec
        accuracy_error = run_io = correctness = greedy_error = reference_run_us = stats_sym_env = None
        retire_worker = False
        if kind == "frontend_graph":
            from emmy.compiler.backend.cuda.compare import bench_lowered_vs_torch

            want_reference = req.get("want_ref", False) or req.get("strict_accuracy", False)
            refs, ref_times, sym_envs = [], [], []
            try:
                response = await bench_lowered_vs_torch(
                    payload,
                    req["graph"],
                    backend,
                    seed=req["seed"],
                    do_bench=True,
                    warmup=req["warmup"],
                    iters=req["iters"],
                    bench_backends=req["bench_backends"],
                    ref_out=refs if want_reference else None,
                    ref_us_out=ref_times if want_reference else None,
                    sym_env_out=sym_envs,
                    strict_accuracy=req.get("strict_accuracy", False),
                    return_reference=want_reference,
                    ahead=req.get("ahead", ()),
                )
                results, bench, avail, captured, accuracy_error = response[:5]
                if want_reference:
                    correctness, run_io = response[5:]
                if any(isinstance(us, str) for us in (results or {}).values()):
                    # A torch backend that died of a device-side assert took the context with it; the Emmy
                    # number it was timed after is good, the next job is not.
                    retire_worker = _context_dirty()
            except RuntimeError as exc:
                # An embedded Loop golden has no Torch twin. Its first greedy execution can
                # finish and produce the candidates' same-input reference before a later
                # repeated timing crosses the watchdog. Preserve only that completed
                # reference; the parent marks greedy timing failed and never selects it.
                if payload is not None or not refs:
                    raise
                results, bench, avail, captured, accuracy_error = None, None, False, False, None
                greedy_error = f"{type(exc).__name__}: {exc}"
                retire_worker = _hung(exc)
            if run_io is None:
                run_io = refs[0] if refs else None
            reference_run_us = ref_times[0] if ref_times else None
            stats_sym_env = sym_envs[0] if sym_envs else None
        elif kind == "trace_args":
            import types

            from emmy.commands.compile import load_or_trace
            from emmy.compiler.backend.cuda.compare import bench_full_model_real

            _, _, bundle = load_or_trace(types.SimpleNamespace(**payload))
            if bundle is None:
                raise RuntimeError("trace_args produced no runnable module (embedded or debug IR has none)")
            module, args_t, kwargs = bundle
            input_data = None  # bound by the correctness gate below; the bench then times emmy on them too
            if req.get("accuracy") or req.get("strict_accuracy") or req.get("want_ref"):
                # The run path's correctness gate, in-child: bind the rebuilt module's real
                # inputs, run the emmy program on them, compare vs the eager forward. A
                # numeric failure skips the bench — the parent aborts on the verdict, so
                # benching a miscompiling program would be wasted GPU time. ``want_ref``
                # ships this run's (inputs, outputs) back as the pinned rows' wrong-answer
                # reference (bounded: pinned rows only exist for --code inputs).
                from emmy.compiler.backend.correctness import (
                    check_accuracy,
                    comparison_outputs,
                    eager_output,
                    eager_outputs_by_name,
                    strict_correctness_proof,
                )
                from emmy.compiler.backend.gpu_lock import torch_gpu_lock
                from emmy.compiler.loader.binder import bind_inputs

                input_data = bind_inputs(req["graph"], module, args_t, kwargs, checkpoint=payload.get("input"))
                run_result, _ = backend.run(req["graph"], input_data=input_data)
                run_outputs = comparison_outputs(run_result.outputs, req["graph"])
                reference_outputs = run_outputs
                if req.get("accuracy") or req.get("strict_accuracy"):
                    with torch_gpu_lock(), reference_precision():
                        eager_out = eager_output(module, args_t, kwargs)
                    if req.get("strict_accuracy"):
                        correctness = strict_correctness_proof(run_outputs, eager_out)
                        # A strict pinned row is held to eager directly, as the greedy row is.
                        reference_outputs = eager_outputs_by_name(run_outputs, eager_out, req["graph"])
                        if correctness["status"] != "pass":
                            accuracy_error = f"strict eager correctness failed: {correctness.get('error', 'tolerance exceeded')}"
                    else:
                        accuracy_error = check_accuracy(run_outputs, eager_out)
                    if accuracy_error is not None:
                        return {
                            "result": None,
                            "results": None,
                            "torch_available": True,
                            "captured": False,
                            "accuracy_error": accuracy_error,
                            "run_io": None,
                        }
                if req.get("want_ref"):
                    run_io = (input_data, reference_outputs)
            results, bench, captured = await bench_full_model_real(
                module,
                args_t,
                kwargs,
                req["graph"],
                backend,
                warmup=req["warmup"],
                iters=req["iters"],
                bench_backends=req["bench_backends"],
                input_data=input_data,
            )
            avail = True
        else:
            raise ValueError(f"unknown torch_spec kind: {kind!r}")
        return {
            "result": bench,
            "results": results,
            "torch_available": avail,
            "captured": captured,
            "accuracy_error": accuracy_error,
            "run_io": run_io,
            "greedy_error": greedy_error,
            "reference_run_us": reference_run_us,
            "sym_env": stats_sym_env,
            "_retire_worker": retire_worker,
            "correctness": correctness,
        }


def _context_dirty() -> bool:
    """``True`` iff the live CUDA context is in a sticky-error state.

    A context synchronize surfaces a context-wide sticky error (e.g.
    ``CUDA_ERROR_MISALIGNED_ADDRESS`` / ``CUDA_ERROR_ILLEGAL_ADDRESS``) left by
    a prior illegal access — those keep returning the same status on every call
    until the context is torn down. Returns ``False`` when no context exists in this
    worker (a compile-only failure touches no context), or when the sync succeeds."""
    from emmy.compiler.backend.cuda.device import context_poisoned

    return context_poisoned()


def main() -> None:
    # A bench worker never dumps compiler artifacts — but a child-built ``CudaBackend()``
    # defaults its dump to ``CompilerDump.from_env()``, whose ``__post_init__`` rmtrees the
    # directory. With ``EMMY_DUMP_DIR`` inherited from the parent that would wipe the
    # parent's dump while the run still reads it.
    from emmy import config
    from emmy.compiler.backend import gpu_lock

    os.environ.pop(config.DUMP_DIR, None)
    in_fd = sys.stdin.buffer.fileno()
    out_fd = sys.stdout.buffer.fileno()

    def send(resp: dict) -> None:
        payload = pickle.dumps(resp, protocol=pickle.HIGHEST_PROTOCOL)
        for part in (len(payload).to_bytes(8, "little"), payload):
            pending = memoryview(part)
            while pending:
                pending = pending[os.write(out_fd, pending) :]

    gpu_lock.on_wait = lambda waiting: send({"waiting": waiting})
    while True:
        header = _read_n(in_fd, 8)
        if len(header) < 8:
            return
        n = int.from_bytes(header, "little")
        body = _read_n(in_fd, n)
        if len(body) < n:
            return
        dirty = False
        try:
            result = asyncio.run(_run_job(pickle.loads(body)))
            dirty = bool(result.get("_retire_worker", False))
            resp = {"ok": True, **result}
        except BaseException as exc:  # noqa: BLE001 — surface every failure mode to the parent
            from emmy.compiler.backend.cuda.program import CompileBudgetExceeded, KernelAheadError

            # A bare ``SystemExit`` repr hides the cause (a CLI-style ``sys.exit`` after a
            # logged error) — point the parent at the traceback + stderr, where it lives.
            error = (
                f"child exited via sys.exit({exc.code}) — the cause is in the traceback / child stderr"
                if isinstance(exc, SystemExit)
                else repr(exc)
            )
            dirty = _hung(exc) or _context_dirty()
            resp = {
                "ok": False,
                "error": error,
                "traceback": traceback.format_exc(),
                "cache_miss": isinstance(exc, InputsCacheMissError),
                "compile_budget": isinstance(exc, CompileBudgetExceeded),
                "ahead": isinstance(exc, KernelAheadError),
                # The parent retires a dirty child itself (SIGKILL + reap): the ``return`` below
                # cannot end a hung kernel's context — the interpreter's CUDA teardown blocks
                # behind the resident kernel, and a request sent to that zombie wedged the next
                # candidate before its first launch.
                "_retire_worker": dirty,
            }
        send(resp)
        if dirty:
            # Corrupted context — don't serve more requests from it. Exit so the
            # parent respawns a fresh context on its next bench (program.py
            # ``_AsyncBenchWorker.run_job`` re-spawns when the proc is dead).
            return


if __name__ == "__main__":
    main()
