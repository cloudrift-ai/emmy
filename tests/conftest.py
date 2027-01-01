"""Shared pytest fixtures for all test modules."""

import ctypes
import functools
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from emmy import gpu
from tests import stale_goldens
from tests.off_lane import asked_for

# Cross-process GPU lock for CUDA tests. Set on conftest import so every
# xdist worker (and any subprocess it spawns) coordinates on the same
# path. With this set, ``CudaBackend.run`` (via
# :func:`emmy.compiler.backend.cuda.program.run_program`) holds the
# lock end-to-end across compile + allocate + ``pre_run`` callback +
# kernel launches + ``.get()``. Tests that compare emmy against
# torch eager pass ``pre_run=<eager closure>`` so the eager forward
# and the emmy launches share one uninterrupted GPU window —
# without this serialization, peer-worker CUDA activity interleaves
# with our kernels and the per-position fp32 rounding drift breaks
# the accuracy comparison.
# Per-uid path: on a multi-user runner the first user's lock file (mode 0644, sticky /tmp)
# is unopenable by everyone else, so a shared path fails the run with PermissionError
# instead of serializing (CI run 32339655489). Cross-user serialization was never real.
os.environ.setdefault("EMMY_GPU_LOCK", f"/tmp/emmy-gpu-{os.getuid()}.lock")

# The CPU lane sees no CUDA device at all. A host with a card but CPU-only torch (the CI runners)
# cannot run a kernel, yet the runtime still reaches the card through the driver and the prior
# features its SM count and memory, so a pick, and the kernel count a test asserts, followed
# whichever card the runner happened to hold. Hidden, every CPU lane features the default card.
if not torch.cuda.is_available():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

# A kernel's PTX is written for a card, and with no device to answer a compile has none unless one is named: the CPU
# lane names the card it features, as ``--target`` would. ``None`` where a device answers.
_LANE_TARGET = None if torch.cuda.is_available() else gpu.DEFAULT_GPU.compute_capability

# Emmy's CPU-parallel work (a cold-pool draw, a dataset export) runs a process per core by default. The suite
# already runs a worker per core, so a test runs it in its own process instead; the results are the same either way.
os.environ.setdefault("EMMY_WORKERS", "1")
# It also draws a smaller cold pool than a deploy (8192): the suite asserts picks, not their quality, and the prior
# reproduction gate draws the same size. The gate's cost is near-linear in it; 2000 made the gate 62 percent of the
# CI job.
os.environ.setdefault("EMMY_POOL_DRAW", "512")

# The session's own tune DB, fresh and removed at exit, unless the caller points ``EMMY_TUNE_DB`` at
# one. The default ``~/.cache/emmy/autotune.db`` is machine-local, mutable evidence: a CLI compile
# picks from its rows, so the same test would decide differently on a box that once measured.
# Set on import, like the lock above, so the xdist workers and every subprocess share the one file.
if "EMMY_TUNE_DB" not in os.environ:
    _TUNE_DB_DIR = tempfile.TemporaryDirectory(prefix="emmy_test_tune_db_")
    os.environ["EMMY_TUNE_DB"] = os.path.join(_TUNE_DB_DIR.name, "autotune.db")


# ── CUDA context poisoning containment ──────────────────────────────
# An illegal / misaligned access leaves the CUDA context in a STICKY error
# state: every later CUDA call in the process returns that same status until
# the context is torn down, which no in-process caller can do. So one faulting
# test silently takes down every later CUDA test in its xdist worker — the run
# that motivated this reported 1 failure and 51 errors, and all 51 named
# innocent tests, because ``--dist=loadgroup`` keeps the whole ``cuda`` group on
# one worker. Worse, the fault does not have to fail anything: an
# ``xfail(strict=False)`` swallows it as an expected failure and the context
# stays poisoned regardless.
#
# The probe is the one the bench worker already trusts
# (``_bench_worker._context_dirty``): a ``deviceSynchronize`` surfaces the
# sticky status. Running it after every test buys the attribution — the process
# stops at the test that poisoned the context, so the culprit is named instead
# of the first innocent bystander. Under xdist the controller then restarts the
# worker on a fresh context and reschedules the rest of its queue, so the run
# still finishes and reports exactly one failure.
def _cuda_context_poisoned() -> bool:
    """Whether the live CUDA context is in a sticky-error state.

    ``False`` when no CUDA context can exist: ``torch.cuda.is_available()`` is
    the CPU-lane gate, and the runtime reports ``False`` itself when nothing in
    this worker ever created a context.
    """
    from emmy.compiler.backend.cuda.device import context_poisoned

    return torch.cuda.is_available() and context_poisoned()


#: Node id of the test that poisoned the context, set the moment it is detected and
#: consumed by the next test's setup — see :func:`pytest_runtest_setup`.
_POISONED_BY: str | None = None


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item):
    global _POISONED_BY
    if _POISONED_BY is not None or not _cuda_context_poisoned():
        return
    _POISONED_BY = item.nodeid
    print(
        f"\nCUDA CONTEXT POISONED by {item.nodeid}\n"
        "The context is in a sticky-error state, so every later CUDA call in this process "
        "returns the same error. This process will stop before the next test rather than "
        "cascade the fault across the rest of its queue.\n",
        file=sys.stderr,
        flush=True,
    )


def pytest_runtest_setup(item):
    """Stop the process once the context is poisoned, before running anything else on it.

    Deliberately here and not at the moment of detection: the poisoning test's own reports
    must reach the xdist controller first, or the controller sees a worker that died mid-test,
    re-queues that test on a fresh worker, and it poisons that one too — a crash loop rather
    than containment. Dying in the NEXT test's setup leaves only that (innocent) test to
    reschedule, which then passes on a clean context.
    """
    if _POISONED_BY is None:
        return
    message = f"stopping: the CUDA context was poisoned by {_POISONED_BY}; {item.nodeid} cannot run on it"
    if hasattr(item.config, "workerinput"):
        # An xdist worker: die so the controller respawns it with a clean context and
        # reschedules the tests this worker had not reached.
        print(f"\n{message}\n", file=sys.stderr, flush=True)
        os._exit(1)
    pytest.exit(message, returncode=1)


@pytest.fixture(autouse=True)
def _isolate_offline_file(monkeypatch):
    """Drop any dev-machine ``EMMY_OFFLINE_FILE`` override so tests always score
    through the repo-checked ``weights/schedule.json``. Unlike the prior file, the
    default here must NOT be a tmp path — a missing offline artifact is a hard
    error by design (no silent fallback), and the shipped one is what tests
    exercise."""
    monkeypatch.delenv("EMMY_OFFLINE_FILE", raising=False)


@pytest.fixture(autouse=True)
def _clear_target_override():
    """Reset the compile target to the lane's around every test. A CLI test that passes ``--target sm_NN`` installs
    it for the process (``emmy.compiler.target.set_target``), and a later test in the same xdist worker would then
    compile for that card instead of the probed one: the carried-state fork offers its register arm on sm_89 and, with
    no prior to rank the fork, a greedy compile took it where the classic serial form was expected."""
    from emmy.compiler.target import set_target  # noqa: PLC0415

    set_target(_LANE_TARGET)
    yield
    set_target(_LANE_TARGET)


#: glibc's ``malloc_trim``, which gives the heap a process freed back to the system; ``None`` off glibc.
_MALLOC_TRIM = getattr(ctypes.CDLL(None), "malloc_trim", None) if sys.platform == "linux" else None


@pytest.fixture(autouse=True)
def _forget_compiles():
    """Empty the compiler's process-wide memos after every test and give the freed heap back to the system. The memos
    (the body memos, with the Python wrappers of the statements they hold; the pieces a cut lifted; the walk of each
    kernel's decisions; the featurizer's schedule geometry) filled to their bounds in every worker and held 0.55 to
    1.3 GB of it at the end of a CI run, where a test meets its own bodies again and the next test seldom does. glibc
    keeps what a process frees until it is asked to return it, 2 ms a test. Restamping thirty programs of the RTX 5090
    golden ends at 0.35 GB with both after each and at 0.8 GB with neither, in the same time."""
    from emmy.emmy_ir import clear_memos  # noqa: PLC0415

    from emmy.compiler.pipeline.passes.tile._row import _WALKS, _lift_formed  # noqa: PLC0415
    from emmy.compiler.pipeline.search import features  # noqa: PLC0415

    yield
    clear_memos()
    _lift_formed.cache_clear()
    _WALKS.clear()
    features._GEOMETRY_MEMO.clear()
    if _MALLOC_TRIM is not None:
        _MALLOC_TRIM(0)


@pytest.fixture
def room_for_workers(monkeypatch):
    """Let :func:`emmy.compiler.pipeline.fork.forked` start the workers a test asks for, however much memory is free: it
    caps them by what fits and runs the jobs in the test's own process where one copy does, which is no test of them."""
    monkeypatch.setattr("emmy.compiler.pipeline.fork._copies_that_fit", lambda: 8)


@pytest.fixture(autouse=True)
def _seed_rng():
    """Pin RNGs for every test so numerical-tolerance assertions
    (e.g. ``test_torch_ops.test_unary``) don't flake on inputs that
    happen to land in tight regions. Determinism > tolerance — a real
    precision regression should still trip these tests.

    Also reseeds module-level ``rng = np.random.default_rng(...)``
    Generators in test modules. They're instantiated once at import,
    so successive ``rng.uniform`` calls inside parametrized tests
    drift across the session and produce order-dependent flakes
    (sigmoid/tanh/rsqrt at near-zero inputs etc.). Re-binding ``rng``
    to a fresh ``default_rng`` with the original seed restores
    intra-test determinism without changing any test's input
    distribution."""
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    for mod in list(sys.modules.values()):
        if mod is None or not getattr(mod, "__name__", "").startswith("tests."):
            continue
        rng = getattr(mod, "rng", None)
        if isinstance(rng, np.random.Generator):
            seed = getattr(mod, "_RNG_SEED", 0)
            mod.rng = np.random.default_rng(seed)


PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
RECIPES_DIR = os.path.join(PROJECT_ROOT, "recipes")

# ── Longest tests first under xdist ─────────────────────────────────
# xdist hands a worker one unit at a time, a group or a test without one, and a
# worker that runs low asks for the next. It orders its queue by unit size, so the
# groups go out first; the tests without a group follow in the order this hook
# leaves them. Ordered longest first, a long test starts early instead of running
# alone at the end while the other workers idle. A group of one test gets neither: it
# is no bigger than a test without a group and has no recorded cost, so it goes last.
# Nothing here adds a group: xdist joins every group name on a test into one, so a
# second group would move the test out of the group its module gave it.
#
# A test's cost is its recorded call time: ``tests/durations_cpu.json``, checked in
# because CI starts every job with an empty pytest cache, with the box's own cache
# over it. The nightly ``make test-durations`` run refreshes the file. It holds only
# tests without a group, at or above ``_MIN_RECORDED`` seconds; anything absent
# keeps its collection order after them. A stale or partial file costs order, never
# correctness.

_DURATIONS_KEY = "test_durations/call"
_DURATIONS_CPU_FILE = os.path.join(os.path.dirname(__file__), "durations_cpu.json")
_CALL_DURATIONS: dict[str, float] = {}

#: Below this a test is noise to the order, not a row: the few hundred tests at or
#: above the floor are the ones that can end a run late, and the file does not churn on the rest.
_MIN_RECORDED = 5.0
#: Markers whose tests are deselected from the default suite. They never run in it, so they are
#: excluded from the written baseline.
_OFF_LANE_MARKERS = ("perf", "sweep", "goldens")
#: Node ids seen carrying an off-lane marker this session (filled during collection).
_OFF_LANE_ITEMS: set[str] = set()


def pytest_addoption(parser):
    parser.addoption(
        "--write-durations",
        action="store_true",
        help="Rewrite tests/durations_cpu.json from this run's CPU timings.",
    )
    # Opt-in native checkpoint qualification (tests/serving/native); ordinary tests use a hermetic tiny model. The
    # options live here because pytest parses the command line before it loads a subdirectory's conftest.
    parser.addoption("--native-checkpoint", help="Local dense Qwen3 checkpoint for full-model native qualification")
    parser.addoption("--native-artifact", help="Prepared native artifact matching --native-checkpoint")


def pytest_runtest_logreport(report):
    if report.when == "call":
        _CALL_DURATIONS[report.nodeid] = report.duration


def _durations(config=None) -> dict[str, float]:
    """The recorded cost of each test without a group: the checked-in file, and over it the
    box's own pytest cache when ``config`` has one."""
    try:
        with open(_DURATIONS_CPU_FILE) as fh:
            durations = json.load(fh)
    except (OSError, ValueError):
        durations = {}
    cache = getattr(config, "cache", None)
    if cache is not None:
        durations.update(cache.get(_DURATIONS_KEY, {}) or {})
    return durations


def _refresh_durations(previous: dict[str, float], measured: dict[str, float]) -> dict[str, float]:
    """Merge one run's timings into the recorded rows.

    A recorded row holds through any measurement within half its value, even one under the floor, so a
    test near the floor does not flip in and out of the file night after night. Outside that band the
    measurement replaces it, and a row enters only at the floor. A test absent from the run drops out.
    """
    fresh = {}
    for key, value in measured.items():
        old = previous.get(key)
        if old is not None and abs(value - old) < old / 2:
            fresh[key] = old
        elif value >= _MIN_RECORDED:
            fresh[key] = round(value, 2)
    return fresh


def pytest_sessionfinish(session):
    # ``workerinput`` marks an xdist WORKER — only the controller sees every
    # test's report, and letting each worker write would race on the file.
    is_controller = not hasattr(session.config, "workerinput")
    if session.config.getoption("--write-durations") and _CALL_DURATIONS and is_controller:
        # Replace the rows so renamed tests drop out; point --write-durations at the whole
        # suite, never a subset. A grouped test's id carries its group after the last
        # ``@`` (xdist's rule); xdist orders those, so they are not rows.
        measured = {k: v for k, v in _CALL_DURATIONS.items() if k not in _OFF_LANE_ITEMS and k.rfind("@") <= k.rfind("]")}
        fresh = _refresh_durations(_durations(), measured)
        with open(_DURATIONS_CPU_FILE, "w") as fh:
            json.dump(dict(sorted(fresh.items())), fh, indent=1)
            fh.write("\n")

    # The controller alone writes the cache too: a worker that ends ahead of the others would put this run's
    # timings under the order the workers still running were given.
    cache = getattr(session.config, "cache", None)
    if cache is None or not _CALL_DURATIONS or not is_controller:
        return
    existing = cache.get(_DURATIONS_KEY, {}) or {}
    existing.update(_CALL_DURATIONS)
    cache.set(_DURATIONS_KEY, existing)


def _is_cuda_item(item) -> bool:
    """True iff this test item issues CUDA work.

    Detected via (a) a ``skipif`` marker whose reason starts with
    ``"CUDA not available"`` (the ``requires_cuda`` decorator used across
    ``tests/compiler/``), (b) a ``[cuda...]`` callspec id (the
    ``run_graph`` fixture's third variant + every ``test_e2e_accuracy``
    parametrization), or (c) an explicit ``xdist_group("cuda")`` marker
    (the ``tests/serving/**/*_gpu.py`` pytestmark convention). One of those
    signals is true for every test that actually touches the device today;
    new CUDA-using tests inherit routing for free as long as they reuse the
    conventions."""
    for mark in item.iter_markers(name="skipif"):
        reason = mark.kwargs.get("reason", "")
        if isinstance(reason, str) and reason.startswith("CUDA not available"):
            return True
    for mark in item.iter_markers(name="xdist_group"):
        if mark.args and mark.args[0] == _CUDA_GROUP:
            return True
    nid = item.nodeid
    return "[cuda" in nid or "-cuda-" in nid or nid.endswith("-cuda]")


_NO_TOOLCHAIN = "CUDA not available (need the emmy.emmy_runtime extension + GPU + ptxas)"


@functools.cache
def _cuda_unavailable_reason() -> str | None:
    """Why Emmy CUDA tests cannot run here, or ``None`` when they can.

    A visible device is not sufficient: Emmy assembles its kernels with the CUDA
    toolkit's ``ptxas`` binary, and launches them through the ``emmy.emmy_runtime``
    extension.  Cached — the answer is a property of the host, and the probe
    touches the driver.
    """
    try:
        from emmy.compiler.backend.cuda.device import compute_capability
        from emmy.compiler.backend.cuda.ptxas import ptxas_path

        if compute_capability() is None or ptxas_path() is None:
            return _NO_TOOLCHAIN
    except Exception:  # noqa: BLE001 -- an unusable CUDA runtime means skip
        return _NO_TOOLCHAIN
    return None


def pytest_report_header() -> list[str]:
    """Name an unusable CUDA toolchain once, at the top of the run, instead of
    letting it reappear as every CUDA test's individual failure."""
    reason = _cuda_unavailable_reason()
    return reason.splitlines() if reason else []


def pytest_terminal_summary(terminalreporter):
    """Count the skips of each module that is not installed: a green run says nothing of the code those tests cover."""
    counts: Counter[str] = Counter()
    for report in terminalreporter.stats.get("skipped", ()):
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) and len(report.longrepr) > 2 else report.longrepr
        if isinstance(reason, str) and (match := re.search(r"No module named '([^']+)'", reason)):
            counts[match[1]] += 1
    for module, count in sorted(counts.items()):
        terminalreporter.write_line(f"{count} skipped tests and test modules need {module}, which is not installed", yellow=True)


# xdist_group for every IN-PROCESS CUDA-touching test. The host only has
# one GPU; running CUDA tests across multiple xdist workers concurrently
# would mean two processes pushing kernels onto the same device. Even
# with ``EMMY_GPU_LOCK`` serializing the kernel-launch window and
# ``backend.run(pre_run=...)`` pulling the torch eager forward into the
# same lock, multi-kernel attention schedules still occasionally drift
# enough across worker contexts (per-context SM scheduling differs, and
# fp32 atomic-add commit order with it) to break the
# ``test_attention_chains`` / ``test_block_accuracy`` 1e-4 thresholds.
# Pinning all in-process CUDA tests to one group makes them run
# sequentially on one worker; non-CUDA tests still parallelize across
# the other workers.
_CUDA_GROUP = "cuda"

# Separate group for CUDA tests that drive the CLI through the ``run_cli``
# fixture: each spawns a FRESH subprocess with its own CUDA context, so
# they don't share the in-process worker's context and don't need to ride
# the (long) ``cuda`` chain. They still need bounded concurrency — left
# ungrouped, ~30 workers can each hold a live CUDA subprocess (~1 GB a
# piece) and OOM the card — so they serialize among themselves on a
# second worker, in parallel with the in-process chain. (Sharding this
# chain 3-way was tried and bought only ~5 s — the in-process ``cuda``
# chain is the critical path — so one shard keeps it simple.)
_CUDA_CLI_GROUP = "cuda-cli"


# ``tryfirst``: xdist's worker-side ``WorkerInteractor.pytest_collection_modifyitems``
# bakes each item's ``xdist_group`` into the nodeid it reports to the
# controller's loadgroup scheduler — and pluggy calls it BEFORE a plain
# conftest hook (the interactor registers after conftests, so LIFO order
# puts it first). Without ``tryfirst`` every marker added here lands too
# late: the routing silently degrades to plain ``load`` and CUDA tests
# scatter across workers (concurrent CUDA contexts → flaky GPU OOM in
# the ``run_cli`` subprocess tests, accuracy drift in attention chains).
#: The ``workerinput`` key the reproduction gate's pool counts ride to each xdist worker under.
_PRIOR_GATE_COUNTS = "prior_gate_counts"


def pytest_configure(config):
    """On the controller of an xdist run that runs the reproduction gate: count the gate's pools once
    (``test_reproduction.pool_counts``), which every worker would otherwise count in its own collection, building
    every hardware golden's pools each time."""
    if hasattr(config, "workerinput") or not asked_for(config, "goldens"):
        return
    if not config.pluginmanager.hasplugin("xdist") or not config.getoption("numprocesses", None):
        return
    from tests.compiler.pipeline.search.prior.test_reproduction import gate_runs, pool_counts  # noqa: PLC0415

    if gate_runs(config):
        config._prior_gate_counts = json.dumps(pool_counts())


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    """Hand each xdist worker the counts the controller took (:func:`pytest_configure`)."""
    counts = getattr(node.config, "_prior_gate_counts", None)
    if counts is not None:
        node.workerinput[_PRIOR_GATE_COUNTS] = counts


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    # Deselect every off-lane marker unless explicitly requested. Lives here — not in
    # ``tests/perf/conftest.py`` — so the gate holds for ANY ``tests/``
    # collection (e.g. ``pytest tests/serving/``), not only runs that happen
    # to collect ``tests/perf/`` and load its conftest.
    _OFF_LANE_ITEMS.update(i.nodeid for i in items if any(m in i.keywords for m in _OFF_LANE_MARKERS))
    for marker in _OFF_LANE_MARKERS:
        if asked_for(config, marker):
            continue
        skip = pytest.mark.skip(reason=f"{marker} marker not selected; run with `pytest -m {marker}`")
        for item in items:
            if marker in item.keywords:
                item.add_marker(skip)

    # The known gaps of pull request #1710: a strict xfail on the parameters a test names, and on no other. The marker and
    # this hook live as long as those gaps do: they go with the last test that carries it.
    for item in items:
        for gap in item.iter_markers("known_gap"):
            if item.callspec.id in gap.args:
                item.add_marker(pytest.mark.xfail(strict=True, **gap.kwargs))

    # The tests that wait for the stored goldens do not run.
    for item in items:
        if held := stale_goldens.FUNCTIONS.get(item.nodeid.partition("[")[0]):
            reason = f"holds a stored golden or candidate file to {held}: waits for the restamp"
            # First among the item's marks: pytest reads one xfail, and a node may carry one of its own.
            item.add_marker(pytest.mark.xfail(reason=reason, run=False), append=False)

    # Pin every CUDA-touching item to an xdist_group so each chain lands
    # on one worker and runs sequentially — ``cuda`` for in-process device
    # work, ``cuda-cli`` for ``run_cli`` subprocess tests (own CUDA context
    # per subprocess; see the group comments above).
    cuda_items: list = []
    other_items: list = []
    cuda_reason = _cuda_unavailable_reason()
    # Only the first line on each item — the full remedy is in the report header.
    skip_cuda = pytest.mark.skip(reason=cuda_reason.splitlines()[0] if cuda_reason else "")
    for it in items:
        if _is_cuda_item(it):
            if cuda_reason:
                it.add_marker(skip_cuda)
            group = _CUDA_CLI_GROUP if "run_cli" in getattr(it, "fixturenames", ()) else _CUDA_GROUP
            it.add_marker(pytest.mark.xdist_group(group))
            cuda_items.append(it)
        else:
            other_items.append(it)

    # On an xdist worker (each one collects, and all must send the same order), the
    # tests without a group go longest first; see the note above ``_DURATIONS_KEY``.
    # A plain run keeps the collection order.
    if hasattr(config, "workerinput"):
        durations = _durations(config)
        other_items.sort(key=lambda it: 0.0 if it.get_closest_marker("xdist_group") else -durations.get(it.nodeid, 0.0))
    items[:] = cuda_items + other_items


@pytest.fixture(scope="session")
def project_root():
    """Absolute path to the project root directory."""
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def recipes_dir():
    """Absolute path to the recipes/ directory."""
    return RECIPES_DIR


@pytest.fixture(scope="session")
def run_cli(project_root):
    """Return a callable that invokes the emmy CLI as a subprocess."""

    def _run(*args):
        result = subprocess.run(
            [sys.executable, "-m", "emmy.emmy", *args],
            capture_output=True,
            text=True,
            cwd=project_root,
        )
        return result.returncode, result.stdout, result.stderr

    return _run


@pytest.fixture
def make_bench_config(recipes_dir):
    """Return a factory that writes a temporary bench config.yaml."""

    def _make(tmp_dir):
        config = {
            "benchmark": {
                "model_dir": "/hf_models",
            },
        }
        config_path = os.path.join(str(tmp_dir), "config.yaml")
        with open(config_path, "w") as f:
            yaml.dump(config, f)
        return config_path

    return _make


# ── Compiler dump fixture ──────────────────────────────────────────


@pytest.fixture
def dump_dir(request):
    """Dump compilation artifacts to _test_data/<test_name>/ for manual inspection."""
    safe_name = request.node.name.replace("[", "_").replace("]", "_").replace("/", "_")
    dump_path = Path(PROJECT_ROOT) / "_test_data" / safe_name

    from emmy.compiler.pipeline.dump import CompilerDump

    return CompilerDump(dir=dump_path)


# ── Unit-test fixtures ──────────────────────────────────────────────


@pytest.fixture
def tmp_recipe_dir(tmp_path):
    """Create a temp directory with a sample recipe.yaml using matrices format."""
    recipe = {
        "model": {"huggingface": "test-org/test-model"},
        "engine": {
            "llm": {
                "tensor_parallel_size": 1,
                "pipeline_parallel_size": 1,
                "gpu_memory_utilization": 0.9,
                "context_length": 8192,
                "vllm": {
                    "image": "vllm/vllm-openai:v0.17.0",
                },
            }
        },
        "benchmark": {
            "max_concurrency": 128,
            "num_prompts": 256,
            "random_input_len": 4000,
            "random_output_len": 4000,
        },
        "matrices": [
            {
                "deploy.gpu": "NVIDIA GeForce RTX 5090",
                "deploy.gpu_count": 1,
            },
            {
                "deploy.gpu": "NVIDIA H200 141GB",
                "deploy.gpu_count": 8,
                "engine.llm.tensor_parallel_size": 8,
                "engine.llm.context_length": 16384,
                "engine.llm.vllm.extra_args": "--kv-cache-dtype fp8",
                "benchmark.random_input_len": 8000,
                "benchmark.random_output_len": 8000,
            },
            {
                "deploy.gpu": "NVIDIA H100 80GB",
                "deploy.gpu_count": 4,
                "engine.llm.tensor_parallel_size": 4,
                "engine.llm.vllm.extra_args": "--kv-cache-dtype fp8",
            },
        ],
    }

    recipe_path = tmp_path / "recipe.yaml"
    with open(recipe_path, "w") as f:
        yaml.dump(recipe, f)

    return str(tmp_path)


@pytest.fixture
def sample_config():
    """Return a resolved config dict for testing compose generation."""
    return {
        "model": {"huggingface": "test-org/test-model"},
        "engine": {
            "llm": {
                "tensor_parallel_size": 1,
                "pipeline_parallel_size": 1,
                "gpu_memory_utilization": 0.9,
                "context_length": 8192,
                "vllm": {
                    "image": "vllm/vllm-openai:v0.17.0",
                },
            }
        },
        "benchmark": {
            "max_concurrency": 128,
            "num_prompts": 256,
            "random_input_len": 4000,
            "random_output_len": 4000,
        },
    }


@pytest.fixture
def sample_config_sglang():
    """Return a resolved config dict for SGLang compose generation."""
    return {
        "model": {"huggingface": "test-org/test-model"},
        "engine": {
            "llm": {
                "tensor_parallel_size": 1,
                "pipeline_parallel_size": 1,
                "gpu_memory_utilization": 0.9,
                "context_length": 8192,
                "sglang": {
                    "image": "lmsysorg/sglang:v0.5.9",
                },
            }
        },
        "benchmark": {
            "max_concurrency": 128,
            "num_prompts": 256,
            "random_input_len": 4000,
            "random_output_len": 4000,
        },
    }


@pytest.fixture
def sample_config_multi():
    """Return a resolved config dict for multi-instance testing."""
    return {
        "model": {"huggingface": "test-org/test-model"},
        "engine": {
            "llm": {
                "tensor_parallel_size": 4,
                "pipeline_parallel_size": 1,
                "gpu_memory_utilization": 0.9,
                "context_length": 16384,
                "vllm": {
                    "image": "vllm/vllm-openai:v0.17.0",
                },
            }
        },
        "deploy": {"gpu": "NVIDIA H100 80GB", "gpu_count": 8},
    }
