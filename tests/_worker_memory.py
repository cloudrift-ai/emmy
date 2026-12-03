"""TEMPORARY measurement, not for merge: what an xdist worker holds over the run and at its end.

Each worker logs its anonymous memory after collection and after every test, sums the growth by test module, and at
the end of the session clears what it can, one kind at a time, noting what each clear gives back. The controller
prints every worker's report in the terminal summary, so the CI job log carries it.
"""

from __future__ import annotations

import collections
import ctypes
import functools
import gc
import json
import sys
import time

import pytest

_T0 = time.time()
_libc = ctypes.CDLL("libc.so.6")


class _MallInfo2(ctypes.Structure):
    _fields_ = [
        (n, ctypes.c_size_t)
        for n in ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")
    ]


_libc.mallinfo2.restype = _MallInfo2


def _anon() -> float:
    values = {}
    with open("/proc/self/status") as f:
        for line in f:
            key, _, value = line.partition(":")
            if key in ("RssAnon", "VmSwap", "VmHWM"):
                values[key] = int(value.split()[0]) / 1024
    return values.get("RssAnon", 0.0) + values.get("VmSwap", 0.0)


def _heap() -> float:
    info = _libc.mallinfo2()
    return (info.uordblks + info.hblkhd) / 2**20


def _settle() -> float:
    gc.collect()
    gc.collect()
    _libc.malloc_trim(0)
    return _anon()


def _memos() -> str:
    ir = sys.modules.get("emmy.emmy_ir")
    weights = getattr(ir, "_memo_weights", None)
    return " ".join(f"{name}={weight}" for name, weight in weights()) if weights else ""


_state = {"collected": None, "last": None, "modules": collections.Counter(), "counts": collections.Counter(), "tests": []}


def _is_worker(config) -> bool:
    return hasattr(config, "workerinput")


def pytest_collection_finish(session):
    if _is_worker(session.config):
        _state["collected"] = _state["last"] = _anon()


def pytest_runtest_logfinish(nodeid, location):
    if _state["last"] is None:
        return
    now = _anon()
    delta = now - _state["last"]
    _state["last"] = now
    module = nodeid.split("::")[0]
    _state["modules"][module] += delta
    _state["counts"][module] += 1
    tests = _state["tests"]
    tests.append((delta, nodeid))
    if len(tests) > 200:
        tests.sort(reverse=True)
        del tests[40:]


def _breakdown(session) -> list[str]:
    rows = []
    last = _anon()
    rows.append(f"{last:7.0f} MB          at the end; C heap in use {_heap():.0f} MB; memos {_memos()}")

    def step(label):
        nonlocal last
        now = _settle()
        rows.append(f"{now:7.0f} MB {now - last:+7.0f}  {label} [C heap in use {_heap():.0f}]")
        last = now

    step("gc + malloc_trim")
    ir = sys.modules.get("emmy.emmy_ir")
    if hasattr(ir, "_clear_memo"):
        for name, _ in ir._memo_weights():
            ir._clear_memo(name)
        step("body memos cleared, wrapper tables purged")
    proxy = sys.modules.get("torch.fx.experimental.proxy_tensor")
    if proxy is not None:
        proxy._FAKE_TENSOR_ID_TO_PROXY_MAP_FOR_EXPORT.clear()
        step("torch export proxy map cleared")
    caches = collections.defaultdict(list)
    for obj in gc.get_objects():
        if isinstance(obj, functools._lru_cache_wrapper):
            module = getattr(obj, "__module__", None) or "?"
            caches[module if module.startswith(("emmy", "tests")) else module.split(".")[0]].append(obj)
    for module in sorted(caches):
        entries = sum(cache.cache_info().currsize for cache in caches[module])
        if not entries:
            continue
        for cache in caches[module]:
            cache.cache_clear()
        now = _settle()
        if abs(now - last) >= 2:
            rows.append(f"{now:7.0f} MB {now - last:+7.0f}  lru caches of {module} ({entries} entries) [C heap in use {_heap():.0f}]")
        last = now
    for name in sorted(sys.modules):
        mod = sys.modules.get(name)
        if mod is None or not name.startswith(("emmy", "tests")):
            continue
        cleared = []
        for attr, value in list(vars(mod).items()):
            if attr.startswith("__") or type(value) not in (
                dict,
                list,
                set,
                collections.OrderedDict,
                collections.defaultdict,
                collections.deque,
            ):
                continue
            if value:
                cleared.append(f"{attr}[{len(value)}]")
                try:
                    value.clear()
                except Exception:  # noqa: BLE001, S110
                    pass
        if not cleared:
            continue
        now = _settle()
        if abs(now - last) >= 2:
            rows.append(f"{now:7.0f} MB {now - last:+7.0f}  globals of {name}: {' '.join(cleared)[:200]} [C heap in use {_heap():.0f}]")
        last = now
    session.items.clear()
    step("session items dropped")
    counts = collections.Counter(type(o).__name__ for o in gc.get_objects())
    rows.append("objects left: " + ", ".join(f"{t} {n}" for t, n in counts.most_common(12)))
    return rows


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session):
    if not _is_worker(session.config) or _state["collected"] is None:
        return
    report = [f"after collection {_state['collected']:.0f} MB, at the end {_anon():.0f} MB, {time.time() - _T0:.0f} s"]
    report.append("growth by module (MB, tests):")
    for module, delta in _state["modules"].most_common(12):
        report.append(f"  {delta:+7.0f} {_state['counts'][module]:5d}  {module}")
    report.append("largest single tests (MB):")
    for delta, nodeid in sorted(_state["tests"], reverse=True)[:12]:
        report.append(f"  {delta:+7.0f}  {nodeid[:150]}")
    try:
        report.extend(_breakdown(session))
    except Exception as exc:  # noqa: BLE001
        report.append(f"breakdown failed: {type(exc).__name__}: {exc}")
    session.config.workeroutput["worker_memory"] = json.dumps(report)


_reports: dict[str, list[str]] = {}


def pytest_testnodedown(node, error):
    text = getattr(node, "workeroutput", {}).get("worker_memory")
    if text:
        _reports[node.gateway.id] = json.loads(text)


def pytest_terminal_summary(terminalreporter):
    if not _reports:
        return
    terminalreporter.section("worker memory")
    for worker in sorted(_reports):
        terminalreporter.write_line(f"== {worker}")
        for line in _reports[worker]:
            terminalreporter.write_line(line)
