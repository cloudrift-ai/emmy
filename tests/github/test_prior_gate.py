"""The nightly prior job's helpers: the JUnit reader and the jq filters that re-derive the known misses and list what a
refit fixed and added."""

import importlib.util
import json
import subprocess
from pathlib import Path

SCRIPTS = Path(__file__).parents[2] / ".github" / "workflows" / "scripts"
KNOWN = Path(__file__).parents[2] / "tests" / "compiler" / "pipeline" / "search" / "prior" / "known_misses.json"
SPEC = importlib.util.spec_from_file_location("prior_gate", SCRIPTS / "prior_gate.py")
prior_gate = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(prior_gate)


def _miss(file, space, k, pool, found="fuse", golden="cut"):
    return {"file": file, "space": space, "slice": k, "pool": pool, "found": found, "golden": golden}


def _case(name, misses=(), errors=(), outcome=""):
    properties = "".join(
        f"<property name='{key}' value='{json.dumps(list(value)).replace(chr(39), '&apos;')}'/>"
        for key, value in (("misses", misses), ("errors", errors))
    )
    return f"<testcase name='{name}'><properties>{properties}</properties>{outcome}</testcase>"


def _records(tmp_path, *cases):
    path = tmp_path / "gate.xml"
    path.write_text(f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>")
    return prior_gate.records(str(path))


def _jq(filter_name, **inputs):
    args = [arg for name, value in inputs.items() for arg in ("--argjson", name, json.dumps([value]))]
    result = subprocess.run(["jq", "-r", "-n", *args, "-f", str(SCRIPTS / filter_name)], capture_output=True, text=True, check=True)
    return result.stdout


def test_the_reader_keeps_every_record_and_names_the_red_and_the_unjudged_nodes(tmp_path):
    missed = _miss("a.json", "placement", 3, "k_1")
    error = {"file": "a.json", "space": "placement", "slice": 0, "pool": "k_2", "error": "TypeError: unknown dtype None"}
    records = _records(
        tmp_path,
        _case("gate[a.json/placement/0]", errors=[error]),
        _case("gate[a.json/placement/3]", misses=[missed], outcome="<skipped type='pytest.xfail' message=''/>"),
        _case("gate[a.json/placement/4]", outcome="<failure message='[XPASS(strict)] known'/>"),
        "<testcase name='gate[a.json/schedule/1]'><error message='collection'/></testcase>",
    )

    assert records == {
        "red": ["gate[a.json/placement/4]", "gate[a.json/schedule/1]"],
        "incomplete": ["gate[a.json/schedule/1]"],
        "misses": [missed],
        "errors": [error],
    }


def test_the_known_misses_are_the_missed_slices_and_proxy_pools_in_the_checked_in_format():
    gate = {"misses": [_miss("b.json", "schedule", 9, "k_3"), _miss("a.json", "placement", 7, "k_1"), _miss("a.json", "placement", 2, "k_2")]}
    gate["misses"].append(_miss("a.json", "placement", 7, "k_4"))
    proxy = {"misses": [{"file": "b.json", "space": "proxy", "pool": "k_9 [FAST_MATH]"}, {"file": "b.json", "space": "proxy", "pool": "k_5"}]}

    known = json.loads(_jq("known_misses.jq", gate=gate, proxy=proxy))

    assert known == {"gate": {"a.json": {"placement": [2, 7]}, "b.json": {"schedule": [9]}}, "proxy": ["k_5", "k_9 [FAST_MATH]"]}
    # The file the nightly rewrites is held in jq's own layout, so a refit's diff shows only the slices that moved.
    assert KNOWN.read_text() == json.dumps(json.loads(KNOWN.read_text()), indent=2) + "\n"


def test_the_refit_lists_the_misses_it_fixed_and_the_ones_it_added():
    kept = _miss("a.json", "placement", 1, "k_1")
    shipped = {"misses": [kept, _miss("a.json", "schedule", 2, "k_2", found="rank 90 of 100", golden="top 50%")]}
    refit = {"misses": [{**kept, "found": "split"}, _miss("b.json", "placement", 4, "k_3")]}

    text = _jq("prior_refit.jq", shipped=shipped, refit=refit)

    assert text == (
        "### Fixed by the refit (1)\n\n- `a.json` schedule slice 2: `k_2` rank 90 of 100 -> top 50%\n\n"
        "### Added by the refit (1)\n\n- `b.json` placement slice 4: `k_3` fuse -> cut\n\n"
    )


def test_the_backlog_groups_each_list_by_golden():
    gate = {
        "misses": [_miss("a.json", "placement", 1, "k_1")],
        "errors": [{"file": "b.json", "space": "placement", "slice": 0, "pool": "k_2", "error": "LoweringError: reduce loop"}],
    }
    short = [{"file": "emmy/records/a.json", "gpu": "A", "row": "k_1_r", "kernel": "k_1", "held": 1, "target": 3}]

    text = subprocess.run(
        ["jq", "-r", "-n", "--argjson", "gate", json.dumps([gate]), "--argjson", "short", json.dumps([short])]
        + ["--arg", "run", "RUN", "--arg", "weights", "the shipped weights", "-f", str(SCRIPTS / "prior_backlog.jq")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    assert "### Misses (1)" in text and "<summary>a.json: 1</summary>\n\n- placement slice 1: `k_1` fuse -> cut" in text
    assert "### Candidate groups under their target (1)" in text and "- `k_1_r` (`k_1`): 1 of 3" in text
    assert "### Pools that raise in the walk (1)" in text and "<summary>b.json: 1</summary>" in text
