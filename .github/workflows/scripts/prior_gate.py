"""Read the prior reproduction gate's records off a pytest JUnit XML file and print them as one JSON object.

Each node of ``tests/compiler/pipeline/search/prior/test_reproduction.py`` records the pools it missed and the pools
whose walk raised as the JUnit properties ``misses`` and ``errors``. The object holds every node's records, the nodes
that failed (``red``: a miss outside the known misses, or a known miss that now reproduces) and the failed nodes that
recorded nothing (``incomplete``: they stopped before the walk, so their pools are not counted). The nightly
refresh's ``prior`` job counts and compares these with jq.
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ElementTree


def records(path: str) -> dict:
    out: dict = {"red": [], "incomplete": [], "misses": [], "errors": []}
    for case in ElementTree.parse(path).iter("testcase"):
        recorded = {p.get("name"): json.loads(p.get("value")) for p in case.iter("property") if p.get("name") in ("misses", "errors")}
        if case.find("failure") is not None or case.find("error") is not None:
            out["red"].append(case.get("name"))
            if not recorded:
                out["incomplete"].append(case.get("name"))
        out["misses"] += recorded.get("misses", [])
        out["errors"] += recorded.get("errors", [])
    return out


if __name__ == "__main__":
    json.dump(records(sys.argv[1]), sys.stdout, indent=2)
    print()
