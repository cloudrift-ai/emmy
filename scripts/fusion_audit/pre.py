"""Stored programs: fused in their own order and in shuffled ones, and with one kernel respelled ahead of fusion.
usage: python order.py OUT WORKERS ORDERS [every Nth program]"""
import json, multiprocessing as mp, random, signal, sys, time, zlib
from dataclasses import replace
OUT, W, ORDERS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); STEP = int(sys.argv[4]) if len(sys.argv) > 4 else 1
from emmy.compiler.graph import Graph
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.passes.loop.fusion import *  # noqa
import importlib
MERGE = importlib.import_module("emmy.compiler.pipeline.passes.loop.fusion.010_merge_loop_ops")
from emmy.compiler.pipeline.search.golden.repository import _RECORDS_DIR, document_of
PATH = next(p for p in _RECORDS_DIR.glob("rtx5090*.json") if "candid" not in p.name)
own_order = Graph.topological_order

def shuffled(seed):
    """Another order of the same graph: whichever node is ready may come next. Every constraint of the graph's own order holds."""
    def order(self):
        rank = {n: zlib.crc32(f"{seed}/{n}".encode()) for n in self.nodes}
        deg = {n: 0 for n in self.nodes}; after = {n: set() for n in self.nodes}
        for node in self.nodes.values():
            deps = {self._producers[i][0] for i in node.inputs if i in self._producers} - {node.id}
            readers = {r for t in node.outputs if t.alias is not None and t.alias in self._producers for r in self.buffer_users(t.alias)} - deps - {node.id}
            for d in deps | readers: after[d].add(node.id)
            deg[node.id] = len(deps | readers)
        import heapq
        q = [(rank[n], n) for n, d in deg.items() if not d]; heapq.heapify(q); out = []
        while q:
            _, n = heapq.heappop(q); out.append(n)
            for c in after[n]:
                deg[c] -= 1
                if not deg[c]: heapq.heappush(q, (rank[c], c))
        assert len(out) == len(self.nodes)
        return out
    return order

def fuse(graph):
    got = Pipeline.build(["loop/fusion"]).run(graph)
    left = MERGE.regions(got)
    return [str(n.op.body) for n in got.nodes.values() if isinstance(n.op, LoopOp)], sum(len(r) > 1 for r in set(left.values()))

def work(index):
    """One kernel of the program respelled ahead of fusion, one of each kind, among those another kernel of its region
    reads and those none does."""
    from random import Random
    from emmy.compiler.ir.stmt import parse_body
    from respell import KINDS
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError())); signal.alarm(240)
    r = dict(program=index, runs=[])
    try:
        graph = Pipeline.build(LOOP_PASSES[:-1]).run(document_of(PATH).program(index))
        r["base"], _ = fuse(graph.copy())
        region = MERGE.regions(graph)
        loops = [n for n in graph.nodes if isinstance(graph.nodes[n].op, LoopOp) and len(region[n]) > 1]
        inner = [n for n in loops if set(graph.users(n)) & set(region[n])]; last = [n for n in loops if n not in inner]
        for kind, fn in KINDS.items():
            for where, among in (("read by another", inner), ("read by none", last)):
                rng = Random(zlib.crc32(f"{kind}/{where}/{index}".encode())); among = list(among); rng.shuffle(among)
                for nid in among:
                    node = graph.nodes[nid]
                    if any(t.alias for t in node.outputs): continue
                    try: body = fn(node.op.body, rng)
                    except TimeoutError: raise
                    except Exception: continue
                    if body is None or str(body) == str(node.op.body): continue
                    g = graph.copy(); row = dict(kind=kind, where=where, node=nid, was=str(node.op.body), now=str(body))
                    try:
                        g.nodes[nid].op = replace(node.op, body=body)
                        row["kernels"], row["left"] = fuse(g)
                    except TimeoutError: raise
                    except Exception as e: row["error"] = f"{type(e).__name__}: {str(e.__cause__ or e)[:160]}"
                    r["runs"].append(row); break
    except BaseException as e: r["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    finally: signal.alarm(0)
    return r
if __name__ == "__main__":
    n = len(document_of(PATH).programs)
    with mp.Pool(W, maxtasksperchild=8) as pool, open(OUT, "w") as f:
        for r in pool.imap_unordered(work, range(0, n, STEP)): f.write(json.dumps(r) + "\n"); f.flush()
    print("programs", len(range(0, n, STEP)))
