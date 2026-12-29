"""The loop nest of a kernel as the key reads it, told from the text alone: for each store the box of its cells, for each
fold its operation, its range and the folds it stands in. No name and no order. Needs a tree on the path."""
import sys
from emmy.compiler.ir.expression import Literal, SimplifyCtx, affine_form
from emmy.compiler.ir.stmt import Accum, Body, Call, Cond, Loop, Write, expand_calls, parse_body

def num(e):
    e = e.simplify(SimplifyCtx.empty())
    return e.value if isinstance(e, Literal) else None

def trips(l):
    if l.range is not None:
        a, b = num(l.range[0]), num(l.range[1])
        return b - a if a is not None and b is not None else "moves"
    return l.axis.extent.as_static() if l.axis.extent.is_static else str(l.axis.extent)

def runs(entry, loops):
    names = [n for n in entry.free_vars() if n in loops]
    if entry.free_vars() - set(names): return ("computed",)
    f = affine_form(entry, set(names)) if names else (entry, {})
    if f is None or num(f[0]) is None: return ("no sum", tuple(sorted(str(loops[n]) for n in names)))
    c, out = num(f[0]), []
    for n, k in f[1].items():
        if not k or loops[n] == 1: continue
        if k < 0 and isinstance(loops[n], int): c += k * (loops[n] - 1)
        out.append((abs(k), loops[n]))
    out.sort(key=str); out.sort(key=lambda r: r[0]); got = []
    for step, count in out:
        if got and isinstance(got[-1][1], int) and isinstance(count, int) and got[-1][0] * got[-1][1] == step: got[-1] = (got[-1][0], got[-1][1] * count)
        else: got.append((step, count))
    return (c, tuple(got))

def sig(text):
    body = expand_calls(parse_body(text)) if isinstance(text, str) else text
    stores, folds, recs = [], {}, []
    def walk(stmts, path):
        for s in stmts:
            if isinstance(s, Loop): walk(s.body, path + (s,))
            elif isinstance(s, Cond): walk(s.body, path); walk(s.else_body, path)
            elif isinstance(s, Write):
                loops = {l.axis.name: trips(l) for l in path}
                read = {n for e in s.index for n in e.free_vars()}
                stores.append((tuple(runs(e, loops) for e in s.index), tuple(sorted(str(t) for n, t in loops.items() if n not in read and t != 1))))
            elif isinstance(s, Accum):
                at = {l.axis.name: trips(l) for l in path}
                own = tuple(sorted(str(at.get(a, "?")) for a in s.axes))
                around = [l for l in path if any(isinstance(i, Accum) and l.axis.name in i.axes for i in l.body.iter()) and l.axis.name not in s.axes]
                folds.setdefault((s.name, tuple(id(l) for l in path if l.axis.name in s.axes)), (s.op.name, own, tuple(sorted(str(trips(l)) for l in around))))
            elif isinstance(s, Call): recs.append(tuple(str(a.extent) for a in s.target.axes))
    walk(body, ())
    return (tuple(sorted(stores, key=str)), tuple(sorted(folds.values(), key=str)), tuple(sorted(set(recs), key=str)))

def first(a, b):
    """The first place two nests differ."""
    if a[0] != b[0]: return "stores of other cells or in other parts" if len(a[0]) != len(b[0]) else "loops of a store"
    if a[1] != b[1]: return "number of folds" if len(a[1]) != len(b[1]) else "loops of a fold"
    return "a recurrence" if a[2] != b[2] else None
