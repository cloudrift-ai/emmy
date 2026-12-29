"""Respellings of one kernel that change its loops and keep what it stores. One of each kind, at a place a seed picks.
Most are the repository's own respellers (tests/compiler/forms/respell); the rest are here."""
import re, zlib
from random import Random
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.elementwise import ElementwiseImpl
from emmy.compiler.ir.expression import BinaryExpression, Literal, Var
from emmy.compiler.ir.stmt import Accum, Assign, Body, Loop, Select, SelectBranch, Write, parse_body
from tests.compiler.forms.respell import loops as L, reductions as R

def lit(n): return Literal(n, "int")
def bound(text):
    """`text` with each named size a number of its own."""
    names = []
    for m in re.finditer(r"in (\S+?)\.\.([A-Za-z_]\w*)(?![\w(])|\b(seq_len|_s\d+|batch|[a-z_]*len[a-z_]*)\b", text):
        n = m[2] or m[3]
        if n and n not in names and not re.match(r"a\d", n): names.append(n)
    loops = set(re.findall(r"for (\w+) in", text)) | set(re.findall(r"(\w+) in \d", text))
    for i, n in enumerate(n for n in names if n not in loops): text = re.sub(rf"\b{n}\b", str(40 + 16 * i), text)
    return text

# ---- folds ----
def exact(site, only_sums=False):
    """Whether the trips of the loop may be taken in any order and parts: it starts at nought, and no statement reads
    a total while it runs. A maximum written out loses the number it starts from, so that is asked for sums alone."""
    l = site.loop
    if l.range is not None and l.range[0] != lit(0): return False
    totals = set(site.totals)
    for st in l.body.iter():
        if isinstance(st, Accum):
            if st.value.free_vars() & totals or not any(st is x for x in R._folds(l)) and st.name in totals: return False
            if only_sums and st.name in totals and st.op.name != "add": return False
        elif not isinstance(st, Loop) and set(st.deps()) & totals: return False
        if type(st).__name__ == "Cond": return False
    return True
def at_folds(fn, ok=lambda s: True):
    def go(body, rng):
        fresh = R._names(body); places = list(R._places(tuple(body))); rng.shuffle(places)
        for block, pos, around, put in places:
            site = R.Site(block[:pos], block[pos], block[pos + 1:], around, fresh, rng)
            try:
                if not isinstance(site.trips, int) or site.trips < 2 or not exact(site) or not ok(site): continue
                new = fn(site)
            except (AssertionError, ValueError, TypeError, KeyError, StopIteration, AttributeError): continue
            if new not in (None, block): return put(new)
        return None
    return go
W = lambda f: f.__wrapped__
def halves(site):
    c = site.trips // 2 if site.rng.random() < .5 else site.rng.randint(1, site.trips - 1)
    ls = [site.walk(lit(c), c, lambda k: k), site.walk(lit(site.trips - c), site.trips - c, lambda k: k + lit(c))]
    return site.replaced(*(l for l, _ in ls), *R._assigned(site.combined(t for _, t in ls)))
def shift(site):
    c, n = site.rng.randint(1, 9), site.trips
    l = site.loop.replace(body=site.moved(lambda k: k - lit(c)))
    return site.replaced(l.replace(axis=Axis(site.axis, n + c), range=(lit(c), lit(n + c))))
def digits(site):
    d = [x for x in range(2, site.trips) if site.trips % x == 0]
    return W(R.cut_a_reduction_into_digits)(site) if d else None
def tested(site):
    """The fold with its term doubled on a part, as one loop with a test and as two loops: a pair of its own."""
    c, n = site.rng.randint(1, site.trips - 1), site.trips
    name, total = next(iter(site.totals.items()))
    if total.op.name != "add" or len(site.totals) > 1: return None
    d, p = site.fresh("dbl"), site.fresh("pick")
    one = site.with_total(name, Assign(d, total.value + total.value), Select(name=p, branches=(SelectBranch(d, BinaryExpression("<", Var(site.axis), lit(c))), SelectBranch(plain(total, site), Literal(True, "bool")))) , total.replace(value=Var(p)))
    a, b = site.walk(lit(c), c, lambda k: k), site.walk(lit(n - c), n - c, lambda k: k + lit(c))
    def dbl(l):
        q = site.fresh("dbl"); f = R._folds(l)[0]
        return l.replace(body=tuple(x for s in l.body for x in ((Assign(q, s.value + s.value), s.replace(value=Var(q))) if s is f else (s,))))
    if not any(s is R._folds(a[0])[0] for s in a[0].body): return None
    two = (dbl(a[0]), b[0], *R._assigned(site.combined([a[1], b[1]])))
    return site.replaced(one), site.replaced(*two)
def plain(total, site):
    if not isinstance(total.value, Var): raise ValueError
    return total.value.name
def pair_at_folds(fn):
    def go(body, rng):
        fresh = R._names(body); places = list(R._places(tuple(body))); rng.shuffle(places)
        for block, pos, around, put in places:
            site = R.Site(block[:pos], block[pos], block[pos + 1:], around, fresh, rng)
            try:
                if not isinstance(site.trips, int) or site.trips < 2 or not exact(site): continue
                new = fn(site)
            except (AssertionError, ValueError, TypeError, KeyError, StopIteration, AttributeError): continue
            if new: return put(new[0]), put(new[1])
        return None
    return go
def range_as_test(body, rng):
    """`for j in 0..i + 1` as the whole loop with nothing folded where `j` is past the end: a sum alone."""
    fresh = R._names(body); found = []
    def walk(stmts, put):
        for at, s in enumerate(stmts):
            if isinstance(s, Loop):
                def back(new, at=at, stmts=stmts, put=put): return put((*stmts[:at], *new, *stmts[at + 1:]))
                if s.range is not None and s.seed and s.range[1].free_vars() and s.range[0] == lit(0): found.append((s, back))
                walk(tuple(s.body), lambda new, s=s, back=back: back((s.replace(body=new),)))
    walk(tuple(body), Body)
    rng.shuffle(found)
    for l, back in found:
        fs = R._folds(l)
        if not fs or any(f.op.name != "add" or not any(f is s for s in l.body) or not isinstance(f.value, Var) for f in fs) or any(isinstance(s, Loop) for s in l.body): continue
        out = []
        for s in l.body:
            if any(s is f for f in fs):
                z, p = fresh("zero"), fresh("pick")
                out += [Assign(z, Literal(0.0, "float")), Select(name=p, branches=(SelectBranch(s.value.name, BinaryExpression("<", Var(l.axis.name), l.range[1])), SelectBranch(z, Literal(True, "bool")))), s.replace(value=Var(p))]
            else: out.append(s)
        return back((l.replace(body=tuple(out), range=None),))
    return None

# ---- loops around stores ----
def store_places(body):
    if set(body.buffers[0]) & set(body.buffers[1]): return
    for path, here in L._bodies(body):
        for at, s in enumerate(here):
            if L._folds_nothing(s) and s.axis.extent.is_static and L._stores(s) and L._extent(s) > 1: yield path, here, at, s
def at_stores(fn):
    def go(body, rng):
        found = list(store_places(body)); rng.shuffle(found); fresh = L._fresh_names(body)
        for path, here, at, s in found:
            try: new = fn(s, rng, fresh)
            except (AssertionError, ValueError, TypeError, KeyError, StopIteration, AttributeError): continue
            if new is not None: return L._with(body, path, Body((*here[:at], *new, *here[at + 1:])))
        return None
    return go
def s_digits(s, rng, fresh):
    if not L._divisors(L._extent(s)): return None
    return tuple(W2(L.cut_a_loop_into_digits)(Body((s,)), (0,), rng, fresh))
def W2(f): return f.__wrapped__
def s_join(s, rng, fresh):
    if len(s.body) != 1 or not L._folds_nothing(s.body[0]) or not s.body[0].axis.extent.is_static: return None
    return tuple(W2(L.join_two_nested_loops)(Body((s,)), (0,), rng, fresh))
def s_swap(s, rng, fresh):
    if len(s.body) != 1 or not L._folds_nothing(s.body[0]): return None
    return tuple(W2(L.swap_two_nested_loops)(Body((s,)), (0,), rng, fresh))
def s_split(s, rng, fresh): return tuple(W2(L.split_a_loop_in_two)(Body((s,)), (0,), rng, fresh))
def s_back(s, rng, fresh): return (L._backwards(s),)
def s_nests(s, rng, fresh):
    return tuple(W2(L.give_the_stores_of_a_loop_two_loops)(Body((s,)), (0,), rng, fresh)) if len(L._stores(s)) > 1 else None
def s_shift(s, rng, fresh):
    c, n = rng.randint(1, 9), L._extent(s)
    return (s.replace(axis=Axis(s.axis.name, n + c), range=(lit(c), lit(n + c)), body=L._read_at(s.body, s.axis.name, Var(s.axis.name) - lit(c))),)
def s_out(s, rng, fresh):
    if L._extent(s) > 8: return None
    out = []
    for t in range(L._extent(s)): out += [L._renamed_inside(x, fresh) if t else x for x in rename_all(L._read_at(s.body, s.axis.name, lit(t)), fresh, t)]
    return tuple(out)
def rename_all(stmts, fresh, t):
    if not t: return stmts
    b = Body(tuple(stmts)); names = {n: fresh(n) for n in sorted(b.defined | b.axis_names)}
    return tuple(x.rename(names) for x in stmts)
def whole(fn):
    """A repository respeller of loops, over a whole body."""
    def go(body, rng):
        try: return fn(body, rng)
        except (AssertionError, ValueError, TypeError, KeyError, StopIteration, AttributeError): return None
    return go

def two_steps(first, then):
    """`first`, then `then` on what it gives."""
    def go(body, rng):
        a = first(body, rng)
        return None if a is None else then(a, rng)
    return go
KINDS = {
    "fold: in digits, those two changed over": two_steps(at_folds(digits), at_folds(W(R.swap_the_loops_of_a_reduction))),
    "fold: in digits, a sum of sums": two_steps(at_folds(digits), at_folds(W(R.fold_an_inner_loop_first))),
    "fold: turned and cut in two": two_steps(at_folds(W(R.walk_a_reduction_backwards)), at_folds(halves)),
    "fold: cut in two": at_folds(halves), "fold: turned": at_folds(W(R.walk_a_reduction_backwards)), "fold: started at another trip, comes round": at_folds(W(R.start_a_reduction_at_another_trip)),
    "fold: shifted": at_folds(shift), "fold: written in digits": at_folds(digits), "fold: digits written as one loop": at_folds(W(R.join_the_digits_of_a_reduction)),
    "fold: two loops changed over": at_folds(W(R.swap_the_loops_of_a_reduction)), "fold: a sum of sums": at_folds(W(R.fold_an_inner_loop_first)), "fold: sums of a sum at once": at_folds(W(R.fold_an_inner_loop_at_once)),
    "fold: short loop written out": at_folds(W(R.unroll_a_reduction), lambda s: s.trips <= 8 and exact(s, True)), "fold: first trips written out": at_folds(W(R.peel_first_trips)),
    "fold: several trips at once": at_folds(W(R.fold_several_trips_at_once), lambda s: any(s.trips % d == 0 for d in (2, 3, 4)) and s.trips <= 64),
    "fold: two folds in two loops": at_folds(W(R.put_two_reductions_in_two_loops)), "fold: two folds in one loop": at_folds(W(R.put_two_reductions_in_one_loop)),
    "fold: a range as a test": range_as_test,
    "store: cut in two": at_stores(s_split), "store: turned": at_stores(s_back), "store: shifted": at_stores(s_shift), "store: written in digits": at_stores(s_digits),
    "store: digits written as one loop": at_stores(s_join), "store: two loops changed over": at_stores(s_swap), "store: short loop written out": at_stores(s_out),
    "store: one nest as two nests": at_stores(s_nests), "value: moved into the loop that reads it": whole(L.compute_a_value_in_the_loop_that_reads_it), "value: moved out of a loop": whole(L.compute_a_value_ahead_of_its_loop),
}
PAIRS = {"fold: a test as two loops": pair_at_folds(tested)}

def respellings(text, seed=0):
    """(kind, the kernel, the respelling), each a text."""
    body = parse_body(text); base = str(body)
    for kind, fn in KINDS.items():
        got = fn(body, Random(zlib.crc32(f"{kind}/{seed}".encode())))
        if got is not None and str(got) != base: yield kind, base, str(got)
    for kind, fn in PAIRS.items():
        got = fn(body, Random(zlib.crc32(f"{kind}/{seed}".encode())))
        if got: yield kind, str(got[0]), str(got[1])
