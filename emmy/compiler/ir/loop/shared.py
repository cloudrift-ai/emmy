"""A kernel's loops, written from what the kernel computes: the reading a schedule is made on.

Fusion stands the nests of a kernel side by side, with the text of a shared value in each nest that reads it. Here the
kernel is read into a graph of values and its loops are written again from the graph, so that a value is computed once
wherever one trip can hold it. What a statement computes is taken from the key's run (``emmy_ir.key_functions``): two
statements compute one value where the key gives them one function at arguments that are the same functions of its
parameters.

* **A value stands in the scope where the last loop it reads opens**, once. A load stays under the ranges that may take
  no trip which it was read under, and is written again in each such loop that needs it. A fold that is read while its
  loop runs is a value of each trip, and that loop opens behind all else the fold reads.
* **Loops are one axis** where two stores load one buffer at a loop's variable and at an expression of other loops that
  takes each number of that range once: a loop and its digits, a loop and the same loop run the other way.
* **In a scope** every store with loops still to open and every fold computed there asks for one loop. The range the
  most of them have a loop of is opened, and every one that has such a loop takes it: a loop inside a nest is brought
  out to be shared, and the work that repeats is for a cut to take out. Loops over one range are one loop where neither
  reads a total of the other: folds with folds and stores with stores first, then a fold with a store.

* **A buffer the kernel stores and loads**, the states of a recurrence, is two buffers here, one stored and one loaded,
  since the key tells no kernel that does both. A load keeps its place behind the stores it stood behind, a loop that
  stores cells and one that loads them are one only where each cell is stored by then, and a loop that mixes the cells
  of a state opens behind the loop over its steps.

The written kernel has the key of the one it was read from, and no load in it stands ahead of the store of its cell, or
the kernel is returned as it was given. A kernel with no key, and one that holds what the writer does not read, keeps
its loops.

The writer works on the text of the statements, each value written from one statement the kernel already had.
"""

# A function defined in a loop here is called within the trip that defines it.
# ruff: noqa: B023

from __future__ import annotations

import contextlib
import re
from collections import Counter

from emmy import emmy_ir as ir
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.expression import BinaryExpression, Literal, Var
from emmy.compiler.ir.stmt import Accum, Body, Load, Loop, Statement, Write, parse_body, written_out

LIMIT = 2_000_000  # the statements a run of the key may take
IDENT = re.compile(r"(?<!\w)[A-Za-z_]\w*")
OWN = "__stored"  # behind the name of a buffer the kernel stores: what the kernel loads from it
EACH = "__each"  # behind the name of a buffer stored in every trip of a loop its place does not name, and how many
QUOTED = "__quoted"  # behind a name that stands in quotes in the text of a body
STORE = "store"  # of an operation: it is a store under a test, which stands in all of its loops and names no value


class Skip(Exception):
    """A kernel the writer does not read, by what it met: its loops stay as they were given."""


def sub(text: str, mapping: dict[str, str]) -> str:
    return IDENT.sub(lambda m: mapping.get(m.group(0), m.group(0)), text) if mapping else text


def spelled(text: str) -> tuple[str, str]:
    """The subroutines that stand ahead of a body or a statement in its text, and the text behind them."""
    at = re.match(r"(?:sub [^\n]*\n(?:[ ]+[^\n]*\n?)*)*", text).end()
    return text[:at], text[at:]


def past(text: str, var: str) -> int | None:
    """How far past `var` the place `text` is, a whole number of trips, or nothing."""
    match = re.fullmatch(rf"{var}(?: ([+-]) (\d+))?", text)
    return match and int(f"{match[1] or '+'}{match[2] or 0}")


def sides(text: str) -> list[str]:
    """What the choice `text` may be: the sides of `test ? one : other`, each a choice too, or `text` itself."""
    text, depth, tests, one = strip(text), 0, 0, 0
    for at, ch in enumerate(text):
        depth += (ch == "(") - (ch == ")")
        if depth:
            continue
        if ch == "?":
            tests += 1
            one = one or at + 1
        elif ch == ":":
            tests -= 1
            if not tests:
                return sides(text[one:at]) + sides(text[at + 1 :])
    return [text]


def stored_by(stored: str, var: str, loaded: str, at: str, least: int) -> bool:
    """Whether a coordinate `stored`, in the loop `var`, is `least` trips or more past the coordinate `loaded` where the
    loops `var` and `at` are one, whichever side a choice takes. No trip is ahead of nought, the side of a choice that
    nothing uses; a loop whose every trip reads the first one is another matter, and would run its trips in order."""
    ahead = past(stored, var)
    behind = [0 if side == "0" else past(side, at) for side in sides(loaded)]
    return ahead is not None and strip(loaded) != "0" and all(steps is not None and ahead - steps >= least for steps in behind)


def paren(text: str) -> str:
    return text if re.fullmatch(r"-?\w+", text) else f"({text})"


# ------------------------------------------------------------------------------------------------------------------
# The graph


class Graph:
    def __init__(self) -> None:
        self.funcs: list[tuple] = []
        self.ids: dict[tuple, int] = {}
        self.first: dict[int, tuple[str, ...]] = {}  # the arguments a function was first read at
        self.parent: dict[str, str] = {}  # classes of loops: which are one axis of the kernel
        self.vars: set[str] = set()
        self.roots: list[Root] = []
        self.bound_class: dict[int, list[str]] = {}
        self.loaded: set[str] = set()
        self.own: dict[int, frozenset[str]] = {}
        self.carried = False  # whether a value is computed from what the kernel stores
        self.subroutines = ""  # the text of those the kernel still calls
        self.fresh = 0
        self.places: dict[int, set] = {}  # the places a load is read at, by its function
        self.taken: set[str] = set()  # the names the kernel holds as it is read
        # A load, by its function: the ranges that may take no trip which a read of it stood under, and whether a fold
        # was open there.
        self.under: dict[int, set[tuple[frozenset[str], bool]]] = {}
        self.folded: set[str] = set()  # the loops a fold runs over
        # Of the key: the first function met of each key function at each list of argument functions, and the
        # functions the text tells apart that the key says are that one, with the order of their arguments.
        self.canon: dict[tuple, tuple[int, list[str]]] = {}
        self.alias: dict[int, tuple[int, list[int]]] = {}

    def resolve(self, ref):
        while ref[0] in self.alias:
            to, perm = self.alias[ref[0]]
            ref = (to, tuple(ref[1][at] for at in perm))
        return ref

    def own_loads(self, function: int) -> frozenset[str]:
        """The buffers the kernel stores that a value of `function` is computed from a load of."""
        while function in self.alias:
            function = self.alias[function][0]
        if function not in self.own:
            func = self.funcs[function]
            reads = {"op": lambda: [fid for fid, _ in func[3]], "fold": lambda: [func[6]], "so far": lambda: [func[4][0]]}
            text = f"load {func[1]}[" if func[0] == "load" else func[2] if func[0] == "op" else ""
            own = frozenset(re.findall(rf"load (\w+){OWN}\[", text))
            self.own[function] = own.union(*(self.own_loads(fid) for fid in reads.get(func[0], list)()))
        return self.own[function]

    def certify(self, ref, entry, rename: dict) -> None:
        """`ref` is the value of a statement the key's run told: its function by the key, and what the variable of each
        loop around it is as a function of that function's parameters. Two functions of the text with one function by
        the key, read at arguments that are the same functions of its parameters, are one."""
        function, at = entry
        by_loop = {rename[axis]: h for axis, h in at.items() if axis in rename}
        if not self.vars_of(ref[1]) <= set(by_loop):
            return
        sigs = [sub(arg, by_loop) for arg in ref[1]]
        if len(set(sigs)) != len(sigs):
            return
        key = (function, frozenset(sigs))
        if key not in self.canon:
            self.canon[key] = (ref[0], sigs)
            return
        first, held = self.resolve((self.canon[key][0], tuple(self.canon[key][1])))
        mine = self.resolve((ref[0], tuple(sigs)))
        if first == mine[0] or self.funcs[first][0] != self.funcs[mine[0]][0]:
            return
        if self.funcs[first][0] == "fold" and self.funcs[first][4] != self.funcs[mine[0]][4]:
            return
        self.alias[mine[0]] = (first, [mine[1].index(sig) for sig in held])
        if mine[0] in self.under:
            self.under.setdefault(first, set()).update(self.under[mine[0]])

    def may_be_empty(self, rng: str) -> bool:
        """A range between two plain bounds, one of them a named size: nothing says it takes a trip."""
        match = re.fullmatch(r"(-?\w+)\.\.(-?\w+)", re.sub(r"~\d+", "", rng))  # a hint says nothing of a trip
        return bool(match) and any(not re.fullmatch(r"-?\d+", b) and b not in self.vars for b in match.groups())

    def guard(self, frames) -> tuple[frozenset[str], bool]:
        """The ranges of `frames` that may take no trip, and whether one of the loops is folded."""
        return frozenset(rng for _, rng in frames if self.may_be_empty(rng)), any(v in self.folded for v, _ in frames)

    def find(self, v: str) -> str:
        while self.parent.get(v, v) != v:
            v = self.parent[v]
        return v

    def union(self, a: str, b: str) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)

    def new(self, prefix: str) -> str:
        """A name the kernel does not hold: it may have been written by this writer before."""
        while True:
            self.fresh += 1
            name = f"{prefix}{self.fresh}"
            if name not in self.taken:
                return name

    def var(self, prefix: str) -> str:
        name = self.new(prefix)
        self.vars.add(name)
        return name

    def ref(self, func: tuple, args: tuple[str, ...]) -> tuple[int, tuple[str, ...]]:
        fid = self.ids.get(func)
        if fid is None:
            fid = len(self.funcs)
            self.ids[func] = fid
            self.funcs.append(func)
            self.first[fid] = args
        else:
            for mine, other in zip(args, self.first[fid], strict=False):
                if mine in self.vars and other in self.vars:
                    self.union(mine, other)
        return fid, args

    def vars_of(self, texts) -> set[str]:
        return {name for text in texts for name in IDENT.findall(text) if name in self.vars}


class Root:
    def __init__(self, buffer, index, value, loops):
        self.buffer, self.index, self.value, self.loops = buffer, index, value, loops


def read(body, told: dict | None = None) -> Graph:
    """The graph of `body`. With `told`, what the key's run says of each statement by its place and name
    (`key_functions`), the functions the key says are one are one."""
    g = Graph()
    text = str(body)
    g.taken, g.subroutines = set(IDENT.findall(text)), spelled(text)[0]
    stored: set[str] = set()
    told = told or {}

    types: dict[str, str] = {}

    def typed(st, prefix: str, env: dict) -> str:
        """The type an untyped assignment computes at, stated, where two of its names are one value: the type of a
        product follows whether its operands are one name."""
        if prefix or type(st).__name__ != "Assign":
            return prefix
        names = [n for n in dict.fromkeys(IDENT.findall(str(st.value))) if n in env]
        if len({env[n] for n in names}) == len(names):
            return prefix
        try:
            return f"{ir.assigned_dtype(st.value, lambda n: types[n])} "
        except Exception:  # noqa: BLE001
            raise Skip("two names of one value in a statement whose type is not known") from None

    def op_node(text: str, prefix: str, env: dict, rename: dict, running: set) -> tuple:
        text = sub(text, rename)
        operands: list[tuple] = []  # distinct refs
        params: list[str] = []
        mapping: dict[str, str] = {}
        for name in dict.fromkeys(IDENT.findall(text)):
            if name in running:
                raise Skip("a fold read ahead of its update in a trip")
            if name in env:
                fid, args = env[name]
                at = []
                for arg in args:
                    if arg not in params:
                        params.append(arg)
                    at.append(params.index(arg))
                operand = (fid, tuple(at))
                if operand not in operands:
                    operands.append(operand)
                mapping[name] = f"__o{operands.index(operand)}__"
            elif name in g.vars:
                if name not in params:
                    params.append(name)
                mapping[name] = f"__p{params.index(name)}__"
        return g.ref(("op", prefix, sub(text, mapping), tuple(operands), len(params)), tuple(params))

    def walk(stmts, frames, env: dict, rename: dict, running: set, path: str = "", ids: dict | None = None) -> None:
        ids = ids or {}
        for at, st in stmts:
            here = f"{path}.{at}" if path else str(at)
            kind = type(st).__name__
            line = spelled(str(st))[1]
            if kind == "Loop":
                header = line.split("\n", 1)[0]
                axis = st.axis.name
                if not header.startswith(f"for {axis} in ") or not header.endswith(":"):
                    raise Skip(f"a loop written as `{header}`")
                if st.step is not None:
                    raise Skip("a loop with a step")
                mine = g.var("V")
                rng = sub(header[len(f"for {axis} in ") : -1], {**rename, axis: "__self__"})
                inner_env, inner_rename = dict(env), {**rename, axis: mine}
                folds: list = []
                inner_ids = {**ids, axis: mine}
                walk_loop(st, frames + [(mine, rng)], inner_env, inner_rename, running, folds, here, ids, inner_ids)
                for name, ref in folds:
                    env[name] = ref
            elif kind == "Load":
                index = tuple(sub(str(e), rename) for e in st.index)
                shown = ", ".join(str(e) for e in st.index)
                dtype = st.dtype.name if st.dtype is not None else ""
                stated = f"{dtype} " if dtype else ""
                if line != f"{stated}{st.name} = load {st.input}[{shown}]":
                    raise Skip("a load with more than a place")
                g.loaded.add(st.input)
                if dtype:
                    types[st.name] = dtype
                if any(name in env for name in IDENT.findall(shown)):
                    # A place that a value picks: the load is an operation on that value.
                    env[st.name] = op_node(f"load {st.input}[{shown}]", stated, env, rename, running)
                    if (here, st.name) in told:
                        g.certify(env[st.name], told[(here, st.name)], ids)
                else:
                    env[st.name] = g.ref(("load", st.input, dtype, len(index)), index)
                    g.places.setdefault(env[st.name][0], set()).add(index)
                g.under.setdefault(env[st.name][0], set()).add(g.guard(frames))
            elif kind in ("Assign", "Let", "Select", "Call"):
                match = re.match(rf"((?:\w+ )*){re.escape(st.name)} = ", line)
                if not match:
                    raise Skip(f"a value written as `{line}`")
                prefix = typed(st, match.group(1), env)
                env[st.name] = op_node(line[match.end() :], prefix, env, rename, running)
                called = re.search(r" = call \w+\[([^]]*)\]", line)
                if called:  # It loads what it is given, where it stands.
                    g.loaded.update(called.group(1).split(", "))
                    g.under.setdefault(env[st.name][0], set()).add(g.guard(frames))
                if (here, st.name) in told:
                    g.certify(env[st.name], told[(here, st.name)], ids)
                try:
                    if getattr(st, "dtype", None) is not None:
                        types[st.name] = st.dtype.name
                    elif kind == "Assign":
                        types[st.name] = str(ir.assigned_dtype(st.value, lambda n: types[n]))
                except Exception:  # noqa: BLE001
                    pass
            elif kind == "Write":
                shown = ", ".join(str(e) for e in st.index)
                if line != f"{st.output}[{shown}] = {st.value}":
                    raise Skip(f"a store written as `{line}`")
                if st.value not in env:
                    value = op_node(str(st.value), "", env, rename, running)
                else:
                    value = env[st.value]
                stored.add(st.output)
                g.roots.append(Root(st.output, tuple(sub(str(e), rename) for e in st.index), value, list(frames)))
            elif kind == "Cond":
                if not re.fullmatch(r"if [^\n]*:\n  [^\n]* = [^\n]*", line) or type(st.body[0]).__name__ != "Write":
                    raise Skip("a test of more than one store")
                # The store with its test is an operation on what both read, and no value names it.
                write = st.body[0]
                stored.update((write.output, f"{write.output}{OWN}"))
                g.roots.append(Root(None, (), op_node(line, STORE, env, rename, running), list(frames)))
            elif kind == "Accum":
                raise Skip("a fold outside the loop it folds")
            else:
                raise Skip(f"a statement of kind {kind}")

    def fold_so_far(acc, frames, env, rename, running) -> tuple:
        """The fold ``acc`` behind its update in a trip of its loop: a function of what its term reads and of the trip."""
        line, value, trip = str(acc), str(acc.value), frames[-1][0]
        match = re.fullmatch(rf"{re.escape(acc.name)} <- (\w+)\({re.escape(acc.name)}, (.*)\)(?: over (\w+))?", line)
        if not match or match.group(2) != value or (match.group(3) and rename.get(match.group(3)) != trip):
            raise Skip("a fold read while its loop runs, over more than that loop")
        term = env[value] if value in env else op_node(value, "", env, rename, running)
        params: list[str] = []
        at = []
        for arg in term[1]:
            if arg not in params:
                params.append(arg)
            at.append(params.index(arg))
        dtype = acc.dtype.name if acc.dtype is not None else ""
        func = ("so far", match.group(1), repr(acc.init), dtype, (term[0], tuple(at)), len(params))
        return g.ref(func, (*params, trip))

    def walk_loop(loop, frames, env, rename, running, folds_out, here, outer, ids) -> None:
        """The body of a loop: its folds are values of the scope around the outermost loop they fold."""
        items = list(enumerate(loop.body))
        folds = [s for _, s in items if type(s).__name__ == "Accum"]
        if folds:
            g.folded.add(frames[-1][0])
        beside = "\n".join(str(s) for _, s in items if type(s).__name__ != "Accum")
        # A fold that a statement of its own loop reads is the fold so far: a value of each trip.
        so_far = {s.name for s in folds if s.name in IDENT.findall(beside)}
        own = [s for s in folds if s.name not in so_far]
        names = {s.name for s in own}
        # What the folds of an inner loop leave is read here; the folds of this loop are closed by the caller.
        ahead: list = []
        for at, st in items:
            if type(st).__name__ != "Accum":
                ahead.append((at, st))
            elif st.name in so_far:
                walk(ahead, frames, env, rename, running | names | so_far, here, ids)
                ahead = []
                so_far.discard(st.name)
                env[st.name] = fold_so_far(st, frames, env, rename, running | names | so_far)
        walk(ahead, frames, env, rename, running | names, here, ids)
        by_name = {v: k for k, v in ids.items()}
        for acc in folds:  # One that is read while its loop runs may be read behind it too, as the total it is then.
            # A fold that names no loop is over the one it stands in.
            over = acc.axes or (loop.axis.name,)
            axes = tuple(ids[a] for a in over)
            if axes != tuple(v for v, _ in frames[-len(axes) :]):
                raise Skip("a fold over loops that are not the innermost ones")
            line = str(acc)
            value = str(acc.value)
            match = re.fullmatch(rf"{re.escape(acc.name)} <- (\w+)\({re.escape(acc.name)}, (.*)\)(?: over (.*))?", line)
            if not match or match.group(2) != value:
                raise Skip(f"a fold written as `{line}`")
            if value in {s.name for s in folds}:
                raise Skip("a fold of a fold of the same loop")
            term = env[value] if value in env else op_node(value, "", env, rename, running | names)
            bound = {axis: f"__b{i}__" for i, axis in enumerate(axes)}
            params: list[str] = []

            def templ(text: str) -> tuple:
                if not (set(IDENT.findall(text)) & set(axes)):
                    if text not in params:
                        params.append(text)
                    return ("p", params.index(text))
                mapping = dict(bound)
                for name in IDENT.findall(text):
                    if name in g.vars and name not in bound:
                        if name not in params:
                            params.append(name)
                        mapping[name] = f"__p{params.index(name)}__"
                return ("e", sub(text, mapping))

            args = tuple(templ(arg) for arg in term[1])
            ranges = []
            for _, rng in frames[-len(axes) :]:
                mapping = dict(bound)
                for name in IDENT.findall(rng):
                    if name in g.vars and name not in bound:
                        if name not in params:
                            params.append(name)
                        mapping[name] = f"__p{params.index(name)}__"
                ranges.append(sub(rng, mapping))
            dtype = acc.dtype.name if acc.dtype is not None else ""
            func = ("fold", match.group(1), repr(acc.init), dtype, len(axes), tuple(ranges), term[0], args, len(params))
            ref = g.ref(func, tuple(params))
            g.bound_class.setdefault(ref[0], [g.find(a) for a in axes])
            if (here, acc.name) in told:
                g.certify(ref, told[(here, acc.name)], outer)
            if len(axes) == 1 or loop.axis.name == by_name[axes[0]]:
                folds_out.append((acc.name, ref))
            else:
                raise Skip("a fold over several loops")

    walk(list(enumerate(body)), [], {}, {}, set())
    if stored & g.loaded:
        raise Skip("a buffer that is stored, and loaded by a call or stored under a test")
    for root in g.roots:
        # A loop that stores a cell and one that loads it there are of one axis.
        for function, places in g.places.items():
            if g.funcs[function][:2] == ("load", f"{root.buffer}{OWN}"):
                for mine, other in ((a, b) for place in places for a, b in zip(root.index, place, strict=True)):
                    if mine in g.vars and other in g.vars:
                        g.union(mine, other)
    if not g.roots:
        raise Skip("no store")
    g.carried = any(g.own_loads(root.value[0]) for root in g.roots)
    return g


# ------------------------------------------------------------------------------------------------------------------
# The loops, written from the graph


class Demand:
    """What asks a scope for a loop: a store with loops still to open, or a fold computed in the scope."""

    def __init__(self, kind, value, rem, sigma, ordered, **extra):
        self.kind, self.value, self.rem, self.sigma, self.ordered = kind, value, rem, sigma, ordered
        self.opened: list[str] = []
        self.__dict__.update(extra)


class Writer:
    def __init__(self, g: Graph) -> None:
        self.g = g
        self.lines: list[str] = []

    def name(self, prefix: str) -> str:
        return self.g.new(prefix)

    def inst(self, ref, sigma):
        return self.g.resolve((ref[0], tuple(strip(sub(arg, sigma)) for arg in ref[1])))

    def term_of(self, inst, bound: list[str]):
        _, _, _, _, nb, _, fterm, templs, _ = self.g.funcs[inst[0]]
        mapping = {f"__b{i}__": b for i, b in enumerate(bound)}
        for j, arg in enumerate(inst[1]):
            mapping[f"__p{j}__"] = paren(arg)
        args = tuple(inst[1][t[1]] if t[0] == "p" else strip(sub(t[1], mapping)) for t in templs)
        return self.g.resolve((fterm, args))

    def ranges_of(self, inst, bound: list[str]) -> list[str]:
        ranges = self.g.funcs[inst[0]][5]
        mapping = {f"__b{i}__": b for i, b in enumerate(bound)}
        for j, arg in enumerate(inst[1]):
            mapping[f"__p{j}__"] = paren(arg)
        return [sub(r, mapping) for r in ranges]

    def operands(self, inst):
        func = self.g.funcs[inst[0]]
        if func[0] == "op":
            return [self.g.resolve((fid, tuple(inst[1][j] for j in at))) for fid, at in func[3]]
        if func[0] == "so far":
            fid, at = func[4]
            return [self.g.resolve((fid, tuple(inst[1][j] for j in at)))]
        return []

    def own_places(self, inst) -> set[tuple]:
        """The places the value `inst` loads the buffers the kernel stores at, by the buffer."""
        func = self.g.funcs[inst[0]]
        if not self.g.own_loads(inst[0]):
            return set()
        if func[0] == "load":
            return {(func[1].removesuffix(OWN), inst[1])}
        deps = [self.term_of(inst, [self.g.var("B") for _ in range(func[4])])] if func[0] == "fold" else self.operands(inst)
        # A load whose place a value picks may load any cell.
        own = {(name, None) for name in re.findall(rf"load (\w+){OWN}\[", func[2])} if func[0] == "op" else set()
        return own.union(*(self.own_places(dep) for dep in deps))

    def behind(self, store: Demand, var: str, reader: Demand, at: str, bound: set[str]) -> bool:
        """Whether every cell that `reader` loads of what `store` stores is stored ahead of the load where the loops
        `var` and `at` of the two are one: in the same trip of it or an earlier one, or in an earlier trip of a loop
        that is open."""
        if store.buffer not in self.g.own_loads(reader.value[0]):
            return True
        stored = [strip(sub(e, store.sigma)) for e in store.index]
        for buffer, place in self.own_places(self.inst(reader.value, reader.sigma)):
            if buffer != store.buffer:
                continue
            if place is None:
                return False
            pairs = list(zip(stored, place, strict=True))
            if any(a != b and self.g.vars_of([a, b]) <= bound for a, b in pairs):
                continue
            least = 0 if store.at <= reader.at else 1
            if not any(stored_by(a, var, b, at, least) for a, b in pairs):
                return False
        return True

    def may_be_one(self, one: tuple, other: tuple, bound: set[str]) -> bool:
        """Whether the loops of two demands may be one loop by what each stores and the other loads. Two that stood in
        one loop may."""
        (d, var), (e, at) = one, other
        return var == at or (self.behind(d, var, e, at, bound) and self.behind(e, at, d, var, bound))

    def loads_allowed(self, inst, ranges: frozenset, memo: dict, outside: frozenset | None = None) -> bool:
        """Whether every load `inst` is computed from may stand under `ranges`: under the ranges that may take no trip
        of one of the places it was read at. A fold's loads stand in the fold's own loops, but one that was read ahead of
        every fold stays `outside` them: it is no part of what a trip of the fold does."""
        key = (inst, ranges, outside)
        if key not in memo:
            g, func = self.g, self.g.funcs[inst[0]]
            if inst[0] in g.under:
                mine = any(alt <= (ranges if folded or outside is None else outside) for alt, folded in g.under[inst[0]])
            else:
                mine = True
            if func[0] == "fold":
                ph = [g.var("B") for _ in range(func[4])]
                own = frozenset(r for r in self.ranges_of(inst, ph) if g.may_be_empty(r))
                memo[key] = mine and self.loads_allowed(self.term_of(inst, ph), ranges | own, memo, ranges if outside is None else outside)
            else:
                memo[key] = mine and all(self.loads_allowed(dep, ranges, memo, outside) for dep in self.operands(inst))
        return memo[key]

    def place(self, demands: list[Demand], bound: list[str], avail: dict, depth: int, ranges=frozenset()) -> None:
        g = self.g
        bound_set = set(bound)
        allowed: dict = {}
        here: dict = {}  # a value of this scope: its name, what it reads here, its fold
        frontier: dict[int, list] = {}
        waits: dict[int, set] = {}  # of each demand: its loops that a fold so far keeps closed for now
        work = list(demands)
        at = 0
        while at < len(work):
            d = work[at]
            at += 1
            seen: set = set()
            front: list = []
            here_now = not d.rem  # what a store or a fold with every loop open reads stands here at the latest
            left = {v for v, _ in d.rem}
            late = waits[id(d)] = set()

            def scan(inst, top: bool) -> None:
                func = g.funcs[inst[0]]
                number = func[0] == "op" and not func[3] and (func[1].startswith("let ") or re.fullmatch(r"-?\d[\w.+-]*", func[2]))
                if inst in seen or (number and top and not here_now):
                    # A number, and what is computed from coordinates alone, is written beside each value that reads it.
                    # Ahead of a loop it would end the nest, and the lift would take it for an operand to stage.
                    return
                seen.add(inst)
                if inst in here:
                    here[inst]["at"] = min(here[inst]["at"], d.at)
                if func[0] == "so far" and (g.vars_of(inst[1][:-1]) & left) - {inst[1][-1]}:
                    # A fold so far starts again with its loop, so that loop opens behind all else the fold reads.
                    late.add(inst[1][-1])
                under_test = func[0] == "op" and func[1] == STORE
                free = not under_test and self.loads_allowed(inst, ranges, allowed)
                if g.vars_of(inst[1]) <= bound_set and (here_now or free):
                    if top:
                        front.append(inst)
                    if (inst in avail and not number) or inst in here:
                        return
                    if func[0] == "fold":
                        nb = func[4]
                        ph = [g.var("B") for _ in range(nb)]
                        for p, cls in zip(ph, g.bound_class[inst[0]], strict=False):
                            g.parent[p] = cls
                        fold = Demand(
                            "fold",
                            self.term_of(inst, ph),
                            list(zip(ph, self.ranges_of(inst, ph), strict=False)),
                            {},
                            True,
                            at=d.at,
                            buffer=None,
                            acc=self.name("acc"),
                            func=func,
                            inst=inst,
                        )
                        here[inst] = {"name": fold.acc, "deps": [], "fold": fold, "at": d.at}
                        work.append(fold)
                    else:
                        deps = self.operands(inst)
                        here[inst] = {"name": self.name("v"), "deps": deps, "fold": None, "at": d.at}
                        for dep in deps:
                            scan(dep, False)
                    return
                if func[0] == "fold":
                    scan(self.term_of(inst, [g.var("B") for _ in range(func[4])]), top)
                else:
                    for dep in self.operands(inst):
                        scan(dep, top)

            scan(self.inst(d.value, d.sigma), True)
            frontier[id(d)] = front

        def totals(insts) -> set:
            out: set = set()
            todo = list(insts)
            while todo:
                inst = todo.pop()
                info = here.get(inst)
                if info is None or inst in out:
                    continue
                out.add(inst)
                todo.extend(info["deps"])
            return out

        needs = {id(d): totals(frontier[id(d)]) for d in work}
        asking = [d for d in work if d.rem]
        ready = [d for d in work if not d.rem]

        # Which loop each asks for.
        def open_to(d: Demand) -> list[tuple]:
            rem = d.rem[:1] if d.ordered else d.rem
            out = []
            for var, rng in rem:
                rng = sub(rng, d.sigma)
                if g.vars_of([rng]) <= bound_set and var not in waits[id(d)]:
                    out.append((var, g.find(var), rng))
            # A loop that mixes the cells of a state opens behind the loop over its steps. The first as given may open.
            return [offer for at, offer in enumerate(out) if not at or self.behind(d, offer[0], d, offer[0], bound_set)]

        def offers(d: Demand) -> list[tuple]:
            """A store of what a step has just stored, in the nest of that step, asks for the loops of the step."""
            nest, read = {var for var, _ in d.rem}, g.own_loads(d.value[0])
            step = next((e for e in asking if e is not d and e.buffer in read and {var for var, _ in e.rem} == nest), None)
            mine, steps = open_to(d), {offer[0] for offer in open_to(step)} if step else set()
            return [offer for offer in mine if offer[0] in steps] or mine

        # The loop opened first is the one the most demands have, then the one the most have first as they were
        # written, then the one written first. Every demand that has a loop of that range takes it, so a loop inside
        # a nest is brought out to be shared, and what that repeats is for a cut to take out.
        loops: list[dict] = []
        left = list(asking)
        for d in asking:
            if not offers(d):
                raise Skip("a loop whose range reads a loop that is not open")

        while left:
            # The loops of one range that the demands left offer, whatever axis each is of: a loop that is only as
            # long as another is shared with it too.
            asked: dict[str, dict[int, tuple]] = {}
            first: Counter = Counter()
            for d in left:
                mine = offers(d)
                first[mine[0][2]] += not g.carried  # A loop over the steps of a state stands first, and says nothing.
                for var, cls, rng in mine:
                    asked.setdefault(rng, {}).setdefault(id(d), (d, []))[1].append((var, cls))
            order = list(asked)
            pick = min(order, key=lambda rng: (-len(asked[rng]), -first[rng], order.index(rng)))

            def shared_with(d: Demand, var: str) -> int:
                """How many of the others have a loop that may be one with the loop `var` of `d`."""
                others = [(e, mine) for e, mine in asked[pick].values() if e is not d]
                return sum(any(self.may_be_one((d, var), (e, at), bound_set) for at, _ in mine) for e, mine in others)

            # A demand with several loops of that range gives the one that may be one loop with the most of them, then
            # the one whose axis the most of its kind are of: a fold's loop is seldom one with a store's.
            axes = Counter((d.kind, cls) for d, mine in asked[pick].values() for _, cls in mine)
            for d, mine in asked[pick].values():
                var, cls = max(mine, key=lambda at: (len(mine) > 1 and shared_with(d, at[0]), axes[d.kind, at[1]]))
                loops.append({"members": [(d, var)], "cls": {cls}, "rng": pick})
                left.remove(d)

        def makes(loop) -> set:
            return {d.inst for d, _ in loop["members"] if d.kind == "fold"}

        def reads(loop) -> set:
            return set().union(*(needs[id(d)] for d, _ in loop["members"]))

        def reachable(src, dst) -> bool:
            todo, seen = [src], set()
            while todo:
                cur = todo.pop()
                if id(cur) in seen:
                    continue
                seen.add(id(cur))
                made = makes(cur)
                for other in loops:
                    if other is cur:
                        continue
                    total, cell = reads(other) & made, loads_of(other, cur)
                    if other is dst and (total or (cell and cur is not src)):
                        return True
                    if (total or cell) and other is not dst:
                        todo.append(other)
            return False

        def loads_of(loop, store) -> bool:
            """Whether `loop` loads what `store` stores ahead of it. Alone that keeps no two loops apart."""
            return any(d.buffer in g.own_loads(e.value[0]) and d.at < e.at for d, _ in store["members"] for e, _ in loop["members"])

        def kinds(loop) -> frozenset:
            return frozenset(d.kind for d, _ in loop["members"])

        for same_class, same_kind in ((True, True), (True, False), (False, True), (False, False)):
            changed = True
            while changed:
                changed = False
                for i in range(len(loops)):
                    for j in range(i + 1, len(loops)):
                        a, b = loops[i], loops[j]
                        if a["rng"] != b["rng"] or (same_class and not (a["cls"] & b["cls"])):
                            continue
                        if same_kind and kinds(a) != kinds(b):
                            continue
                        if reachable(a, b) or reachable(b, a):
                            continue
                        if not all(self.may_be_one(one, other, bound_set) for one in a["members"] for other in b["members"]):
                            continue
                        a["members"] += b["members"]
                        a["cls"] |= b["cls"]
                        del loops[j]
                        changed = True
                        break
                    if changed:
                        break

        # The order of the scope: a value behind what it reads, a loop behind every value and total it reads.
        # What is left free keeps the order the stores were given in: the first store that each loop is for says where.
        stands = [(min(d.at for d, _ in loop["members"]), ("loop", i)) for i, loop in enumerate(loops)]
        stands += [(d.at, ("ready", d)) for d in ready]
        items = [item for _, item in sorted(stands, key=lambda each: each[0])]
        maker = {inst: i for i, loop in enumerate(loops) for inst in makes(loop)}

        def before(item) -> list[tuple]:
            kind, what = item
            if kind == "value":
                wanted = here[what]["deps"]
            elif kind == "loop":
                wanted = [inst for d, _ in loops[what]["members"] for inst in frontier[id(d)]]
            else:
                wanted = frontier[id(what)]
            out = []
            for inst in wanted:
                info = here.get(inst)
                if info is None:
                    continue
                out.append(("loop", maker[inst]) if info["fold"] is not None else ("value", inst))
            return out

        def waits_on(item) -> list[tuple]:
            """What stores a buffer ahead of `item`, which loads it, in the kernel as it was given. A step of a state
            loads what it stores itself a step back, so two may wait on each other, and the order is one to try."""
            kind, what = item
            if kind == "value":
                reads = [(g.own_loads(what[0]), here[what]["at"])]
            else:
                reads = [(g.own_loads(d.value[0]), d.at) for d in ([m for m, _ in loops[what]["members"]] if kind == "loop" else [what])]
            stores = [(("loop", i), d) for i, loop in enumerate(loops) for d, _ in loop["members"]]
            stores += [(("ready", d), d) for d in ready]
            return [other for other, d in stores if other != item and any(d.buffer in own and d.at < at for own, at in reads)]

        done: set = set()
        pad = "  " * depth

        def key(item):
            return (item[0], item[1] if item[0] != "ready" else id(item[1]))

        def emit(item, stack=()) -> None:
            if key(item) in done:
                return
            if key(item) in stack:
                raise Skip("a loop that would read its own total")
            for dep in before(item):
                if key(dep) != key(item):
                    emit(dep, stack + (key(item),))
            for dep in waits_on(item):
                if key(dep) not in stack:
                    emit(dep, stack + (key(item),))
            done.add(key(item))
            kind, what = item
            names = {**avail, **{inst: info["name"] for inst, info in here.items()}}
            if kind == "value":
                func, name = g.funcs[what[0]], here[what]["name"]
                if func[0] == "load":
                    stated = f"{func[2]} " if func[2] else ""
                    self.lines.append(f"{pad}{stated}{name} = load {func[1]}[{', '.join(what[1])}]")
                elif func[0] == "so far":
                    (term,) = self.operands(what)
                    self.lines.append(f"{pad}{name} <- {func[1]}({name}, {names[term]}) over {what[1][-1]}")
                else:
                    mapping = {f"__p{j}__": paren(arg) for j, arg in enumerate(what[1])}
                    for i, dep in enumerate(self.operands(what)):
                        mapping[f"__o{i}__"] = names[dep]
                    text = sub(func[2], mapping).replace("\n", "\n" + pad)
                    self.lines.append(pad + text if func[1] == STORE else f"{pad}{func[1]}{name} = {text}")
            elif kind == "loop":
                loop = loops[what]
                # The lift breaks a tie between the two sides of a product by the names of their loops. So a loop is
                # named by where it stands in the place of an output, and the rows come ahead of the columns.
                at = [
                    place
                    for d, own in loop["members"]
                    if d.kind == "store" and f"{d.buffer}{OWN}" not in g.loaded
                    for place, index in enumerate(d.index)
                    if own in IDENT.findall(index)
                ]
                var = g.var(f"L{max(at, default=9)}_")
                g.parent[var] = min(loop["cls"])
                self.lines.append(f"{pad}for {var} in {sub(loop['rng'], {'__self__': var})}:")
                for d, own in loop["members"]:
                    d.sigma = {**d.sigma, own: var}
                    d.rem = [(v, r) for v, r in d.rem if v != own]
                    d.opened.append(var)
                inner = ranges | {loop["rng"]} if g.may_be_empty(loop["rng"]) else ranges
                self.place([d for d, _ in loop["members"]], bound + [var], names, depth + 1, inner)
            else:
                d = what
                value = names[self.inst(d.value, d.sigma)]
                if d.kind == "store" and d.buffer is not None:
                    index = ", ".join(strip(sub(e, d.sigma)) for e in d.index)
                    self.lines.append(f"{pad}{d.buffer}[{index}] = {value}")
                elif d.kind == "fold":
                    over = ", ".join(d.opened)
                    self.lines.append(f"{pad}{d.acc} <- {d.func[1]}({d.acc}, {value}) over {over}")

        for item in items:
            emit(item)


def strip(text: str) -> str:
    text = text.strip()
    while text.startswith("(") and text.endswith(")"):
        depth = 0
        for i, ch in enumerate(text):
            depth += ch == "("
            depth -= ch == ")"
            if depth == 0 and i < len(text) - 1:
                return text
        text = text[1:-1].strip()
    return text


def whole_range(rng: str):
    match = re.fullmatch(r"(-?\d+)\.\.(-?\d+)", rng)
    return (int(match.group(1)), int(match.group(2))) if match else None


def one_to_one(expr: str, ranges: dict[str, tuple[int, int]]):
    """The range `expr` takes each number of exactly once as its variables run over `ranges`, or nothing: an affine
    map whose steps are those of digits, whichever way each digit runs."""
    if re.search(r"[/%?<>=]", expr) or not set(IDENT.findall(expr)) <= set(ranges):
        return None
    at = lambda point: eval(expr, {"__builtins__": {}}, point)  # noqa: E731, S307
    try:
        first = {v: lo for v, (lo, _) in ranges.items()}
        base = at(first)
        step = {v: at({**first, v: lo + 1}) - base for v, (lo, hi) in ranges.items() if hi - lo > 1}
        last = {v: hi - 1 for v, (_, hi) in ranges.items()}
        if at(last) != base + sum(step.get(v, 0) * (hi - lo - 1) for v, (lo, hi) in ranges.items()):
            return None
    except Exception:  # noqa: BLE001
        return None
    size, least = 1, base
    for v in sorted(step, key=lambda v: abs(step[v])):
        lo, hi = ranges[v]
        if abs(step[v]) != size:
            return None
        if step[v] < 0:
            least += step[v] * (hi - lo - 1)
        size *= hi - lo
    return (least, least + size)


def paired(w: Writer) -> int:
    """Two stores that load one buffer, one at a loop's variable and the other at an expression of its own loops that
    takes each number of that loop's range once: the first store is written over the loops of the second. So a loop and
    the digits another store reads it in are one axis, and so is a loop and the same loop run the other way."""
    g, count = w.g, 0
    for _ in range(64):
        loads: dict[int, list] = {}
        kept: dict[int, set] = {}  # of each store: the loops a fold so far runs along, which stay as they are
        for root in g.roots:
            own = {v for v, _ in root.loops}
            todo, seen = [g.resolve(root.value)], set()
            while todo:
                inst = todo.pop()
                if inst in seen:
                    continue
                seen.add(inst)
                func = g.funcs[inst[0]]
                if func[0] == "so far":
                    kept.setdefault(id(root), set()).add(inst[1][-1])
                if func[0] == "load" and g.vars_of(inst[1]) <= own:
                    loads.setdefault(inst[0], []).append((root, inst[1]))
                if func[0] == "fold":
                    todo.append(w.term_of(inst, [g.var("B") for _ in range(func[4])]))
                else:
                    todo.extend(w.operands(inst))
        change = None
        for entries in loads.values():
            for one, at_one in entries:
                ranges_one = {v: whole_range(r) for v, r in one.loops}
                for other, at_other in entries:
                    if one is other or change:
                        continue
                    ranges_other = {v: whole_range(r) for v, r in other.loops}
                    for a, b in zip(at_one, at_other, strict=False):
                        reads = g.vars_of([a])
                        if b not in ranges_other or a in ranges_one or not reads or ranges_other[b] is None:
                            continue
                        if b in kept.get(id(other), ()):
                            continue
                        if any(ranges_one.get(v) is None for v in reads):
                            continue
                        if one_to_one(a, {v: ranges_one[v] for v in reads}) == ranges_other[b]:
                            change = (other, b, one, a, [v for v, _ in one.loops if v in reads])
                            break
        if change is None:
            break
        other, b, one, a, reads = change
        fresh = {v: g.var("V") for v in reads}
        for v, new in fresh.items():
            g.union(new, v)
        by = {b: paren(sub(a, fresh))}
        ranges_one = dict(one.loops)
        loops = []
        for v, rng in other.loops:
            loops += [(fresh[r], ranges_one[r]) for r in reads] if v == b else [(v, sub(rng, by))]
        other.loops = loops
        other.index = tuple(strip(sub(e, by)) for e in other.index)
        other.value = (other.value[0], tuple(strip(sub(arg, by)) for arg in other.value[1]))
        count += 1
    return count


def write(g: Graph) -> str:
    """The kernel written from the graph."""
    paired(Writer(g))
    w = Writer(g)
    if any((root.buffer, root.index) in w.own_places(g.resolve(root.value)) for root in g.roots):
        raise Skip("an update in place")

    def loops(root: Root) -> list[tuple[str, str]]:
        """The loops of a store in the order its place names them, whatever order they were given in, each where the last
        coordinate that reads it stands: that one moves along the row. In a kernel that loads what it stores they stay:
        the loop over the steps of a state stands where it is."""
        named = {} if g.carried else {name: at for at, index in enumerate(root.index) for name in IDENT.findall(index)}
        return sorted(root.loops, key=lambda loop: named.get(loop[0], len(root.index)))

    stores = [Demand("store", r.value, loops(r), {}, False, at=at, buffer=r.buffer, index=r.index) for at, r in enumerate(g.roots)]
    w.place(stores, [], {}, 0)
    return g.subroutines + "\n".join(w.lines) + "\n"


def named_apart(body: Body) -> Body:
    """`body` with each value a name of its own. Two nests that were written out alone may name two values alike, and the
    key reads the type of a value by its name."""
    seen: set[str] = set()
    out = []
    for at, stmt in enumerate(body):
        names = set(Body((stmt,)).defined)
        twice = names & seen
        seen |= names
        out.append(stmt.rename(lambda name, at=at, twice=twice: f"{name}__nest{at}" if name in twice else name) if twice else stmt)
    return Body(tuple(out))


def written(body: Body) -> Body:
    """`body` with its loops written from what it computes, or itself where the writer does not read it or the key does
    not take what was written for it. A kernel with no key is refused by name (`NotTold`)."""
    try:
        key = ir.fingerprint(body, LIMIT, True)
        read_as, found = ir.key_functions(body, LIMIT)
    except ir.NotTold:
        raise
    except ValueError:  # It has no value somewhere: a choice whose tests all fail.
        return body
    at: dict = {}
    for path, name, function, loops in found:
        at.setdefault((path, name), set()).add((function, tuple(loops)))
    # A statement the run took more than once has no one function.
    told = {place: (function, dict(loops)) for place, left in at.items() if len(left) == 1 for function, loops in left}
    try:
        made = parse_body(write(read(read_as, told)))
    except Skip:
        return body
    return made if ir.fingerprint(made, LIMIT, True) == key else body


def each_trip_apart(text: str, buffers: set[str]) -> str:
    """The text of a body with each store to `buffers` that several trips take of one cell a store of a cell of each
    trip: its place names the loops around it that it did not. A cell holds what the last trip stored, and any order that
    runs each loop upwards leaves that trip the last."""
    out, around = [], []
    for line in text.split("\n"):
        depth = (len(line) - len(line.lstrip())) // 2
        del around[depth:]
        if loop := re.match(r" *for (\w+) in ", line):
            around.append(loop.group(1))
        elif (store := re.match(r"( *(\w+))\[(.*)\]( = \w+)$", line)) and store.group(2) in buffers:
            unnamed = [v for v in around if v not in IDENT.findall(store.group(3))]
            if unnamed:
                line = f"{store.group(1)}{EACH}{len(unnamed)}[{', '.join([*unnamed, store.group(3)])}]{store.group(4)}"
        out.append(line)
    return "\n".join(out)


def in_blocks(body: Body) -> Body:
    """`body` with each loop of a nest that is read by its quotient, in the place of a buffer, as the two loops of its
    digits where another nest has a loop as long as the quotient: the blocks of the one are the trips of the other, and
    the two then share them. A loop that is folded stays whole."""
    nests = [Body((stmt,)) for stmt in body]
    sizes = [{str(loop.axis.extent) for loop in nest.iter_of_type(Loop)} for nest in nests]

    def split(stmt: Statement, at: int) -> Statement:
        nested = stmt.nested()
        if isinstance(stmt, Loop) and stmt.range is None and stmt.step is None and stmt.axis.extent.is_static:
            name, size, inside = stmt.axis.name, stmt.axis.extent.as_static(), Body(stmt.body)
            blocks = {
                int(n)
                for load in inside.iter_of_type(Load)
                for n in re.findall(rf"(?<!\w){name} / (\d+)", " ".join(map(str, load.index)))
                if size % int(n) == 0 and any(str(size // int(n)) in sizes[k] for k in range(len(nests)) if k != at)
            }
            if blocks and not any(name in accum.axes or not accum.axes for accum in inside.iter_of_type(Accum)):
                n = min(blocks)
                high, low = Axis(f"{name}__block", size // n), Axis(f"{name}__in", n)
                trip = BinaryExpression("+", BinaryExpression("*", Literal(n, "int"), Var(high.name)), Var(low.name))
                inner = Body(tuple(split(each.substitute({name: trip}), at) for each in inside))
                return stmt.replace(axis=high, body=Body((stmt.replace(axis=low, body=inner),)))
        if not nested:
            return stmt
        return stmt.with_bodies(tuple(Body(tuple(split(each, at) for each in inner)) for inner in nested))

    return Body(tuple(split(stmt, at) for at, stmt in enumerate(body))) if len(nests) > 1 else body


def loops_shared(body: Body) -> Body:
    """``body`` with its loops written from what it computes (the module's note), or ``body`` itself where it has no
    key, holds what the writer does not read, or the key does not take what was written for the same kernel. Nothing
    that names a kernel reads it."""
    given, body = body, named_apart(body)
    if (blocks := in_blocks(body)) != body:
        with contextlib.suppress(ValueError):  # Nests of states that are in no order yet.
            body = written_out(blocks)
    # A name that is a word of the text stands in quotes there.
    subroutines, text = spelled(re.sub(r"`(\w+)`", rf"\1{QUOTED}", str(body)))
    # What a kernel loads of a buffer it stores is read as a buffer of its own, which the key tells. That a load still
    # stands behind the store of its cell is then asked of what was written.
    stores = Counter(write.output for write in body.iter_of_type(Write))
    own = {load.input for load in body.iter_of_type(Load)} & set(stores)
    own -= set(re.findall(rf"(\w+){QUOTED}\b", text))
    text = re.sub(r"(= load )(\w+)(?=\[)", lambda m: m.group(0) + (OWN if m.group(2) in own else ""), text)
    text = each_trip_apart(text, {name for name, count in stores.items() if count == 1} - own)
    # The key tells no kernel with a number its type does not hold. Each number is read as a cell nothing is known of
    # then, which makes fewer kernels one and never more.
    numbers: list[str] = []

    def apart(match: re.Match) -> str:
        if match.group(3) not in numbers:
            numbers.append(match.group(3))
        return f"{match.group(1)} {match.group(2)} = load number__{numbers.index(match.group(3))}[0]"

    unknown = re.sub(r"let (\w+) (\w+) = (-?\d[\w.+-]*)$", apart, text, flags=re.M)
    for spelling in (text, unknown):
        try:
            read_as = parse_body(subroutines + spelling)
            made = written(read_as)
        except ir.NotTold:
            continue
        if made is read_as:
            return given
        back = lambda m: f"let {m.group(1)} {m.group(2)} = {numbers[int(m.group(3))]}"  # noqa: E731
        found = re.sub(r"(\w+) (\w+) = load number__(\d+)\[0\]", back, str(made)).replace(f"{OWN}[", "[")
        found = re.sub(rf"(\w+){QUOTED}\b", r"`\1`", found)
        made = parse_body(re.sub(rf"{EACH}(\d+)\[(.*)\] = ", lambda m: f"[{', '.join(m[2].split(', ')[int(m[1]) :])}] = ", found))
        try:
            return made if not own or written_out(made) else given
        except ValueError:  # a load ahead of the store of its cell
            return given
    return given
