"""The twisted rewrite over a Tile IR Fold tree — every recipe tried on every reduce that reads a
reduce (:mod:`~emmy.compiler.ir.pure.twist`), the tree's operands rewritten onto each fold that
clicks, to a fixpoint. The one algebra of its own: a factor constant along the fold axis commutes
out of an additive fold, which is what exposes an expectation channel's pattern (attention's
``exp(s − m)·v / l`` streams ``exp(s − m)·v`` and applies ``1/l`` once, after the fold)."""

from __future__ import annotations

import logging

import numpy as np

from emmy.compiler.ir.elementwise import ElementwiseImpl
from emmy.compiler.ir.expression import Expression, Literal, Var, affine_node, affine_sum, affine_terms, apply
from emmy.compiler.ir.pure import Fold, Lambda
from emmy.compiler.ir.pure.twist import RECIPES
from emmy.compiler.ir.stmt import Assign, Body, Let, Load, Statement
from emmy.compiler.pipeline.passes.tile._fromloop import product_spine

logger = logging.getLogger(__name__)


def _decline(what: str, why: str) -> None:
    """Record why a cluster that LOOKS like a recipe's did not click. Declining is not neutral:
    the kernel keeps a planar fold, and the only visible symptom is the measurement — so
    ``compile -vv`` names the predicate that refused instead of leaving a silent demotion."""
    logger.debug("twisted rewrite declined (%s): %s", what, why)


def _terms(root: Fold):
    """Every term of the tree, each object once, readers before what they read."""
    seen: set[int] = set()
    pending = [root]
    while pending:
        term = pending.pop()
        if id(term) in seen:
            continue
        seen.add(id(term))
        yield term
        pending.extend(reversed(term.operands))


def _replace(term: Fold, mapping: dict[int, tuple[Fold, dict[int, int]]]) -> Fold:
    """The tree with every operand in ``mapping`` (by identity) replaced by ``(edge, seats)`` — the
    replacement and, per old component, WHICH of its results now carries that value. Binding is
    positional, so a reader keeps its own param names and only their order follows the new
    operands; an operand reached twice binds once, and a component no old edge covered binds a
    fresh name.

    Seats, not an offset: the fused carrier seats each channel where its recipe declares it, so an
    absorbed edge's components can land interleaved rather than as a run."""
    order: list[Fold] = []
    slots: dict[int, list[str | None]] = {}
    aliases: dict[str, str] = {}
    for param, edge, index in term.bindings:
        new, seats = mapping.get(id(edge), (edge, None))
        if id(new) not in slots:
            order.append(new)
            slots[id(new)] = [None] * len(new.exposes)
        slot = index if seats is None else seats[index]
        aliases[param] = slots[id(new)][slot] or param
        slots[id(new)][slot] = aliases[param]
    operands = tuple(_replace(edge, mapping) for edge in order)
    if len(operands) == len(term.operands) and all(a is b for a, b in zip(operands, term.operands, strict=True)):
        return term
    lead = term.lift.params[:1] if term.axis is not None else ()
    bound = [param or f"_unread{index}" for index, param in enumerate(param for edge in order for param in slots[id(edge)])]
    params = (*lead, *bound, *term.lift.params[len(lead) + len(term.bindings) :])
    return term.replace(operands=operands, lift=term.lift.rename(aliases).replace(params=params))


def _varies(fold: Fold, name: str, bound: dict[str, Fold]) -> bool:
    """Whether ``name`` — a lift param or a body definition — changes along the fold's axis."""
    if name == fold.axis:
        return True
    if name in bound:
        return fold.axis in bound[name].free_axes
    if name not in fold.lift.params:
        return any(_varies(fold, read, bound) for read in fold.lift.cone(name).params)
    return False


def _hoist_invariant(fold: Fold) -> tuple[Fold, Fold] | None:
    """``Σ_k c·x_k = c·Σ_k x_k`` for every factor ``c`` of the summand constant along the axis —
    the fold over the varying factors alone and the epilogue projection that applies the rest to
    its state under the original name, or ``None`` when nothing is invariant. Divisors hoist as
    divisions; a varying divisor keeps the fold whole."""
    view = fold.as_reduction()
    if view is None or view.ops is None or len(view.states) != 1 or view.ops[0].reduce_canon != "add":
        return None
    result = fold.lift.results[0]
    body = fold.lift.body
    top = body.definitions.get(result)
    if not isinstance(top, Assign):
        return None
    leaves, divisors, followed = product_spine(top.value, body.definitions, divide=True)
    bound = {param: edge for param, edge, _ in fold.bindings}
    # A literal factor is invariant; a bound name is when its edge does not vary along the axis; a computed factor
    # (an operation over the leaves) varies with what it reads.
    invariant = [
        leaf
        for leaf in leaves
        if isinstance(leaf, Literal) or (isinstance(leaf, Var) and leaf.name in bound and not _varies(fold, leaf.name, bound))
    ]
    varying = [leaf for leaf in leaves if not any(leaf is held for held in invariant)]
    if not invariant or not varying or any(leaf in divisors for leaf in varying):
        return None
    spine = {id(top), *(id(stmt) for stmt in followed)}
    kept = [stmt for stmt in body if id(stmt) not in spine]
    if {stmt.name for stmt in followed} & {name for stmt in kept for name in stmt.deps()}:
        return None  # a product the summand also reads elsewhere (a scale the encode divides by) stays in the fold
    product = varying[0] if len(varying) == 1 else apply("multiply", *varying)
    state = view.states[0]
    inner_state = f"{state}__sum"
    reads = {name for stmt in kept for name in stmt.deps()} | product.free_vars()
    kept_edges = {id(edge) for param, edge, _ in fold.bindings if param in reads}
    operands = tuple(edge for edge in fold.operands if id(edge) in kept_edges)
    lift = Lambda(
        params=(
            fold.axis,
            *(param for param, edge, _ in fold.bindings if id(edge) in kept_edges),
            *fold.lift.params[1 + len(bound) :],
        ),
        body=Body((*kept, Assign(result, product))),
        results=(result,),
    )
    inner = fold.replace(operands=operands, lift=lift, base=fold.base.rename({state: inner_state}))
    epilogue: list[Statement] = []
    current: Expression = Var(inner_state)
    for index, leaf in enumerate(invariant):
        name = state if index == len(invariant) - 1 else f"{state}__c{index}"
        epilogue.append(Assign(name, apply("divide" if leaf in divisors else "multiply", current, leaf)))
        current = Var(name)
    edges = (inner, *dict.fromkeys(bound[leaf.name] for leaf in invariant if isinstance(leaf, Var)))
    params = (inner_state, *(param for edge in edges[1:] for param, held, _ in fold.bindings if held is edge))
    projection = Fold(operands=edges, lift=Lambda.closing(params, Body(epilogue), (state,)))
    return inner, projection


def _inline(term: Fold, edge: Fold) -> Fold:
    """``term`` with its zero-axis operand ``edge`` composed into the lift — the reader binds the
    edge's operands in its place and computes the edge's body itself, a projection β-reduced into
    its reader. What lets a recipe see a pivot a projection stands in front of (Welford's
    ``mean = sum / N``); the tree keeps the projection for any other reader."""
    (param,) = [p for p, e, _ in term.bindings if e is edge]
    applied = edge.applied
    loads = tuple(stmt for stmt in applied.body if isinstance(stmt, Load))  # a projection keeps its gmem reads inline
    reader = term.lift.rename({param: applied.results[0]})
    lead = 1 if term.axis is not None else 0
    params: list[str] = list(reader.params[:lead])
    operands: list[Fold] = []
    for operand in term.operands:
        if operand is edge:
            params.extend((*applied.params[: len(edge.bindings)], *(load.name for load in loads)))
            operands.extend((*edge.operands, *(Fold.slab(load) for load in loads)))
        else:
            params.extend(p for p, e, _ in term.bindings if e is operand)
            operands.append(operand)
    body = Body((*(stmt for stmt in applied.body if not isinstance(stmt, Load)), *reader.body))
    return term.replace(operands=tuple(operands), lift=Lambda.closing(tuple(params), body, reader.results))


def _factored(term: Fold, param: str) -> Fold | None:
    """``term`` with the sum reading the reduce bound to ``param`` split so the pivot stands alone against the rest:
    the lift ``exp(mask + c·score − m)`` becomes ``exp(s − m)`` with ``s = mask + c·score``, the cone the pivot
    itself folds, which a recipe then matches as the score. A projection composed in first (``−m`` hoisted out of
    the loop) joins the sum before the split; ``None`` when no sum reads ``param`` beside other terms."""
    lift = term.lift
    for index, stmt in enumerate(lift.body):
        if not isinstance(stmt, Assign):
            continue
        for sum_ in stmt.value.subterms():
            form = _sum_terms(sum_)
            if form is None:
                continue
            terms, offset, float_literal = form
            own = [(coefficient, operand) for coefficient, operand in terms if operand == Var(param)]
            rest = [(coefficient, operand) for coefficient, operand in terms if operand != Var(param)]
            if len(own) != 1 or not rest:
                continue
            if len(rest) == 1 and rest[0][0] == 1 and offset == 0 and isinstance(rest[0][1], Var):
                return None  # already ``s + c·g`` with the score named
            score = Assign(f"{stmt.name}__s", affine_sum(rest, offset, float_literal))
            # The score's definition carries the literals; the split sum over two names spells none.
            against = affine_sum([(1.0, Var(score.name)), own[0]], 0.0, False)
            split = stmt.replace(value=stmt.value.rebuild(lambda e, sum_=sum_, against=against: against if e == sum_ else e))
            body = Body((*lift.body[:index], score, split, *lift.body[index + 1 :]))
            return term.replace(lift=Lambda(lift.params, body, lift.results))
    return None


def _sum_terms(expression: Expression) -> tuple[list[tuple[float, Expression]], float, bool] | None:
    """The affine form of a sum of two or more terms (an offset counts as one) — its terms, offset and whether a float
    literal fed it; ``None`` for any other value (a lone product, a name)."""
    if not affine_node(expression):
        return None
    terms, offset, float_literal = affine_terms(expression)
    return (terms, offset, float_literal) if len(terms) + (offset != 0) >= 2 else None


def _reads_reduce(edge: Fold) -> bool:
    return edge.axis is None and any(operand.axis is not None for operand in edge.operands)


def _candidates(term: Fold):
    """The spellings of ``term`` a recipe is tried on, each with the replacement its fusion implies
    — the term itself; with its invariant factors hoisted into an epilogue projection; with a
    projection composed in, so a pivot behind one is an operand, and hoisted again after that."""

    def factorings(candidate: Fold):
        yield candidate
        for param, edge, _ in candidate.bindings:
            if edge.axis is not None and (factored := _factored(candidate, param)) is not None:
                yield factored

    def spellings(candidate: Fold):
        # Each spelling also with the pivot's cone pulled out of the sum that reads it (:func:`_factored`).
        for spelled in factorings(candidate):
            yield spelled, lambda fused, spelled=spelled: (fused, _seats(spelled, fused))
        hoisted = _hoist_invariant(candidate)
        if hoisted is not None:
            inner, epilogue = hoisted
            # The epilogue stands in for the whole candidate: it exposes the state under its
            # original name, so the reader above seats that one component first.
            for spelled in factorings(inner):
                yield (
                    spelled,
                    lambda fused, spelled=spelled, epilogue=epilogue: (
                        _replace(epilogue, {id(inner): (fused, _seats(spelled, fused))}),
                        {0: 0},
                    ),
                )

    yield from spellings(term)
    for edge in term.operands:
        if _reads_reduce(edge) and len(edge.exposes) == 1:
            # A factored product argument (flash's P cone) is composed back in, then hoisted like
            # the term itself: the two rewrites compose, so a pivot behind a cone that also carries
            # an invariant factor (P's ``1/l``) is reachable.
            yield from spellings(_inline(term, edge))


def _click(root: Fold, axes: dict) -> dict[int, tuple[Fold, int]] | None:
    """The first fusion some recipe accepts anywhere in the tree, as the operand replacement it
    implies — the dependent and its pivot both become the fused fold, each of their states seated
    where the fused carrier now carries it (:func:`_seats`)."""
    for term in _terms(root):
        # A reduce reading a reduce — directly, or through a projection of one (Welford's mean).
        if term.axis is None or not any(edge.axis is not None or _reads_reduce(edge) for edge in term.operands):
            continue
        for recipe in RECIPES:
            for candidate, stands_in in _candidates(term):
                fused = candidate.fuse(recipe, axes)
                if fused is not None:
                    pivot = _pivot_of(candidate, fused)
                    return {id(term): stands_in(fused), id(pivot): (fused, _seats(pivot, fused))}
    return None


def _seats(edge: Fold, fused: Fold) -> dict[int, int]:
    """Where each of ``edge``'s components sits among ``fused``'s — by NAME, because the fusion
    carries the absorbed states' own spellings and seats them in the recipe's declared order."""
    where = {name: index for index, name in enumerate(fused.exposes)}
    return {index: where[name] for index, name in enumerate(edge.exposes) if name in where}


def _pivot_of(dependent: Fold, fused: Fold) -> Fold:
    """The operand of ``dependent`` the fusion absorbed — the reduce whose whole carrier the fused
    fold now holds, under the same pivot.

    CONTAINMENT, not a prefix: a channel joins the carrier at the position its RECIPE declares, so a
    later fusion can seat a state ahead of one the pivot already carried (softmax's denominator
    lands before an expectation that clicked first)."""
    states = fused.as_reduction().states
    return next(
        edge
        for edge in dependent.operands
        if edge.axis is not None and (carried := edge.as_reduction().states)[0] == states[0] and set(carried) <= set(states)
    )


def _report(root: Fold, axes: dict) -> None:
    """Name every pivot-shaped reduce left beside a same-axis sibling once the fixpoint settles —
    the shape this pass exists for, refusing, and the demotion is otherwise invisible."""
    reduces = [term for term in _terms(root) if term.axis is not None]
    pivots = {recipe.pivot for recipe in RECIPES}
    for fold in reduces:
        view = fold.as_reduction()
        if view.ops is None or view.ops[0].reduce_canon not in pivots:
            continue
        siblings = [other for other in reduces if other is not fold and axes[other.axis].extent == axes[fold.axis].extent]
        if siblings:
            _decline("sibling cluster", f"{view.states[0]!r} keeps {len(siblings)} same-axis sibling(s) no recipe fuses onto it")


def rewrite_twisted(root, axes: tuple):
    """Fuse every two-pass reduce pair a recipe recognizes into its twisted carrier, to a fixpoint.
    ``axes`` is the kernel's axis table: two reduces fuse only over one extent, which the terms
    name and the table holds."""
    if not isinstance(root, Fold):
        return root
    table = {axis.name: axis for axis in axes}
    while (mapping := _click(root, table)) is not None:
        root = _replace(mapping.get(id(root), (root, 0))[0], mapping)
    _report(root, table)
    return root


def _two_pass(fold: Fold, axes: dict) -> Fold:
    """The two-pass form of one twisted ``fold``, exposing its states under their own names: a reduce per state, each
    channel folding its recipe's ``pattern`` against the pivot's finished value. A state the two-pass form never had
    (Welford's count and running mean) is its base form's reduce taken through ``psi``, and the one value a pattern reads
    that no injection holds (the ``1/N`` of the mean) is the literal the fusion matched: the f32 reciprocal of the
    extent ``axes`` holds for the fold's axis. Raises for a split's finalize, which merges finished states and names no
    channels."""
    recipe, channels = fold.twist.recipe, fold.twist.channels
    names, results = fold.exposes, fold.lift.results
    if len(channels) != len(names) - 1:
        raise ValueError(f"the merge of finished states {list(names)} has no two-pass form")
    bound = 1 + len(fold.bindings)

    def reduce(component: int, name: str, init, value, body=(), held: tuple[tuple[str, Fold], ...] = ()) -> Fold:
        """One state's reduce of ``value``, which the fold's own lift or ``body`` behind it computes; ``body`` reads the
        ``held`` finished values by name."""
        params = (*fold.lift.params[:bound], *(read for read, _ in held), *fold.lift.params[bound:])
        return Fold(
            operands=(*fold.operands, *(edge for _, edge in held)),
            lift=Lambda(params, Body((*fold.lift.body, *body)), (value,)),
            init=(init,),
            base=Lambda.componentwise((ElementwiseImpl(recipe.base[component]),), (name,)),
            range=fold.range,
        )

    states = list(zip(names[1:], channels, results[1:], fold.init[1:], strict=True))
    pivot = reduce(0, names[0], fold.init[0], results[0])
    base = {recipe.psi.params[0]: (names[0], pivot)}
    for name, index, _, init in states:
        if recipe.channels[index].pattern is None:
            cone = recipe.lift.cone(recipe.lift.results[1 + index])
            own = f"{name}__base"
            spelled = cone.rename(lambda n, own=own: results[0] if n == recipe.lift.params[0] else f"{own}__{n}")
            base[recipe.psi.params[1 + index]] = (own, reduce(1 + index, own, init, spelled.results[0], spelled.body))
    edges: list[Fold] = [pivot]
    for name, index, result, init in states:
        channel = recipe.channels[index]
        if channel.pattern is None:
            cone = recipe.psi.cone(recipe.psi.results[1 + index])
            read = [base[param] for param in cone.params]
            spelled = cone.rename({param: own for param, (own, _) in zip(cone.params, read, strict=True)})
            copy = Assign(name, spelled.results[0])
            edges.append(Fold(operands=tuple(edge for _, edge in read), lift=Lambda(spelled.params, Body((*spelled.body, copy)), (name,))))
            continue
        score, against, *extras = channel.pattern.params
        stored = dict(zip(channel.injection.results, (result,), strict=True))
        roles = {score: results[0], against: names[0]}
        literals = []
        for extra in extras:
            if extra not in stored:
                reciprocal = float(np.float32(1.0) / np.float32(axes[fold.axis].extent.as_static()))
                literals.append(Let(name=f"{name}__{extra}", value=reciprocal))
            roles[extra] = stored.get(extra, f"{name}__{extra}")
        spelled = channel.pattern.rename(lambda n, roles=roles, name=name: roles.get(n, f"{name}__{n}"))
        edges.append(reduce(1 + index, name, init, spelled.results[0], (*literals, *spelled.body), ((names[0], pivot),)))
    return Fold(operands=tuple(edges), lift=Lambda(names, Body(()), names))


def two_pass(root: Fold, axes: tuple) -> Fold:
    """The tree with every twisted fold back in the two-pass form :func:`rewrite_twisted` fused, over the kernel's axis
    table ``axes``. Its Loop IR holds independent reductions alone — a twisted fold's holds states that read each
    other's running values, which neither the Loop splicer nor the lift takes."""
    if not any(term.twist is not None for term in _terms(root)):
        return root
    term = root.replace(operands=tuple(two_pass(edge, axes) for edge in root.operands))
    return _two_pass(term, {axis.name: axis for axis in axes}) if term.twist is not None else term


__all__ = ["rewrite_twisted", "two_pass"]
