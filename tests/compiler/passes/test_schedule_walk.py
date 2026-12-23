"""The schedule walk's enumeration contracts.

One recursive traversal enumerates the compatible subset of the classic schedule product. The
prescan asks each domain catalog once, and sampling is a reservoir over the leaf stream
(``search/pool.py``). These tests pin the traversal contract: every node and operand-use edge has a
stable schedule-site identity, the flash pair can select its paired mma choices, and structural
split choices remain separate from classic schedule choices.
"""

from __future__ import annotations

import functools
import importlib
from collections import Counter
from dataclasses import replace as dc_replace
from types import SimpleNamespace

import pytest

from emmy.compiler.context import Context
from emmy.compiler.dim import Dim
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.frontend.ir import MatmulOp, SdpaOp
from emmy.compiler.ir.pure import Fold, Lambda
from emmy.compiler.ir.schedule import Placement, Tile, Work
from emmy.compiler.ir.schedule.catalog import coop_reduce_moves
from emmy.compiler.ir.schedule.classic import refusals as _classic
from emmy.compiler.ir.schedule.classic import sites as _sites
from emmy.compiler.ir.schedule.classic.schedule import NodeSchedule
from emmy.compiler.ir.schedule.views import ContractionFacts
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.ir.tile import OutputSpec, Reduce, TileOp, ops
from emmy.compiler.ir.tile.ops import Sched
from emmy.compiler.pipeline.fork import iter_leaves
from emmy.compiler.pipeline.knob import family_of
from emmy.compiler.pipeline.passes.tile import _row
from emmy.compiler.pipeline.passes.tile._fromloop import fold_from_loop, scan_from_loop
from emmy.compiler.pipeline.search.pins import pinned_knobs
from emmy.compiler.pipeline.search.pool import PoolSample
from emmy.compiler.pipeline.search.ranking import enumerate_graph
from tests.compiler.terms import contraction, projection, reduction, slab

_CC = (12, 0)

#: The scheduling rule, reached through ``importlib`` because its module name starts with a digit.
_SCHEDULE_RULE = importlib.import_module("emmy.compiler.pipeline.passes.tile.schedule.040_schedule")

#: The knob pins the enumeration reads off the environment. A host with one set would enumerate a
#: narrowed pool and fail the offer assertions here for a reason that has nothing to do with the
#: traversal.
_PIN_VARS = ("EMMY_KNOBS", "EMMY_PLACE", "EMMY_TILE", "EMMY_WORK", "EMMY_STAGE", "EMMY_REDUCE", "EMMY_RASTER")


def _matmul_graph(m: int, n: int, k: int, dtype: str) -> Graph:
    g = Graph()
    g.add_node(InputOp(), [], Tensor("a", (Dim(m), Dim(k)), dtype=dtype), node_id="a")
    g.add_node(InputOp(), [], Tensor("b", (Dim(k), Dim(n)), dtype=dtype), node_id="b")
    g.add_node(MatmulOp(), ["a", "b"], Tensor("o", (Dim(m), Dim(n)), dtype=dtype), node_id="o")
    g.inputs, g.outputs = ["a", "b"], ["o"]
    return g


def _sdpa_graph(b: int = 1, h: int = 2, s: int = 64, d: int = 32) -> Graph:
    """The fused streaming cell: one primary and one derived site over its computed score edge."""
    g = Graph()
    for name in ("q", "k", "v"):
        g.add_node(InputOp(), [], Tensor(name, (Dim(b), Dim(h), Dim(s), Dim(d)), dtype="f16"), node_id=name)
    g.add_node(SdpaOp(is_causal=False), ["q", "k", "v"], Tensor("o", (Dim(b), Dim(h), Dim(s), Dim(d)), dtype="f16"), node_id="o")
    g.inputs, g.outputs = ["q", "k", "v"], ["o"]
    return g


def _code_graph(code: str) -> Graph:
    from emmy.commands.trace import graph_from_code  # noqa: PLC0415

    return graph_from_code(code)[0]


_NORM = "(lambda t: t*torch.rsqrt((t.float()*t.float()).mean(-1,keepdim=True)+1e-6).to(t.dtype))"

FIXTURES = {
    "scalar_matmul": lambda: _matmul_graph(128, 128, 128, "f32"),
    "warp_matmul": lambda: _matmul_graph(128, 128, 128, "f16"),
    "reduce_matvec": lambda: _code_graph("torch.nn.functional.linear(torch.randn(1, 4096), torch.randn(512, 4096))"),
    "fused_norm_linear": lambda: _code_graph(
        f"torch.nn.functional.linear({_NORM}(torch.randn(128, 256, dtype=torch.float16)), torch.randn(256, 256, dtype=torch.float16))"
    ),
    "flash_pair": _sdpa_graph,
}


def _rows(graph, cc: tuple[int, int] = _CC) -> list[dict]:
    """The sampled candidate rows of every schedule fork ``graph`` opens.

    The sample draws eight complete rows by seeded descents through each fork's tree, so these tests
    read legal rows of a live space without flattening it into test memory."""
    ctx = dc_replace(Context.from_target(cc), pool_sample=PoolSample(rows=8, seed=0))
    return enumerate_graph(graph, ctx).rows


def _pin(monkeypatch, **pins: str) -> None:
    """Pin canonical classic schedule keys without a family-wide fallback."""
    for key, value in pins.items():
        monkeypatch.setenv(f"EMMY_{key.upper()}", value)


def _pin_sdpa(monkeypatch) -> None:
    _pin(
        monkeypatch,
        **{
            "TILE@map.1/twist.1/inner": "mma_m16n8k16_f16_f32/f1x2",
            "TILE@map.1/twist": "mma_m16n8k16_f16_f32/f1x1",
            "REDUCE": "",
            "STAGE@map.1/twist.1/inner": "",
            # The chunked carrier stages the value it streams; `d1/smem` is the Volta blocking
            # copy, which this target has no atom for. It read that while the site spelled no
            # STAGE key and the pin was inert.
            "STAGE@map.1/twist": "d1/smem-async",
        },
    )


@pytest.fixture
def unpinned(monkeypatch):
    for var in _PIN_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.mark.parametrize("case", sorted(FIXTURES))
def test_the_prescan_asks_each_catalog_question_once(case, unpinned, monkeypatch) -> None:
    """Every catalog question is asked ONCE per term — the invariant the walk rests on. The offer of the kernel's keys
    (``_row.kernel_offers``) and the schedule fork read one catalog: the fork narrows the problem the offer was read
    from, so a site's plans, its reductions and each choice's transports are derived once for both. Within one
    problem the options are a function of the node and the live pins, and every branch expansion only READS them:
    asking a site what it offers per branch re-resolves every stage once per member of a list those same catalogs
    produce — seconds per lowered kernel while the fork above reads a single row. The sampled enumeration exhausts
    every leaf, so a reintroduced re-ask shows up here as a repeated question, not as a slow test somebody eventually
    notices."""
    asked: list[tuple] = []

    def spy(name, question):
        original = getattr(_sites, name)

        def ask(*args):
            asked.append((name, *question(*args)))
            return original(*args)

        monkeypatch.setattr(_sites, name, ask)

    # A term, a node and a problem are held in ``asked``, so an ``id`` below never names a freed object.
    spy("_contraction_plans", lambda node, facts, atoms: (node,))
    spy("_contraction_reductions", lambda tile, node, facts, target: (tile, node))
    spy("_reduction_domain", lambda tile, node, target: (tile, node))
    spy("_stage_candidates", lambda tile, target, node, choice: (tile, node, choice))
    nodes = _sites.ClassicNodeSite.nodes.func
    spied = functools.cached_property(lambda site: asked.append(("nodes", site.problem, site.node)) or nodes(site))
    spied.__set_name__(_sites.ClassicNodeSite, "nodes")
    monkeypatch.setattr(_sites.ClassicNodeSite, "nodes", spied)

    assert _rows(FIXTURES[case]())
    assert {name for name, *_ in asked} >= {"nodes"} and len(asked) > 1, "the fixture built no catalog at all"
    keys = [(name, *(id(part) if not isinstance(part, NodeSchedule) else part for part in question)) for name, *question in asked]
    repeated = [key[0] for key, count in Counter(keys).items() if count > 1]
    assert not repeated, f"asked more than once over {len(keys)} questions: {sorted(repeated)}"


def test_the_prescan_reads_each_computed_a_seam_once(unpinned, monkeypatch) -> None:
    """A computed-A cone is lowered once for its stat-row seam, not once per tile plan."""
    from emmy.compiler.ir.schedule import staging, views  # noqa: PLC0415

    calls: list[tuple] = []
    original = views.cone_seam

    def spy(cone, k_name, axes=()):
        calls.append((cone, k_name))
        return original(cone, k_name, axes)

    monkeypatch.setattr(views, "cone_seam", spy)
    monkeypatch.setattr(
        staging,
        "cone_seam",
        lambda *_: (_ for _ in ()).throw(AssertionError("the fill must reuse the prescan's seam")),
    )
    rows = _rows(FIXTURES["fused_norm_linear"]())
    assert rows
    assert calls
    # ONE distinct seam, read once per TileOp that composes over the term -- the unscheduled tile
    # plus each materialized candidate re-validating itself -- and never once per candidate PLAN,
    # which is the cost this guards. The facts are cached on the kernel, so the bound is the number
    # of kernels, not the size of the search.
    assert len({(id(cone), k_name) for cone, k_name in calls}) == 1
    assert len(calls) < len(rows)


def test_computed_fold_sites_are_keyed_schedule_sites(unpinned) -> None:
    """A computed cone's fold is a real schedule site: every row spells it with a stable node
    identity, so nothing nested is silently undecided."""
    row = _rows(FIXTURES["fused_norm_linear"]())[0]
    assert sum(key == "TILE" or key.startswith("TILE@") for key in row) == 1
    assert sum(key == "REDUCE" or key.startswith("REDUCE@") for key in row) == 2


def test_sdpa_fold_tree_offers_a_paired_mma_row(unpinned, monkeypatch) -> None:
    """The walk reaches a row where BOTH flash contractions ride the tensor core — the score's N
    tile feeding the value contraction's streamed K block through the fragment seam."""
    monkeypatch.setenv("EMMY_WORK", "w1x1")
    _pin_sdpa(monkeypatch)
    monkeypatch.setenv("EMMY_RASTER", "")
    rows = _rows(_sdpa_graph())
    assert any(sum(key.startswith("TILE@") and "mma_" in str(value) for key, value in row.items()) == 2 for row in rows)


@pytest.mark.parametrize(("tile", "paired"), (("f1x1", False), ("f1x1/k2", False), ("f1x1/k4", True)))
def test_volta_sdpa_chunk_requires_a_full_c_fragment(tile, paired, unpinned, monkeypatch) -> None:
    """Volta can keep both attention contractions on tensor cores once the score fragment spans
    the value MMA's 16-column K block. Smaller chunks cannot supply one complete A fragment, and a pin naming
    the site with one is an error that says so."""
    _pin(
        monkeypatch,
        **{
            "WORK": "w1x1",
            "TILE@map.1/twist.1/inner": "mma_m8n8k4_f16_f32/f1x1",
            "TILE@map.1/twist": f"mma_m8n8k4_f16_f32/{tile}",
            "REDUCE": "",
            "STAGE@map.1/twist.1/inner": "",
            "STAGE@map.1/twist": "",
            "RASTER": "",
        },
    )
    if not paired:
        with pytest.raises(ValueError, match="is not a multiple of the atom's N"):
            _rows(_sdpa_graph(), cc=(7, 0))
        return
    rows = _rows(_sdpa_graph(), cc=(7, 0))
    assert any(sum(key.startswith("TILE@") and "mma_" in str(value) for key, value in row.items()) == 2 for row in rows)


def test_global_classic_pins_restrict_every_applicable_site(unpinned, monkeypatch) -> None:
    """Bare families form one immutable restriction without manufacturing domain choices."""
    _pin(monkeypatch, WORK="", TILE="", REDUCE="", STAGE="", RASTER="")
    rows = _rows(_matmul_graph(64, 64, 64, "f16"))
    assert rows
    for family in ("WORK", "TILE", "REDUCE", "STAGE", "RASTER"):
        assert all(all(value == "" for key, value in row.items() if family_of(key) == family) for row in rows)


def test_the_split_fork_offers_atomic_and_deferred_arms(unpinned) -> None:
    """The old product kept the cross-CTA partitions as combined rows; they are now STRUCTURAL
    siblings of the unsplit tree (``030_cut``), and a fold that admits both finalizes
    still sees the atomic and the deferred arm offered together, beside the unsplit one."""
    from emmy.compiler.pipeline import TILE_PASSES, Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.pipeline import Run  # noqa: PLC0415

    offered: set[str] = set()

    def decide(fp):
        if any(getattr(option, "structural", False) for option in fp.options):
            offered.update(str(v) for option in fp.options for k, v in option.knobs.items() if family_of(k) == "REDUCE")
        return next(fp.leaves())

    Run(pipeline=Pipeline.build(TILE_PASSES), ctx=Context.from_target(_CC)).resolve(_matmul_graph(64, 64, 64, "f32"), decide)
    assert {"", "g2a", "g2k"} <= offered


def test_an_observed_fold_offers_serial_and_warp_prefix_scans(unpinned) -> None:
    """Warp cooperation preserves every prefix; partial reductions and splits do not. Launched once a step, the scan is
    a state of its own read one launch back, and its row says so at the state's key."""
    rows = _rows(_code_graph("torch.cumsum(torch.randn(8, 32), -1)"))
    whole = [row for row in rows if not any(key.startswith("STAGE@") for key in row)]
    assert {row["REDUCE"] for row in whole} == {"", "coop"}
    for row in whole:
        if row["REDUCE"]:
            assert Work.parse(row["WORK"]).units[0] <= 32
    launched = [row for row in rows if row not in whole]
    assert launched and all("REDUCE" not in row and "serial" in row.values() for row in launched)


@pytest.mark.parametrize(
    ("code", "counts"),
    [
        ("x=torch.randn(128,512);w=torch.randn(512,256);torch.cumsum(x @ w, 0)", (9, 107)),
        ("x=torch.randn(64,128);torch.cumsum(x, -1)", (9, 4)),
    ],
    ids=["over-a-product", "alone"],
)
def test_a_scan_builds_every_row_it_is_offered_under_its_own_name(unpinned, code: str, counts: tuple[int, int]) -> None:
    """A running sum is offered the scan in one launch and the kernel launched once a step, whose step takes the
    reduce schedules of its products. Every row goes through the binder, the materializer and ptxas, and the kernel
    realizes the row it was offered under, by its own name: a row of the scan in one launch names its sites and no
    state, and is no row of the launched kernel."""
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.knob import tuning_knob_items  # noqa: PLC0415
    from emmy.compiler.pipeline.search.pins import unreproducible_pin_flag  # noqa: PLC0415
    from tests.compiler.helpers import built_row, offered_rows  # noqa: PLC0415

    ctx = Context.from_target(_CC)
    graph = _code_graph(code)
    lifted = Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph, ctx=ctx)
    rows = offered_rows(lifted, ctx)
    launched = [row for row in rows if "serial" in row.values()]
    assert (len(rows) - len(launched), len(launched)) == counts
    for row in rows:
        _, kernel = built_row(lifted, row, ctx)
        assert unreproducible_pin_flag(dict(tuning_knob_items(row)), [dict(kernel.knobs or {})]) is None, row
        assert bool(kernel.serial) == (row in launched), row


def test_a_row_read_against_its_kernel_is_held_to_the_walks_offer(unpinned) -> None:
    """A row meets its kernel where the codec decodes it on the walk's offer (``_row.kernel_offers``): a value its
    site does not offer is refused, a key of another kernel is refused, and a site that offers one value spells no
    key, at that value or another."""
    from emmy.compiler.ir.schedule.classic import ClassicScheduleCodec, ClassicScheduleContext  # noqa: PLC0415
    from emmy.compiler.pipeline import LOOP_PASSES, Pipeline  # noqa: PLC0415
    from emmy.compiler.pipeline.passes.tile._row import kernel_offers  # noqa: PLC0415

    ctx = Context.from_target(_CC)
    graph = FIXTURES["flash_pair"]()
    lifted = Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph.copy(), ctx=ctx)
    (tile,) = (node.op.with_io(lifted, node) for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    ((term, offers),) = kernel_offers(tile, ctx)
    codec = ClassicScheduleCodec(ClassicScheduleContext(term.tile, ctx), offers)
    (one, *_) = [key for key, values in offers.items() if len(values) == 1]
    row = {key: value for key, value in _rows(graph)[0].items() if key in codec.keys()}
    codec.decode(row)
    assert "t7" not in offers["WORK"] and "REDUCE@map.2/reduce" not in offers
    for refused in ({"WORK": "t7"}, {"REDUCE@map.2/reduce": ""}, {one: offers[one][0]}, {one: "coop"}):
        with pytest.raises(ValueError):
            codec.decode({**row, **refused})


def test_every_computed_statistic_receives_a_node_id(unpinned, monkeypatch) -> None:
    """A score contraction's computed B operand cone closes over its per-key statistic
    (``normalize_fold_tree``'s reduce-body closing), and the walk keys that relocated fold as an
    ordinary schedule site. Its identity is independent of its changing structural path."""
    _pin(
        monkeypatch,
        **{
            "TILE": "",
            "REDUCE": "",
            "STAGE": "",
        },
    )
    monkeypatch.setenv("EMMY_RASTER", "")
    graph = _code_graph(
        "torch.nn.functional.scaled_dot_product_attention("
        f"{_NORM}(torch.randn(1, 2, 8, 16, dtype=torch.float16)), "
        f"{_NORM}(torch.randn(1, 2, 8, 16, dtype=torch.float16)), "
        "torch.randn(1, 2, 8, 16, dtype=torch.float16))"
    )
    offered: dict[str, set[str]] = {}
    offers = _row.site_offers

    def offer(problem):
        out = offers(problem)
        for key, values in out.items():
            offered.setdefault(key, set()).update(values)
        return out

    monkeypatch.setattr(_row, "site_offers", offer)
    rows = _rows(graph)
    assert rows, "the fused attention kernel must still enumerate"
    # Four reduce sites, each keyed by its route: the twisted carrier, the score contraction under
    # its weight cone, and the two norm statistics under the score's Q and K cones. ONE score node —
    # the cone the carrier's product multiplies by carries it, so no second binder reaches it.
    sites = {key for key in offered if key.startswith("REDUCE@")}
    assert sites == {
        "REDUCE@map.1/twist",
        "REDUCE@map.1/twist.1/inner",
        "REDUCE@map.1/twist.1/inner.1/map.2/map.1/reduce",
        "REDUCE@map.1/twist.1/inner.2/map.2/map.1/reduce",
    }
    # A row spells the sites that offer more than one value.
    assert {key for row in rows for key in row if key.startswith("REDUCE@")} == {key for key in sites if len(offered[key]) > 1}


# --- a root's member reduce domain -------------------------------------------------------------- #
#
# A root's members are its operand edges; a member that reads a provider chain closes over it as an
# operand of its own. These project the domain directly — the projection is a pure function of the
# tree and the output specs, so a hand-built root states the contract without a graph to route it
# through.

_K = Axis("k", 128)


def _provider() -> Fold:
    """The provider chain a member closes over: a workspace row read and its rsqrt, ``v25``."""
    return projection(
        (),
        parse_body(
            """
            ws = load cutbuf[m]
            v25 = rsqrt(ws)
            """
        ),
    )


def _chain_member(acc: str, axis: str, src: str, factor: Fold):
    """One reduce fold over ``factor``, the provider it closes over."""
    scaled = parse_body(f"{acc}__v = multiply({src}_e, {factor.exposes[0]})")
    return reduction(axis, (slab(f"{src}_e", src, "m", axis), factor), scaled, (acc,))


def _chain_root(*members, results=("acc",)):
    return projection(members, results=results)


def _tile_stub(root, output_specs=()):
    return SimpleNamespace(
        output_specs=output_specs, op=root, place=SimpleNamespace(free=()), axis_of=lambda name: Axis(name=name, extent=Dim(1))
    )


def _member_catalog() -> tuple:
    return (Reduce(), *(choice for choice in coop_reduce_moves() if not choice.coop_transposed))


def test_a_direct_chain_member_offers_the_non_transposed_catalog(unpinned) -> None:
    """A DIRECT body member of a chain-form root binds through the factorizer's chain arm — its
    sibling providers emit ahead of one shared strided loop — so it offers the whole cooperative /
    ILP catalog, priced at the offer rather than dropped at the binder."""
    red = _chain_member("acc", "k", "x", _provider())
    assert _classic._reduction_domain(_tile_stub(_chain_root(red)), red, Context.from_target(_CC)) == _member_catalog()


def _norm_linear_root() -> Fold:
    """A fused norm→linear: the contraction's A cone normalizes its row by a statistic the cone
    folds itself. A tier COULD fold this root whole — its one carried state is the bilinear
    channel — and the untiled tiers do not, which is the shape every pre-attention gate has."""
    stat = reduction("k", (slab("x_e", "x", "m", "k"),), parse_body("acc_ms__v = multiply(x_e, x_e)"), ("acc_ms",))
    cone = projection(
        operands=(slab("x_k", "x", "m", "k"), stat),
        body=parse_body(
            """
            rs = rsqrt(acc_ms)
            xn = multiply(x_k, rs)
            """
        ),
        results=("xn",),
    )
    return contraction("k", cone, (slab("w_e", "w", "n", "k"), "acc"))


def test_a_tilable_contraction_roots_own_statistic_is_still_a_chain_member(unpinned) -> None:
    """Whether a FILL takes the root's cone over is the schedule's answer, not the term's. A
    contraction a tier could fold whole still binds through the untiled arm when nothing tiles it,
    and there its statistic is a fold beside the root — so the member offers the catalog. Read off
    the term, the statistic was serial-only, and the cooperative reduce over a 16384-wide gate
    evaluated its whole row statistic once per thread."""
    root = _norm_linear_root()
    assert root.tiles_whole(), "the probe root is one a tier COULD fold whole"
    statistic = next(member for member in ops.chain_members(root) if member.axis == "k")
    assert _classic._reduction_domain(_tile_stub(root), statistic, Context.from_target(_CC)) == _member_catalog()


def test_a_root_that_leaves_the_chain_arm_offers_its_member_no_partition(unpinned) -> None:
    """The complement, and the reason the member's own catalog may stay term-read: a chain binds in
    ONE of the binder's arms. A root that output-tiles reaches its cone through the fill, and one
    carrying a transposed band binds its fold alone — either way a row that also partitions the
    member spells a kernel the binder never builds, realizing without the partition and reading as
    an unreproducible pin. The context refuses those two pairs and nothing else: the band survives
    a member that folds SERIALLY, which is what the recorded transposed rows of a fused reduce
    are, and withdrawing it there turned ten of them undecodable."""
    tile = TileOp(
        op=_norm_linear_root(),
        place=Placement(free=(Axis("m", 64), Axis("n", 64))),
        axes=(Axis("m", 64), Axis("n", 64), Axis("k", 256)),
        knobs={},
    )
    (root,) = ops.kernel_roots(tile.op)
    statistic = next(member for member in ops.chain_members(root) if member.axis == "k")
    sched = Sched(tile, place=tile.place.on_grid())
    tile_key, band_key = sched.key("TILE", root), sched.key("REDUCE", root)
    member_key = sched.key("REDUCE", statistic)

    rows = [dict(leaf.knobs) for leaf in iter_leaves(_SCHEDULE_RULE.classic_forks(tile, {}, Context.from_target(_CC)))]
    picks = []
    for row in rows:
        work = Work.parse(str(row["WORK"])) if str(row.get("WORK", "")) else None
        picks.append(
            (
                Tile.parse(str(row.get(tile_key, "")), work),
                Reduce.parse(str(row.get(band_key, "")), work),
                Reduce.parse(str(row.get(member_key, "")), work),
            )
        )
    assert not [1 for plan, _, partition in picks if plan.is_tiled and partition != Reduce()], (
        "the fill owns the cone; the pin would not realize"
    )
    assert not [1 for _, band, partition in picks if band.coop_transposed and partition != Reduce()], (
        "the band binds its fold alone; the pin would not realize"
    )
    assert [1 for plan, _, partition in picks if not plan.is_tiled and partition != Reduce()], (
        "an untiled root must still reach the partition"
    )
    assert [1 for plan, _, _ in picks if plan.is_tiled], "the root must still reach a tile"
    assert [1 for _, band, _ in picks if band.coop_transposed], (
        "a member that folds serially is hoisted ahead of the band's loop, and must not withdraw it"
    )


def test_a_transposed_band_is_not_in_a_direct_chain_members_domain(unpinned) -> None:
    """The ``coop-t`` band's σ-substitution and guarded close assume the fold is the kernel ROOT,
    so no chain member may carry one — offering it would mint one kernel from two knob spellings."""
    red = _chain_member("acc", "k", "x", _provider())
    domain = _classic._reduction_domain(_tile_stub(_chain_root(red)), red, Context.from_target(_CC))
    assert domain, "the member still offers the serial fold and the plain bands"
    assert not any(choice.coop_transposed for choice in domain)


def test_a_fold_nested_under_a_chain_member_offers_only_the_serial_reduce(unpinned) -> None:
    """A fold nested UNDER a direct member — not itself a member of the root's own body — binds
    through that member's schedule-blind body recursion, so no partition can ride under it."""
    (outer_loop,) = parse_body(
        """
        for m in 0..4:
            for k in 0..128:
                x_e = load x[m, k]
                acc_inner <- add(acc_inner, x_e) over k
            acc_outer <- add(acc_outer, acc_inner) over m
        """
    )
    outer = fold_from_loop(outer_loop)
    inner = next(edge for edge in outer.operands if edge.axis is not None)

    root = _chain_root(outer, results=("acc_outer",))
    assert _classic._reduction_domain(_tile_stub(root), outer, Context.from_target(_CC)) == _member_catalog()
    assert _classic._reduction_domain(_tile_stub(root), inner, Context.from_target(_CC)) == (Reduce(),)


def test_a_sweep_carrying_store_keeps_a_member_serial_only_when_the_member_reads_it(unpinned) -> None:
    """A boundary store carrying an output sweep the member is evaluated over keeps it serial: the
    sweep loop must wrap the reduce loop, which only the serial fold spells. A sweep the member
    never reads wraps the projection tail alone, after the member's lane-distributed close, so the
    catalog stands — the binder realizes exactly that (``_factorize``'s sweep gate reads the root's
    free axes)."""
    red = _chain_member("acc", "k", "x", _provider())
    spec = OutputSpec(write=parse_body("o[m, j] = v")[0], sweep=(Axis("j", 4),))
    assert _classic._reduction_domain(_tile_stub(_chain_root(red), (spec,)), red, Context.from_target(_CC)) == _member_catalog()
    over = OutputSpec(write=parse_body("o[m] = v")[0], sweep=(Axis("m", 4),))
    assert _classic._reduction_domain(_tile_stub(_chain_root(red), (over,)), red, Context.from_target(_CC)) == (Reduce(),)


def test_a_sweep_the_chain_root_reads_keeps_every_member_serial(unpinned) -> None:
    """A sweep the ROOT is evaluated over wraps the whole chain, so a member that never reads it
    is serial too: the chain arm closes one grid cell and dropped the sweep, leaving its coordinate
    unbound (a cut piece's group amax over a projection, on a Qwen3.8 FP8 layer)."""
    root = _norm_linear_root()
    statistic = next(member for member in ops.chain_members(root) if member.axis == "k")
    assert "n" in root.free_axes and "n" not in statistic.free_axes
    swept = OutputSpec(write=parse_body("o[m, n] = acc")[0], sweep=(Axis("n", 4),))
    assert _classic._reduction_domain(_tile_stub(root, (swept,)), statistic, Context.from_target(_CC)) == (Reduce(),)


def test_a_streamed_store_keeps_chain_members_serial(unpinned) -> None:
    """A boundary store that streams into a SIBLING observed member's reduce loop keeps every
    OTHER direct member serial too: the trailing splice cannot reach a loop that already sits in an
    earlier segment. Also kernel-level, and the exact gate the factorizer's chain arm applies."""
    (scan_loop,) = parse_body(
        """
        for j in 0..4:
            y_e = load y[m, j]
            scan_acc <- add(scan_acc, y_e) over j
            running[m, j] = scan_acc
        """
    )
    scan, _trailing = scan_from_loop(scan_loop)
    assert scan.observe is not None
    red = _chain_member("acc", "k", "x", _provider())
    spec = OutputSpec(write=parse_body(f"running[m, j] = {scan.observe.results[0]}")[0], sweep=())
    assert _classic._reduction_domain(_tile_stub(_chain_root(scan, red), (spec,)), red, Context.from_target(_CC)) == (Reduce(),)


def _per_cell_reductions(root, output_specs=()) -> set:
    """The reduce values the PER-CELL tier of ``root``'s contraction offers — asked through the
    contraction's own reduction factor (``_contraction_reductions``), not through
    ``_reduction_domain``, so that deleting the delegation between them fails this."""
    con = next(edge for edge in root.operands if edge.as_contraction() is not None)
    tile = SimpleNamespace(
        output_specs=output_specs,
        op=root,
        inputs={},
        place=SimpleNamespace(free=()),
        packed_reading=lambda _node: (None, None),
        axis_of=lambda name: Axis(name=name, extent=Dim(1)),
    )
    return set(_classic._contraction_reductions(tile, con, ContractionFacts(k_axis=_K), Context.from_target(_CC)))


def test_a_contraction_chain_member_inherits_the_member_domain(unpinned) -> None:
    """The contraction per-cell tier reads the SAME projection, so a contraction that is a direct
    chain member inherits the member catalog, the transposed exclusion, and the swept / streamed
    serial-only gates with no carve-out of its own. A contraction is a monoid with a ⊗ lift;
    nothing about the chain arm reads its algebra.

    Asked through ``_contraction_reductions``, which is the only thing that makes this a test OF
    the delegation: routed through ``_reduction_domain`` directly it would stay green with the
    delegation deleted."""
    cone = projection(
        (_provider(),),
        parse_body(
            """
            a_e = load A[m, k]
            a_scaled = multiply(a_e, v25)
            """
        ),
    )
    con = contraction(_K, cone, (slab("b_e", "B", "k"), "acc"))
    root = _chain_root(con)
    assert _per_cell_reductions(root) == set(_member_catalog())

    swept = OutputSpec(write=parse_body("o[m] = v")[0], sweep=(Axis("m", 4),))
    assert _per_cell_reductions(root, (swept,)) == {Reduce()}


def test_a_scoped_partition_pin_on_a_serial_only_chain_site_enumerates_nothing(unpinned) -> None:
    """The refusal direction, through the real pin path. A ``REDUCE`` value scoped to a site whose
    projected domain does not hold it empties that site's restriction, and the kernel enumerates NO
    row at all — the pin is never quietly satisfied by the serial fold it did not name. That, not
    a per-site exception, is what replaced the old walk's refusal: #691 made a pin a restriction on
    the projected domain, so a partition a reduce cannot carry simply has nothing to select: a reduce
    read PER STEP of its member (it indexes the member's axis) lowers inside that member's loop and
    is no chain member, so its site projects the serial fold alone.

    Only a SCOPED pin refuses. A graph-wide bare ``REDUCE: coop`` is applicable at a site only when
    ``coop`` is already in that site's projected values, so on a serial-only member it is silently
    inapplicable — the same adaptation that lets one ambient pin sweep a whole model.

    The positive direction rides along: the DIRECT member's own site does enumerate under the same
    pin, so a green assertion here cannot come from the kernel being unschedulable outright."""
    provider = _provider()
    scaled = parse_body(f"acc_inner__v = multiply(x_e, {provider.exposes[0]})")
    inner = reduction("k", (slab("x_e", "x", "m", "j", "k"), provider), scaled, ("acc_inner",))
    # The outer fold over ``j`` accumulates the inner's state as its per-step value — a lift whose
    # result is the bound operand param, as the total lift spells ``Accum(acc_outer, acc_inner)``.
    outer = Fold(
        operands=(inner,),
        lift=Lambda.closing(("j", "acc_inner"), parse_body(""), ("acc_inner",)),
        init=(0.0,),
        base=Lambda.componentwise(("add",), ("acc_outer",)),
    )
    root = _chain_root(outer, results=("acc_outer",))
    tile = TileOp(op=root, place=Placement(free=(Axis("m", 4),)), axes=(Axis("m", 4), Axis("j", 4), _K), knobs={})
    assert tile.op is outer, "an identity projection over one member dissolves into the member"

    member = tile.op
    nested = next(edge for edge in member.operands if edge.axis is not None)
    sched = Sched(tile, place=tile.place.on_grid())
    member_key, nested_key = sched.key("REDUCE", member), sched.key("REDUCE", nested)
    ctx = Context.from_target(_CC)

    def rows(pins: dict) -> list[dict]:
        with pinned_knobs(pins):
            return [dict(leaf.knobs) for leaf in iter_leaves(_SCHEDULE_RULE.classic_forks(tile, {}, ctx))]

    unpinned_rows = rows({})
    # The member is the kernel's peeled root, so its rows are exactly its projected domain — the
    # transposed band included, which only a root may carry.
    assert {str(row[member_key]) for row in unpinned_rows} == {choice.spell() for choice in _classic._reduction_domain(tile, member, ctx)}
    assert any(choice.coop_transposed for choice in _classic._reduction_domain(tile, member, ctx))
    assert all(nested_key not in row for row in unpinned_rows), "the nested fold is serial-only: one value, no key"

    assert rows({nested_key: "coop"}) == [], "a partition scoped to a serial-only site must enumerate nothing"
    assert rows({member_key: "coop"}), "the direct member's own site still enumerates under the same value"
