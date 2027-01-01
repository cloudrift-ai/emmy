"""The statement classes at the Python boundary, checked over every statement type in every IR layer. The protocol
itself (rename, substitute, the roles a statement type's fields play, the buffers it reads and writes) is tested in the
`emmy-ir` crate."""

import importlib
import pickle
import pkgutil

import pytest

import emmy.compiler.ir as ir_pkg
import emmy.compiler.ir.stmt as stmt_pkg
from emmy.compiler.dtype import F32
from emmy.compiler.ir.axis import Axis
from emmy.compiler.ir.elementwise import ElementwiseImpl
from emmy.compiler.ir.expression import BinaryExpression, Builtin, Expression, Literal, Var, apply
from emmy.compiler.ir.kernel import ir as kernel_ir
from emmy.compiler.ir.stmt import (
    Accum,
    Assign,
    Body,
    Call,
    Cond,
    Init,
    Let,
    Load,
    Loop,
    Recur,
    Select,
    SelectBranch,
    Statement,
    Subroutine,
    Write,
    ZeroPrologue,
    canonical_subroutine,
    fields_of,
    normalize_body,
    parse_body,
)


def _statement_types() -> list[type]:
    for mod in pkgutil.walk_packages(ir_pkg.__path__, prefix="emmy.compiler.ir."):
        importlib.import_module(mod.name)

    def subclasses(cls):
        for sub in cls.__subclasses__():
            yield sub
            yield from subclasses(sub)

    return sorted(set(subclasses(Statement)), key=lambda cls: cls.__qualname__)


def test_a_statement_type_check_is_native() -> None:
    """No statement class has a metaclass of its own: ``isinstance`` on a statement type stays the interpreter's check."""
    assert [cls.__qualname__ for cls in (Statement, *_statement_types()) if type(cls) is not type] == []


_K = Axis("k", 8)
_BELOW = BinaryExpression("<", Var("i"), Literal(2, "int"))
_EXAMPLES = [
    Load(("x",), "a", (Var("i"),), dtype=F32),
    Assign("y", apply("exp", "x")),
    Assign("z", apply("add", apply("multiply", 2.0, "x"), apply("negative", "y"), 0.5)),
    Accum("s", "x", "add"),
    Init("s", 0.0, dtype=F32),
    Let("n", BinaryExpression("+", Var("i"), Literal(1, "int"))),
    Write("out", (Var("i"),), ("x",)),
    Select("m", (SelectBranch("x", _BELOW), SelectBranch("y", Literal(1, "int")))),
    ZeroPrologue(dst="out", words=16),
    Loop(_K, (Load(("x",), "a", (Var("k"),)), Accum("s", "x", "add"))),
    Loop.strided(_K, Literal(0, "int"), Literal(2, "int"), (Load(("x",), "a", (Var("k"),)),), end=Var("n")),
    Cond(_BELOW, (Write("out", (), ("x",)),), (Write("out", (), ("y",)),)),
    Call(
        "r",
        Subroutine("row_sum", (Axis("row", 4),), (Loop(_K, (Load(("x",), "a", (Var("row"), Var("k"))), Accum("s", "x", "add"))),), "s"),
        (Var("i"),),
    ),
    Recur("x", (Var("t") - Literal(1, "int"), Var("i"))),
]
# A call's definition is compared by object: a stored body names the canonical one, which its normal form makes.
_STORED = [example for example in _EXAMPLES if not isinstance(example, Call)]


_INDEX = (Var("i"), Var("j"))
_COMBINE = (Assign("t", apply("multiply", "acc", "acc__o")), Assign("acc", apply("add", "acc", "t")))
_OPERANDS = kernel_ir.fragment_args(
    (BinaryExpression(">", Var(kernel_ir.FRAG_COL), Var(kernel_ir.FRAG_ROW)), "u", ("r0", "r1"), "f", ("mask", _INDEX)),
    (kernel_ir.COORD, kernel_ir.UNIFORM, kernel_ir.ROW, kernel_ir.FRAG, kernel_ir.GMEM),
)
_KERNEL_EXAMPLES = [
    kernel_ir.Smem("s", (16, 16)),
    kernel_ir.Sync(),
    kernel_ir.Tile(
        axes=(Axis("m", 4), Axis("n", 8)), body=(Load(("x",), "a", (Var("m"), Var("n"))),), raster_axes=("m", "n"), raster_group=2
    ),
    kernel_ir.Grid(
        axes=(Axis("m", 4), Axis("n", 8)),
        decode=(BinaryExpression("//", Builtin("block_idx.x"), Literal(2, "int")), Builtin("thread_idx.x")),
        body=(Load(("x",), "a", (Var("m"), Var("n"))),),
        block_threads=8,
    ),
    kernel_ir.CpAsyncCopy(smem="s", smem_index=_INDEX, src="a", src_index=_INDEX, lane_index=_INDEX, valid=_BELOW),
    kernel_ir.CpAsyncCommit(),
    kernel_ir.CpAsyncWait(1),
    kernel_ir.TmaDescriptor(name="d", src_buf="a", src_shape=(64, 64), box_extents=(16, 16)),
    kernel_ir.TmaLoad(smem="s", smem_index=_INDEX, desc="d", coords=_INDEX, mbar="mb", mbar_slot=Var("p")),
    kernel_ir.MbarrierInit("mb", slot=Var("p")),
    kernel_ir.MbarrierArriveExpectTx("mb", 64, slot=Var("p")),
    kernel_ir.MbarrierArrive("mb", slot=Var("p")),
    kernel_ir.SetMaxNReg(64, "dec"),
    kernel_ir.MbarrierWait("mb", phase=Var("ph"), slot=Var("p")),
    kernel_ir.TreeHalve(bufs=("b",), state=("acc",), state_b=("acc__o",), combine_states=_COMBINE, length=8, tid_var="t"),
    kernel_ir.WarpShuffle(state=("acc",), state_b=("acc__o",), combine_states=_COMBINE, length=8),
    kernel_ir.WarpBroadcast(state=("acc",), length=8),
    kernel_ir.FragmentApply(out="o", op=ElementwiseImpl("where"), args=_OPERANDS, row_base=Var("q"), col_base=Var("kv")),
    kernel_ir.FragmentRowReduce(top="t0", bot="b0", frags=("f0", "f1"), op=ElementwiseImpl("maximum")),
    kernel_ir.RegFragment(name="f", role="c", dtype=F32),
    kernel_ir.BlockScaleLoad(frag="sf", src_buffer="s", src_index=_INDEX, role="a", ldm=16),
    kernel_ir.LdmatrixLoad(frag="f", src_buffer="s", src_index=_INDEX, role="b", ldm=64, swizzle="B128", b_trans=True, pair_frag="g"),
    kernel_ir.FragmentLoad(
        frag="f",
        src_buffer="s",
        src_index=_INDEX,
        role="b",
        fragment_layout="m8n8k4",
        staged=True,
        slab_layout="V70B",
        pair_frag="g",
        scale_buffer="sc",
        scale_index=_INDEX,
        scale_ldm=4,
    ),
    kernel_ir.MmaSyncPtx(c_frag="c", a_frag="a", b_frag="b", shape=(16, 8, 16), sfa_frag="sa", sfb_frag="sb"),
    kernel_ir.FragmentPromote(dst="c", src="h"),
    kernel_ir.FragmentRepack(frag="a", srcs=("c0", "c1")),
    kernel_ir.WgmmaDescriptor(name="bD", smem="s", smem_index=Var("i"), swizzle="B128", lbo_bytes=16, sbo_bytes=1024),
    kernel_ir.WgmmaMma(c_frags=tuple(f"c{i}" for i in range(8)), b_desc="bD", shape=(64, 64, 16), a_desc="aD"),
    kernel_ir.WgmmaFence(),
    kernel_ir.ProxyFence(),
    kernel_ir.WgmmaCommit(),
    kernel_ir.WgmmaWait(),
    kernel_ir.RegStore(
        dst_buffer="out",
        dst_index=_INDEX,
        frag="c",
        shape=(16, 8, 16),
        epilogue=Body((Load(("r",), "res", _INDEX), Assign("y", apply("add", "acc", "r")))),
        epilogue_params=("acc",),
        epilogue_result="y",
        extra_frags=("c2",),
        m_guard=_INDEX,
        n_guard=_INDEX,
        run=(kernel_ir.RegStore(dst_buffer="out", dst_index=_INDEX, frag="d", shape=(16, 8, 16)),),
    ),
]
_ALL_EXAMPLES = _EXAMPLES + _KERNEL_EXAMPLES


def test_a_body_is_no_tuple() -> None:
    """A tuple never equals a body."""
    assert not issubclass(Body, tuple) and Body() != ()


def test_a_statement_read_through_two_wrappers_of_one_body_is_one_object() -> None:
    """A statement placed in a body is the same object every time it is read, through every wrapper of that body: the
    normal form is cached with the body, so two calls hand back two wrappers of one body, and passes key side tables
    by statement."""
    body = parse_body("x = load X[a]\ny = exp(x)\nO[a] = y")
    first, second = normalize_body(body), normalize_body(body)
    assert first == second and [stmt for stmt in first] == [stmt for stmt in second]
    assert all(a is b for a, b in zip(first, second, strict=True))
    assert first[0] is first[0] and first[-1].nested() == second[-1].nested()


def test_a_statement_type_holds_its_elementwise_operation_as_op() -> None:
    """A statement that applies one elementwise operation of its own (a reduction's combine, a fragment operation)
    holds it by the name ``op``, in every layer: what the Python getter hands back is the operation object. A value's
    operations are its expression's nodes."""
    held = [
        (type(stmt).__name__, name)
        for stmt in _ALL_EXAMPLES
        for name in fields_of(type(stmt))
        if isinstance(getattr(stmt, name), ElementwiseImpl)
    ]
    assert {type_name for type_name, _ in held} >= {"Accum"} and {name for _, name in held} == {"op"}


def test_a_number_in_a_role_field_is_plain_data() -> None:
    """A bare number given for an expression is an integer literal when it is one."""
    loop = Loop.strided(_K, Var("t"), 4, (Load(("x",), "a", (Var("k"),)),))
    assert loop.step == Literal(4, "int") and str(loop).splitlines()[0] == "for k in t..8 step 4:"
    assert loop.expressions() == (Var("t"), Literal(8, "int"), Literal(4, "int"))
    assert loop.rewrite(lambda name: f"{name}_").step == Literal(4, "int")


@pytest.mark.parametrize("stmt", _ALL_EXAMPLES, ids=lambda stmt: type(stmt).__name__)
def test_a_statement_rebuilds_as_itself(stmt) -> None:
    """Every rebuilding member, given what its reading half returned, gives back an equal statement, and a map that
    changes nothing gives back the object."""
    assert stmt.rewrite(lambda name: name) == stmt
    assert stmt.with_bodies(stmt.nested()) == stmt
    assert stmt.map_expressions(lambda expression: expression) is stmt
    assert stmt.rename_buffers({}) == stmt


def _held_expressions(value, child_bodies=()) -> list:
    """Every expression a statement holds in its fields, found by reflection: the check on what ``expressions`` reports.
    A child body's expressions are its own statements'; any other statement it holds is part of it."""
    if isinstance(value, Expression):
        return [value]
    if isinstance(value, (tuple, list, Body)) and not any(value is body for body in child_bodies):
        return [expression for item in value for expression in _held_expressions(item)]
    if isinstance(value, (Statement, SelectBranch, kernel_ir.FragmentArg)):
        nested = value.nested() if isinstance(value, Statement) else ()
        return [expression for name in fields_of(type(value)) for expression in _held_expressions(getattr(value, name), nested)]
    return []


@pytest.mark.parametrize("stmt", _ALL_EXAMPLES, ids=lambda stmt: type(stmt).__name__)
def test_an_expression_map_reaches_every_expression_a_statement_holds(stmt) -> None:
    """``expressions`` lists every expression of the statement and ``map_expressions`` calls the Python function on
    each one in that order."""
    held = _held_expressions(stmt)
    assert sorted(map(repr, stmt.expressions())) == sorted(map(repr, held))
    markers = tuple(Var(f"e{index}") for index in range(len(held)))
    fresh = iter(markers)
    mapped = stmt.map_expressions(lambda _expression: next(fresh))
    assert tuple(mapped.expressions()) == markers
    assert sorted(map(repr, _held_expressions(mapped))) == sorted(map(repr, markers))
    back = iter(stmt.expressions())
    assert mapped.map_expressions(lambda _expression: next(back)) == stmt


def test_an_error_in_an_expression_map_reaches_the_caller() -> None:
    class Marker(Exception):
        pass

    def fail(_expression):
        raise Marker("from the callback")

    with pytest.raises(Marker, match="from the callback"):
        parse_body("x = load a[i]")[0].map_expressions(fail)
    with pytest.raises(Marker, match="from the callback"):
        parse_body("x = load a[i]").map(lambda stmt: stmt.map_expressions(fail))


def test_every_statement_type_reads_back_from_its_text_and_lists_its_fields() -> None:
    """Every statement type, in every layer, has a text its reader takes back, and its fields are the ones ``fields_of`` lists."""
    for stmt in _ALL_EXAMPLES:
        if not isinstance(stmt, Call):
            assert parse_body(str(stmt)) == Body((stmt,))
        assert stmt.replace(**{name: getattr(stmt, name) for name in fields_of(type(stmt))}) == stmt


def test_every_exported_statement_type_has_an_example() -> None:
    exported = {cls for name in stmt_pkg.__all__ if isinstance(cls := getattr(stmt_pkg, name), type) and issubclass(cls, Statement)}
    assert {type(example) for example in _EXAMPLES} == exported - {Statement}
    kernel = {cls for cls in _statement_types() if cls.__module__ == kernel_ir.__name__}
    assert {type(example) for example in _KERNEL_EXAMPLES} == kernel


@pytest.mark.parametrize("stmt", _STORED, ids=lambda stmt: type(stmt).__name__)
def test_a_statement_survives_the_wire_form_and_pickling(stmt) -> None:
    body = Body((stmt,))
    assert Body.from_wire(body.to_wire()) == body
    assert pickle.loads(pickle.dumps(body)) == body


def test_a_pickled_body_calls_the_canonical_subroutines_it_called() -> None:
    """A body's text holds its subroutines' statements and not that they are canonical, so its pickle carries that
    beside the text. A kernel a worker process hands back then calls the objects a kernel formed here calls: two
    calls of one subroutine agree by object, which is how a cut tells that two stores share a value. A recurrence is the
    subroutine a body keeps."""
    body = normalize_body(
        parse_body(
            """
            sub zero(row in 0..3) -> s:
              let f32 s = 0.0
            sub walk(t in 0..16, row in 0..3) -> next seed zero[]:
              back = recur(t - 1, row)
              x = load x[row, t]
              next = back * x + x
            for r in 0..3:
              v = call walk[x](15, r)
              out[r] = v
            """
        )
    )
    (call,) = body.iter_of_type(Call)
    assert canonical_subroutine(call.target) is call.target
    (read,) = pickle.loads(pickle.dumps(body)).iter_of_type(Call)
    assert read.target is call.target
    assert pickle.loads(pickle.dumps(call)).target is call.target
    assert pickle.loads(pickle.dumps(call.target)) is call.target
    # A subroutine that is no canonical form reads back as no canonical form.
    (loose,) = parse_body(str(body)).iter_of_type(Call)
    assert canonical_subroutine(pickle.loads(pickle.dumps(loose)).target) is call.target and loose.target is not call.target


def test_a_body_is_an_immutable_sequence_of_its_statements() -> None:
    """What callers may rely on in a ``Body``: it is built from any iterable, a slice or a sum of bodies is a
    body, two bodies with equal statements are equal and hash alike, and a statement placed in one is the same
    object every time it is read — passes key their side tables on that object."""
    load, write = Load(("x",), "a", (Var("i"),)), Write("out", (Var("i"),), ("x",))
    body = Body(stmt for stmt in [load, write])
    assert len(body) == 2 and list(body) == [load, write] and write in body
    assert isinstance(body[:1], Body) and isinstance(body + [load], Body) and isinstance([load] + body, Body)
    assert body == Body([load, write]) and hash(body) == hash(Body((load, write))) and body != Body((write, load))
    assert body[0] is load and next(iter(body)) is load and body[-1] is write
    looped = Body((Loop(_K, body),))
    assert [id(stmt) for stmt in looped.iter()] == [id(looped[0]), id(load), id(write)]
    assert looped[0].nested()[0][0] is load
    with pytest.raises(TypeError):
        Body((load, "not a statement"))
