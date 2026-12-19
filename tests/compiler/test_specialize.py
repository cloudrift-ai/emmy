import numpy as np

from emmy.compiler.dim import Dim
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import ConstantOp, InputOp
from emmy.compiler.ir.expression import Literal, placeholder
from emmy.compiler.ir.frontend.ir import ReshapeOp, SliceOp
from emmy.compiler.ir.loop.ir import LoopOp
from emmy.compiler.ir.stmt import Body, Call, parse_body
from emmy.compiler.ir.tensor.ir import IndexMapOp, IndexSource
from emmy.compiler.specialize import rehint_program, specialize_program


def test_specialize_program_binds_tensor_and_semantic_dimensions():
    rows = Dim("num_tokens", hint=32)
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (rows, 8)), node_id="x")
    graph.add_node(ReshapeOp(shape=(rows * 2, 4)), ["x"], Tensor("y", (rows * 2, 4)), node_id="y")
    graph.inputs, graph.outputs = ["x"], ["y"]

    specialized = specialize_program(graph, {"num_tokens": 16})

    assert specialized.nodes["x"].outputs[0].shape == (16, 8)
    assert specialized.nodes["y"].op.shape == (32, 4)
    assert specialized.nodes["y"].outputs[0].shape == (32, 4)
    assert graph.nodes["x"].outputs[0].shape == (Dim("num_tokens"), 8)


def test_specialize_program_binds_named_frontend_shape_fields_only():
    rows = Dim("num_tokens", hint=32)
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (rows, 4)), node_id="x")
    graph.add_node(ReshapeOp(shape=("num_tokens", 4)), ["x"], Tensor("y", (rows, 4)), node_id="y")
    graph.add_node(
        SliceOp(shape=("num_tokens", 2), dim=1, start=0),
        ["y"],
        Tensor("z", (rows, 2)),
        node_id="z",
    )
    graph.add_node(
        ConstantOp(name="num_tokens", value=1),
        [],
        Tensor("unrelated", (1,), "f32"),
        node_id="unrelated",
    )
    graph.inputs, graph.outputs = ["x"], ["z"]

    specialized = specialize_program(graph, {"num_tokens": 16})
    missing = specialize_program(graph, {"other": 8})

    assert specialized.nodes["y"].op.shape == (16, 4)
    assert specialized.nodes["z"].op.shape == (16, 2)
    assert specialized.nodes["unrelated"].op.name == "num_tokens"
    assert missing.nodes["y"].op.shape == ("num_tokens", 4)
    assert missing.nodes["z"].op.shape == ("num_tokens", 2)


def test_rehint_program_keeps_the_hint_of_a_dim_over_no_measured_name():
    """A kernel's identity rehints its program at no sizes: a dim spelled as an expression (a split's slice of a
    symbolic stream) keeps its hint, and takes its value once the sizes name its symbol."""
    keys = Dim("keys", hint=64)
    slices = Dim((keys.expression + 31) / 32, hint=2)
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (slices, 8)), node_id="x")
    graph.inputs = graph.outputs = ["x"]

    assert rehint_program(graph, {}).nodes["x"].outputs[0].shape[0].hint == 2
    assert rehint_program(graph, {"keys": 100}).nodes["x"].outputs[0].shape[0].hint == 4


def test_rehint_program_rehints_the_loops_of_a_loop_ir_body():
    """A stored kernel's loops take the sizes too, not only its buffers: a loop keeping the hint its program was
    stored at gives a cut's intermediate that hint, and a piece's row is filed at sizes it never ran at."""
    keys = Dim("keys", hint=64)
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (keys,)), node_id="x")
    body = Body(parse_body("for a0 in 0..keys~64:\n  in0 = load x[a0]\n  y[a0] = in0"))
    graph.add_node(LoopOp(body=body), ["x"], Tensor("y", (keys,)), node_id="y")
    graph.inputs, graph.outputs = ["x"], ["y"]

    rehinted = rehint_program(graph, {"keys": 100})

    assert [loop.axis.extent.hint for loop in rehinted.nodes["y"].op.body.loops] == [100]


def test_rehint_program_rehints_the_parent_of_a_loop_window():
    """A window's parent takes the sizes too: a loop whose own extent and hint stay put still changes when only its
    window's parent is rehinted."""
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (8,)), node_id="x")
    body = Body(parse_body("for i in 0..8 window(parent=j in 0..keys~64):\n  v = load x[i]\n  y[i] = v"))
    graph.add_node(LoopOp(body=body), ["x"], Tensor("y", (8,)), node_id="y")
    graph.inputs, graph.outputs = ["x"], ["y"]

    rehinted = rehint_program(graph, {"keys": 100})

    assert [loop.axis.window.parent.extent.hint for loop in rehinted.nodes["y"].op.body.loops] == [100]


def test_rehint_program_keeps_a_kernel_its_sizes_change_nothing_in():
    """Sizes that name no dim of a kernel leave its op the object it was, so the kernel is not formed again. A call
    names its subroutine by the object: a subroutine built again equal makes the body another one, which misses
    every memo of the normal form. A kernel's identity rehints its stored program at no sizes."""
    body = parse_body(
        """
sub project(row in 0..3, col in 0..8) -> sum:
    for k in 0..16:
        xv = load x[row, k]
        wv = load weight[col, k]
        product = multiply(xv, wv)
        sum <- add(sum, product) over k

for r in 0..3:
    for c in 0..8:
        left = call project[x, weight](r, c)
        right = call project[x, weight](r, (c + 4) % 8)
        value = add(left, right)
        out[r, c] = value
"""
    )
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (3, 16)), node_id="x")
    graph.add_node(InputOp(), [], Tensor("weight", (8, 16)), node_id="weight")
    graph.add_node(LoopOp(body=body), ["x", "weight"], Tensor("out", (3, 8)), node_id="out")
    graph.inputs, graph.outputs = ["x", "weight"], ["out"]
    op = graph.nodes["out"].op
    assert tuple(op.body.iter_of_type(Call)), "the kernel keeps its subroutine"

    assert rehint_program(graph, {}).nodes["out"].op is op
    assert rehint_program(graph, {"keys": 100}).nodes["out"].op is op


def test_specialize_program_rejects_invalid_binding_values():
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (Dim("num_tokens"),)), node_id="x")
    graph.inputs = graph.outputs = ["x"]

    for invalid in (0, -1, True):
        try:
            specialize_program(graph, {"num_tokens": invalid})
        except ValueError as exc:
            assert "positive integers" in str(exc)
        else:
            raise AssertionError(f"accepted invalid binding {invalid!r}")


def test_specialize_program_keeps_a_coordinate_predicate_out_of_the_extent_range():
    """An unbound symbolic dimension is a tensor EXTENT and is therefore at least 1; a
    ``select`` is a predicate over the output's own coordinates and carries no such floor.
    Reading a coordinate as an extent folds ``out_coord_1 < 1`` to false, which drops the
    first source of every two-source IndexMap — the NVFP4 pair table (``_f4_pair_table``)
    then decodes each byte's high nibble into both halves, and the folded literal is an
    integer where the select is read as a mask.

    Pinned on the values, not on the expression shape: the specialized op must still put
    source 0 in column 0."""
    rows = Dim("num_tokens", hint=32)
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (rows, 4)), node_id="x")
    graph.add_node(InputOp(), [], Tensor("low", (4,)), node_id="low")
    graph.add_node(InputOp(), [], Tensor("high", (4,)), node_id="high")
    graph.add_node(
        IndexMapOp(
            out_shape=(4, 2),
            sources=(
                IndexSource(input_idx=0, coord_map=(placeholder(0),), select=placeholder(1).lt(Literal(1, "int"))),
                IndexSource(input_idx=1, coord_map=(placeholder(0),)),
            ),
        ),
        ["low", "high"],
        Tensor("pairs", (4, 2)),
        node_id="pairs",
    )
    graph.inputs, graph.outputs = ["x", "low", "high"], ["pairs"]

    specialized = specialize_program(graph, {"num_tokens": 16})

    low = np.arange(4, dtype=np.float32)
    high = np.arange(4, dtype=np.float32) + 10
    pairs = specialized.nodes["pairs"].op.forward(low, high)
    assert np.array_equal(pairs, np.stack([low, high], axis=-1))


def test_a_graph_is_sent_between_processes():
    """A compile worker sends its graph back pickled, and Python 3.14 pickles no ``itertools.count``. A copy still
    numbers its new nodes past the ones it took."""
    import pickle

    from emmy.compiler.graph import Graph

    g = Graph()
    first = g._next_id()
    sent = pickle.loads(pickle.dumps(g.copy()))
    assert sent._next_id() != first
