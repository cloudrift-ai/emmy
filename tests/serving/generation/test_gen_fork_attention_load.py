"""``EmmyGenModel.load_weights`` — the hosted fork attention's ownership table (no GPU).

The published checkpoint spells its attention weights three ways, one per layer type: sliding
layers carry the base projections, heavily-compressed layers add a compressor, compressed-sparse
layers add the compressor AND a lightning indexer (with its own inner compressor). ``load_weights``
must route every one of those keys into the fork's attention sublayer — through the fp8 ``.scale``
sibling rename, the compressor's ``mla_attn`` placement, and the two fused-projection stackings —
and fail loudly both ways: an attention key mapping to no parameter, and a parameter the stream
did not fully load. This suite drives ``load_weights`` unbound against a light double streaming
the EXACT published key sets, so the table is pinned without a GPU or a vLLM engine.
"""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")
vllm_model_gen = pytest.importorskip("emmy.serving.vllm_model_gen")

# The checkpoint's attention keys (relative to ``layers.N.attn.``), copied from the published
# model's safetensors index — one list per layer type.
SLIDING_KEYS = [
    "attn_sink",
    "kv_norm.weight",
    "q_norm.weight",
    "wkv.scale",
    "wkv.weight",
    "wo_a.scale",
    "wo_a.weight",
    "wo_b.scale",
    "wo_b.weight",
    "wq_a.scale",
    "wq_a.weight",
    "wq_b.scale",
    "wq_b.weight",
]
HCA_KEYS = SLIDING_KEYS + [
    "compressor.ape",
    "compressor.norm.weight",
    "compressor.wgate.weight",
    "compressor.wkv.weight",
]
CSA_KEYS = HCA_KEYS + [
    "indexer.compressor.ape",
    "indexer.compressor.norm.weight",
    "indexer.compressor.wgate.weight",
    "indexer.compressor.wkv.weight",
    "indexer.weights_proj.weight",
    "indexer.wq_b.scale",
    "indexer.wq_b.weight",
]

# Where each key must land in the fork's attention module (relative parameter name, fused shard).
# Hand-written on purpose — an independent statement of the ownership table, not derived from the
# implementation's own mapping.
EXPECTED_DEST = {
    "attn_sink": ("attn_sink", None),
    "kv_norm.weight": ("kv_norm.weight", None),
    "q_norm.weight": ("q_norm.weight", None),
    "wq_a.weight": ("fused_wqa_wkv.weight", 0),
    "wq_a.scale": ("fused_wqa_wkv.weight_scale_inv", 0),
    "wkv.weight": ("fused_wqa_wkv.weight", 1),
    "wkv.scale": ("fused_wqa_wkv.weight_scale_inv", 1),
    "wq_b.weight": ("wq_b.weight", None),
    "wq_b.scale": ("wq_b.weight_scale_inv", None),
    "wo_a.weight": ("wo_a.weight", None),
    "wo_a.scale": ("wo_a.weight_scale_inv", None),
    "wo_b.weight": ("wo_b.weight", None),
    "wo_b.scale": ("wo_b.weight_scale_inv", None),
    "compressor.ape": ("mla_attn.compressor.ape", None),
    "compressor.norm.weight": ("mla_attn.compressor.norm.weight", None),
    "compressor.wkv.weight": ("mla_attn.compressor.fused_wkv_wgate.weight", 0),
    "compressor.wgate.weight": ("mla_attn.compressor.fused_wkv_wgate.weight", 1),
    "indexer.compressor.ape": ("indexer.compressor.ape", None),
    "indexer.compressor.norm.weight": ("indexer.compressor.norm.weight", None),
    "indexer.compressor.wkv.weight": ("indexer.compressor.fused_wkv_wgate.weight", 0),
    "indexer.compressor.wgate.weight": ("indexer.compressor.fused_wkv_wgate.weight", 1),
    "indexer.weights_proj.weight": ("indexer.weights_proj.weight", None),
    "indexer.wq_b.weight": ("indexer.wq_b.weight", None),
    "indexer.wq_b.scale": ("indexer.wq_b.weight_scale_inv", None),
}

N_HEADS = 4


class _FakeAttention(torch.nn.Module):
    """A stand-in with the fork attention's parameter NAMES; every parameter records its loads."""

    def __init__(self, param_names):
        super().__init__()
        for dotted in param_names:
            parent = self
            *path, leaf = dotted.split(".")
            for part in path:
                child = getattr(parent, part, None)
                if child is None:
                    child = torch.nn.Module()
                    parent.add_module(part, child)
                parent = child
            size = N_HEADS if leaf == "attn_sink" else 2
            param = torch.nn.Parameter(torch.zeros(size), requires_grad=False)
            param.loads = []
            param.weight_loader = lambda p, w, shard=None, _param=param: _param.loads.append(shard)
            parent.register_parameter(leaf, param)


def _fake_layers():
    """One fake per layer type, parameter names taken from the expected destinations."""
    layers = []
    for keys in (SLIDING_KEYS, CSA_KEYS, HCA_KEYS):
        layers.append(_FakeAttention(sorted({EXPECTED_DEST[k][0] for k in keys})))
    return layers


def _model(fork_attn, vocab=8, hidden=4):
    head = torch.nn.Parameter(torch.full((vocab, hidden), float("nan")), requires_grad=False)
    model = types.SimpleNamespace(
        lm_head=types.SimpleNamespace(weight=head),
        config=types.SimpleNamespace(tie_word_embeddings=False, num_attention_heads=N_HEADS),
        sinks=None,
        runner=types.SimpleNamespace(_embed_scale=1.0, adopt_embed_table=lambda *a, **k: None, decode_bucket=0),
        _model_id="does-not-exist/nowhere",
        _is_last_rank=True,
        fork_attn=fork_attn,
        start_layer=0,
        end_layer=len(fork_attn),
        reclaim_device_memory=lambda: None,
    )
    return model, head


def _stream(vocab=8, hidden=4):
    """The full checkpoint stream: three attention layers, the head, and families no one claims
    here — the runner-owned trunk (loaded at construction) and the MTP head (serves no twin)."""
    items = [("head.weight", torch.zeros(vocab, hidden))]
    for layer, keys in ((0, SLIDING_KEYS), (1, CSA_KEYS), (2, HCA_KEYS)):
        items += [(f"layers.{layer}.attn.{key}", torch.arange(N_HEADS, dtype=torch.float32)) for key in keys]
        items += [
            (f"layers.{layer}.attn_norm.weight", torch.zeros(2)),
            (f"layers.{layer}.ffn_norm.weight", torch.zeros(2)),
            (f"layers.{layer}.ffn.gate.weight", torch.zeros(2)),
            (f"layers.{layer}.ffn.experts.0.w1.weight", torch.zeros(2)),
            (f"layers.{layer}.hc_attn_scale", torch.zeros(2)),
        ]
    items += [
        ("embed.weight", torch.zeros(2)),
        ("norm.weight", torch.zeros(2)),
        ("mtp.0.attn.wq_a.weight", torch.zeros(2)),
    ]
    return items


@pytest.fixture(autouse=True)
def _single_rank_tp(monkeypatch):
    # The ``attn_sink`` lane reads the tensor-parallel group; this suite runs without one.
    monkeypatch.setattr(vllm_model_gen, "get_tp_group", lambda: types.SimpleNamespace(world_size=1, rank_in_group=0))


def test_every_published_attention_key_lands_where_the_fork_expects_it():
    layers = _fake_layers()
    model, head = _model(layers)

    loaded = vllm_model_gen.EmmyGenModel.load_weights(model, iter(_stream()))

    for layer, keys in ((0, SLIDING_KEYS), (1, CSA_KEYS), (2, HCA_KEYS)):
        params = dict(layers[layer].named_parameters())
        for key in keys:
            dest, shard = EXPECTED_DEST[key]
            assert f"fork_attn.{layer}.{dest}" in loaded, f"{key} was not claimed for layer {layer}"
            if dest == "attn_sink":
                assert torch.equal(params[dest].data, torch.arange(N_HEADS, dtype=torch.float32))
            else:
                assert shard in params[dest].loads, f"{key} did not reach {dest} (shard {shard})"
        for dest, param in params.items():
            expected = [0, 1] if "fused_" in dest else [] if dest == "attn_sink" else [None]
            assert sorted(param.loads, key=str) == expected, f"layer {layer} {dest}: loads {param.loads}"
    # ``head.weight`` is the published spelling of the head; the trunk and MTP families pass through.
    assert "lm_head.weight" in loaded
    assert not torch.isnan(head.data).any()


def test_an_unmapped_attention_key_is_a_loud_failure():
    model, _head = _model(_fake_layers())
    stream = _stream() + [("layers.0.attn.wq_c.weight", torch.zeros(2))]
    with pytest.raises(ValueError, match="wq_c"):
        vllm_model_gen.EmmyGenModel.load_weights(model, iter(stream))


def test_a_missing_attention_weight_is_a_loud_failure():
    """vLLM's own strict check waives fp8-quantized parameters, so a fork weight the checkpoint
    never sourced must be caught HERE — otherwise that layer serves construction garbage."""
    model, _head = _model(_fake_layers())
    stream = [(name, w) for name, w in _stream() if not name.endswith("2.attn.compressor.wgate.weight")]
    with pytest.raises(ValueError, match="fused_wkv_wgate"):
        vllm_model_gen.EmmyGenModel.load_weights(model, iter(stream))


def test_another_pipeline_ranks_attention_is_not_claimed():
    """Keys outside this rank's layer interval belong to another stage: skipped, not errors."""
    layers = _fake_layers()[:1]
    model, _head = _model(layers)
    model.start_layer, model.end_layer = 1, 2
    stream = [("head.weight", torch.zeros(8, 4))]
    stream += [(f"layers.1.attn.{key}", torch.arange(N_HEADS, dtype=torch.float32)) for key in SLIDING_KEYS]
    stream += [(f"layers.0.attn.{key}", torch.zeros(2)) for key in CSA_KEYS]  # first rank's layer

    loaded = vllm_model_gen.EmmyGenModel.load_weights(model, iter(stream))

    assert {name for name in loaded if name.startswith("fork_attn.")} == {f"fork_attn.0.{EXPECTED_DEST[key][0]}" for key in SLIDING_KEYS}


# Qwen3.8-Flash-Next's sparse-attention keys (relative to ``model.language_model.layers.N.self_attn.``), from the
# published checkpoint's index, and where the fork's ``Qwen4ExpQSAAttention`` holds each one.
QSA_DEST = {
    "q_proj.weight": ("qkv_proj.weight", "q"),
    "k_proj.weight": ("qkv_proj.weight", "k"),
    "v_proj.weight": ("qkv_proj.weight", "v"),
    "o_proj.weight": ("o_proj.weight", None),
    "q_norm.weight": ("q_norm.weight", None),
    "k_norm.weight": ("k_norm.weight", None),
    "indexer.index_qk_proj.weight": ("indexer.index_qk_proj.weight", None),
    "indexer.q_layernorm.weight": ("indexer.q_layernorm.weight", None),
    "indexer.k_layernorm.weight": ("indexer.k_layernorm.weight", None),
}


def test_qwen_sparse_attention_keys_land_where_the_fork_expects_them():
    """Layer 3 is the stage's one sparse-attention layer. Its query (with the output gate), key and value load as
    the three shards of the fork's fused projection; the Gated DeltaNet layer before it is another stage's, and the
    gated residuals and the MTP head's attention are not the hosted attention's."""
    layer = _FakeAttention(sorted({dest for dest, _shard in QSA_DEST.values()}))
    model, _head = _model([layer])
    model.start_layer, model.end_layer = 3, 4
    base = "model.language_model.layers"
    stream = [("lm_head.weight", torch.zeros(8, 4))]
    stream += [(f"{base}.3.self_attn.{key}", torch.zeros(2)) for key in QSA_DEST]
    stream += [
        (f"{base}.3.attn_hyper_connection.hc_norm.weight", torch.zeros(2)),
        (f"{base}.2.linear_attn.in_proj_qkv.weight", torch.zeros(2)),
        ("mtp.layers.0.self_attn.q_proj.weight", torch.zeros(2)),
    ]

    loaded = vllm_model_gen.EmmyGenModel.load_weights(model, iter(stream))

    params = dict(layer.named_parameters())
    assert {name for name in loaded if name.startswith("fork_attn.")} == {f"fork_attn.0.{dest}" for dest in params}
    assert sorted(params["qkv_proj.weight"].loads) == ["k", "q", "v"]
    for dest, param in params.items():
        if dest != "qkv_proj.weight":
            assert param.loads == [None], f"{dest}: loads {param.loads}"


def test_qwen_sparse_attention_keys_land_where_upstream_vllm_expects_them():
    """Upstream vLLM's sparse attention packs the indexer's projection behind the query, key and value (its
    ``fuse_indexer_projection``) and numbers the four shards; the 1Cat fork keeps the indexer's own and names three."""
    dests = sorted({dest for dest, _shard in QSA_DEST.values()} - {"indexer.index_qk_proj.weight"})
    layer = _FakeAttention(dests)
    layer.fuse_indexer_projection = True
    model, _head = _model([layer])
    model.start_layer, model.end_layer = 3, 4
    stream = [("lm_head.weight", torch.zeros(8, 4))]
    stream += [(f"model.language_model.layers.3.self_attn.{key}", torch.zeros(2)) for key in QSA_DEST]

    loaded = vllm_model_gen.EmmyGenModel.load_weights(model, iter(stream))

    params = dict(layer.named_parameters())
    assert {name for name in loaded if name.startswith("fork_attn.")} == {f"fork_attn.0.{dest}" for dest in params}
    assert sorted(params["qkv_proj.weight"].loads) == [0, 1, 2, 3]


# A Qwen3.8-Flash-Next Gated DeltaNet layer's keys (relative to ``model.language_model.layers.N.linear_attn.``), from
# the published checkpoint's index, and where vLLM's ``QwenGatedDeltaNetAttention`` holds each one.
GDN_DEST = {
    "in_proj_qkv.weight": ("in_proj_qkvz.weight", (0, 1, 2)),
    "in_proj_z.weight": ("in_proj_qkvz.weight", 3),
    "in_proj_b.weight": ("in_proj_ba.weight", 0),
    "in_proj_a.weight": ("in_proj_ba.weight", 1),
    "conv1d.weight": ("conv1d.weight", None),
    "A_log": ("A_log", None),
    "dt_bias": ("dt_bias", None),
    "norm.weight": ("norm.weight", None),
    "out_proj.weight": ("out_proj.weight", None),
}


def test_qwen_gated_deltanet_keys_land_where_the_fork_expects_them():
    """Layer 2 is a Gated DeltaNet layer. Its fused query, key and value projection loads as the first three shards of
    the merged input projection and its output gate as the fourth, its two decay projections as the two shards of
    theirs, and the rest whole; the sparse-attention layer after it is another stage's."""
    layer = _FakeAttention(sorted({dest for dest, _shard in GDN_DEST.values()}))
    model, _head = _model([layer])
    model.start_layer, model.end_layer = 2, 3
    base = "model.language_model.layers"
    stream = [("lm_head.weight", torch.zeros(8, 4))]
    stream += [(f"{base}.2.linear_attn.{key}", torch.zeros(2)) for key in GDN_DEST]
    stream += [
        (f"{base}.2.attn_hyper_connection.hc_norm.weight", torch.zeros(2)),
        (f"{base}.3.self_attn.q_proj.weight", torch.zeros(2)),
    ]

    loaded = vllm_model_gen.EmmyGenModel.load_weights(model, iter(stream))

    params = dict(layer.named_parameters())
    assert {name for name in loaded if name.startswith("fork_attn.")} == {f"fork_attn.0.{dest}" for dest in params}
    assert set(params["in_proj_qkvz.weight"].loads) == {(0, 1, 2), 3}
    assert set(params["in_proj_ba.weight"].loads) == {0, 1}
    for dest, param in params.items():
        if dest not in ("in_proj_qkvz.weight", "in_proj_ba.weight"):
            assert param.loads == [None], f"{dest}: loads {param.loads}"


def test_a_double_loaded_attention_weight_is_a_loud_failure():
    """Two checkpoint keys landing on one destination shard would silently let the later one win."""
    model, _head = _model(_fake_layers())
    stream = _stream() + [("layers.0.attn.wq_b.weight", torch.zeros(2))]
    with pytest.raises(ValueError, match="second time"):
        vllm_model_gen.EmmyGenModel.load_weights(model, iter(stream))


# A Qwen3.8-Flash-Next n-gram PLE's parameters (relative to ``model.language_model.layers.N.ple.``), from the published
# checkpoint's index, beside its embedding's table: 128 FP8 row shards and one scale there, two here.
PLE_KEYS = ["conv1d.weight", "key_proj.weight", "norm_conv.weight", "norm_key.weight", "norm_query.weight", "value_proj.weight"]
TABLE_KEYS = ["layer_multipliers", "ngram_embedding.shard_0.weight", "ngram_embedding.shard_1.weight", "ngram_embedding.weight_scale"]


class _FakeNGramEmbedding(torch.nn.Module):
    """Loads itself, as the fork's n-gram embedding does: the row shards fill its one table."""

    def __init__(self):
        super().__init__()
        self.ngram_embedding = _FakeAttention(["weight", "weight_scale"])
        self.names = []

    def load_weights(self, weights):
        names = [name for name, _w in weights]
        self.names += names
        return {"ngram_embedding.weight" if ".shard_" in name else name for name in names}


def _ple_stream(keys=PLE_KEYS):
    base = "model.language_model.layers"
    stream = [("lm_head.weight", torch.zeros(8, 4))]
    stream += [(f"{base}.1.ple.{key}", torch.zeros(2)) for key in keys]
    stream += [(f"{base}.1.ple.ple_embedding.{key}", torch.zeros(2)) for key in TABLE_KEYS]
    return stream + [(f"{base}.5.ple.key_proj.weight", torch.zeros(2))]  # a layer this stage does not hold


def test_qwen_ple_keys_load_through_the_hosted_ple_module():
    """Layer 2 (one-indexed) reads the n-gram PLE. Its keys load into the hosted PLE module by its own loader, the
    table's through the embedding's own; a key of a layer this stage does not hold is not claimed."""
    ple = _FakeAttention(PLE_KEYS)
    ple.ple_embedding = _FakeNGramEmbedding()
    model, _head = _model([])
    model.fork_ple = torch.nn.ModuleDict({"1": ple})

    loaded = vllm_model_gen.EmmyGenModel.load_weights(model, iter(_ple_stream()))

    assert {f"fork_ple.1.{name}" for name, _ in ple.named_parameters()} <= loaded
    assert not any(".5." in name for name in loaded)
    assert ple.ple_embedding.names == TABLE_KEYS
    for name in PLE_KEYS:
        assert ple.get_parameter(name).loads == [None], name


def test_an_unloaded_ple_parameter_is_a_loud_failure():
    ple = _FakeAttention(PLE_KEYS)
    ple.ple_embedding = _FakeNGramEmbedding()
    model, _head = _model([])
    model.fork_ple = torch.nn.ModuleDict({"1": ple})
    with pytest.raises(ValueError, match="key_proj.weight"):
        vllm_model_gen.EmmyGenModel.load_weights(model, iter(_ple_stream([key for key in PLE_KEYS if key != "key_proj.weight"])))
