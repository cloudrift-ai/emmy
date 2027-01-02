"""CLI tests for ``emmy compile`` argument handling and ``--code``."""

import re

from emmy.compiler.ir.stmt import parse_body
from tests.compiler.helpers import same_computation

#: The card a compile that writes PTX names: the subprocess may see no device (the CPU lane hides it), and a kernel's
#: PTX is written for a card.
_TARGET = ("--target", "sm_120")


def test_compile_code_torch_ir(run_cli):
    rc, stdout, stderr = run_cli("compile", "--code", "torch.nn.RMSNorm(2048)(torch.randn(1,32,2048))", "--ir", "torch")
    assert rc == 0, f"stderr: {stderr}"
    assert "rms_norm" in stdout
    assert "f32[1,32,2048]" in stdout


def test_compile_code_tensor_ir(run_cli):
    rc, stdout, stderr = run_cli("compile", "--code", "torch.nn.Linear(3, 2, bias=False)(torch.randn(4, 3))", "--ir", "tensor")
    assert rc == 0, f"stderr: {stderr}"
    assert "multiply(" in stdout
    assert "sum(" in stdout


def test_compile_code_loop_ir(run_cli):
    rc, stdout, stderr = run_cli("compile", "--code", "torch.nn.ReLU()(torch.randn(8))", "--ir", "loop")
    assert rc == 0, f"stderr: {stderr}"
    assert "===" in stdout
    assert "load " in stdout
    _, _, body = stdout.partition(" ===\n")
    assert same_computation(parse_body(body), parse_body("for i in 0..8:\n  x = load input[i]\n  y = maximum(x, 0.0)\n  relu[i] = y"))


def test_compile_code_saves_default_ptx_to_output(run_cli, tmp_path):
    """Default ``handle_compile`` path: no ``--ir`` ⇒ ptx. With ``--output``
    each kernel's PTX lands on disk.

    Covers the full decomposition→optimization→fusion→tile→kernel→ptx
    pipeline (where ``LoopOp.__post_init__`` runs normalize_body →
    simplify_body on the first LoopOp construction).
    """
    out = tmp_path / "k.ptx"
    rc, stdout, stderr = run_cli(
        "compile",
        "--code",
        "torch.nn.RMSNorm(64)(torch.randn(1, 8, 64))",
        "--output",
        str(out),
        *_TARGET,
    )
    assert rc == 0, f"stderr: {stderr}"
    assert out.exists()
    text = out.read_text()
    # The default IR is each kernel's PTX.
    assert ".visible .entry" in text
    assert re.search(r"\.entry k_[0-9a-f]{12}\(", text), "a kernel is named by its exact identity"


def test_compile_code_functional_silu(run_cli):
    """Functional expressions (non-Module callables) should trace too."""
    rc, stdout, stderr = run_cli("compile", "--code", "F.silu(torch.randn(1,32,128))", "--ir", "tensor")
    assert rc == 0, f"stderr: {stderr}"
    assert "exp(" in stdout
    assert "divide(" in stdout


def test_compile_code_functional_softmax_bakes_kwargs(run_cli):
    """Non-tensor kwargs (e.g. dim=-1) must be baked, not turned into graph inputs."""
    rc, stdout, stderr = run_cli("compile", "--code", "F.softmax(torch.randn(1,32,128), dim=-1)", "--ir", "tensor")
    assert rc == 0, f"stderr: {stderr}"
    assert "1 inputs" in stdout
    assert "amax(" in stdout and "sum(" in stdout


def test_compile_passes_shorthand(run_cli, tmp_path):
    """'dolftph' should expand to every pass through the tile schedule."""
    out = tmp_path / "out.txt"
    rc, stdout, stderr = run_cli("compile", "-c", "F.relu(torch.randn(8))", "--passes", "dolftph", "-o", str(out), "-vv")
    assert rc == 0, f"stderr: {stderr}"
    log = stdout + stderr
    for name in (
        "frontend/decomposition",
        "frontend/optimization",
        "loop/lowering",
        "loop/fusion",
        "tile/lift",
        "tile/cut",
        "tile/schedule",
    ):
        assert name in log, f"missing pass {name!r} in log"
    assert "lowering/cuda" not in log


def test_compile_dump_dir_writes_rule_application_files(run_cli, tmp_path):
    """``--dump-dir`` should produce per-rule .rules.{txt,json} files alongside per-pass graph dumps.

    Smoke check: at least one fusion rule fires on RMSNorm, the per-rule
    text snapshot has a ``=== rule ... matched at ... ===`` header, and
    the JSON sibling parses as a non-empty list.
    """
    import json

    dump = tmp_path / "dump"
    rc, _stdout, stderr = run_cli("compile", "-c", "torch.nn.RMSNorm(64)(torch.randn(1,8,64))", "--dump-dir", str(dump), *_TARGET)
    assert rc == 0, f"stderr: {stderr}"

    # Per-pass graph dump is still produced.
    assert (dump / "01_frontend_decomposition.txt").exists()

    # Per-rule application snapshots — at least one fusion rule fires.
    rule_txts = sorted(dump.glob("*.rules.txt"))
    rule_jsons = sorted(dump.glob("*.rules.json"))
    assert rule_txts, "expected at least one .rules.txt file in the dump dir"
    assert len(rule_txts) == len(rule_jsons), "every .rules.txt should have a sibling .rules.json"

    # Inspect one of the merge_loop_ops snapshots — that rule reliably
    # fires on RMSNorm decomposition.
    # Globbed, not hardcoded: the leading number is the PASS INDEX, so inserting a pass anywhere
    # earlier in the list renumbers this file and the assertion becomes about the pass list rather
    # than about the dump.
    (fusion_txt,) = dump.glob("*_loop_fusion__010_merge_loop_ops.rules.txt")
    (fusion_json,) = dump.glob("*_loop_fusion__010_merge_loop_ops.rules.json")
    assert fusion_txt.exists() and fusion_json.exists()
    text = fusion_txt.read_text()
    # Diff-style rendering with bracketing markers (see pipeline/rule_diff.py);
    # the ``f:`` prefix is the loop/fusion pass shorthand.
    assert ">>> f:010_merge_loop_ops" in text
    assert "<<< f:010_merge_loop_ops" in text
    assert "@@ matched at" in text

    records = json.loads(fusion_json.read_text())
    assert isinstance(records, list) and records
    first = records[0]
    assert "root" in first and "before" in first and "after" in first
    assert all(isinstance(n, dict) and "op_class" in n for n in first["before"])


def test_compile_no_input_errors(run_cli):
    rc, stdout, stderr = run_cli("compile")
    assert rc != 0
    assert "required" in stdout + stderr


def test_compile_code_and_input_mutually_exclusive(run_cli, tmp_path):
    dummy = tmp_path / "dummy.json"
    dummy.write_text("{}")
    rc, stdout, stderr = run_cli("compile", "--code", "x", str(dummy))
    assert rc != 0
    assert "mutually exclusive" in stdout + stderr


def test_compile_dynamic_emits_runtime_arg(run_cli):
    """``--dynamic seq_len@x:1`` traces with torch.export's dynamic_shapes
    so the kernel's PTX gains a 32-bit ``seq_len`` parameter."""
    rc, stdout, stderr = run_cli(
        "compile",
        "--code",
        "torch.nn.RMSNorm(2048)(torch.randn(1,32,2048))",
        "--dynamic",
        "seq_len@x:1",
        "--ir",
        "ptx",
        *_TARGET,
    )
    assert rc == 0, f"stderr: {stderr}"
    assert ".param .u32" in stdout, f"expected the ``seq_len`` parameter in the kernel's PTX, got:\n{stdout[:500]}"


def test_compile_dynamic_bad_spec_rejected(run_cli):
    """Bad spec (missing ``@`` / ``:``) exits with usage error rather than
    crashing inside the tracer."""
    rc, stdout, stderr = run_cli(
        "compile",
        "--code",
        "torch.nn.RMSNorm(2048)(torch.randn(1,32,2048))",
        "--dynamic",
        "seq_len",
        "--ir",
        "ptx",
    )
    assert rc != 0
    assert "NAME@INPUT:AXIS" in stdout + stderr


def test_compile_golden_substring_resolves_dynamic(run_cli, monkeypatch):
    """``compile --realization`` accepts the same name **substring** ``eval --kernel``
    filters on, and a dynamic golden carries its recorded symbolic spec through — so
    the kernel gains a 32-bit ``seq_len`` parameter (the masked-tile path), proving
    the golden was resolved via compile, not just run."""
    # Hide CUDA from the subprocess: --golden scopes to the live card's recordings,
    # so the name only resolves everywhere via the off-GPU multi-card union.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    rc, stdout, stderr = run_cli("compile", "--realization", "matmul.o_proj.h4096.dynM", "--ir", "ptx", *_TARGET)
    assert rc == 0, f"stderr: {stderr}"
    assert ".param .u32" in stdout, f"expected the masked tile's ``seq_len`` parameter from the dynamic golden, got:\n{stdout[:500]}"


def test_compile_code_fp32_stat_free_cone_demotes(run_cli):
    """An fp32 pointwise cone fused into a matmul A operand (the stat-free computed-A shape)
    has NO legal contraction row — no fp32 mma atoms — and unlike the MONOID composition no
    Map-form fork sibling: the recognizer must demote the node back to its PLANAR reduce and
    compile, not IndexError on the empty enumeration (the branch regression: this snippet
    compiled at the fork point via pre-nodification demotion)."""
    snippet = "(torch.nn.functional.silu(torch.randn(64, 256)) * torch.randn(64, 256)) @ torch.randn(256, 128)"
    rc, stdout, stderr = run_cli("compile", "--code", snippet, "--ir", "ptx", *_TARGET)
    assert rc == 0, f"stderr: {stderr}"
    assert ".visible .entry" in stdout, f"expected a kernel's PTX, got:\n{stdout[:500]}"
