"""Batched steps: several requests a step, one row each or a verify step's rows each, against each request's solo
run."""

import asyncio
import contextlib
import json
import os
import shutil
import socket
import subprocess
import time

import httpx
import numpy as np
import pytest
import torch

from emmy.compiler.backend.gpu_lock import gpu_lock
from emmy.compiler.backend.native import NativeWorker
from emmy.serving.native.prepare import export_model
from tests.compiler.helpers import requires_cuda
from tests.serving.helpers import evidence_scope, qwen3_5_model, qwen3_5_moe_model

pytestmark = [requires_cuda, pytest.mark.xdist_group("cuda")]

#: Device memory for the regions of every request a test holds at once: the tiny models take a few hundred bytes a
#: position and a few KiB a state block.
MEMORY = 1 << 28
#: How far a batched row's log-probabilities may part from its solo run's here. A batched step runs other kernels than
#: the solo step, with another order of reduction; this bound catches a broken row, not the serving gate's bound.
LOOSE = 0.05


def _log_softmax(logits):
    rows = torch.from_numpy(logits).double()
    return torch.log_softmax(rows, dim=-1).numpy()


class _Worker:
    """The native worker over a pack, one job at a time."""

    def __init__(self, worker, tmp_path, root):
        self.worker, self.tmp_path, self.root = worker, tmp_path, root

    async def job(self, **command):
        return await self.worker.run_job(command, wall_timeout_s=120)

    async def load(self, draft=True):
        """Load the pack, its verify program drafting or, with ``draft`` off, every step decoding one token."""
        await self.job(op="load_generation", root=str(self.root), memory=MEMORY, draft=draft)

    async def admit(self, prompt, budget=None, temperature=0.0, top_p=1.0, seed=3):
        path = self.tmp_path / "prompt.bin"
        np.asarray(prompt, np.int64).tofile(path)
        sampling = {"temperature": temperature, "top_p": top_p, "seed": seed}
        result = await self.job(op="start_generation", prompt=str(path), keep=True, budget=budget, sampling=sampling)
        return result["request"]

    async def solo(self, request, capture, prefill=True):
        """One step of ``request`` alone: its tokens and its rows of logits."""
        logits = self.tmp_path / "logits.bin"
        step = {"op": "generation_step", "prefill": prefill, "capture": capture, "logits": str(logits), "request": request}
        result = await self.worker.run_job(step, wall_timeout_s=120)
        rows = np.fromfile(logits, np.float32) if result["tokens"] or not prefill else None
        return result["tokens"], rows

    async def batch(self, requests, capture):
        """One batched step of ``requests``: each one's tokens (none inside its prompt) and its rows of logits, one a
        token, or its one row inside its prompt."""
        logits = self.tmp_path / "batch.bin"
        result = await self.job(op="generation_batch", requests=requests, capture=capture, logits=str(logits))
        counts = [max(1, len(tokens)) for tokens in result["tokens"]]
        rows = np.fromfile(logits, np.float32).reshape(sum(counts), -1)
        return result["tokens"], np.split(rows, np.cumsum(counts)[:-1])


def _run(root, tmp_path, scenario, executable=None):
    async def run():
        worker = _Worker(NativeWorker(executable=executable or shutil.which("emmy-runtime-worker")), tmp_path, root)
        try:
            await worker.load()
            return await scenario(worker)
        finally:
            await worker.worker.aclose()

    return asyncio.run(run())


async def _teacher_forced(worker, sequences, capture, solo):
    """Every position of each sequence, one row a request, as its prompt: alone (``solo``) through the one-token step,
    else in batched steps of every request with positions left, the longest first, so the width narrows as the short
    ones end and the last request's tail runs alone. Returns each sequence's rows of logits."""
    requests = [await worker.admit(sequence) for sequence in sequences]
    rows = [[] for _ in sequences]
    if solo:
        for index, (request, sequence) in enumerate(zip(requests, sequences, strict=True)):
            for _ in sequence:
                rows[index].append((await worker.solo(request, capture, prefill=False))[1])
    else:
        for at in range(max(map(len, sequences))):
            live = [i for i, sequence in enumerate(sequences) if at < len(sequence)]
            _, logits = await worker.batch([requests[i] for i in live], capture)
            for i, row in zip(live, logits, strict=True):
                rows[i].append(row[0])
    for request in requests:
        await worker.job(op="retire_generation", request=request)
    return [np.stack(r) for r in rows]


def _parted(solo, batched):
    """Each position's largest difference in log-probability over the vocabulary, every sequence's together."""
    return np.concatenate([np.abs(_log_softmax(b) - _log_softmax(s)).max(axis=-1) for s, b in zip(solo, batched, strict=True)])


@pytest.fixture(scope="module", params=["gdn", "paged-experts", "gdn-drafted", "paged-experts-drafted"])
def pack(request, tmp_path_factory):
    """A tiny Qwen3.5 with a Gated DeltaNet layer beside an attention layer, one-row prefill, at a context past the
    window step, so a long request's window passes a short one's region; or a Qwen3.5-MoE of three attention layers,
    32 experts a layer and two picks a row, like Qwen3.6 in the fixed-slot form at both widths, its experts paged at
    16 of 32 a layer, so the slots hold one row's picks, the batched steps read the misses in place at width 8 and
    stage at width 16, and the router's padded rows pick the two resident experts it starts with. Both batch at
    widths 8 and 16 over the trunk's 16-row decode width. Drafted (``-drafted``), each with a one-layer
    multi-token-prediction head drafting two tokens, which drafts the target's own pick again: its batched steps are
    verify steps of three rows a request, 24 and 48 rows over a 64-row decode width."""
    if not shutil.which("emmy-runtime-worker"):
        pytest.skip("build native worker and add it to PATH")
    tmp_path = tmp_path_factory.mktemp(request.param)
    drafted = request.param.endswith("-drafted")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("EMMY_REDUCE", "")
        patch.setenv("EMMY_GEN_M1_TIER", "0")
        patch.setenv("EMMY_GEN_DECODE_BUCKET", "64" if drafted else "16")
        if request.param.startswith("gdn"):
            context, prefill, staged = 8192, 1, ()
            model = qwen3_5_model(max_position_embeddings=context, layer_types=["linear_attention", "full_attention"]).to(torch.float16)
        else:
            patch.setenv("EMMY_GEN_EXPERTS_GPU", "16")
            context, prefill, staged = 64, 4, (16,)
            model = qwen3_5_moe_model(
                max_position_embeddings=context, num_hidden_layers=3, layer_types=["full_attention"] * 3, num_experts=32
            )
            model = model.to(torch.bfloat16)
        model.config._attn_implementation = "eager"
        drafter = None
        if drafted:
            from emmy.serving.native.prepare import load_drafter
            from tests.serving.helpers import add_mtp_head

            model.save_pretrained(tmp_path / "checkpoint")
            add_mtp_head(tmp_path / "checkpoint", repeats=True)
            drafter, _ = load_drafter(str(tmp_path / "checkpoint"), None, model, 2)
        with gpu_lock(), evidence_scope(strict=False):
            root = export_model(
                model,
                tmp_path / "pack",
                context_length=context,
                prefill_size=prefill,
                batch_widths=(8, 16),
                staged_widths=staged,
                drafter=drafter,
            )
    return request.param, root, tmp_path


def test_batched_steps_agree_with_solo_steps(pack):
    """Eleven requests of mixed prompt lengths, each teacher-forced on its solo run's tokens: every position in batched
    steps of every request with positions left (eleven rows at width 16, then fewer at width 8, then one alone) gives
    the solo one-token step's log-probabilities within a loose bound, captured and not, and the captured steps replay
    the uncaptured ones bit for bit. Then each request prefills alone, as a running request does, and decodes in
    batched steps: a generated token differs from its solo run's only where the solo run's top two are near tied."""
    kind, root, tmp_path = pack
    if kind.endswith("-drafted"):
        pytest.skip("a drafted pack's batched steps are verify steps")
    new, rng = 8, np.random.default_rng(0)
    prompts = [rng.integers(2, 64, size=n).tolist() for n in (1, 2, 3, 4, 5, 7, 9, 11, 13, 16, 19)]

    async def scenario(worker):
        # Each request's solo run: chunked prefill, then a decode step a token.
        greedy, solo_logits = [], []
        for prompt in prompts:
            request, tokens, rows = await worker.admit(prompt), [], []
            while len(tokens) < new:
                generated, logits = await worker.solo(request, capture=True)
                tokens += generated
                rows += [] if logits is None else [logits]
            await worker.job(op="retire_generation", request=request)
            greedy.append(tokens[:new])
            solo_logits.append(np.stack(rows)[:new])
        sequences = [p + g[:-1] for p, g in zip(prompts, greedy, strict=True)]
        solo = await _teacher_forced(worker, sequences, capture=True, solo=True)
        batched = {c: await _teacher_forced(worker, sequences, capture=c, solo=False) for c in (True, False)}
        # The same requests decoding in batched steps after a solo prefill.
        requests = [await worker.admit(prompt) for prompt in prompts]
        decoded = [[] for _ in prompts]
        for index, request in enumerate(requests):
            while not decoded[index]:
                decoded[index] += (await worker.solo(request, capture=True))[0]
        while min(map(len, decoded)) < new:
            live = [i for i in range(len(prompts)) if len(decoded[i]) < new]
            tokens, _ = await worker.batch([requests[i] for i in live], capture=True)
            for i, token in zip(live, tokens, strict=True):
                decoded[i] += token
        return greedy, solo_logits, solo, batched, decoded

    greedy, solo_logits, solo, batched, decoded = _run(root, tmp_path, scenario)
    for captured, replayed in zip(batched[True], batched[False], strict=True):
        np.testing.assert_array_equal(captured, replayed)
    parted = _parted(solo, batched[True])
    print(f"{kind}: {parted.size} rows, log-probability parted by median {np.median(parted):.2e}, "
          f"p99 {np.percentile(parted, 99):.2e}, max {parted.max():.2e}")  # fmt: skip
    assert np.isfinite(parted).all() and parted.max() < LOOSE
    for tokens, expected, logits in zip(decoded, greedy, solo_logits, strict=True):
        differ = next((j for j, (a, b) in enumerate(zip(tokens, expected, strict=False)) if a != b), None)
        if differ is not None:
            top = np.sort(_log_softmax(logits[differ]))[-2:]
            print(f"{kind}: token {differ} differs, solo top two {top[1] - top[0]:.2e} apart")
            assert top[1] - top[0] < LOOSE


def test_a_short_request_beside_a_long_one_reads_its_own_region(pack):
    """A short request's region ends at the window step, 4,096 positions, and a long request past it sets the step's
    window to the context, so the short row's window runs past its region, into its state blocks and the next region.
    The row reads only the positions it wrote: its logits agree with its solo steps' and are the same bit for bit
    beside another long request, whose region and whose padded rows' garbage differ."""
    kind, root, tmp_path = pack
    if kind != "gdn":
        pytest.skip("the window passes a region only past the window step; a drafted pack's batched steps verify")
    rng = np.random.default_rng(1)
    short = rng.integers(2, 64, size=24).tolist()
    longs = [rng.integers(2, 64, size=4100 + n).tolist() for n in (0, 7)]

    async def scenario(worker):
        solo = (await _teacher_forced(worker, [short], capture=True, solo=True))[0]
        beside = []
        for long in longs:
            request, other = await worker.admit(short, budget=8), await worker.admit(long)
            # The long request runs alone up to past the window step, then beside the short one.
            for _ in range(4097):
                await worker.solo(other, capture=True, prefill=False)
            rows = [(await worker.batch([request, other], capture=True))[1][0][0] for _ in short]
            beside.append(np.stack(rows))
            for r in (request, other):
                await worker.job(op="retire_generation", request=r)
        return solo, beside

    solo, beside = _run(root, tmp_path, scenario)
    np.testing.assert_array_equal(beside[0], beside[1])
    parted = _parted([solo], [beside[0]])
    print(f"{kind} short beside long: parted by max {parted.max():.2e}")
    assert np.isfinite(parted).all() and parted.max() < LOOSE


async def _generated(worker, prompts, temperatures, new, *, batched, capture=True):
    """Each prompt's first ``new`` tokens and their rows of logits, and the most tokens a step of two requests or more
    gave a request: alone, each request's own steps with drafting off (its chunks, then decode steps: the target's own
    tokens, which drafting keeps), or ``batched``, every request from its first position in batched steps of the
    requests still generating.
    The solo reference does not draft because a drafted Gated DeltaNet pack's one-request verify program takes its
    kernels from the prior, with no evidence, and one of them runs 15 s a step on the RTX 4080."""
    if not batched:
        await worker.load(draft=False)
    requests = [await worker.admit(p, budget=new, temperature=t) for p, t in zip(prompts, temperatures, strict=True)]
    tokens, rows, most = [[] for _ in prompts], [[] for _ in prompts], 0
    if not batched:
        for index, request in enumerate(requests):
            while len(tokens[index]) < new:
                generated, logits = await worker.solo(request, capture)
                tokens[index] += generated
                rows[index] += [] if logits is None else list(logits.reshape(len(generated), -1))
    while batched and (live := [i for i in range(len(prompts)) if len(tokens[i]) < new]):
        generated, logits = await worker.batch([requests[i] for i in live], capture)
        for i, made, row in zip(live, generated, logits, strict=True):
            tokens[i] += made
            rows[i] += list(row) if made else []
            most = max(most, len(made)) if len(live) > 1 else most
    for request in requests:
        await worker.job(op="retire_generation", request=request)
    if not batched:
        await worker.load()
    return [t[:new] for t in tokens], [np.stack(r[:new]) for r in rows], most


def _agreement(kind, solo, batched, temperatures):
    """Each request's tokens are its solo run's but where the solo run's top two are near tied, and a greedy request's
    rows, while its tokens agree, part from the solo run's by a loose bound; prints how far they part."""
    (solo_tokens, solo_rows, _), (tokens, rows, _) = solo, batched
    parted = []
    for index, temperature in enumerate(temperatures):
        differ = next((j for j, (a, b) in enumerate(zip(tokens[index], solo_tokens[index], strict=True)) if a != b), None)
        agreed = len(tokens[index]) if differ is None else differ
        parted.append(_parted([solo_rows[index][:agreed]], [rows[index][:agreed]]))
        if differ is not None:
            assert temperature == 0.0, (index, tokens[index], solo_tokens[index])
            top = np.sort(_log_softmax(solo_rows[index][differ]))[-2:]
            print(f"{kind}: request {index} token {differ} differs, solo top two {top[1] - top[0]:.2e} apart")
            assert top[1] - top[0] < LOOSE
    parted = np.concatenate(parted)
    print(f"{kind}: {parted.size} rows, log-probability parted by median {np.median(parted):.2e}, "
          f"p99 {np.percentile(parted, 99):.2e}, max {parted.max():.2e}")  # fmt: skip
    assert np.isfinite(parted).all() and parted.max() < LOOSE


def test_batched_verify_steps_agree_with_solo_runs(pack):
    """Eleven requests of mixed prompt lengths, every fourth sampled at temperature 0.8, from their first position in
    batched verify steps (eleven requests at width 16, fewer at width 8 as they end, the last alone): a prompt token
    rides its request's first row, a drafting request takes the drafts its target confirms, a sampling one samples
    its first row. Each request's tokens are its solo run's, which decodes with drafting off, but at a near tie;
    its rows part from the solo run's by a loose bound; captured steps replay the uncaptured ones bit for bit; and
    some request accepted a draft."""
    kind, root, tmp_path = pack
    if not kind.endswith("-drafted"):
        pytest.skip("an undrafted pack's batched steps decode one row a request")
    # Twenty tokens: the Gated DeltaNet model first repeats a token, which is when a draft stands, at the nine-token
    # prompt's seventeenth.
    new, rng = 20, np.random.default_rng(0)
    lengths = (1, 2, 3, 4, 5, 7, 9, 11, 13, 16, 19)
    prompts = [([5, 6, 7] * 7)[:n] if i % 3 == 0 else rng.integers(2, 64, size=n).tolist() for i, n in enumerate(lengths)]
    temperatures = [0.8 if i % 4 == 3 else 0.0 for i in range(len(prompts))]

    async def scenario(worker):
        solo = await _generated(worker, prompts, temperatures, new, batched=False)
        batched = {c: await _generated(worker, prompts, temperatures, new, batched=True, capture=c) for c in (True, False)}
        return solo, batched

    solo, batched = _run(root, tmp_path, scenario)
    assert batched[True][0] == batched[False][0]
    for captured, replayed in zip(batched[True][1], batched[False][1], strict=True):
        np.testing.assert_array_equal(captured, replayed)
    _agreement(kind, solo, batched[True], temperatures)
    print(f"{kind}: at most {batched[True][2]} tokens a step")
    assert batched[True][2] > 1


def test_a_requests_verify_rows_do_not_depend_on_its_neighbours(pack):
    """A drafting request beside a drafting neighbour, beside the same neighbour sampling, which drafts nothing and
    pads its rows, and beside two neighbours: its tokens and rows are the same bit for bit, so one request's accepted
    drafts, or none, change nothing of another's."""
    kind, root, tmp_path = pack
    if not kind.endswith("-drafted"):
        pytest.skip("an undrafted pack's batched steps decode one row a request")
    new, rng = 12, np.random.default_rng(5)
    mine, other = [5, 6, 7] * 3, rng.integers(2, 64, size=9).tolist()
    sides = [([other], [0.0]), ([other], [0.8]), ([other, mine], [0.0, 0.0])]

    async def scenario(worker):
        return [await _generated(worker, [mine, *p], [0.0, *t], new, batched=True) for p, t in sides]

    runs = _run(root, tmp_path, scenario)
    for tokens, rows, _ in runs[1:]:
        assert tokens[0] == runs[0][0][0]
        np.testing.assert_array_equal(rows[0], runs[0][1][0])


def test_a_short_verifying_request_beside_a_long_one_reads_its_own_region(pack):
    """The verify steps' form of the short-beside-long check: a short request's region ends at the window step, and a
    long request past it sets the step's window to the context. The short request's verify rows read only the positions
    it wrote: its tokens and rows are the same bit for bit beside either of two long requests, and agree with its solo
    run's."""
    kind, root, tmp_path = pack
    if kind != "gdn-drafted":
        pytest.skip("the window passes a region only past the window step")
    rng = np.random.default_rng(1)
    short = rng.integers(2, 64, size=24).tolist()
    longs = [rng.integers(2, 64, size=4100 + n).tolist() for n in (0, 7)]
    new = 8

    async def scenario(worker):
        solo = await _generated(worker, [short], [0.0], new, batched=False)
        beside = []
        for long in longs:
            request, other = await worker.admit(short, budget=new), await worker.admit(long)
            # The long request runs alone up to past the window step, then beside the short one.
            for _ in range(4097):
                await worker.solo(other, capture=True, prefill=False)
            tokens, rows = [], []
            while len(tokens) < new:
                made, logits = await worker.batch([request, other], capture=True)
                tokens += made[0]
                rows += list(logits[0]) if made[0] else []
            beside.append((tokens[:new], np.stack(rows[:new])))
            for r in (request, other):
                await worker.job(op="retire_generation", request=r)
        return solo, beside

    solo, beside = _run(root, tmp_path, scenario)
    assert beside[0][0] == beside[1][0]
    np.testing.assert_array_equal(beside[0][1], beside[1][1])
    _agreement(f"{kind} short beside long", solo, ([beside[0][0]], [beside[0][1]], 0), [0.0])


def test_sampled_rows_do_not_depend_on_the_host_cores(pack, tmp_path):
    """Sixteen requests of mixed prompt lengths sampled at temperature 0.8, each from its own seed, every other one
    under top-p 0.9, in batched steps from their first position: with the worker on every host core it may use and
    pinned to one, each request's tokens and rows are the same bit for bit, so a sampled token depends neither on how
    many threads sample a step's rows nor on the order they finish."""
    kind, root, _ = pack
    new, rng = 8, np.random.default_rng(6)
    prompts = [rng.integers(2, 64, size=n).tolist() for n in (1, 2, 3, 5, 9, 17, 25, 33) * 2]
    if shutil.which("taskset") is None:
        pytest.skip("taskset is not installed")
    one_core = tmp_path / "one-core-worker"
    cpu = min(os.sched_getaffinity(0))
    one_core.write_text(f'#!/bin/sh\nexec taskset -c {cpu} {shutil.which("emmy-runtime-worker")} "$@"\n')
    one_core.chmod(0o755)

    async def scenario(worker):
        requests = [await worker.admit(p, budget=new, temperature=0.8, top_p=0.9 if i % 2 else 1.0, seed=i) for i, p in enumerate(prompts)]
        tokens, rows = [[] for _ in prompts], [[] for _ in prompts]
        while live := [i for i in range(len(prompts)) if len(tokens[i]) < new]:
            generated, logits = await worker.batch([requests[i] for i in live], capture=True)
            for i, made, row in zip(live, generated, logits, strict=True):
                tokens[i] += made
                rows[i] += list(row) if made else []
        for request in requests:
            await worker.job(op="retire_generation", request=request)
        return tokens, [np.stack(r) for r in rows]

    every, one = (_run(root, tmp_path, scenario, executable) for executable in (None, str(one_core)))
    assert every[0] == one[0]
    for a, b in zip(every[1], one[1], strict=True):
        np.testing.assert_array_equal(a, b)


#: Tokens the server's requests generate: ``ignore_eos`` makes every request run its whole budget.
BUDGET = 16


def _text_pack(root):
    """Give the pack a tokenizer whose token ``i`` is the word ``ti`` and a chat template that joins the messages, so a
    request's text is its tokens and the server's output names the tokens it generated."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = json.loads((root / "manifest.json").read_text())["key"]["generation"]["vocab_size"]
    tokenizer = Tokenizer(models.WordLevel({f"t{i}": i for i in range(vocab)}, unk_token="t0"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(root / "tokenizer.json"))
    (root / "chat_template.jinja").write_text("{% for m in messages %}{{ m.content }} {% endfor %}")


def _region_bytes(root, tmp_path, prompts):
    """The request memory's bytes for one region of the whole context and the reserved padding region, which is the
    least the server starts with, and the bytes a region of each prompt takes, read off the worker."""

    async def scenario(worker):
        whole = (await worker.job(op="generation_memory"))["free"]
        regions = []
        for prompt in prompts:
            request = await worker.admit(prompt, budget=BUDGET)
            regions.append(whole - (await worker.job(op="generation_memory"))["free"])
            await worker.job(op="retire_generation", request=request)
        return MEMORY - whole, regions

    padding, regions = _run(root, tmp_path, scenario)
    window = _run_default(root)
    return window + padding, regions


def _run_default(root):
    """The free bytes of the request memory a worker loads by default: one region of the whole context."""

    async def run():
        worker = NativeWorker(executable=shutil.which("emmy-runtime-worker"))
        try:
            await worker.run_job({"op": "load_generation", "root": str(root)}, wall_timeout_s=120)
            return (await worker.run_job({"op": "generation_memory"}, wall_timeout_s=120))["free"]
        finally:
            await worker.aclose()

    return asyncio.run(run())


@contextlib.contextmanager
def _server(root, log, *flags):
    """``emmy-server`` over the pack with ``flags``, ready; yields its base URL and process."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [shutil.which("emmy-server"), "--artifact", str(root), "--model", "tiny", "--port", str(port), *flags]
    with open(log, "a") as stderr, subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=stderr) as server:
        try:
            deadline = time.monotonic() + 120
            while True:
                assert server.poll() is None, log.read_text()
                with contextlib.suppress(httpx.TransportError):
                    if httpx.get(f"http://127.0.0.1:{port}/health").status_code == 200:
                        break
                assert time.monotonic() < deadline
                time.sleep(0.05)
            yield f"http://127.0.0.1:{port}", server
        finally:
            server.terminate()
            server.wait(timeout=60)


async def _complete(client, prompt, *, temperature=0.0, budget=BUDGET, read=None):
    """One streamed completion: its status, its tokens, when it started, when its first token came and when it
    ended. With ``read`` the client leaves after that many events, cancelling the request."""
    body = {"model": "tiny", "prompt": " ".join(f"t{t}" for t in prompt), "max_tokens": budget, "ignore_eos": True}
    body |= {"temperature": temperature, "seed": 7, "stream": True}
    started, first, text, events = time.monotonic(), None, "", 0
    async with client.stream("POST", "/v1/completions", json=body) as response:
        if response.status_code != 200:
            return response.status_code, None, started, None, time.monotonic()
        async for line in response.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk["choices"][0]["text"]:
                first = first or time.monotonic()
                text += chunk["choices"][0]["text"]
            events += 1
            if read is not None and events >= read:
                break
    return 200, [int(word[1:]) for word in text.split()], started, first, time.monotonic()


async def _together(base, prompts, *, stagger=0.0, temperatures=None, **options):
    """Every prompt's completion at once, sent in their order ``stagger`` seconds apart, each at its temperature."""
    temperatures = temperatures or [0.0] * len(prompts)
    async with httpx.AsyncClient(base_url=base, timeout=600, limits=httpx.Limits(max_connections=None)) as client:

        async def one(index, prompt):
            await asyncio.sleep(index * stagger)
            return await _complete(client, prompt, temperature=temperatures[index], **options)

        return await asyncio.gather(*(one(i, p) for i, p in enumerate(prompts)))


def _device_memory(server):
    """The device memory the server's process holds, in MiB."""
    query = ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]
    rows = [line.split(", ") for line in subprocess.check_output(query, text=True).splitlines()]
    return next(int(used) for pid, used in rows if int(pid) == server.pid)


def _prompts(kind, count, seed):
    """``count`` prompts of mixed lengths that fit the pack's context with the output budget."""
    rng = np.random.default_rng(seed)
    lengths = (1, 2, 3, 5, 9, 17, 33, 300, 700, 1500) if kind.startswith("gdn") else (1, 2, 3, 5, 9, 17, 25, 33, 40)
    return [rng.integers(2, 64, size=lengths[i % len(lengths)]).tolist() for i in range(count)]


def _tokens(results):
    """Each completion's tokens, every one of them answered."""
    assert all(status == 200 for status, *_ in results), results
    return [result[1] for result in results]


def _report(name, results, started):
    firsts = [first - start for _, _, start, first, _ in results if first]
    print(f"{name}: {len(results)} requests in {time.monotonic() - started:.2f} s, "
          f"first token median {np.median(firsts) * 1e3:.0f} ms")  # fmt: skip


def test_server_batches_concurrent_requests(pack):
    """The server at 8 and 32 requests, prompt lengths mixed, every fifth request sampled at temperature 0.8: at 8
    with room for three regions, so most requests wait for one; at 32 with the memory the utilization gives, twice. Every
    request's tokens are its solo run's, served one request at a time with drafting off, but where a greedy one parts
    from it at a token whose solo top two are near tied; requests cancelled mid-stream free their
    regions (a server with room for one region at a time still serves the next request), and the server's device
    memory after a long mixed run is what it held after the first batch."""
    kind, root, tmp_path = pack
    _text_pack(root)
    log = tmp_path / "server.log"
    prompts = _prompts(kind, 32, 2)
    temperatures = [0.8 if index % 5 == 4 else 0.0 for index in range(len(prompts))]
    window, _ = _region_bytes(root, tmp_path, [])
    parts = set()

    def agree(results, indices):
        """Every request's tokens are its solo run's: a sampled one draws from its own seed, step by step. A greedy one
        may part from it at a near tie, which its solo run's logits decide (below); its tokens after that are another
        sequence's."""
        for got, index in zip(_tokens(results), indices, strict=True):
            differ = next((j for j, (a, b) in enumerate(zip(got, solo[index], strict=True)) if a != b), None)
            assert differ is None or temperatures[index] == 0.0, (index, temperatures[index], got, solo[index])
            if differ is not None:
                parts.add((index, differ))

    with gpu_lock():
        # A drafted pack's solo run decodes with drafting off: the target's own tokens, which drafting keeps.
        with _server(root, log, *(["--no-draft"] if kind.endswith("-drafted") else [])) as (base, _):
            solo = [_tokens(asyncio.run(_together(base, [p], temperatures=[t])))[0] for p, t in zip(prompts, temperatures, strict=True)]
        assert all(len(tokens) == BUDGET for tokens in solo)
        with _server(root, log, "--max-num-seqs", "8", "--kv-cache-memory-bytes", str(3 * window)) as (base, server):
            started = time.monotonic()
            accepted = asyncio.run(_together(base, prompts[:8], temperatures=temperatures[:8]))
            _report(f"{kind} at 8, room for 3", accepted, started)
            agree(accepted, range(8))
            baseline = _device_memory(server)
            for at in range(0, 32, 8):
                # Every other request leaves after its first event, the rest run to their end.
                async def mixed(at=at):
                    async with httpx.AsyncClient(base_url=base, timeout=600) as client:
                        return await asyncio.gather(
                            *(
                                _complete(client, prompts[i], temperature=temperatures[i], read=1 if i % 2 else None)
                                for i in range(at, at + 8)
                            )
                        )

                results = asyncio.run(mixed())
                agree([r for i, r in zip(range(at, at + 8), results, strict=True) if i % 2 == 0], range(at, at + 8, 2))
            assert _device_memory(server) == baseline
        with _server(root, log, "--max-num-seqs", "32", "--gpu-memory-utilization", "0.5") as (base, _):
            for _ in range(2):
                started = time.monotonic()
                results = asyncio.run(_together(base, prompts, stagger=0.002, temperatures=temperatures))
                _report(f"{kind} at 32", results, started)
                agree(results, range(32))
        with _server(root, log, "--max-num-seqs", "8", "--kv-cache-memory-bytes", str(window)) as (base, _):
            # Room for one region at a time: each cancelled request must have freed its region for the next.
            assert all(status == 200 for status, *_ in asyncio.run(_together(base, prompts[:6], read=1)))
            agree(asyncio.run(_together(base, prompts[:1])), range(1))

        async def solo_rows(worker):
            # The solo run's logits where a batched request's tokens parted from it, drafting off as the solo run.
            await worker.load(draft=False)
            sequences = [prompts[index] + solo[index][:at] for index, at in sorted(parts)]
            return [rows[-1] for rows in await _teacher_forced(worker, sequences, capture=True, solo=True)]

        for (index, at), row in zip(sorted(parts), _run(root, tmp_path, solo_rows) if parts else [], strict=True):
            top = np.sort(_log_softmax(row))[-2:]
            print(f"{kind}: request {index} token {at} differs, solo top two {top[1] - top[0]:.2e} apart")
            assert top[1] - top[0] < LOOSE, (index, at)


def test_server_admits_in_arrival_order(pack):
    """A short request runs; a long one arrives whose region the memory holds only once the short one retires; then,
    while the first still runs, a second short one, which would fit beside it. It waits behind the long one: no
    request is skipped."""
    kind, root, tmp_path = pack
    if kind != "gdn":
        pytest.skip("a short and a long request take regions of two sizes only past the window step")
    _text_pack(root)
    rng = np.random.default_rng(3)
    short, long = rng.integers(2, 64, size=8).tolist(), rng.integers(2, 64, size=4100).tolist()
    window, (region,) = _region_bytes(root, tmp_path, [short])
    padding = window - _run_default(root)
    with (
        gpu_lock(),
        _server(root, tmp_path / "server.log", "--max-num-seqs", "4", "--kv-cache-memory-bytes", str(padding + 2 * region)) as (base, _),
    ):

        async def arrivals():
            async with httpx.AsyncClient(base_url=base, timeout=600) as client:
                first = asyncio.create_task(_complete(client, short, budget=4000))
                await asyncio.sleep(0.2)
                second = asyncio.create_task(_complete(client, long))
                await asyncio.sleep(0.2)
                third = asyncio.create_task(_complete(client, short))
                return await first, await second, await third

        first, second, third = asyncio.run(arrivals())
    times = (first[2:], second[2:], third[2:])
    assert third[2] < first[4], ("the second short request came after the first ended", times)
    assert second[3] > first[4] and third[3] > second[4], times


def test_server_answers_busy_above_its_requests(pack):
    """With room for one region, a long prompt prefills a token a step and the requests after it wait for its region;
    every request above ``--max-num-seqs`` is answered busy. The long prompt's first token comes after the busy
    answers, so no accepted request could have ended and freed its slot before them."""
    kind, root, tmp_path = pack
    if kind != "gdn":
        pytest.skip("only the Gated DeltaNet pack's context holds a prompt that prefills for seconds")
    _text_pack(root)
    rng = np.random.default_rng(4)
    long = rng.integers(2, 64, size=8000).tolist()
    shorts = [rng.integers(2, 64, size=8).tolist() for _ in range(5)]
    window, _ = _region_bytes(root, tmp_path, [])
    with (
        gpu_lock(),
        _server(root, tmp_path / "server.log", "--max-num-seqs", "3", "--kv-cache-memory-bytes", str(window)) as (base, _),
    ):

        async def overload():
            async with httpx.AsyncClient(base_url=base, timeout=600) as client:
                accepted = [asyncio.create_task(_complete(client, long))]
                await asyncio.sleep(0.2)
                accepted += [asyncio.create_task(_complete(client, p)) for p in shorts[:2]]
                await asyncio.sleep(0.2)
                busy = await asyncio.gather(*(_complete(client, p) for p in shorts[2:]))
                return await asyncio.gather(*accepted), busy

        accepted, busy = asyncio.run(overload())
    assert [status for status, *_ in busy] == [429] * 3
    assert accepted[0][3] > max(end for *_, end in busy), "the long prompt's prefill ended before the busy answers"
    assert all(len(tokens) == BUDGET for tokens in _tokens(accepted))
