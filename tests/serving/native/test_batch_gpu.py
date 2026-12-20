"""Batched decode: several requests a step, one row each, against each request's solo run."""

import asyncio
import contextlib
import json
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

    def __init__(self, worker, tmp_path):
        self.worker, self.tmp_path = worker, tmp_path

    async def job(self, **command):
        return await self.worker.run_job(command, wall_timeout_s=120)

    async def admit(self, prompt, budget=None):
        path = self.tmp_path / "prompt.bin"
        np.asarray(prompt, np.int64).tofile(path)
        result = await self.job(op="start_generation", prompt=str(path), keep=True, budget=budget)
        return result["request"]

    async def solo(self, request, capture, prefill=True):
        """One step of ``request`` alone: its tokens and its rows of logits."""
        logits = self.tmp_path / "logits.bin"
        step = {"op": "generation_step", "prefill": prefill, "capture": capture, "logits": str(logits), "request": request}
        result = await self.worker.run_job(step, wall_timeout_s=120)
        rows = np.fromfile(logits, np.float32) if result["tokens"] or not prefill else None
        return result["tokens"], rows

    async def batch(self, requests, capture):
        """One batched step of ``requests``: each one's token (``None`` inside its prompt) and its row of logits."""
        logits = self.tmp_path / "batch.bin"
        result = await self.job(op="generation_batch", requests=requests, capture=capture, logits=str(logits))
        return result["tokens"], np.fromfile(logits, np.float32).reshape(len(requests), -1)


def _run(root, tmp_path, scenario):
    async def run():
        worker = NativeWorker(executable=shutil.which("emmy-runtime-worker"))
        try:
            await worker.run_job({"op": "load_generation", "root": str(root), "memory": MEMORY}, wall_timeout_s=120)
            return await scenario(_Worker(worker, tmp_path))
        finally:
            await worker.aclose()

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
                rows[i].append(row)
    for request in requests:
        await worker.job(op="retire_generation", request=request)
    return [np.stack(r) for r in rows]


def _parted(solo, batched):
    """Each position's largest difference in log-probability over the vocabulary, every sequence's together."""
    return np.concatenate([np.abs(_log_softmax(b) - _log_softmax(s)).max(axis=-1) for s, b in zip(solo, batched, strict=True)])


@pytest.fixture(scope="module", params=["gdn", "paged-experts"])
def pack(request, tmp_path_factory):
    """A tiny Qwen3.5 with a Gated DeltaNet layer beside an attention layer, one-row prefill, at a context past the
    window step, so a long request's window passes a short one's region; or a Qwen3.5-MoE of three attention layers,
    32 experts a layer and two picks a row, like Qwen3.6 in the fixed-slot form at both widths, its experts paged at
    16 of 32 a layer, so the slots hold one row's picks, the batched steps read the misses in place at width 8 and
    stage at width 16, and the router's padded rows pick the two resident experts it starts with. Both batch at
    widths 8 and 16 over the trunk's 16-row decode width."""
    if not shutil.which("emmy-runtime-worker"):
        pytest.skip("build native worker and add it to PATH")
    tmp_path = tmp_path_factory.mktemp(request.param)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("EMMY_REDUCE", "")
        patch.setenv("EMMY_GEN_M1_TIER", "0")
        patch.setenv("EMMY_GEN_DECODE_BUCKET", "16")
        if request.param == "gdn":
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
        with gpu_lock(), evidence_scope(strict=False):
            root = export_model(
                model, tmp_path / "pack", context_length=context, prefill_size=prefill, batch_widths=(8, 16), staged_widths=staged
            )
    return request.param, root, tmp_path


def test_batched_steps_agree_with_solo_steps(pack):
    """Eleven requests of mixed prompt lengths, each teacher-forced on its solo run's tokens: every position in batched
    steps of every request with positions left (eleven rows at width 16, then fewer at width 8, then one alone) gives
    the solo one-token step's log-probabilities within a loose bound, captured and not, and the captured steps replay
    the uncaptured ones bit for bit. Then each request prefills alone, as a running request does, and decodes in
    batched steps: a generated token differs from its solo run's only where the solo run's top two are near tied."""
    kind, root, tmp_path = pack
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
                decoded[i].append(token)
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
        pytest.skip("the window passes a region only past the window step")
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
            rows = [(await worker.batch([request, other], capture=True))[1][0] for _ in short]
            beside.append(np.stack(rows))
            for r in (request, other):
                await worker.job(op="retire_generation", request=r)
        return solo, beside

    solo, beside = _run(root, tmp_path, scenario)
    np.testing.assert_array_equal(beside[0], beside[1])
    parted = _parted([solo], [beside[0]])
    print(f"{kind} short beside long: parted by max {parted.max():.2e}")
    assert np.isfinite(parted).all() and parted.max() < LOOSE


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
    lengths = (1, 2, 3, 5, 9, 17, 33, 300, 700, 1500) if kind == "gdn" else (1, 2, 3, 5, 9, 17, 25, 33, 40)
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
    with room for three regions, so most requests wait for one; at 32 with the memory the utilization gives. Every
    request's tokens are its solo run's, served one request at a time; requests cancelled mid-stream free their
    regions (a server with room for one region at a time still serves the next request), and the server's device
    memory after a long mixed run is what it held after the first batch."""
    kind, root, tmp_path = pack
    _text_pack(root)
    log = tmp_path / "server.log"
    prompts = _prompts(kind, 32, 2)
    temperatures = [0.8 if index % 5 == 4 else 0.0 for index in range(len(prompts))]
    window, _ = _region_bytes(root, tmp_path, [])

    def agree(results, indices):
        """Every request's tokens are its solo run's: a sampled one draws from its own seed, step by step."""
        for got, index in zip(_tokens(results), indices, strict=True):
            assert got == solo[index], (index, temperatures[index], got, solo[index])

    with gpu_lock():
        with _server(root, log) as (base, _):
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
            started = time.monotonic()
            results = asyncio.run(_together(base, prompts, stagger=0.002, temperatures=temperatures))
            _report(f"{kind} at 32", results, started)
            agree(results, range(32))
        with _server(root, log, "--max-num-seqs", "8", "--kv-cache-memory-bytes", str(window)) as (base, _):
            # Room for one region at a time: each cancelled request must have freed its region for the next.
            assert all(status == 200 for status, *_ in asyncio.run(_together(base, prompts[:6], read=1)))
            agree(asyncio.run(_together(base, prompts[:1])), range(1))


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
