"""Pinned serving configuration and its compiler realization matrix."""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from pathlib import Path

from emmy.compiler.pipeline.search.space import COLD_CACHE, FAST_MATH
from emmy.compiler.trace.dynamic import DYNAMIC_DIM_MAX
from emmy.publish import model_slug

# The static prefill expert twin's row count: the mean per-expert width of a full 2048-token
# chunk (T·k/E — OLMoE 2048·8/64 = 256, gpt-oss 2048·4/32 = 256). Routed rows in
# (decode_bucket, 256] ride this twin via the prefix upload (pad-up; per-token-independent),
# wider row sets fall to the symbolic program. Every boot with an any-width program builds it.
EXPERT_PREFILL_M = 256
# The grouped prefill programs' expert count: on experts sliced across ranks, a prefill step runs its experts in
# launches of this many, each against blocks of its rows: the decode bucket's for the experts routed that many rows or
# fewer, ``EXPERT_PREFILL_M`` for the rest. The wide program's decoded weights are the launch's transient, 2.4 MB per
# expert for Qwen3.8-Flash-Next's slices.
EXPERT_GROUP = 32


def native_prefill_widths(widest: int, plugin: int) -> tuple[int, ...]:
    """Native generation's own chunk widths above the plugin's chunk ``plugin``, widest first: ``widest`` and each
    quarter of it that stays wider than the plugin's. A model with carried state runs a prompt's tail in chunks the
    prompt fills, so each narrower width takes at most three chunks of what the wider ones leave. Without a plugin
    chunk (zero or less), ``widest`` alone."""
    widths = [widest]
    while plugin > 0 and widths[-1] // 4 > plugin:
        widths.append(widths[-1] // 4)
    return tuple(widths)


def slot_widths(bucket: int) -> tuple[int, ...]:
    """The fixed-slot program's widths past one row, on experts sliced across ranks: the decode bucket and its halvings
    down to two rows. A decode step runs the narrowest that holds its rows, so it reads no more experts than it must."""
    return tuple(sorted({w for i in range(bucket.bit_length()) if (w := bucket >> i) > 1}))


#: The widest fixed-slot program that weights, sums and adds its own picks (``ExpertFFN.slots_sum``). Its down
#: product writes one value per (output, pick), picks fastest, since the cut that parts it from the sum keeps the
#: sum's axis order: a block of two rows' twenty picks still reads few experts' rows at a time, one of four or
#: eight rows' reads thirty-two (Qwen3.8-Flash-Next on the V100, per layer: 71.7 us at eight rows against 41.5 us
#: for the program that leaves the sum to the runner).
SUMMED_SLOT_ROWS = 2

#: The text model types of the Qwen4Exp family: Qwen3.8-Flash-Next, and Qwen4's sparse models, which Transformers
#: names as a subclass of it.
QWEN4_EXP_TEXT_TYPES = ("qwen4_exp_text", "qwen4_moe_text")

_KEY = re.compile(r"[A-Z][A-Z0-9_]*")
_HEX_REVISION = re.compile(r"[0-9a-f]{7,40}")


@dataclass(frozen=True)
class ServingRealization:
    """One symbolic or statically bound compiler lane used by serving."""

    name: str
    bindings: tuple[tuple[str, int], ...]
    pins: tuple[tuple[str, object], ...]

    def to_golden(self) -> dict:
        return {"name": self.name, "bindings": dict(self.bindings), "pins": dict(self.pins)}


@dataclass(frozen=True)
class ServingConfig:
    """The release identity and realized compiler matrix from one pinned env file."""

    source: Path
    model: str
    revision: str | None
    gpu_name: str
    golden_file: Path
    realizations: tuple[ServingRealization, ...]
    static_only: bool
    tensor_parallel_size: int = 1
    #: The trunk's data type as a torch name: the ``--dtype`` the engine serves with, ``None`` when the env names none
    #: (the plugin then serves :data:`PLUGIN_DTYPE`, native generation the checkpoint's own).
    dtype: str | None = None
    #: Maximum adapter rank carried by the pre/post programs, when LoRA serving is enabled.
    lora_rank: int | None = None
    #: A speculative verify step's widest request, the token it continues from and every draft token; 0 without
    #: speculative decoding.
    verify_width: int = 0
    #: Whether the golden also covers native generation's programs (``SERVE_NATIVE=1``): the twins then include them.
    native: bool = False
    #: The width the plugin runs a one-token decode step at (``SERVE_DECODE_BUCKET`` without the M=1 tier, else 1) and
    #: its static prefill chunk (``SERVE_PREFILL_BUCKET``, 0 for none): native generation's trunk is the plugin's
    #: programs at these widths.
    decode_width: int = 1
    prefill_width: int = 0
    #: Native generation's own prefill chunk (``SERVE_NATIVE_PREFILL``, its ``--prefill-size``) where it is wider than
    #: the plugin's, which it keeps for a prompt's tail; 0 when it runs the plugin's. The trunk's twins at it are rows
    #: of the server's lane.
    native_prefill: int = 0
    #: Native generation's batched steps' widths (``SERVE_NATIVE_BATCH``, e.g. ``"8 16"``): each adds its own programs,
    #: whose twins take their width's row in the server's lane; the trunk runs at the widths above.
    native_batch: tuple[int, ...] = ()
    #: The decode bucket (``SERVE_DECODE_BUCKET``): on experts sliced across ranks, the fixed-slot program's width.
    decode_bucket: int = 0
    #: Whether the server runs the fast-math lane (``SERVE_ENV`` sets ``EMMY_FAST_MATH=1``), the one lane native
    #: generation compiles in.
    fast_math: bool = False
    #: How many routed experts per MoE layer the device holds (``SERVE_EXPERTS_GPU``, the boot's
    #: ``EMMY_GEN_EXPERTS_GPU``); ``None`` holds them all. Native generation's expert programs read them as paged inputs
    #: below it, so its twins are traced at it.
    experts_gpu: int | None = None
    #: How many pages of the token-embedding table the device holds (``SERVE_EMBED_GPU``, the boot's
    #: ``EMMY_GEN_EMBED_GPU``); ``None`` holds it whole. Below the page count the table is paged and its gather is a twin.
    embed_gpu: int | None = None
    #: Whether the boot answers images (``--limit-mm-per-prompt`` allows one): the twins then include the vision
    #: tower's programs.
    images: bool = False
    #: The KV cache's data type (``--kv-cache-dtype``, a :data:`KV_CACHE_DTYPES` name), which native generation's
    #: programs store and read, so its twins are traced in it.
    kv_cache_dtype: str = "auto"

    @property
    def model_provenance(self) -> str:
        return f"{self.model}@{self.revision}" if self.revision else self.model

    @property
    def static_widths(self) -> tuple[int, ...]:
        return tuple(sorted({dict(row.bindings)["num_tokens"] for row in self.realizations if row.bindings}))

    def realizations_for(
        self,
        width: int | None,
        *,
        expert: bool = False,
        gdn: bool = False,
        verify: bool = False,
        native: bool = False,
        tower: bool = False,
    ) -> tuple[ServingRealization, ...]:
        """The rows a twin at ``width`` reaches: a static twin is compiled at its own width only,
        so its target carries that width's rows; a symbolic twin (``None``) carries the dynamic
        rows, the any-width compile. An ``expert`` twin at width 1 carries the server's lane's M=1 row
        even when the config serves no M=1 trunk: every MoE boot compiles that expert program for the
        fixed-slot tier. One at width ``EXPERT_PREFILL_M`` carries an M=256 row per any-width lane:
        every boot with an any-width program also builds that static expert prefill program. A ``gdn``
        twin at width 1 carries an M=1 row in every lane: a gated DeltaNet layer has no any-width
        program, so every lane builds its width-1 program; so does a ``verify`` twin, a verify program every lane
        builds at its own width, and a ``tower`` twin, a vision tower program at one of the tower's own widths.
        A ``native`` twin carries its width's row in the server's lane only: native generation compiles every
        program at its own width, in the one regime the server runs."""
        rows = tuple(row for row in self.realizations if (dict(row.bindings).get("num_tokens") if row.bindings else None) == width)
        [lane] = {tuple(sorted({**dict(row.pins), "FAST_MATH": self.fast_math}.items())) for row in self.realizations}
        own = ServingRealization(name=f"m{width}.fm" if self.fast_math else f"m{width}", bindings=(("num_tokens", width),), pins=lane)
        if native:
            return tuple(row for row in rows if row.pins == lane) or (own,)
        if expert and width == 1 and not rows:
            return (own,)
        if expert and width == EXPERT_PREFILL_M and not rows:
            return tuple(
                ServingRealization(name=f"m{width}{row.name.removeprefix('dynamic')}", bindings=(("num_tokens", width),), pins=row.pins)
                for row in self.realizations
                if not row.bindings
            )
        if (gdn and (width == 1 or verify)) or tower:
            lanes = {row.pins for row in self.realizations} - {row.pins for row in rows}
            return rows + tuple(
                ServingRealization(
                    name=f"m{width}.fm" if dict(pins).get("FAST_MATH") else f"m{width}", bindings=(("num_tokens", width),), pins=pins
                )
                for pins in sorted(lanes)
            )
        return rows


def _read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line_number, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"{path}:{line_number}: expected KEY=value")
        key, encoded = line.split("=", 1)
        if _KEY.fullmatch(key) is None:
            raise ValueError(f"{path}:{line_number}: invalid field name {key!r}")
        if key in values:
            raise ValueError(f"{path}:{line_number}: duplicate field {key}")
        try:
            parsed = shlex.split(encoded, posix=True)
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: invalid quoted value for {key}: {exc}") from exc
        if encoded == "":
            value = ""
        elif len(parsed) == 1:
            value = parsed[0]
        else:
            raise ValueError(f"{path}:{line_number}: {key} must be one shell-free value (quote values containing spaces)")
        if "$" in value or "`" in value:
            raise ValueError(f"{path}:{line_number}: {key} cannot contain shell expansion")
        values[key] = value
    return values


def _integer(values: dict[str, str], field: str, *, default: int | None = None, minimum: int = 0) -> int:
    raw = values.get(field)
    if raw in (None, ""):
        if default is None:
            raise ValueError(f"missing required {field}")
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{field} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {value}")
    return value


def _serve_env_flag(values: dict[str, str], source: Path, knob) -> bool:
    """Whether ``SERVE_ENV`` sets ``knob``: ``serve.sh`` exports its words before the server starts, so an
    ``EMMY_COLD_CACHE`` among them is the regime every lane compiles in and records its rows under, and an
    ``EMMY_FAST_MATH`` the lane the server runs. The value is read through the knob's own parser, so the spelling is
    the knob's."""
    for word in values.get("SERVE_ENV", "").split():
        name, _, raw = word.partition("=")
        if name == knob.env:
            try:
                return bool(knob.parse(raw))
            except ValueError as exc:
                raise ValueError(f"{source}: SERVE_ENV: {exc}") from exc
    return False


def _root(source: Path) -> Path:
    for parent in (source.parent, *source.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd()


def _lane_realizations(
    *,
    decode: int,
    prefill: int,
    max_tokens: int,
    m1: bool,
    pins: tuple[tuple[str, object], ...],
    static_only: bool,
) -> list[ServingRealization]:
    suffix = ".fm" if dict(pins).get("FAST_MATH") else ""
    widths = set()
    if decode:
        widths.add(decode)
    if m1 and decode > 1:
        widths.add(1)
    if prefill > decode:
        widths.add(prefill)
    rows = [
        ServingRealization(
            name=f"m{width}{suffix}",
            bindings=(("num_tokens", width),),
            pins=pins,
        )
        for width in sorted(widths)
    ]
    if max_tokens and not static_only:
        rows.append(
            ServingRealization(
                name=f"dynamic{suffix}",
                bindings=(),
                pins=pins,
            )
        )
    return rows


def _realizations(values: dict[str, str], source: Path, *, static_only: bool) -> tuple[ServingRealization, ...]:
    pinned_decode = _integer(values, "SERVE_DECODE_BUCKET", minimum=0)
    max_tokens = _integer(values, "SERVE_MAX_NUM_BATCHED_TOKENS", minimum=1)
    capacity = _integer(values, "SERVE_PREFILL_CAPACITY", default=DYNAMIC_DIM_MAX, minimum=1)
    pinned_prefill = _integer(values, "SERVE_PREFILL_BUCKET", default=capacity, minimum=0)
    m1_value = _integer(values, "SERVE_M1_TIER", default=1, minimum=0)
    if m1_value not in {0, 1}:
        raise ValueError(f"{source}: SERVE_M1_TIER must be 0 or 1")
    m1 = bool(m1_value)
    regime = {COLD_CACHE.name: True} if _serve_env_flag(values, source, COLD_CACHE) else {}
    # ``serve.sh`` exports ``SERVE_ENV`` over its standard-lane default, so a server whose ``SERVE_ENV`` sets
    # ``EMMY_FAST_MATH=1`` compiles every shape in the fast-math lane, the pinned one included.
    server_fast = _serve_env_flag(values, source, FAST_MATH)
    lane_pins = {fast: tuple(sorted({**regime, "FAST_MATH": fast or server_fast}.items())) for fast in (False, True)}
    lanes = [(pinned_decode, pinned_prefill, max_tokens, lane_pins[False])]
    for spec in values.get("SERVE_WARM_SHAPES", "").split():
        fields = spec.split(":")
        if len(fields) not in {3, 4}:
            raise ValueError(f"{source}: invalid SERVE_WARM_SHAPES entry {spec!r}")
        decode = int(fields[0]) if fields[0] else pinned_decode
        prefill = int(fields[1]) if fields[1] else pinned_prefill
        maximum = int(fields[2]) if fields[2] else max_tokens
        lane = fields[3] if len(fields) == 4 else ""
        if lane not in {"", "fm"}:
            raise ValueError(f"{source}: warm shape {spec!r} has unsupported lane {lane!r}")
        if min(decode, prefill) < 0 or maximum <= 0:
            raise ValueError(f"{source}: warm shape {spec!r} requires non-negative buckets and positive max tokens")
        lanes.append((decode, prefill, maximum, lane_pins[lane == "fm"]))
    # Native generation's wider chunks: the trunk's static twins at each, in the server's lane, and no any-width row.
    native_prefill = _integer(values, "SERVE_NATIVE_PREFILL", default=0, minimum=0)
    if native_prefill:
        lanes.extend((0, width, 0, lane_pins[False]) for width in native_prefill_widths(native_prefill, pinned_prefill))

    standard_m1 = (1, 0, 1, lane_pins[False])
    if static_only and any(lane != standard_m1 for lane in lanes):
        raise ValueError(f"{source}: static-only release warm shapes must stay in the standard M=1 envelope")

    rows = {
        row
        for decode, prefill, maximum, pins in lanes
        for row in _lane_realizations(
            decode=decode,
            prefill=prefill,
            max_tokens=maximum,
            m1=m1,
            pins=pins,
            static_only=static_only,
        )
    }
    return tuple(sorted(rows, key=lambda row: (row.pins, not row.bindings, row.bindings, row.name)))


def _widths(value: str, source: Path) -> tuple[int, ...]:
    """Whitespace-separated widths of two rows or more, narrowest first."""
    try:
        widths = tuple(sorted({int(word) for word in value.split()}))
    except ValueError:
        widths = (0,)
    if any(width < 2 for width in widths):
        raise ValueError(f"{source}: SERVE_NATIVE_BATCH holds widths of two rows or more, got {value!r}")
    return widths


def load_serving_config(path: str | Path) -> ServingConfig:
    """Parse a pinned release env without evaluating it as shell code."""
    source = Path(path).resolve()
    values = _read_env(source)
    model = values.get("SERVE_MODEL", "").strip()
    gpu_name = values.get("SERVE_GPU", "").strip()
    golden = values.get("SERVE_GOLDEN_FILE", "").strip()
    if not model or not gpu_name or not golden:
        raise ValueError(f"{source}: SERVE_MODEL, SERVE_GPU, and SERVE_GOLDEN_FILE are required")
    revision = values.get("SERVE_REVISION", "").strip() or None
    static_only = values.get("SERVE_STATIC_ONLY", "0") == "1"
    if values.get("SERVE_STATIC_ONLY", "0") not in {"0", "1"} or values.get("SERVE_NATIVE", "0") not in {"0", "1"}:
        raise ValueError(f"{source}: SERVE_STATIC_ONLY and SERVE_NATIVE must be 0 or 1")
    if static_only:
        required = {
            "SERVE_MAX_NUM_BATCHED_TOKENS": "1",
            "SERVE_DECODE_BUCKET": "1",
            "SERVE_PREFILL_CAPACITY": "1",
            "SERVE_PREFILL_BUCKET": "0",
            "SERVE_M1_TIER": "1",
            "SERVE_CAPTURE_SIZES": "[1]",
        }
        wrong = {key: values.get(key) for key, expected in required.items() if values.get(key) != expected}
        if wrong:
            raise ValueError(f"{source}: unsafe static-only serving envelope: {wrong!r}")
    golden_path = Path(golden)
    if not golden_path.is_absolute():
        golden_path = _root(source) / golden_path
    realizations = _realizations(values, source, static_only=static_only)
    if static_only and [(row.name, row.bindings) for row in realizations] != [("m1", (("num_tokens", 1),))]:
        raise ValueError(f"{source}: static-only release warm shapes must stay in the standard M=1 lane")
    return ServingConfig(
        source=source,
        model=model,
        revision=revision,
        gpu_name=gpu_name,
        golden_file=golden_path.resolve(),
        realizations=realizations,
        static_only=static_only,
        tensor_parallel_size=_tensor_parallel_size(values.get("SERVE_EXTRA_ARGS", ""), source),
        dtype=_trunk_dtype(values.get("SERVE_EXTRA_ARGS", ""), source),
        verify_width=_verify_width(values.get("SERVE_EXTRA_ARGS", ""), source),
        lora_rank=_integer(values, "SERVE_LORA_RANK", minimum=1) if values.get("SERVE_LORA_RANK") else None,
        native=values.get("SERVE_NATIVE") == "1",
        decode_width=1 if _integer(values, "SERVE_M1_TIER", default=1) else max(1, _integer(values, "SERVE_DECODE_BUCKET", minimum=0)),
        prefill_width=_integer(values, "SERVE_PREFILL_BUCKET", default=0, minimum=0),
        native_prefill=_integer(values, "SERVE_NATIVE_PREFILL", default=0, minimum=0),
        native_batch=_widths(values.get("SERVE_NATIVE_BATCH", ""), source),
        decode_bucket=_integer(values, "SERVE_DECODE_BUCKET", minimum=0),
        fast_math=_serve_env_flag(values, source, FAST_MATH),
        experts_gpu=_integer(values, "SERVE_EXPERTS_GPU", minimum=1) if values.get("SERVE_EXPERTS_GPU") else None,
        embed_gpu=_integer(values, "SERVE_EMBED_GPU", minimum=0) if values.get("SERVE_EMBED_GPU") else None,
        images=_images(values.get("SERVE_EXTRA_ARGS", ""), source),
        kv_cache_dtype=_kv_cache_dtype(values.get("SERVE_EXTRA_ARGS", ""), source),
    )


def _flag_value(extra_args: str, flags: tuple[str, ...]) -> tuple[str, str] | None:
    """``(flag, value)`` for the first of ``flags`` in ``SERVE_EXTRA_ARGS``, either spelling, or ``None``."""
    args = shlex.split(extra_args)
    for i, arg in enumerate(args):
        flag, eq, value = arg.partition("=")
        if flag in flags:
            return flag, value if eq else (args[i + 1] if i + 1 < len(args) else "")
    return None


def _tensor_parallel_size(extra_args: str, source: Path) -> int:
    """The tensor-parallel width ``SERVE_EXTRA_ARGS`` serves at: each rank holds that slice of every
    routed expert, so the expert twins are traced at it."""
    found = _flag_value(extra_args, ("--tensor-parallel-size", "-tp"))
    if found is None:
        return 1
    flag, value = found
    if not value.isdigit() or int(value) < 1:
        raise ValueError(f"{source}: {flag} must be a positive integer, got {value!r}")
    return int(value)


#: The 16-bit model dtypes serving takes, by the names ``--dtype`` takes, as torch names.
DTYPES = {"float16": "float16", "half": "float16", "fp16": "float16", "bfloat16": "bfloat16", "bf16": "bfloat16"}

#: The dtype the plugin serves when ``--dtype`` names none (``emmy serve`` passes it to vLLM); native generation
#: takes the checkpoint's instead.
PLUGIN_DTYPE = "float16"

#: The KV cache data types native generation stores, by the names vLLM's ``--kv-cache-dtype`` takes, as torch names:
#: the model's (``None``), or FP8 e4m3.
KV_CACHE_DTYPES = {"auto": None, "fp8": "float8_e4m3fn"}


def _kv_cache_dtype(extra_args: str, source: Path) -> str:
    """The cache data type ``SERVE_EXTRA_ARGS`` serves, a :data:`KV_CACHE_DTYPES` name: native generation's programs
    store and read it."""
    found = _flag_value(extra_args, ("--kv-cache-dtype",))
    if found is not None and found[1] not in KV_CACHE_DTYPES:
        raise ValueError(f"{source}: --kv-cache-dtype must be one of {sorted(KV_CACHE_DTYPES)}, got {found[1]!r}")
    return "auto" if found is None else found[1]


def _trunk_dtype(extra_args: str, source: Path) -> str | None:
    """The data type ``SERVE_EXTRA_ARGS`` serves the trunk in, as a torch name, or ``None`` when it names none: the
    twins are traced in it, because buffer types are part of a kernel's identity."""
    found = _flag_value(extra_args, ("--dtype",))
    if found is None:
        return None
    if found[1] not in DTYPES:
        raise ValueError(f"{source}: --dtype must be one of {sorted(DTYPES)}, got {found[1]!r}")
    return DTYPES[found[1]]


def _verify_width(extra_args: str, source: Path) -> int:
    """A verify step's widest request under ``--speculative-config``: its draft tokens plus the one it continues from."""
    import json

    found = _flag_value(extra_args, ("--speculative-config",))
    if found is None:
        return 0
    try:
        drafts = int(json.loads(found[1])["num_speculative_tokens"])
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{source}: --speculative-config must be JSON naming num_speculative_tokens, got {found[1]!r}") from exc
    return drafts + 1


def _images(extra_args: str, source: Path) -> bool:
    """Whether ``SERVE_EXTRA_ARGS`` lets a prompt carry an image (``--limit-mm-per-prompt``)."""
    import json

    found = _flag_value(extra_args, ("--limit-mm-per-prompt",))
    if found is None:
        return False
    try:
        return int(json.loads(found[1]).get("image", 0)) > 0
    except (ValueError, AttributeError, TypeError) as exc:
        raise ValueError(f"{source}: --limit-mm-per-prompt must be a JSON object of counts, got {found[1]!r}") from exc


def revision_matches(golden_revision: str | None, serving_revision: str | None) -> bool:
    if golden_revision is None:
        return True
    if serving_revision is None:
        return False
    if golden_revision == serving_revision:
        return True
    return bool(
        _HEX_REVISION.fullmatch(golden_revision)
        and _HEX_REVISION.fullmatch(serving_revision)
        and (golden_revision.startswith(serving_revision) or serving_revision.startswith(golden_revision))
    )


def split_revision(model: str) -> tuple[str, str | None]:
    repo, separator, revision = model.rpartition("@")
    return (repo, revision or None) if separator and repo else (model, None)


def model_matches(golden_model: str | None, config: ServingConfig) -> bool:
    """Match a base checkpoint to an instruction-tuned sibling, plus revision."""
    if not golden_model:
        return False
    repo, revision = split_revision(golden_model)
    golden_slug = model_slug(repo)
    serving_slug = model_slug(config.model)
    return (golden_slug == serving_slug or serving_slug.startswith(f"{golden_slug}-")) and revision_matches(revision, config.revision)


__all__ = ["ServingConfig", "ServingRealization", "load_serving_config", "model_matches", "revision_matches", "split_revision"]
