//! Emmy's execution plan: the JSON contract the compiler writes, read into typed form and
//! validated, plus the memory layout the runtime derives from it.
//!
//! The plan carries a tiny expression grammar — an `int` literal, a `"name"` variable, or
//! `[op, lhs, rhs]` with `op` in `+ - * / // %` — for symbolic shapes, grid factors and runtime
//! constants. Everything else is plain data.

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Format 2 carried the per-launch pointer-table operand the serving MoE dispatch once resolved in-kernel; a plan
/// stored in it is refused and recompiled.
const SUPPORTED_PLAN_FORMATS: [u32; 4] = [1, 3, 4, 5];
/// The first plan format whose launches may carry a `cpu` thread split.
const CPU_PLAN_FORMAT: u32 = 5;
const PACK_FORMAT: u32 = 1;
const STANDALONE_FORMAT: u32 = 1;
const LAUNCH_DIMENSIONS: usize = 3;
/// Byte alignment of every scratch buffer inside the slab.
pub const SLAB_ALIGN: usize = 256;
/// The region every scratch buffer is packed into.
pub const SCRATCH_REGION: &str = "scratch";

/// Every symbolic axis name bound to its runtime extent.
pub type Env = BTreeMap<String, i64>;

/// An expression of the plan grammar.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Int(i64),
    Float(f64),
    Var(String),
    Bin(String, Box<Expr>, Box<Expr>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Num {
    I(i64),
    F(f64),
}

impl Num {
    fn f(self) -> f64 {
        match self {
            Num::I(v) => v as f64,
            Num::F(v) => v,
        }
    }
}

fn floor_div(a: i64, b: i64) -> Result<i64> {
    ensure!(b != 0, "division by zero in a plan expression");
    let q = a / b;
    Ok(if a % b != 0 && ((a < 0) != (b < 0)) {
        q - 1
    } else {
        q
    })
}

fn floor_mod(a: i64, b: i64) -> Result<i64> {
    ensure!(b != 0, "modulo by zero in a plan expression");
    Ok(((a % b) + b) % b)
}

impl Expr {
    pub fn from_value(value: &Value) -> Result<Expr> {
        match value {
            Value::Number(n) if n.is_i64() => Ok(Expr::Int(n.as_i64().unwrap())),
            Value::Number(n) if n.is_u64() => Ok(Expr::Int(i64::try_from(n.as_u64().unwrap())?)),
            Value::Number(n) => Ok(Expr::Float(n.as_f64().context("invalid literal")?)),
            Value::String(name) => Ok(Expr::Var(name.clone())),
            Value::Array(items) if items.len() == 3 => {
                let op = items[0].as_str().context("malformed expression operator")?;
                ensure!(
                    ["+", "-", "*", "/", "//", "%"].contains(&op),
                    "unknown expression operator {op}"
                );
                Ok(Expr::Bin(
                    op.to_owned(),
                    Box::new(Expr::from_value(&items[1])?),
                    Box::new(Expr::from_value(&items[2])?),
                ))
            }
            other => bail!("malformed plan expression {other}"),
        }
    }

    fn num(&self, env: &Env) -> Result<Num> {
        Ok(match self {
            Expr::Int(v) => Num::I(*v),
            Expr::Float(v) => Num::F(*v),
            Expr::Var(name) => Num::I(
                *env.get(name)
                    .with_context(|| format!("unbound symbolic axis {name:?}"))?,
            ),
            Expr::Bin(op, l, r) => {
                let (l, r) = (l.num(env)?, r.num(env)?);
                match (op.as_str(), l, r) {
                    ("+", Num::I(a), Num::I(b)) => Num::I(a + b),
                    ("-", Num::I(a), Num::I(b)) => Num::I(a - b),
                    ("*", Num::I(a), Num::I(b)) => Num::I(a * b),
                    ("/" | "//", Num::I(a), Num::I(b)) => Num::I(floor_div(a, b)?),
                    ("%", Num::I(a), Num::I(b)) => Num::I(floor_mod(a, b)?),
                    ("+", a, b) => Num::F(a.f() + b.f()),
                    ("-", a, b) => Num::F(a.f() - b.f()),
                    ("*", a, b) => Num::F(a.f() * b.f()),
                    ("/" | "//", a, b) => Num::F((a.f() / b.f()).floor()),
                    ("%", a, b) => Num::F(a.f().rem_euclid(b.f())),
                    (op, _, _) => bail!("unknown expression operator {op}"),
                }
            }
        })
    }

    /// The expression's integer value under `env`.
    pub fn eval(&self, env: &Env) -> Result<i64> {
        match self.num(env)? {
            Num::I(v) => Ok(v),
            Num::F(v) => bail!("expression evaluates to a non-integer {v}"),
        }
    }

    /// The expression's value as a float — how a runtime constant fills its buffer.
    pub fn eval_f64(&self, env: &Env) -> Result<f64> {
        Ok(self.num(env)?.f())
    }

    pub fn is_static(&self) -> bool {
        match self {
            Expr::Int(_) | Expr::Float(_) => true,
            Expr::Var(_) => false,
            Expr::Bin(_, l, r) => l.is_static() && r.is_static(),
        }
    }
}

/// Bytes per stored element of a plan dtype. Shapes count stored elements: a packed fp4 pair
/// is one byte holding two values.
pub fn dtype_bytes(dtype: &str) -> Result<usize> {
    Ok(match dtype {
        "f16" | "bf16" | "i16" | "u16" => 2,
        "f32" | "i32" | "u32" | "f16x2" => 4,
        "f64" | "i64" | "u64" => 8,
        "i8" | "u8" | "bool" | "f8e4m3" | "f8e5m2" | "f4e2m1x2" => 1,
        other => bail!("unsupported dtype: {other}"),
    })
}

#[derive(Debug, Clone)]
pub struct Buffer {
    pub name: String,
    pub shape: Vec<Expr>,
    pub dtype: String,
    pub role: String,
    /// The buffer this one is stored in, when its producer writes it in place: the two share
    /// their bytes, the producer stores only the cells it names, and nothing reads the other
    /// after that store.
    pub alias: Option<String>,
}

impl Buffer {
    fn from_raw(raw: RawBuffer) -> Result<Self> {
        Ok(Self {
            shape: raw
                .shape
                .iter()
                .map(Expr::from_value)
                .collect::<Result<_>>()?,
            name: raw.name,
            dtype: raw.dtype,
            role: raw.role,
            alias: raw.alias,
        })
    }

    pub fn is_symbolic(&self) -> bool {
        self.shape.iter().any(|d| !d.is_static())
    }

    pub fn resolve_shape(&self, env: &Env) -> Result<Vec<i64>> {
        self.shape
            .iter()
            .map(|d| {
                let n = d.eval(env)?;
                ensure!(n >= 0, "negative extent in buffer {}", self.name);
                Ok(n)
            })
            .collect()
    }

    pub fn byte_len(&self, env: &Env) -> Result<usize> {
        let mut bytes = dtype_bytes(&self.dtype)?;
        for n in self.resolve_shape(env)? {
            bytes = bytes
                .checked_mul(usize::try_from(n)?)
                .context("buffer size overflow")?;
        }
        Ok(bytes)
    }

    /// The shape when every extent is a literal, `None` for a symbolic buffer.
    pub fn static_shape(&self) -> Option<Vec<i64>> {
        self.resolve_shape(&Env::new()).ok()
    }
}

/// How one buffer is virtualized: not one allocation but a table of equal-sized pages, cut
/// along `axis` every `page` elements. The plan says what shape a page has; whose pages they
/// are is the host's or the runtime's.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Paging {
    pub axis: usize,
    pub page: u64,
    /// How many pages the device holds at once — the pager's slots; `None` holds every page, `0` none.
    #[serde(default)]
    pub slots: Option<usize>,
}

impl Paging {
    /// The launch operand that carries the page table in place of the buffer's pointer.
    pub fn table(name: &str) -> String {
        format!("{name}__pages")
    }

    /// How the buffer's flat bytes split into pages under `env`: `(outer, extent, row)` — the
    /// product of the axes before the paged one, the paged axis' extent, and the bytes of
    /// everything after it. A page holds, for each of the `outer` indices, `page` rows.
    pub fn geometry(&self, buffer: &Buffer, env: &Env) -> Result<(usize, usize, usize)> {
        let shape = buffer.resolve_shape(env)?;
        let outer: i64 = shape[..self.axis].iter().product();
        let row =
            shape[self.axis + 1..].iter().product::<i64>() * dtype_bytes(&buffer.dtype)? as i64;
        Ok((
            usize::try_from(outer)?,
            usize::try_from(shape[self.axis])?,
            usize::try_from(row)?,
        ))
    }

    /// One page's byte size: the buffer's shape with the paged axis cut to `page`.
    pub fn page_bytes(&self, buffer: &Buffer, env: &Env) -> Result<usize> {
        let (outer, _, row) = self.geometry(buffer, env)?;
        Ok(outer * usize::try_from(self.page)? * row)
    }

    /// How many pages the buffer's declared shape spans.
    pub fn page_count(&self, buffer: &Buffer, env: &Env) -> Result<usize> {
        let (_, extent, _) = self.geometry(buffer, env)?;
        Ok(extent.div_ceil(usize::try_from(self.page)?))
    }
}

#[derive(Debug, Clone)]
pub struct Tma {
    pub name: String,
    pub src_buf: String,
    pub box_extents: Vec<u32>,
    pub swizzle: String,
}

/// How a CPU launch splits across threads: each thread runs iterations `[lo, hi)` of a split
/// axis of `extent` iterations. A `reduce` launch writes `partial_floats` per thread and its
/// kernel's `finish` combines them; a launch that is not `parallel` runs on the calling thread.
#[derive(Debug, Clone)]
pub struct CpuLaunch {
    pub reduce: bool,
    pub extent: Expr,
    pub partial_floats: usize,
    pub parallel: bool,
}

#[derive(Debug, Clone)]
pub struct Launch {
    pub node_id: String,
    pub kernel: String,
    pub args: Vec<String>,
    pub grid: Vec<Vec<Expr>>,
    pub block: Vec<Vec<Expr>>,
    pub smem: u32,
    pub zero_outputs: Vec<String>,
    pub zero_prologues: Vec<String>,
    pub writes: Vec<String>,
    /// The buffers of `writes` the launch also loads: its own, live through it and read by no other.
    pub own: Vec<String>,
    pub runtime_args: Vec<String>,
    pub serial: Vec<(String, i64)>,
    pub tma: Vec<Tma>,
    pub cpu: Option<CpuLaunch>,
    /// The symbolic size and the values, first to last, the launch runs at; `None` runs at every
    /// size. Each of native's attention programs runs in its range of windows.
    pub size_range: Option<(String, i64, i64)>,
}

impl Launch {
    fn from_raw(raw: RawLaunch) -> Result<Self> {
        let cpu = raw.cpu.is_some();
        Ok(Self {
            grid: if cpu { Vec::new() } else { factors(&raw.grid)? },
            block: if cpu {
                Vec::new()
            } else {
                factors(&raw.block)?
            },
            node_id: raw.node_id,
            kernel: raw.kernel,
            args: raw.args,
            smem: raw.smem,
            zero_outputs: raw.zero_outputs,
            zero_prologues: raw.zero_prologues,
            writes: raw.writes,
            own: raw.own,
            runtime_args: raw.runtime_args,
            serial: raw.serial,
            size_range: raw.size_range,
            tma: raw
                .cuda
                .map(|c| c.tma)
                .unwrap_or_default()
                .into_iter()
                .map(|t| Tma {
                    name: t.name,
                    src_buf: t.src_buf,
                    box_extents: t.box_extents,
                    swizzle: t.swizzle,
                })
                .collect(),
            cpu: raw
                .cpu
                .map(|c| {
                    ensure!(
                        ["range", "reduce"].contains(&c.mode.as_str()),
                        "unknown cpu launch mode {}",
                        c.mode
                    );
                    ensure!(
                        (c.mode == "reduce") == (c.partial_floats > 0),
                        "a cpu reduce launch, and only one, writes partials"
                    );
                    Ok(CpuLaunch {
                        reduce: c.mode == "reduce",
                        extent: Expr::from_value(&c.extent)?,
                        partial_floats: c.partial_floats,
                        parallel: c.parallel,
                    })
                })
                .transpose()?,
        })
    }

    /// Whether the launch runs at `env`: at every size, or while its sized axis lies in its range.
    pub fn runs_at(&self, env: &Env) -> Result<bool> {
        let Some((name, first, last)) = &self.size_range else {
            return Ok(true);
        };
        let size = env
            .get(name)
            .with_context(|| format!("unbound symbolic axis {name:?}"))?;
        Ok((first..=last).contains(&size))
    }

    /// The buffers the launch stores: `writes`, or the buffer the launch is named after.
    pub fn stored(&self) -> &[String] {
        if self.writes.is_empty() {
            std::slice::from_ref(&self.node_id)
        } else {
            &self.writes
        }
    }

    /// The buffers the launch zeroes.
    fn zeroed(&self) -> impl Iterator<Item = &str> {
        (self.zero_outputs.iter().chain(&self.zero_prologues)).map(String::as_str)
    }

    /// The names the launch is handed: its arguments and its TMA descriptors' sources.
    fn operands(&self) -> impl Iterator<Item = &str> {
        (self.args.iter().map(String::as_str)).chain(self.tma.iter().map(|t| t.src_buf.as_str()))
    }
}

#[derive(Debug, Clone)]
pub struct Kernel {
    pub binary_key: Option<String>,
    pub source: Option<String>,
    /// The kernel waits on the grid ahead of it before touching memory, so it may launch as a
    /// programmatic dependent launch.
    pub dependent_launch: bool,
}

/// One buffer's place in the layout: a byte range inside a named region.
#[derive(Debug, Clone, PartialEq)]
pub struct Placement {
    pub region: String,
    pub offset: usize,
    pub bytes: usize,
    pub shape: Vec<i64>,
}

/// Where every buffer lives for one symbol environment: named regions the host (or the runtime)
/// allocates, and one placement per buffer. Every non-scratch buffer owns its own region,
/// `"{role}:{name}"`; scratch buffers pack into the one `scratch` region by liveness.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Layout {
    pub regions: BTreeMap<String, usize>,
    pub buffers: BTreeMap<String, Placement>,
}

/// Buffers that share one packed interval of the slab: a scratch buffer and every buffer stored
/// over it, as indices into `Program::buffers`, live over the launches `first..free`.
#[derive(Debug, Clone)]
struct SlabGroup {
    members: Vec<usize>,
    first: usize,
    free: usize,
}

#[derive(Debug, Clone)]
pub struct Program {
    pub format: u32,
    /// `"cuda"` or `"cpu"`: which executor runs the plan.
    pub backend: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub buffers: Vec<Buffer>,
    pub constants: BTreeMap<String, f64>,
    pub runtime_constants: BTreeMap<String, Expr>,
    pub launches: Vec<Launch>,
    pub kernels: BTreeMap<String, Kernel>,
    pub weights: BTreeSet<String>,
    /// Buffers reached through a page table instead of one allocation.
    pub paged: BTreeMap<String, Paging>,
    /// Symbolic axis name → the input buffer and dimension it is read from.
    pub bindings: BTreeMap<String, (String, usize)>,
    pub hints: BTreeMap<String, i64>,
    pub caps: BTreeMap<String, i64>,
    /// Each buffer's index in `buffers`, by name: a plan holds a hundred thousand buffers and more,
    /// and every lookup by name would otherwise scan them.
    positions: HashMap<String, usize>,
    /// Each scratch buffer whose every launch runs in a range of one symbolic size: that size and
    /// the last value any of them runs at.
    ranged: HashMap<String, (String, i64)>,
    /// Each buffer's root, by index: the buffer whose bytes it is stored in.
    roots: Vec<usize>,
    /// What shares bytes in the slab and for how long. The plan alone decides it; an environment
    /// decides only the sizes.
    slab: Vec<SlabGroup>,
}

// ---------------------------------------------------------------------------------------------
// Raw JSON form
// ---------------------------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawBuffer {
    name: String,
    shape: Vec<Value>,
    dtype: String,
    role: String,
    #[serde(default)]
    alias: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawKernel {
    #[serde(default)]
    binary_key: Option<String>,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    dependent_launch: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTma {
    name: String,
    src_buf: String,
    box_extents: Vec<u32>,
    #[serde(default = "default_swizzle")]
    swizzle: String,
}

fn default_swizzle() -> String {
    "NONE".to_owned()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCuda {
    #[serde(default)]
    tma: Vec<RawTma>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawLaunch {
    node_id: String,
    kernel: String,
    args: Vec<String>,
    #[serde(default)]
    grid: Vec<Vec<Value>>,
    #[serde(default)]
    block: Vec<Vec<Value>>,
    #[serde(default)]
    smem: u32,
    #[serde(default)]
    zero_outputs: Vec<String>,
    #[serde(default)]
    zero_prologues: Vec<String>,
    #[serde(default)]
    writes: Vec<String>,
    #[serde(default)]
    own: Vec<String>,
    #[serde(default)]
    runtime_args: Vec<String>,
    #[serde(default)]
    serial: Vec<(String, i64)>,
    #[serde(default)]
    size_range: Option<(String, i64, i64)>,
    #[serde(default)]
    cuda: Option<RawCuda>,
    #[serde(default)]
    cpu: Option<RawCpu>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCpu {
    mode: String,
    extent: Value,
    partial_floats: usize,
    parallel: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSymbols {
    #[serde(default)]
    bindings: BTreeMap<String, (String, usize)>,
    #[serde(default)]
    hints: BTreeMap<String, i64>,
    #[serde(default)]
    caps: BTreeMap<String, i64>,
}

/// A plan constant: a JSON number, or `"inf"`, `"-inf"` or `"nan"`, which JSON has no number for.
struct Scalar(f64);

impl<'de> Deserialize<'de> for Scalar {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        match Value::deserialize(deserializer)? {
            Value::Number(n) => n
                .as_f64()
                .map(Scalar)
                .ok_or_else(|| serde::de::Error::custom("constant out of range")),
            Value::String(s) if s == "inf" => Ok(Scalar(f64::INFINITY)),
            Value::String(s) if s == "-inf" => Ok(Scalar(f64::NEG_INFINITY)),
            Value::String(s) if s == "nan" => Ok(Scalar(f64::NAN)),
            other => Err(serde::de::Error::custom(format!(
                "constant is not a number: {other}"
            ))),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPlan {
    format: u32,
    backend: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    buffers: Vec<RawBuffer>,
    #[serde(default)]
    constants: BTreeMap<String, Scalar>,
    #[serde(default)]
    runtime_constants: BTreeMap<String, Value>,
    launches: Vec<RawLaunch>,
    kernels: BTreeMap<String, RawKernel>,
    #[serde(default)]
    weights: BTreeMap<String, Value>,
    #[serde(default)]
    paged: BTreeMap<String, Paging>,
    #[serde(default)]
    symbols: Option<RawSymbols>,
}

fn factors(axes: &[Vec<Value>]) -> Result<Vec<Vec<Expr>>> {
    ensure!(
        axes.len() == LAUNCH_DIMENSIONS,
        "launch dimensions must have three axes"
    );
    axes.iter()
        .map(|axis| axis.iter().map(Expr::from_value).collect())
        .collect()
}

/// Multiply one launch axis' factors under `env` into a driver dimension.
pub fn dimensions(axes: &[Vec<Expr>], env: &Env) -> Result<(u32, u32, u32)> {
    let mut dims = [1u32; LAUNCH_DIMENSIONS];
    for (out, axis) in dims.iter_mut().zip(axes) {
        for factor in axis {
            let value = factor.eval(env)?;
            ensure!(value > 0, "launch dimensions must be positive");
            *out = out
                .checked_mul(u32::try_from(value)?)
                .context("launch dimension overflow")?;
        }
    }
    Ok((dims[0], dims[1], dims[2]))
}

impl Program {
    pub fn parse(json: &str) -> Result<Self> {
        Self::from_raw(serde_json::from_str(json)?)
    }

    fn from_raw(raw: RawPlan) -> Result<Self> {
        ensure!(
            SUPPORTED_PLAN_FORMATS.contains(&raw.format),
            "unsupported plan format {}",
            raw.format
        );
        ensure!(
            ["cuda", "cpu"].contains(&raw.backend.as_str()),
            "unsupported plan backend {}",
            raw.backend
        );
        let cpu = raw.backend == "cpu";
        ensure!(
            !cpu || raw.format >= CPU_PLAN_FORMAT,
            "a cpu plan needs format {CPU_PLAN_FORMAT}"
        );
        let symbols = raw.symbols.unwrap_or(RawSymbols {
            bindings: BTreeMap::new(),
            hints: BTreeMap::new(),
            caps: BTreeMap::new(),
        });
        let mut program = Self {
            format: raw.format,
            backend: raw.backend,
            inputs: raw.inputs,
            outputs: raw.outputs,
            buffers: raw
                .buffers
                .into_iter()
                .map(Buffer::from_raw)
                .collect::<Result<_>>()?,
            constants: raw
                .constants
                .into_iter()
                .map(|(name, value)| (name, value.0))
                .collect(),
            runtime_constants: raw
                .runtime_constants
                .iter()
                .map(|(k, v)| Ok((k.clone(), Expr::from_value(v)?)))
                .collect::<Result<_>>()?,
            launches: raw
                .launches
                .into_iter()
                .map(|l| {
                    ensure!(
                        l.cpu.is_some() == cpu,
                        "launch {} must carry a cpu section exactly when the plan's backend is cpu",
                        l.node_id
                    );
                    Launch::from_raw(l)
                })
                .collect::<Result<_>>()?,
            kernels: raw
                .kernels
                .into_iter()
                .map(|(name, k)| {
                    (
                        name,
                        Kernel {
                            binary_key: k.binary_key,
                            source: k.source,
                            dependent_launch: k.dependent_launch,
                        },
                    )
                })
                .collect(),
            weights: raw.weights.into_keys().collect(),
            paged: raw.paged,
            bindings: symbols.bindings,
            hints: symbols.hints,
            caps: symbols.caps,
            positions: HashMap::new(),
            ranged: HashMap::new(),
            roots: Vec::new(),
            slab: Vec::new(),
        };
        program.positions = (program.buffers.iter().enumerate())
            .map(|(index, buffer)| (buffer.name.clone(), index))
            .collect();
        program.ranged = program.ranged_scratch();
        program.validate()?;
        program.roots = program.alias_roots()?;
        program.slab = program.slab_groups()?;
        Ok(program)
    }

    fn validate(&self) -> Result<()> {
        let mut names = BTreeSet::new();
        for buffer in &self.buffers {
            ensure!(
                names.insert(buffer.name.as_str()),
                "duplicate buffer {}",
                buffer.name
            );
            ensure!(
                ["input", "constant", "output", "scratch"].contains(&buffer.role.as_str()),
                "invalid buffer role for {}",
                buffer.name
            );
            dtype_bytes(&buffer.dtype)?;
        }
        for name in self
            .inputs
            .iter()
            .chain(&self.outputs)
            .chain(self.constants.keys())
            .chain(self.runtime_constants.keys())
            .chain(&self.weights)
        {
            ensure!(names.contains(name.as_str()), "unknown buffer {name}");
        }
        for (list, role) in [(&self.inputs, "input"), (&self.outputs, "output")] {
            ensure!(
                list.iter().collect::<BTreeSet<_>>().len() == list.len(),
                "duplicate {role}"
            );
            for name in list {
                ensure!(
                    self.buffer(name).is_ok_and(|b| b.role == role),
                    "invalid {role} buffer {name}"
                );
            }
        }
        for (axis, (buffer, dim)) in &self.bindings {
            let b = self.buffer(buffer)?;
            ensure!(
                *dim < b.shape.len(),
                "symbolic axis {axis} reads past the rank of {buffer}"
            );
        }
        // A buffer stored over another is a scratch or output a kernel produced; what it is stored
        // over is anything but a constant, which the host uploaded to read back unchanged.
        for buffer in self.buffers.iter().filter(|b| b.alias.is_some()) {
            let alias = buffer.alias.as_deref().unwrap();
            let target = self.buffer(alias)?;
            ensure!(
                alias != buffer.name && target.role != "constant" && buffer.dtype == target.dtype,
                "{} cannot be stored over the {} buffer {alias}",
                buffer.name,
                target.role
            );
            // Two paged buffers, one stored over the other, are one set of pages: the alias shares
            // its root's table, and may view the pages at another shape as long as a page is a page.
            // A paged buffer has no bytes to store a flat one over, nor the reverse; a flat alias is
            // something a kernel produced, never an input or a constant the host would upload.
            match (self.paged.get(&buffer.name), self.paged.get(alias)) {
                (None, None) => ensure!(
                    buffer.role != "input" && buffer.role != "constant",
                    "{} cannot be stored over {alias}",
                    buffer.name
                ),
                (Some(mine), Some(theirs)) => {
                    let env = Env::new();
                    ensure!(
                        mine.page_bytes(buffer, &env)? == theirs.page_bytes(target, &env)?
                            && mine.page_count(buffer, &env)? == theirs.page_count(target, &env)?,
                        "{} is stored over {alias} but their pages differ",
                        buffer.name
                    );
                }
                _ => bail!("a paged buffer has no bytes to store {} over", buffer.name),
            }
            ensure!(
                !self
                    .launches
                    .iter()
                    .any(|l| l.zero_outputs.contains(&buffer.name)),
                "zeroing {} would erase {alias}, which it is stored over",
                buffer.name
            );
        }
        // A paged buffer is what a kernel reads or writes through a table: an input, an output or
        // a weight whose pages the host keeps, never a slab the runtime would allocate or zero.
        let tables: BTreeSet<String> = self.paged.keys().map(|n| Paging::table(n)).collect();
        for (name, paging) in &self.paged {
            let buffer = self.buffer(name)?;
            ensure!(
                ["input", "constant", "output"].contains(&buffer.role.as_str()),
                "only inputs, constants and outputs may be paged: {name}"
            );
            ensure!(
                paging.axis < buffer.shape.len() && paging.page > 0,
                "invalid paging for {name}"
            );
            // Pages are sized and counted once, at load: a shape the environment could grow
            // later would leave a table short of pages.
            ensure!(
                buffer.static_shape().is_some(),
                "paged buffer {name} must have a static shape"
            );
        }
        for launch in &self.launches {
            ensure!(
                self.kernels.contains_key(&launch.kernel),
                "unknown kernel {}",
                launch.kernel
            );
            let descriptors: BTreeSet<&str> = launch.tma.iter().map(|t| t.name.as_str()).collect();
            for name in &launch.args {
                ensure!(
                    names.contains(name.as_str())
                        || descriptors.contains(name.as_str())
                        || tables.contains(name),
                    "unknown launch buffer {name}"
                );
                ensure!(
                    !self.paged.contains_key(name),
                    "paged buffer {name} has no pointer to pass; its launch must name {}",
                    Paging::table(name)
                );
            }
            for name in launch
                .zero_outputs
                .iter()
                .chain(&launch.zero_prologues)
                .chain(&launch.writes)
            {
                ensure!(
                    names.contains(name.as_str()),
                    "unknown launch buffer {name}"
                );
            }
            for name in launch.zero_outputs.iter().chain(&launch.zero_prologues) {
                ensure!(
                    !self.paged.contains_key(name),
                    "paged buffer {name} cannot be zero-initialized per launch"
                );
            }
            for t in &launch.tma {
                ensure!(
                    names.contains(t.src_buf.as_str()),
                    "unknown TMA source {}",
                    t.src_buf
                );
                ensure!(
                    !t.box_extents.is_empty() && t.box_extents.len() <= 5,
                    "TMA rank must be 1..5"
                );
                ensure!(
                    t.box_extents.iter().all(|&b| (1..=256).contains(&b)),
                    "TMA box extents must be within 1..256"
                );
                ensure!(
                    ["NONE", "B32", "B64", "B128"].contains(&t.swizzle.as_str()),
                    "unknown TMA swizzle {}",
                    t.swizzle
                );
            }
            for (_, extent) in &launch.serial {
                ensure!(*extent >= 0, "negative serial extent");
            }
            if launch.cpu.is_some() {
                // A CPU kernel takes plain pointers and runs once per launch.
                ensure!(
                    launch.tma.is_empty() && launch.serial.is_empty(),
                    "cpu launch {} uses a CUDA-only feature",
                    launch.node_id
                );
            }
        }
        Ok(())
    }

    pub fn buffer(&self, name: &str) -> Result<&Buffer> {
        self.positions
            .get(name)
            .map(|&index| &self.buffers[index])
            .with_context(|| format!("unknown buffer {name}"))
    }

    /// Whether `name` may start from host bytes: an input or a constant.
    pub fn check_bindable(&self, name: &str) -> Result<()> {
        let role = &self.buffer(name)?.role;
        ensure!(
            role == "input" || role == "constant",
            "only inputs and constants may be bound: {name}"
        );
        Ok(())
    }

    /// The environment scratch buffer `name` is sized at: `env`, its launches' sized axis held to
    /// the last value they run at. No launch uses the buffer past it: an attention program's
    /// scores, which runs in its range of windows, need no room for the whole context.
    pub fn sizing_env<'a>(&self, name: &str, env: &'a Env) -> Cow<'a, Env> {
        match self.ranged.get(name) {
            Some((axis, last)) if env.get(axis).is_some_and(|size| size > last) => {
                let mut held = env.clone();
                held.insert(axis.clone(), *last);
                Cow::Owned(held)
            }
            _ => Cow::Borrowed(env),
        }
    }

    fn ranged_scratch(&self) -> HashMap<String, (String, i64)> {
        let mut seen: HashMap<&str, Option<(&str, i64)>> = HashMap::new();
        for launch in &self.launches {
            let range = (launch.size_range.as_ref()).map(|(axis, _, last)| (axis.as_str(), *last));
            let touched = (launch.stored().iter().map(String::as_str))
                .chain(launch.zeroed())
                .chain(launch.operands());
            for name in touched {
                let entry = seen.entry(name).or_insert(range);
                *entry = match (*entry, range) {
                    (Some((a, x)), Some((b, y))) if a == b => Some((a, x.max(y))),
                    _ => None,
                };
            }
        }
        (seen.into_iter())
            .filter(|(name, _)| {
                // Holding an axis at its range's last size bounds the shape only where each extent is a literal
                // or a plain axis; an expression over the axis (`n % 64 + 1`) may peak below that size.
                self.buffer(name).is_ok_and(|b| {
                    b.role == "scratch"
                        && b.shape
                            .iter()
                            .all(|d| matches!(d, Expr::Int(_) | Expr::Var(_)))
                })
            })
            .filter_map(|(name, range)| {
                range.map(|(axis, last)| (name.to_owned(), (axis.to_owned(), last)))
            })
            .collect()
    }

    /// The environment a program runs at when nothing binds its axes: every hint.
    pub fn default_env(&self) -> Env {
        self.hints.clone()
    }

    /// Every buffer's placement under `env`. A buffer stored over another (`Buffer::alias`) takes
    /// its root's bytes. Outside the slab a root owns one region and what is stored over it starts
    /// where it does. Scratch roots share one slab: a group is as large as its largest member, and
    /// groups whose live intervals do not overlap share bytes (largest first, deterministic). A
    /// paged buffer has no place here: it is reached through its table.
    pub fn layout(&self, env: &Env) -> Result<Layout> {
        let mut layout = Layout::default();
        for (buffer, &root) in self.buffers.iter().zip(&self.roots) {
            let root = &self.buffers[root];
            if root.role == "scratch" || self.paged.contains_key(&buffer.name) {
                continue;
            }
            let bytes = buffer.byte_len(env)?;
            let region = format!("{}:{}", root.role, root.name);
            if buffer.alias.is_none() {
                layout.regions.insert(region.clone(), bytes.max(1));
            } else {
                ensure!(
                    bytes == root.byte_len(env)?,
                    "{} is stored over {} but their sizes differ",
                    buffer.name,
                    root.name
                );
            }
            layout.buffers.insert(
                buffer.name.clone(),
                Placement {
                    region,
                    offset: 0,
                    bytes,
                    shape: buffer.resolve_shape(env)?,
                },
            );
        }
        if self.slab.is_empty() {
            return Ok(layout);
        }
        let mut sizes = vec![0; self.slab.len()];
        for (group, size) in self.slab.iter().zip(&mut sizes) {
            for &member in &group.members {
                let buffer = &self.buffers[member];
                let env = self.sizing_env(&buffer.name, env);
                let bytes = buffer.byte_len(&env)?;
                *size = (*size).max(bytes);
                layout.buffers.insert(
                    buffer.name.clone(),
                    Placement {
                        region: SCRATCH_REGION.to_owned(),
                        offset: 0,
                        bytes,
                        shape: buffer.resolve_shape(&env)?,
                    },
                );
            }
        }
        let (offsets, total) = plan_offsets(&self.slab, &sizes);
        layout
            .regions
            .insert(SCRATCH_REGION.to_owned(), total.max(1));
        for (group, offset) in self.slab.iter().zip(offsets) {
            for &member in &group.members {
                let name = &self.buffers[member].name;
                layout.buffers.get_mut(name).unwrap().offset = offset;
            }
        }
        Ok(layout)
    }

    /// The paged buffer whose pages `name` reads and writes: itself, or the one it is stored over.
    pub fn paged_root<'a>(&'a self, name: &'a str) -> &'a str {
        let mut root = name;
        while let Some(alias) = self.buffer(root).ok().and_then(|b| b.alias.as_deref()) {
            if !self.paged.contains_key(alias) {
                break;
            }
            root = alias;
        }
        root
    }

    /// Every buffer's root, as its index: the buffer whose bytes it is stored in, itself when it
    /// is no alias.
    fn alias_roots(&self) -> Result<Vec<usize>> {
        let mut roots = Vec::with_capacity(self.buffers.len());
        for (index, buffer) in self.buffers.iter().enumerate() {
            let mut root = index;
            let mut hops = 0;
            while let Some(alias) = &self.buffers[root].alias {
                root = self.positions[alias];
                hops += 1;
                ensure!(
                    hops <= self.buffers.len(),
                    "{} is stored over itself",
                    buffer.name
                );
            }
            roots.push(root);
        }
        Ok(roots)
    }

    /// The slab's groups, in the order of their roots' names: each scratch buffer with every
    /// buffer stored over it, live from the first launch that writes one of them until the last
    /// that reads one.
    fn slab_groups(&self) -> Result<Vec<SlabGroup>> {
        let root = |index: usize| self.buffers[self.roots[index]].name.as_str();
        let members: BTreeMap<&str, usize> = (0..self.buffers.len())
            .filter(|&index| self.buffers[self.roots[index]].role == "scratch")
            .map(|index| (self.buffers[index].name.as_str(), index))
            .collect();
        let intervals = self.live_intervals(&members)?;
        let stored_over: BTreeSet<&str> = members
            .values()
            .filter_map(|&index| self.buffers[index].alias.as_deref())
            .collect();
        let mut groups: BTreeMap<&str, SlabGroup> = BTreeMap::new();
        for (&name, &index) in &members {
            let root = root(index);
            let (first, last_read) = intervals[name];
            // A buffer nothing reads is live to the end when it is a program output, and to the
            // store over it when another buffer is stored over it; otherwise it is dead scratch.
            let free = match last_read {
                Some(last) => last + 1,
                None if self.outputs.iter().any(|o| o == name) => self.launches.len(),
                None if stored_over.contains(name) => first + 1,
                None => bail!("scratch buffer {name:?} has no consuming launch (dead scratch)"),
            };
            if name != root {
                // The bytes are the root's until its last reader has run: a store over it before
                // that would be read back as the root's value.
                ensure!(
                    intervals[root].1.is_none_or(|last| last <= first),
                    "{name} is stored over {root}, which a later launch reads"
                );
            }
            let group = groups.entry(root).or_insert(SlabGroup {
                members: Vec::new(),
                first,
                free,
            });
            group.members.push(index);
            group.first = group.first.min(first);
            group.free = group.free.max(free);
        }
        Ok(groups.into_values().collect())
    }

    /// Per slab member, the launch that first writes it and the last that reads it (`None` when
    /// nothing does). A launch reads the operands it does not itself store; a serial launch also
    /// reads what its own earlier steps stored, and any launch the buffers of its own it loads
    /// again (`own`). A launch's output overlaps its inputs, so an output never shares bytes with
    /// its own input unless the plan says it is stored over it.
    fn live_intervals<'a>(
        &'a self,
        members: &BTreeMap<&'a str, usize>,
    ) -> Result<BTreeMap<&'a str, (usize, Option<usize>)>> {
        let mut first_write: BTreeMap<&str, usize> = BTreeMap::new();
        let mut last_read: BTreeMap<&str, usize> = BTreeMap::new();
        for (i, launch) in self.launches.iter().enumerate() {
            let stored = launch.stored();
            for name in stored.iter().map(String::as_str).chain(launch.zeroed()) {
                if members.contains_key(name) {
                    first_write.entry(name).or_insert(i);
                }
            }
            for name in launch.operands() {
                let reads = !launch.serial.is_empty()
                    || launch.own.iter().any(|s| s == name)
                    || !stored.iter().any(|s| s == name);
                if reads && members.contains_key(name) {
                    last_read.insert(name, i);
                }
            }
        }
        let mut intervals = BTreeMap::new();
        for &name in members.keys() {
            let first = *first_write
                .get(name)
                .with_context(|| format!("scratch buffer {name:?} has no producing launch"))?;
            intervals.insert(name, (first, last_read.get(name).copied()));
        }
        Ok(intervals)
    }
}

/// Greedy-by-size slab packing: place the largest groups first, each at the lowest aligned offset
/// that collides with no already-placed group whose live interval overlaps. Returns each group's
/// offset and the slab's size.
fn plan_offsets(groups: &[SlabGroup], sizes: &[usize]) -> (Vec<usize>, usize) {
    // A stable sort: groups of one size keep the order of their roots' names.
    let mut order: Vec<usize> = (0..groups.len()).collect();
    order.sort_by_key(|&group| std::cmp::Reverse(sizes[group]));
    let mut offsets = vec![0; groups.len()];
    let mut placed: Vec<usize> = Vec::new();
    let mut total = 0;
    for group in order {
        let (size, live) = (sizes[group], &groups[group]);
        let mut occupied: Vec<(usize, usize)> = placed
            .iter()
            .filter(|&&other| live.first < groups[other].free && groups[other].first < live.free)
            .map(|&other| (offsets[other], offsets[other] + sizes[other]))
            .collect();
        occupied.sort_unstable();
        let mut off = 0;
        for (lo, hi) in occupied {
            if off + size <= lo {
                break;
            }
            if off < hi {
                off = hi.div_ceil(SLAB_ALIGN) * SLAB_ALIGN;
            }
        }
        offsets[group] = off;
        placed.push(group);
        total = total.max(off + size);
    }
    (offsets, total)
}

pub struct Artifact {
    pub program: Arc<Program>,
    /// The pack's recorded target; `None` for a program the host compiled for the live device.
    pub arch: Option<String>,
    pub bindings: BTreeMap<String, Vec<u8>>,
    /// A pack's bindings as the files that hold them, read one at a time as they upload, so a load never
    /// holds a trunk's bytes at once; the pack keeps one file for a binding two programs share.
    pub files: BTreeMap<String, PathBuf>,
    pub binaries: BTreeMap<String, PathBuf>,
}

pub(crate) fn member(root: &Path, name: &str) -> Result<PathBuf> {
    let path = root.join(name).canonicalize()?;
    ensure!(
        path.starts_with(root) && path.is_file(),
        "artifact member escapes bundle: {name}"
    );
    Ok(path)
}

impl Artifact {
    /// A program the host compiled itself: the plan's JSON form, the bound input and constant
    /// bytes, and one cubin path per kernel. Nothing is read from disk but the cubins.
    pub fn new(
        plan: &str,
        bindings: BTreeMap<String, Vec<u8>>,
        binaries: BTreeMap<String, PathBuf>,
    ) -> Result<Self> {
        Self::from_program(Arc::new(Program::parse(plan)?), bindings, binaries)
    }

    /// The same, from an already parsed program.
    pub fn from_program(
        program: Arc<Program>,
        bindings: BTreeMap<String, Vec<u8>>,
        binaries: BTreeMap<String, PathBuf>,
    ) -> Result<Self> {
        for (name, path) in &binaries {
            ensure!(
                program.kernels.contains_key(name),
                "cubin for unknown kernel {name}"
            );
            ensure!(
                path.is_file(),
                "missing cubin for kernel {name}: {}",
                path.display()
            );
        }
        for name in program.kernels.keys() {
            ensure!(binaries.contains_key(name), "no cubin for kernel {name}");
        }
        for name in bindings.keys() {
            program.check_bindable(name)?;
        }
        Ok(Self {
            program,
            arch: None,
            bindings,
            files: BTreeMap::new(),
            binaries,
        })
    }

    /// A standalone pack: every constant resolved to bytes, cubins bundled, no compiler needed.
    pub fn load(root: &Path, program: &str) -> Result<Self> {
        let root = root.canonicalize()?;
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(member(&root, "manifest.json")?)?)?;
        ensure!(
            manifest["format"] == PACK_FORMAT && manifest["standalone"] == STANDALONE_FORMAT,
            "unsupported standalone pack format"
        );
        let path = manifest["programs"][program]
            .as_str()
            .context("unknown program")?;
        let parsed = Program::parse(&std::fs::read_to_string(member(&root, path)?)?)?;
        let mut files = BTreeMap::new();
        for (name, path) in manifest["bindings"][program]
            .as_object()
            .context("missing binding index")?
        {
            parsed.check_bindable(name)?;
            files.insert(
                name.clone(),
                member(&root, path.as_str().context("invalid binding path")?)?,
            );
        }
        // A paged constant's bytes are pages of the pager, which the host binds by its page table.
        for buffer in &parsed.buffers {
            ensure!(
                buffer.role != "constant"
                    || files.contains_key(&buffer.name)
                    || parsed.paged.contains_key(&buffer.name),
                "missing constant bytes: {}",
                buffer.name
            );
        }
        let mut binaries = BTreeMap::new();
        for (name, kernel) in &parsed.kernels {
            let key = kernel.binary_key.as_deref().unwrap_or_default();
            ensure!(
                !key.is_empty() && key.bytes().all(|b| b.is_ascii_hexdigit()),
                "invalid cubin key"
            );
            binaries.insert(name.clone(), member(&root, &format!("cubin/{key}.cubin"))?);
        }
        let arch = manifest["environment"]["arch"]
            .as_str()
            .context("missing target architecture")?
            .to_owned();
        Ok(Self {
            program: Arc::new(parsed),
            arch: Some(arch),
            bindings: BTreeMap::new(),
            files,
            binaries,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn example() -> Value {
        json!({
            "format": 1, "backend": "cuda", "inputs": ["x"], "outputs": ["y"],
            "buffers": [
                {"name":"x", "shape":[4], "dtype":"f32", "role":"input"},
                {"name":"y", "shape":[4], "dtype":"f32", "role":"output"},
                {"name":"w", "shape":[1], "dtype":"f32", "role":"constant"}
            ],
            "constants": {"w": 2.0}, "runtime_constants": {}, "weights": {},
            "kernels": {"add": {"binary_key":"ab"}},
            "symbols": {"bindings":{},"hints":{},"caps":{}},
            "launches": [{"node_id":"y", "kernel":"add", "args":["x","w","y"],
                "grid":[[1],[1],[1]],"block":[[32],[1],[1]],"smem":0,
                "zero_outputs":[],"runtime_args":[],"cuda":{"tma":[]}}]
        })
    }

    #[test]
    fn plan_reads_non_finite_constants_spelled_as_strings() {
        let mut plan = example();
        plan["constants"] = json!({"w": "-inf"});
        assert_eq!(
            Program::parse(&plan.to_string()).unwrap().constants["w"],
            f64::NEG_INFINITY
        );
        plan["constants"] = json!({"w": "huge"});
        assert!(Program::parse(&plan.to_string()).is_err());
    }

    #[test]
    fn plan_parses_and_rejects_bad_references() {
        Program::parse(&example().to_string()).unwrap();
        for (pointer, value) in [
            ("/format", json!(999)),
            ("/buffers/1/name", json!("x")),
            ("/launches/0/args/0", json!("missing")),
            ("/launches/0/kernel", json!("missing")),
            ("/buffers/0/dtype", json!("void")),
            (
                "/launches/0/cuda/tma",
                json!([{"name":"d","src_buf":"nope","box_extents":[8]}]),
            ),
        ] {
            let mut bad = example();
            *bad.pointer_mut(pointer).unwrap() = value;
            assert!(
                Program::parse(&bad.to_string()).is_err(),
                "accepted {pointer}"
            );
        }
        let mut unknown = example();
        unknown["launches"][0]["unrecognized_abi"] = json!(true);
        assert!(Program::parse(&unknown.to_string()).is_err());
    }

    #[test]
    fn scratch_only_ranged_launches_use_is_sized_at_their_last_size() {
        // Two attention programs over the window `n`, sized at the whole context: the short one's
        // scores need room only for the windows it runs at.
        let launch = |id: &str, args: [&str; 2], last: i64| {
            json!({"node_id": id, "kernel": "k", "args": args, "grid": [[1], [1], [1]],
                "block": [[32], [1], [1]], "size_range": ["n", 1, last], "cuda": {"tma": []}})
        };
        let plan = json!({
            "format": 1, "backend": "cuda", "inputs": ["q"], "outputs": ["y"],
            "buffers": [
                {"name": "q", "shape": [4], "dtype": "f32", "role": "input"},
                {"name": "y", "shape": [4], "dtype": "f32", "role": "output"},
                {"name": "s", "shape": [2, "n"], "dtype": "f32", "role": "scratch"}
            ],
            "kernels": {"k": {"binary_key": "ab"}},
            "symbols": {"bindings": {}, "hints": {"n": 1024}, "caps": {}},
            "launches": [launch("s", ["q", "s"], 64), launch("y", ["s", "y"], 64)]
        });
        let program = Program::parse(&plan.to_string()).unwrap();
        let layout = program.layout(&program.default_env()).unwrap();
        assert_eq!(layout.regions[SCRATCH_REGION], 2 * 64 * 4);
        assert_eq!(layout.buffers["s"].shape, [2, 64]);
        // A launch that runs at every size sizes it at the env again.
        let mut open = plan.clone();
        open["launches"][1]
            .as_object_mut()
            .unwrap()
            .remove("size_range");
        let program = Program::parse(&open.to_string()).unwrap();
        let layout = program.layout(&program.default_env()).unwrap();
        assert_eq!(layout.regions[SCRATCH_REGION], 2 * 1024 * 4);
        // So do launches ranged over two axes.
        let mut two = plan.clone();
        two["launches"][1]["size_range"] = json!(["m", 1, 64]);
        let program = Program::parse(&two.to_string()).unwrap();
        let layout = program.layout(&program.default_env()).unwrap();
        assert_eq!(layout.regions[SCRATCH_REGION], 2 * 1024 * 4);
        // And an extent that is an expression over the axis, which may peak below the range's last size.
        let mut wrapped = plan.clone();
        wrapped["buffers"][2]["shape"] = json!([2, ["+", ["%", "n", 64], 1]]);
        let program = Program::parse(&wrapped.to_string()).unwrap();
        assert_eq!(program.sizing_env("s", &program.default_env())["n"], 1024);
    }

    /// `y = x * w` on the CPU, split over a runtime-sized axis.
    fn cpu_example() -> Value {
        json!({
            "format": 5, "backend": "cpu", "inputs": ["x"], "outputs": ["y"],
            "buffers": [
                {"name":"x", "shape":["n"], "dtype":"f32", "role":"input"},
                {"name":"y", "shape":["n"], "dtype":"f32", "role":"output"},
                {"name":"w", "shape":[1], "dtype":"f32", "role":"constant"}
            ],
            "constants": {"w": 2.0}, "runtime_constants": {}, "weights": {},
            "kernels": {"k0": {}},
            "symbols": {"bindings":{"n":["x",0]},"hints":{"n":4},"caps":{}},
            "launches": [{"node_id":"y", "kernel":"k0", "args":["x","w","y"], "writes":["y"],
                "zero_outputs":["y"], "runtime_args":["n"],
                "cpu":{"mode":"range","extent":"n","partial_floats":0,"parallel":true}}]
        })
    }

    #[test]
    fn cpu_plan_carries_a_thread_split_and_no_cuda_launch_fields() {
        let program = Program::parse(&cpu_example().to_string()).unwrap();
        let split = program.launches[0].cpu.as_ref().unwrap();
        let env: Env = [("n".to_owned(), 300)].into_iter().collect();
        assert_eq!(split.extent.eval(&env).unwrap(), 300);
        assert!(!split.reduce && split.parallel);
        assert!(program.launches[0].grid.is_empty());
        let mut reduce = cpu_example();
        reduce["launches"][0]["cpu"]["mode"] = json!("reduce");
        reduce["launches"][0]["cpu"]["partial_floats"] = json!(32);
        assert!(
            Program::parse(&reduce.to_string()).unwrap().launches[0]
                .cpu
                .as_ref()
                .unwrap()
                .reduce
        );

        let rejected = |edit: &dyn Fn(&mut Value), base: Value, reason: &str| {
            let mut plan = base;
            edit(&mut plan);
            let error = Program::parse(&plan.to_string()).unwrap_err().to_string();
            assert!(error.contains(reason), "expected {reason:?}, got {error:?}");
        };
        let cpu = cpu_example;
        rejected(
            &|p| p["backend"] = json!("metal"),
            cpu(),
            "unsupported plan backend",
        );
        rejected(&|p| p["format"] = json!(4), cpu(), "needs format 5");
        // A cpu split appears exactly when the plan's backend is cpu.
        rejected(
            &|p| p["backend"] = json!("cuda"),
            cpu(),
            "cpu section exactly",
        );
        rejected(
            &|p| drop(p["launches"][0].as_object_mut().unwrap().remove("cpu")),
            cpu(),
            "cpu section exactly",
        );
        rejected(
            &|p| p["launches"][0]["cpu"] = cpu()["launches"][0]["cpu"].clone(),
            example(),
            "cpu section exactly",
        );
        rejected(
            &|p| p["launches"][0]["cpu"]["mode"] = json!("tiled"),
            cpu(),
            "unknown cpu launch mode",
        );
        rejected(
            &|p| p["launches"][0]["cpu"]["partial_floats"] = json!(32),
            cpu(),
            "writes partials",
        );
        rejected(
            &|p| p["launches"][0]["serial"] = json!([["t", 4]]),
            cpu(),
            "CUDA-only feature",
        );
    }

    /// One step of a cache fill: `k` holds the four keys this step produces, written through
    /// the cache's page table.
    fn paged_example() -> Value {
        json!({
            "format": 1, "backend": "cuda", "inputs": ["x"], "outputs": ["k"],
            "buffers": [
                {"name":"x", "shape":[1,2,4,8], "dtype":"f32", "role":"input"},
                {"name":"k", "shape":[1,2,4,8], "dtype":"f32", "role":"output"}
            ],
            "constants": {}, "runtime_constants": {}, "weights": {},
            "paged": {"k": {"axis": 2, "page": 8}},
            "kernels": {"fill": {"binary_key":"ab"}},
            "symbols": {"bindings":{},"hints":{},"caps":{}},
            "launches": [{"node_id":"k", "kernel":"fill", "args":["x","k__pages"], "writes":["k"],
                "grid":[[1],[1],[1]],"block":[[32],[1],[1]],"smem":0,
                "zero_outputs":[],"runtime_args":[],"cuda":{"tma":[]}}]
        })
    }

    #[test]
    fn paged_buffer_is_reached_through_its_table_and_has_no_place_in_the_layout() {
        let program = Program::parse(&paged_example().to_string()).unwrap();
        let layout = program.layout(&Env::new()).unwrap();
        assert!(!layout.regions.contains_key("output:k") && !layout.buffers.contains_key("k"));
        assert_eq!(layout.buffers["x"].bytes, 256);
        // One page is the buffer's shape with the paged axis cut to the page size.
        let paging = &program.paged["k"];
        let k = program.buffer("k").unwrap();
        assert_eq!(paging.geometry(k, &Env::new()).unwrap(), (2, 4, 32));
        assert_eq!(paging.page_bytes(k, &Env::new()).unwrap(), 2 * 8 * 8 * 4);
        assert_eq!(paging.page_count(k, &Env::new()).unwrap(), 1);
        assert_eq!(Paging::table("k"), "k__pages");
    }

    fn aliased_example() -> Value {
        // k0: s = f(x); k1: y stored over x at idx; k2: t stored over s at idx; k2's t is the output.
        json!({
            "format": 1, "backend": "cuda", "inputs": ["x", "idx"], "outputs": ["y", "t"],
            "buffers": [
                {"name":"x", "shape":[8, 4], "dtype":"f32", "role":"input"},
                {"name":"idx", "shape":[3], "dtype":"i64", "role":"input"},
                {"name":"s", "shape":[8, 4], "dtype":"f32", "role":"scratch"},
                {"name":"y", "shape":[8, 4], "dtype":"f32", "role":"output", "alias":"x"},
                {"name":"t", "shape":[8, 4], "dtype":"f32", "role":"output", "alias":"s"}
            ],
            "constants": {}, "runtime_constants": {}, "weights": {},
            "kernels": {"k": {"binary_key":"k"}},
            "symbols": {"bindings":{},"hints":{},"caps":{}},
            "launches": [
                {"node_id":"s", "kernel":"k", "args":["x","s"], "grid":[[1],[1],[1]],"block":[[32],[1],[1]],"smem":0,
                 "zero_outputs":[],"runtime_args":[],"cuda":{"tma":[]}},
                {"node_id":"y", "kernel":"k", "args":["idx","y"], "grid":[[1],[1],[1]],"block":[[32],[1],[1]],"smem":0,
                 "zero_outputs":[],"runtime_args":[],"cuda":{"tma":[]}},
                {"node_id":"t", "kernel":"k", "args":["idx","t"], "grid":[[1],[1],[1]],"block":[[32],[1],[1]],"smem":0,
                 "zero_outputs":[],"runtime_args":[],"cuda":{"tma":[]}}
            ]
        })
    }

    #[test]
    fn a_buffer_stored_over_another_takes_its_bytes() {
        let program = Program::parse(&aliased_example().to_string()).unwrap();
        let layout = program.layout(&Env::new()).unwrap();
        // Over an input: the input's region, no region of its own.
        assert_eq!(layout.buffers["y"].region, "input:x");
        assert!(!layout.regions.contains_key("output:y"));
        // Over a scratch buffer: the slab, at the same offset, one interval for both.
        assert_eq!(layout.buffers["t"].region, SCRATCH_REGION);
        assert_eq!(layout.buffers["t"].offset, layout.buffers["s"].offset);
        assert_eq!(layout.regions[SCRATCH_REGION], 8 * 4 * 4);
    }

    #[test]
    fn storing_over_a_buffer_something_still_reads_is_refused() {
        let mut plan = aliased_example();
        // A launch after the store over `s` reads `s`.
        plan["launches"]
            .as_array_mut()
            .unwrap()
            .push(json!({"node_id":"u", "kernel":"k", "args":["s","y"], "grid":[[1],[1],[1]],"block":[[32],[1],[1]],
                "smem":0, "zero_outputs":[],"runtime_args":[],"cuda":{"tma":[]}}));
        assert!(Program::parse(&plan.to_string()).is_err());
        for (pointer, value) in [
            ("/buffers/3/alias", json!("y")),
            ("/buffers/3/alias", json!("idx")),
            ("/buffers/3/alias", json!("missing")),
            ("/launches/1/zero_outputs", json!(["y"])),
        ] {
            let mut bad = aliased_example();
            *bad.pointer_mut(pointer).unwrap() = value;
            assert!(
                Program::parse(&bad.to_string()).is_err(),
                "accepted {pointer}"
            );
        }
    }

    #[test]
    fn a_paged_weight_is_reached_through_its_table_and_a_paged_scratch_is_refused() {
        let mut plan = paged_example();
        plan["inputs"] = json!([]);
        plan["buffers"][0]["role"] = json!("constant");
        plan["paged"]["x"] = json!({"axis": 0, "page": 1, "slots": 0});
        plan["launches"][0]["args"][0] = json!("x__pages");
        let program = Program::parse(&plan.to_string()).unwrap();
        assert!(
            !program
                .layout(&Env::new())
                .unwrap()
                .regions
                .contains_key("constant:x")
        );
        plan["buffers"][0]["role"] = json!("scratch");
        assert!(Program::parse(&plan.to_string()).is_err());
    }

    #[test]
    fn paging_rejects_geometry_and_arguments_it_cannot_honor() {
        for (pointer, value) in [
            // The launch must name the table; the buffer itself has no pointer to pass.
            ("/launches/0/args/1", json!("k")),
            // Zeroing a paged buffer would memset a slab that does not exist.
            ("/launches/0/zero_outputs", json!(["k"])),
            // The axis must exist and a page must hold something.
            ("/paged/k/axis", json!(9)),
            ("/paged/k/page", json!(0)),
            // Only what a kernel reads or writes can be paged.
            ("/paged", json!({"missing": {"axis": 0, "page": 1}})),
            // Pages are counted at load, so the shape cannot follow a symbol.
            ("/buffers/1/shape/2", json!("n")),
        ] {
            let mut bad = paged_example();
            *bad.pointer_mut(pointer).unwrap() = value;
            assert!(
                Program::parse(&bad.to_string()).is_err(),
                "accepted {pointer}"
            );
        }
    }

    #[test]
    fn expressions_follow_python_integer_semantics() {
        let env: Env = [("n".to_owned(), 70)].into_iter().collect();
        let ceil = Expr::from_value(&json!(["//", ["+", "n", 63], 64])).unwrap();
        assert_eq!(ceil.eval(&env).unwrap(), 2);
        assert_eq!(
            Expr::from_value(&json!(["//", -7, 2]))
                .unwrap()
                .eval(&env)
                .unwrap(),
            -4
        );
        assert_eq!(
            Expr::from_value(&json!(["%", -7, 4]))
                .unwrap()
                .eval(&env)
                .unwrap(),
            1
        );
        assert!(Expr::from_value(&json!("m")).unwrap().eval(&env).is_err());
        assert!(Expr::from_value(&json!(["^", 1, 2])).is_err());
        assert_eq!(
            dimensions(
                &[
                    vec![ceil.clone(), Expr::Int(3)],
                    vec![Expr::Int(4)],
                    vec![Expr::Int(1)]
                ],
                &env
            )
            .unwrap(),
            (6, 4, 1)
        );
        assert!(
            dimensions(
                &[vec![Expr::Int(0)], vec![Expr::Int(1)], vec![Expr::Int(1)]],
                &env
            )
            .is_err()
        );
    }

    #[test]
    fn buffer_size_checks_dtype_shape_and_overflow() {
        let mut buffer = Buffer {
            name: "x".into(),
            shape: vec![Expr::Int(2), Expr::Int(3)],
            dtype: "f16".into(),
            role: "input".into(),
            alias: None,
        };
        assert_eq!(buffer.byte_len(&Env::new()).unwrap(), 12);
        buffer.shape = vec![Expr::Int(i64::MAX), Expr::Int(i64::MAX)];
        assert!(buffer.byte_len(&Env::new()).is_err());
        buffer.shape = vec![Expr::Var("n".into())];
        assert!(buffer.is_symbolic() && buffer.static_shape().is_none());
    }

    #[test]
    fn scratch_buffers_share_the_slab_by_liveness() {
        // a -> t1 -> t2 -> t3 -> y. t1 is live through the launch that reads it to produce t2,
        // so t2 cannot alias it (an output never aliases its own input); t3 is born after t1
        // died and reuses t1's bytes.
        let plan = json!({
            "format": 1, "backend": "cuda", "inputs": ["a"], "outputs": ["y"],
            "buffers": [
                {"name":"a", "shape":[1024], "dtype":"f32", "role":"input"},
                {"name":"t1", "shape":[1024], "dtype":"f32", "role":"scratch"},
                {"name":"t2", "shape":[1024], "dtype":"f32", "role":"scratch"},
                {"name":"t3", "shape":[1024], "dtype":"f32", "role":"scratch"},
                {"name":"y", "shape":[1024], "dtype":"f32", "role":"output"}
            ],
            "constants": {}, "runtime_constants": {}, "weights": {},
            "kernels": {"k": {"source": "..."}},
            "launches": [
                {"node_id":"t1","kernel":"k","args":["a","t1"],"grid":[[1],[1],[1]],"block":[[32],[1],[1]],"smem":0},
                {"node_id":"t2","kernel":"k","args":["t1","t2"],"grid":[[1],[1],[1]],"block":[[32],[1],[1]],"smem":0},
                {"node_id":"t3","kernel":"k","args":["t2","t3"],"grid":[[1],[1],[1]],"block":[[32],[1],[1]],"smem":0},
                {"node_id":"y","kernel":"k","args":["t3","y"],"grid":[[1],[1],[1]],"block":[[32],[1],[1]],"smem":0}
            ]
        });
        let program = Program::parse(&plan.to_string()).unwrap();
        let layout = program.layout(&Env::new()).unwrap();
        assert_eq!(layout.regions[SCRATCH_REGION], 8192);
        assert_ne!(layout.buffers["t1"].offset, layout.buffers["t2"].offset);
        assert_eq!(layout.buffers["t3"].offset, layout.buffers["t1"].offset);
        assert_eq!(layout.buffers["y"].region, "output:y");
        // A scratch buffer nobody reads is a lowering-contract violation, not a free slot.
        let mut dead = plan.clone();
        dead["launches"][3]["args"] = json!(["t2", "y"]);
        assert!(Program::parse(&dead.to_string()).is_err());
    }

    #[test]
    fn symbolic_layout_follows_the_environment() {
        let plan = json!({
            "format": 1, "backend": "cuda", "inputs": ["x"], "outputs": ["y"],
            "buffers": [
                {"name":"x", "shape":[1, "n", 8], "dtype":"f16", "role":"input"},
                {"name":"y", "shape":[1, "n", 8], "dtype":"f16", "role":"output"}
            ],
            "constants": {}, "runtime_constants": {}, "weights": {},
            "kernels": {"k": {"source": "..."}},
            "symbols": {"bindings": {"n": ["x", 1]}, "hints": {"n": 32}, "caps": {}},
            "launches": [
                {"node_id":"y","kernel":"k","args":["x","y"],"grid":[[["//", ["+", "n", 15], 16]],[1],[1]],
                 "block":[[16],[1],[1]],"smem":0,"runtime_args":["n"]}
            ]
        });
        let program = Program::parse(&plan.to_string()).unwrap();
        let env: Env = [("n".to_owned(), 5)].into_iter().collect();
        let layout = program.layout(&env).unwrap();
        assert_eq!(layout.buffers["x"].bytes, 80);
        assert_eq!(layout.buffers["x"].shape, vec![1, 5, 8]);
        assert_eq!(
            program.layout(&program.default_env()).unwrap().buffers["x"].bytes,
            512
        );
        assert!(program.layout(&Env::new()).is_err());
    }

    #[test]
    fn artifact_resolves_only_bundled_members() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root =
            std::env::temp_dir().join(format!("emmy-artifact-{}-{nonce}", std::process::id()));
        std::fs::create_dir_all(root.join("cubin")).unwrap();
        std::fs::write(
            root.join("plan.json"),
            serde_json::to_vec(&example()).unwrap(),
        )
        .unwrap();
        std::fs::write(root.join("w.bin"), 2.0f32.to_le_bytes()).unwrap();
        std::fs::write(root.join("cubin/ab.cubin"), b"compiler binary").unwrap();
        let mut manifest = json!({"format":1,"standalone":1,"environment":{"arch":"sm_89"},
            "programs":{"p":"plan.json"},"bindings":{"p":{"w":"w.bin"}}});
        std::fs::write(
            root.join("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        // A pack's binding is the file that holds it, read as it uploads.
        let artifact = Artifact::load(&root, "p").unwrap();
        assert!(artifact.bindings.is_empty());
        assert_eq!(
            artifact.files["w"],
            root.join("w.bin").canonicalize().unwrap()
        );
        assert!(Artifact::load(&root, "missing").is_err());
        manifest["bindings"]["p"] = json!({});
        std::fs::write(
            root.join("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        assert!(
            Artifact::load(&root, "p").is_err(),
            "a pack must bind every constant"
        );
        manifest["bindings"]["p"] = json!({"w": "w.bin"});
        manifest["programs"]["p"] = json!("/etc/passwd");
        std::fs::write(
            root.join("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        assert!(Artifact::load(&root, "p").is_err());
        std::fs::remove_dir_all(root).unwrap();
    }
}
