//! Cached generation over a compiler-prepared token-step program. The step computes the logits
//! and the greedy token on the device; sampling at positive temperature happens here, on the
//! host, so nothing the device runs is hand-written. The prompt stays on the host: each step
//! uploads the tokens it embeds. A pack with a drafter also holds a verify program, which at
//! temperature zero checks the last step's drafts and drafts the next ones, deciding on the device
//! which drafts stand. What is one per pack — the programs, the pager, the request memory — is the
//! [`Generator`]; what is one per request — its region of the request memory, its current state
//! block, its position and prompt — is a [`Request`] the host hands to each step.

use crate::{
    artifact::{Artifact, Env, Paging, Program, member},
    cuda::{Device, DeviceMemory, Executor, HostMemory},
    memory::{Layout, Region, RequestMemory},
    pager::Pager,
    vision::{Image, Rows, STEP_INPUTS, Tower, Vision},
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

const GENERATION_FORMAT: u32 = 19;
const DEFAULT_TEMPERATURE: f64 = 0.0;
const DEFAULT_TOP_P: f64 = 1.0;
const DEFAULT_SEED: u64 = 0;
const TOKEN_BYTES: usize = size_of::<i64>();
/// The longest context a pack may declare: the window of the checkpoints native serves.
const MAX_CONTEXT: usize = 262_144;
/// The symbolic axis attention reads the cache to: the leading positions a step attends over.
const WINDOW: &str = "cache_tokens";
/// The window grows in steps of this many positions, so a request captures a graph per step.
const WINDOW_STEP: usize = 4096;
const PROGRAM: &str = "decode";
const LOGIT_BYTES: usize = size_of::<f32>();
/// The token after a chunk's row past the prompt, which its drafter pass embeds: the chunk's own
/// greedy pick, which its program puts in place of this.
const CHUNK_PICK: i64 = -1;
/// Where a paged buffer's pages live: the resident ones in device memory, the rest in pinned host
/// memory.
type Homes = (DeviceMemory, HostMemory);
/// The bytes of a page table's entry: one page's address.
const ENTRY_BYTES: usize = size_of::<u64>();

/// The nucleus of `logits`: the tokens of the smallest prefix of the descending-logit order (ties
/// by ascending id) reaching top-p, each with its positive f64 weight at the sampling temperature,
/// in id order, and their weights' sum.
fn nucleus(logits: &[f32], sampling: &Sampling) -> (Vec<(usize, f64)>, f64) {
    let maximum = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = logits
        .iter()
        .map(|&value| ((f64::from(value) - f64::from(maximum)) / sampling.temperature).exp())
        .collect();
    if sampling.top_p == 1.0 {
        // Every positive weight is kept, in the id order the tokens already have.
        let kept: Vec<(usize, f64)> = weights
            .into_iter()
            .enumerate()
            .filter(|&(_, weight)| weight > 0.0)
            .collect();
        let mass = kept.iter().map(|&(_, weight)| weight).sum();
        return (kept, mass);
    }
    let target_mass = sampling.top_p * weights.iter().sum::<f64>();
    // Signed zeros compare equal, and every logit is finite, so the order is total.
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .expect("finite logits")
            .then(a.cmp(&b))
    });
    let mut kept = Vec::with_capacity(logits.len());
    let mut mass = 0.0;
    for &token in &order {
        // Weights descend with the logits, so the first underflow ends the positive ones.
        if weights[token] == 0.0 {
            break;
        }
        kept.push((token, weights[token]));
        mass += weights[token];
        if mass >= target_mass {
            break;
        }
    }
    kept.sort_unstable_by_key(|&(token, _)| token);
    (kept, mass)
}

/// A uniform draw in [0, 1) from the SplitMix64 counter of `seed` and `index`.
fn uniform(seed: u64, index: u64) -> f64 {
    let mut random = seed.wrapping_add(0x9e37_79b9_7f4a_7c15u64.wrapping_mul(index));
    random = (random ^ (random >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    random = (random ^ (random >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    random ^= random >> 31;
    (random >> 11) as f64 * 2f64.powi(-53)
}

/// The token one decode step selects from its FP32 logits at positive temperature: a draw over
/// the nucleus in id order against the request seed and the generated-token `index`, so captured
/// and uncaptured steps select the same token for the same logits. Greedy selection is the decode
/// program's own output. A nonfinite logit fails the request.
fn sample(logits: &[f32], sampling: &Sampling, index: u64) -> Result<i64> {
    ensure!(
        logits.iter().all(|value| value.is_finite()),
        "nonfinite logit"
    );
    let (kept, mass) = nucleus(logits, sampling);
    let target = uniform(sampling.seed, index) * mass;
    let (mut cumulative, mut last) = (0.0, None);
    for (token, weight) in kept {
        last = Some(token as i64);
        cumulative += weight;
        if target < cumulative {
            return Ok(token as i64);
        }
    }
    // Rounding at the final cumulative boundary.
    last.context("no token carries weight")
}

/// Request-local sampling controls. Temperature zero selects greedy decoding.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Sampling {
    pub temperature: f64,
    pub top_p: f64,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: DEFAULT_TEMPERATURE,
            top_p: DEFAULT_TOP_P,
            seed: DEFAULT_SEED,
        }
    }
}

impl Sampling {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.temperature.is_finite() && self.temperature >= 0.0,
            "temperature must be finite and nonnegative"
        );
        ensure!(
            self.top_p.is_finite() && self.top_p > 0.0 && self.top_p <= 1.0,
            "top_p must be in (0, 1]"
        );
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub version: u32,
    pub context_length: usize,
    pub vocab_size: usize,
    /// The prefill chunk widths, widest first; a chunk is taken at the widest that fits
    /// (`chunk_fits`), so a prompt's tail runs at a narrower one before it runs a token at a time.
    pub prefill_sizes: Vec<usize>,
    pub eos_ids: Vec<i64>,
    /// The request memory: the cache buffers, which every program reaches at a request's region,
    /// and each Gated DeltaNet state buffer with the buffer its next value is written into, which
    /// a step reads from the request's current block and writes into the blocks after it.
    pub cache: Vec<String>,
    pub state: BTreeMap<String, String>,
    /// A pack that answers images: its vision tower (`vision.rs`).
    #[serde(default)]
    pub vision: Option<Vision>,
    /// The tokens the verify program drafts a step; zero for a pack without one.
    pub drafts: usize,
    /// The batched steps' widths, narrowest first: a step of several requests runs at the narrowest
    /// that holds them, one row a request, the rows past them padding. In a pack with a verify
    /// program they are batched verify steps, each request's `drafts + 1` rows.
    pub batch_sizes: Vec<usize>,
}

/// Whether the prefill program may take the chunk at `position` of a request whose region holds
/// `capacity` positions. A chunk's head reads its last row, so the chunk whose last row is the
/// prompt's last token gives the first generated token. A chunk's rows past the prompt embed a
/// padding token and write cache rows the decode step overwrites, so it is taken wherever the
/// whole chunk fits the region, and the prompt's last token then stays for decode. Carried state
/// has no such repair: a row past the prompt would be folded into the request, so then every row
/// of the chunk must be a prompt token.
fn chunk_fits(
    position: usize,
    prompt_length: usize,
    prefill_size: usize,
    capacity: usize,
    carried: bool,
) -> bool {
    position + 1 < prompt_length
        && position + prefill_size <= capacity
        && (!carried || position + prefill_size <= prompt_length)
}

/// The positions a verify step at `position` reaches: the target's rows, the token it continues
/// from and the `drafts` drafts, and the drafter's later steps, each one past the last accepted
/// row, up to one row short of twice the drafts past `position`.
fn verify_reach(drafts: usize) -> usize {
    2 * drafts
}

/// The static shape of step input `name` in a program of `rows` rows: the position is one
/// word, an M-RoPE position three a row, every other input one a row.
fn input_shape(name: &str, rows: i64) -> Vec<i64> {
    match name {
        "position" => vec![1],
        "mrope" => vec![rows, 3],
        _ => vec![rows],
    }
}

impl Config {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.version == GENERATION_FORMAT,
            "unsupported generation format"
        );
        ensure!(
            (1..=MAX_CONTEXT).contains(&self.context_length),
            "unsupported context length"
        );
        ensure!(
            self.prefill_sizes
                .iter()
                .all(|&size| (2..=self.context_length).contains(&size))
                && self.prefill_sizes.windows(2).all(|pair| pair[0] > pair[1]),
            "invalid prefill sizes"
        );
        ensure!(
            self.vocab_size > 0 && self.vocab_size <= i64::MAX as usize,
            "invalid vocabulary size"
        );
        ensure!(
            self.eos_ids
                .iter()
                .all(|&id| id >= 0 && (id as usize) < self.vocab_size),
            "invalid EOS token"
        );
        let mut names = BTreeSet::new();
        ensure!(
            self.memory().all(|name| names.insert(name)),
            "a buffer of the request memory is named twice"
        );
        ensure!(
            verify_reach(self.drafts) < self.context_length,
            "invalid draft count"
        );
        ensure!(
            self.batch_sizes.first().is_none_or(|&size| size > 1)
                && self.batch_sizes.windows(2).all(|pair| pair[0] < pair[1]),
            "invalid batch sizes"
        );
        Ok(())
    }

    /// Every buffer of the request memory: the cache, the state and the buffers its next values
    /// are written into.
    fn memory(&self) -> impl Iterator<Item = &String> {
        self.cache
            .iter()
            .chain(self.state.iter().flat_map(|(state, next)| [state, next]))
    }

    fn validate_prompt(&self, prompt: &[i64]) -> Result<()> {
        ensure!(
            !prompt.is_empty() && prompt.len() <= self.context_length,
            "prompt outside context capacity"
        );
        ensure!(
            prompt
                .iter()
                .all(|&id| id >= 0 && (id as usize) < self.vocab_size),
            "token outside vocabulary"
        );
        Ok(())
    }

    /// The decode and prefill programs' step inputs: the position, the tokens they embed, in a
    /// pack with a drafter the token after each of them, which the drafter embeds as it writes its
    /// cache, and in a pack with a tower each row's M-RoPE position and image row.
    fn inputs(&self) -> Vec<&'static str> {
        let next = (self.drafts > 0).then_some("next_tokens");
        ["position", "tokens"]
            .into_iter()
            .chain(next)
            .chain(self.vision.iter().flat_map(|_| STEP_INPUTS))
            .collect()
    }
}

/// How much device memory the request memory takes. It is allocated at load, after the programs.
#[derive(Clone, Copy, Debug)]
pub enum Memory {
    /// One region of the whole context with a drafting request's blocks: what one request at a
    /// time needs, and today's footprint.
    Request,
    /// This many bytes.
    Bytes(usize),
    /// What this fraction of the device's memory leaves once the programs are loaded, as vLLM's
    /// `--gpu-memory-utilization` means it.
    Utilization(f64),
}

/// The program the last step's tokens came from, whose rows of logits are theirs.
#[derive(Clone, Copy)]
enum Last {
    Decode,
    /// The prefill program at this index, whose chunk ended the prompt.
    Chunk(usize),
    /// The verify program, with the rows of the tokens it generated.
    Verify(usize),
    /// The batched program at this index, the request's first row of it and the rows of the
    /// tokens it generated: one in a batched decode step, a verify step's picks through its last
    /// accepted row, and one for a row inside its prompt.
    Batch {
        index: usize,
        row: usize,
        rows: usize,
    },
}

/// What is one per request: its region of the request memory and the block of it that holds its
/// current state, its prompt, position and sampling, and what its last step left.
pub struct Request {
    region: Region,
    current: usize,
    sampling: Sampling,
    position: usize,
    prompt: Vec<i64>,
    // The token the last decode step selected, which the next one embeds.
    selected: i64,
    // The drafts the last verify step made for the next one; zeros before the first, which may
    // match by chance, and a draft the target confirms is its greedy token whatever drafted it.
    drafts: Vec<i64>,
    last: Last,
    // A pack with a tower: each row's M-RoPE position and image row, which every step uploads.
    rows: Option<Rows>,
    stopped: bool,
}

impl Request {
    pub fn position(&self) -> usize {
        self.position
    }

    /// The positions its region holds: no step writes or reads past them.
    fn capacity(&self) -> usize {
        self.region.positions
    }
}

pub struct Generator {
    // The borrowers drop before the decode executor that owns the shared allocations, and all
    // before the pager's tables and slots and the pages they point at, and the request memory.
    tower: Option<Tower>,
    // The region of the request whose image the tower's rows hold: one at a time.
    image: Option<usize>,
    // The prefill chunk programs, widest first, each with its rows and its tables.
    prefill: Vec<(usize, Executor, Tables)>,
    verify: Option<(Executor, Tables)>,
    // The batched programs, narrowest first, each with the requests it holds and its tables: the
    // batched verify programs in a generator that drafts, else the batched decode programs.
    batches: Vec<(usize, Executor, Tables)>,
    // The reserved region and block a batched step's padded rows read and write, which nothing reads
    // back: one block, and one position, or a verify step's reach.
    padding: Option<Request>,
    executor: Executor,
    tables: Tables,
    memory: RequestMemory,
    _pager: Pager,
    _homes: Vec<Homes>,
    config: Config,
}

/// The cache positions a step of `rows` rows at `position` attends over: every position it reads,
/// in steps of [`WINDOW_STEP`] up to the context.
fn window(position: usize, rows: usize, context: usize) -> i64 {
    (position + rows).next_multiple_of(WINDOW_STEP).min(context) as i64
}

/// Point `executor`'s attention at its [`window`]; a program with no attention has none. Each
/// window replays its own graph, so the env moves only when the window grows.
fn set_window(executor: &mut Executor, position: usize, rows: usize, context: usize) -> Result<()> {
    let window = window(position, rows, context);
    match executor.env().get(WINDOW) {
        Some(&current) if current != window => {
            executor.set_env(Env::from([(WINDOW.to_owned(), window)]))
        }
        _ => Ok(()),
    }
}

/// Check that `artifact` has the step buffer `name` with this dtype, role and static shape.
fn check_buffer(
    artifact: &Artifact,
    name: &str,
    dtype: &str,
    role: &str,
    shape: &[i64],
) -> Result<()> {
    let buffer = artifact
        .program
        .buffer(name)
        .with_context(|| format!("missing generation buffer {name}"))?;
    ensure!(
        buffer.dtype == dtype
            && buffer.role == role
            && buffer.static_shape().as_deref() == Some(shape),
        "invalid generation buffer {name}"
    );
    Ok(())
}

/// Check that `artifact` is a token-step program over `inputs` of `rows` rows writing the logits
/// and greedy token of `logit_rows` rows, then the single-token outputs `extra`, and nothing else.
fn check_interface(
    artifact: &Artifact,
    inputs: &[&str],
    rows: i64,
    logit_rows: i64,
    vocab: i64,
    extra: &[String],
) -> Result<()> {
    for name in inputs {
        check_buffer(artifact, name, "i64", "input", &input_shape(name, rows))?;
    }
    check_buffer(artifact, "logits", "f32", "output", &[logit_rows, vocab])?;
    check_buffer(artifact, "token", "i64", "output", &[logit_rows])?;
    for name in extra {
        check_buffer(artifact, name, "i64", "output", &[1])?;
    }
    let outputs = ["logits", "token"]
        .into_iter()
        .map(str::to_owned)
        .chain(extra.iter().cloned());
    ensure!(
        artifact.program.inputs == inputs && artifact.program.outputs.iter().cloned().eq(outputs),
        "invalid generation interface"
    );
    Ok(())
}

/// Read the pages of `owner`'s paged buffer `name` from the pack where the manifest `entry` puts
/// them, the resident ones into device memory and the rest into pinned host memory, and declare
/// them with `pager`. The two homes live as long as the pager.
fn declare_pages(
    device: &Device,
    root: &Path,
    name: &str,
    entry: &serde_json::Value,
    owner: &Artifact,
    pager: &mut Pager,
) -> Result<Homes> {
    let (buffer, paging) = (owner.program.buffer(name)?, &owner.program.paged[name]);
    let env = owner.program.default_env();
    ensure!(
        paging.geometry(buffer, &env)?.0 == 1,
        "{name} is not paged along its leading axis, so its bytes are not page after page"
    );
    let (pages, page_bytes) = (
        paging.page_count(buffer, &env)?,
        paging.page_bytes(buffer, &env)?,
    );
    let slots = paging
        .slots
        .with_context(|| format!("{name} has pages but no device slots"))?;
    let resident = entry["resident"]
        .as_u64()
        .with_context(|| format!("{name} has no resident page count"))? as usize;
    ensure!(
        resident <= pages,
        "{name} has {resident} resident pages of {pages}"
    );
    let path = member(root, entry["path"].as_str().context("invalid page path")?)?;
    let mut file = std::fs::File::open(&path)?;
    ensure!(
        file.metadata()?.len() == (pages * page_bytes) as u64,
        "{} does not hold {pages} pages of {page_bytes} bytes",
        path.display()
    );
    let on_device = DeviceMemory::read(device, &mut file, resident * page_bytes)?;
    let home = HostMemory::read(device, &mut file, (pages - resident) * page_bytes)?;
    pager.declare(
        device,
        name,
        (on_device.ptr(), home.device_ptr()?),
        (pages, page_bytes, slots, resident),
    )?;
    Ok((on_device, home))
}

/// Load the pack's prefill programs, widest first as `config` lists them, and check each one's
/// interface: a step over a chunk of that many prompt rows writing the logits and greedy token of
/// its last row.
fn load_prefill(root: &Path, config: &Config, vocab: i64) -> Result<Vec<(usize, Artifact)>> {
    let inputs = config.inputs();
    config
        .prefill_sizes
        .iter()
        .map(|&size| {
            let prefill = Artifact::load(root, &format!("prefill{size}"))?;
            check_interface(&prefill, &inputs, size as i64, 1, vocab, &[])?;
            Ok((size, prefill))
        })
        .collect()
}

/// The request memory's layout, read off decode's buffers: each cache buffer, paged along its
/// positions and read where the host points it, with the bytes a position takes; each state
/// buffer, one row paged by the row, with its bytes. Every program that reaches a buffer of the
/// request memory pages it so (`Tables::bind`).
fn layout(decode: &Artifact, config: &Config) -> Result<Layout> {
    let program = &decode.program;
    let env = program.default_env();
    let mut layout = Layout::default();
    for name in &config.cache {
        let (_, (_, positions, bytes)) = paging_of(program, name, &env)?;
        ensure!(
            positions == config.context_length,
            "cache buffer {name} does not hold the context"
        );
        layout.cache.push((name.clone(), bytes));
    }
    for (state, next) in &config.state {
        let (paging, (_, rows, bytes)) = paging_of(program, state, &env)?;
        ensure!(
            paging.page == 1 && rows == 1,
            "state buffer {state} is not one row a block"
        );
        let (paging, (_, _, row)) = paging_of(program, next, &env)?;
        ensure!(
            paging.page == 1 && row == bytes,
            "{next} does not take {state}'s next value a row a block"
        );
        layout.state.push((state.clone(), bytes));
    }
    Ok(layout)
}

/// A paged buffer's paging and its geometry under `env`.
fn paging_of<'a>(
    program: &'a Program,
    name: &str,
    env: &Env,
) -> Result<(&'a Paging, (usize, usize, usize))> {
    let paging = program
        .paged
        .get(name)
        .with_context(|| format!("{name} of the request memory is not paged"))?;
    ensure!(
        paging.axis == 0 && paging.slots == Some(0),
        "{name} of the request memory is not paged along its leading axis, in place"
    );
    Ok((paging, paging.geometry(program.buffer(name)?, env)?))
}

/// What a program's table of a request-memory buffer points at.
enum Entry {
    /// A cache buffer's pages, each `page_bytes` past the one before from the buffer's start in
    /// the request's region; a batched program's, one page a row, at each row's request's.
    Cache {
        name: String,
        pages: usize,
        page_bytes: usize,
    },
    /// A state buffer, read from the current block of each row's request.
    State(String),
    /// The buffer `state`'s next value is written into, `rows` rows: the blocks after the current
    /// one, a row each; a batched program's, each row's request's next block, and a batched verify
    /// program's, each request's rows' blocks, the requests' first rows first.
    Next { state: String, rows: usize },
}

/// One program's page tables of the request memory, in one allocation the host rewrites before
/// each step from its requests' regions and current blocks: one request, or one a row of a
/// batched program. The kernels and a captured graph hold only the tables' addresses, so nothing
/// they hold changes with the requests.
struct Tables {
    memory: Option<DeviceMemory>,
    entries: Vec<Entry>,
    requests: usize,
}

impl Tables {
    /// Bind every buffer of the request memory `executor`'s program reaches to its part of one
    /// table allocation, for `requests` requests: one, or a batched program's rows.
    fn bind(
        device: &Device,
        executor: &mut Executor,
        config: &Config,
        requests: usize,
    ) -> Result<Self> {
        let program = executor.program();
        let env = program.default_env();
        let mut entries = Vec::new();
        for name in config
            .cache
            .iter()
            .filter(|n| program.paged.contains_key(*n))
        {
            let (paging, _) = paging_of(program, name, &env)?;
            let buffer = program.buffer(name)?;
            let pages = paging.page_count(buffer, &env)?;
            ensure!(
                requests == 1 || pages == requests,
                "a batched program reads cache buffer {name} in {pages} pages, not one a row"
            );
            entries.push(Entry::Cache {
                name: name.clone(),
                pages,
                page_bytes: paging.page_bytes(buffer, &env)?,
            });
        }
        for (state, next) in &config.state {
            if program.paged.contains_key(state) {
                let (_, (_, rows, _)) = paging_of(program, state, &env)?;
                ensure!(
                    rows == requests,
                    "{state} holds {rows} rows, not one a request"
                );
                entries.push(Entry::State(state.clone()));
            }
            if program.paged.contains_key(next) {
                let (_, (_, rows, _)) = paging_of(program, next, &env)?;
                ensure!(
                    rows % requests == 0,
                    "{next} holds {rows} rows, not as many a request"
                );
                let state = state.clone();
                entries.push(Entry::Next { state, rows });
            }
        }
        let names: Vec<(String, usize)> = entries
            .iter()
            .map(|entry| match entry {
                Entry::Cache { name, pages, .. } => (name.clone(), *pages),
                Entry::State(name) => (name.clone(), requests),
                Entry::Next { state, rows } => (config.state[state].clone(), *rows),
            })
            .collect();
        let count: usize = names.iter().map(|(_, n)| n).sum();
        let memory = (count > 0)
            .then(|| DeviceMemory::zeroed(device, count * ENTRY_BYTES))
            .transpose()?;
        let mut at = 0;
        for (name, n) in names {
            let ptr = memory.as_ref().map_or(0, DeviceMemory::ptr) + (at * ENTRY_BYTES) as u64;
            executor.set_external(&Paging::table(&name), ptr, n * ENTRY_BYTES)?;
            at += n;
        }
        Ok(Self {
            memory,
            entries,
            requests,
        })
    }

    /// Point every table of a program of one request at `request`'s region.
    fn write_one(&self, memory: &RequestMemory, request: &Request) -> Result<()> {
        self.write(memory, &[request], &[usize::MAX], None)
    }

    /// Point every table at `requests`' regions, one request a row of a batched program, or its
    /// rows of a batched verify program: the cache at their positions, a state at their current
    /// block and a next value at the blocks after it. A request's first `live` rows write their
    /// states into its blocks, the rest into the `spare` request's current block, which nothing
    /// reads back.
    fn write(
        &self,
        memory: &RequestMemory,
        requests: &[&Request],
        live: &[usize],
        spare: Option<&Request>,
    ) -> Result<()> {
        let Some(tables) = &self.memory else {
            return Ok(());
        };
        ensure!(
            requests.len() == self.requests,
            "a program of {} requests takes {}",
            self.requests,
            requests.len()
        );
        let mut bytes = Vec::new();
        for entry in &self.entries {
            match entry {
                Entry::Cache {
                    name,
                    pages,
                    page_bytes,
                } => {
                    for request in requests {
                        let base = memory.cache(&request.region, name)?;
                        let pages = if self.requests == 1 { *pages } else { 1 };
                        bytes
                            .extend((0..pages).flat_map(|page| {
                                (base + (page * page_bytes) as u64).to_le_bytes()
                            }));
                    }
                }
                Entry::State(name) => {
                    for request in requests {
                        let state = memory.state(&request.region, request.current, name)?;
                        bytes.extend(state.to_le_bytes());
                    }
                }
                // Row `t` of every request, then row `t + 1`: the order a verify step keeps them in.
                Entry::Next { state, rows } => {
                    for row in 0..rows / self.requests {
                        for (request, &live) in requests.iter().zip(live) {
                            let (region, block) = match spare {
                                Some(spare) if row >= live => (&spare.region, spare.current),
                                _ => {
                                    let region = &request.region;
                                    ensure!(
                                        row + 1 < region.blocks,
                                        "a step writing {} rows of a request needs more state \
                                         blocks than the request's {}",
                                        row + 1,
                                        region.blocks
                                    );
                                    (region, (request.current + 1 + row) % region.blocks)
                                }
                            };
                            bytes.extend(memory.state(region, block, state)?.to_le_bytes());
                        }
                    }
                }
            }
        }
        tables.write(0, &bytes)
    }
}

/// Declare every paged buffer the pack's `manifest` holds pages for with `pager`, each owned by
/// the first of `owners` that pages it. Returns the homes of the pages and the names declared.
fn declare_pack(
    device: &Device,
    root: &Path,
    manifest: &serde_json::Value,
    owners: &[&Artifact],
    pager: &mut Pager,
) -> Result<(Vec<Homes>, BTreeSet<String>)> {
    let (mut homes, mut held) = (Vec::new(), BTreeSet::new());
    for (name, entry) in manifest["pages"].as_object().into_iter().flatten() {
        let owner = owners
            .iter()
            .find(|a| a.program.paged.contains_key(name))
            .with_context(|| format!("{name} has pages but is not paged"))?;
        homes.push(declare_pages(device, root, name, entry, owner, pager)?);
        held.insert(name.clone());
    }
    Ok((homes, held))
}

/// Check that every paged buffer with device slots in `programs` has its pages `held` by the pack.
/// The request memory's buffers are the exception: the host points their tables.
fn check_held<'a>(
    programs: impl IntoIterator<Item = &'a Artifact>,
    held: &BTreeSet<String>,
    memory: &BTreeSet<&String>,
) -> Result<()> {
    for program in programs {
        for (name, paging) in &program.program.paged {
            let owner = name.strip_suffix("__view").unwrap_or(name);
            ensure!(
                paging.slots.is_none() || held.contains(owner) || memory.contains(&name),
                "paged buffer {name} has no pages in the pack"
            );
        }
    }
    Ok(())
}

/// Load the pack's verify program and check its interface: a step over the token it continues
/// from and `config`'s drafts, writing their logits and greedy tokens, the count of drafts the
/// target confirmed, then each draft for the next step.
fn load_verify(root: &Path, config: &Config, vocab: i64) -> Result<Artifact> {
    let verify = Artifact::load(root, "verify")?;
    let rows = config.drafts as i64 + 1;
    // Its rows are past the prompt: with a tower it takes their M-RoPE positions alone.
    let inputs: Vec<&str> = ["position", "tokens"]
        .into_iter()
        .chain(config.vision.iter().map(|_| STEP_INPUTS[0]))
        .collect();
    let outputs: Vec<String> = std::iter::once("accepted".to_owned())
        .chain((1..=config.drafts).map(|j| format!("draft{j}")))
        .collect();
    check_interface(&verify, &inputs, rows, rows, vocab, &outputs)?;
    Ok(verify)
}

/// Load the pack's batched programs, narrowest first, and check each one's interface: a step of
/// one token for each of its rows, each at its own position, in a pack with a tower also each row's
/// M-RoPE position, with routed experts also the count of the step's requests, writing every row's
/// logits and greedy token. With `drafts` they are the batched verify programs (`verify<width>`):
/// each request's `drafts + 1` rows from its position, also the token after each row, which the
/// drafter's first step embeds, writing every row's logits and greedy token, then each request's
/// accepted count and drafts.
fn load_batches(
    root: &Path,
    config: &Config,
    vocab: i64,
    drafts: usize,
) -> Result<Vec<(usize, Artifact)>> {
    config
        .batch_sizes
        .iter()
        .map(|&size| {
            let kind = if drafts > 0 { "verify" } else { "batch" };
            let batch = Artifact::load(root, &format!("{kind}{size}"))?;
            let (requests, rows) = (size as i64, (size * (drafts + 1)) as i64);
            check_buffer(&batch, "position", "i64", "input", &[requests])?;
            check_buffer(&batch, "tokens", "i64", "input", &[rows])?;
            if drafts > 0 {
                check_buffer(&batch, "next_tokens", "i64", "input", &[rows])?;
            }
            let counted = batch.program.inputs.iter().any(|name| name == "count");
            if counted {
                check_buffer(&batch, "count", "i64", "input", &[1])?;
            }
            if config.vision.is_some() {
                check_buffer(
                    &batch,
                    STEP_INPUTS[0],
                    "i64",
                    "input",
                    &input_shape(STEP_INPUTS[0], rows),
                )?;
            }
            check_buffer(&batch, "logits", "f32", "output", &[rows, vocab])?;
            check_buffer(&batch, "token", "i64", "output", &[rows])?;
            let outputs: Vec<String> = ["logits", "token"]
                .into_iter()
                .map(str::to_owned)
                .chain((drafts > 0).then(|| "accepted".to_owned()))
                .chain((1..=drafts).map(|j| format!("draft{j}")))
                .collect();
            for name in &outputs[2..] {
                check_buffer(&batch, name, "i64", "output", &[requests])?;
            }
            let inputs: Vec<&str> = ["position", "tokens"]
                .into_iter()
                .chain((drafts > 0).then_some("next_tokens"))
                .chain(config.vision.iter().map(|_| STEP_INPUTS[0]))
                .chain(counted.then_some("count"))
                .collect();
            ensure!(
                batch.program.inputs == inputs && batch.program.outputs == outputs,
                "invalid batched generation interface"
            );
            Ok((size, batch))
        })
        .collect()
}

/// The names of the buffers a program takes from decode, by how it takes them (`shared`).
#[derive(Default)]
struct Shared {
    flat: Vec<String>,
    paged: Vec<String>,
    staged: Vec<String>,
}

/// Whether `borrower` stages decode's paged buffer `name`: decode holds it in slots and it declares
/// none, so its pages are copied ahead of the launches that read them (`Pager::stage`).
fn staged(owner: &Program, borrower: &Program, name: &str) -> bool {
    match (owner.paged.get(name), borrower.paged.get(name)) {
        (Some(held), Some(own)) => {
            let shape = Paging {
                slots: own.slots,
                ..held.clone()
            };
            held.slots.is_some_and(|slots| slots > 0) && own.slots == Some(0) && *own == shape
        }
        _ => false,
    }
}

/// The buffers `borrower` takes from decode's `owner` as it loads: every output decode carries,
/// constant whose binding is decode's file, and pager table, split into
/// the flat ones it lends as regions, the paged ones whose page tables it lends and the ones the
/// borrower stages (`staged`), whose tables the pager binds. A program's
/// step inputs and outputs are its own: the host binds and reads them every step. So are its
/// tables of the request memory (`Tables`). The borrower reads none of the files it shares: decode
/// uploads them and lends them.
fn shared(owner: &Artifact, borrower: &mut Artifact, config: &Config) -> Result<Shared> {
    let mut shared = Shared::default();
    let memory: BTreeSet<&String> = config.memory().collect();
    for buffer in &borrower.program.buffers {
        let own = &borrower.program;
        if buffer.role == "scratch"
            || memory.contains(&buffer.name)
            || own.inputs.contains(&buffer.name)
            || own.outputs.contains(&buffer.name)
            || (buffer.role == "output"
                && !owner
                    .program
                    .buffer(&buffer.name)
                    .is_ok_and(|b| b.role == "output"))
        {
            continue;
        }
        // A constant decode and the borrower share is one file of the pack.
        if buffer.role == "constant"
            && owner.files.get(&buffer.name) != borrower.files.get(&buffer.name)
        {
            continue;
        }
        let original = owner
            .program
            .buffer(&buffer.name)
            .context("missing shared buffer")?;
        let stage = staged(&owner.program, own, &buffer.name);
        ensure!(
            buffer.dtype == original.dtype
                && buffer.role == original.role
                && buffer.static_shape() == original.static_shape()
                && (own.paged.get(&buffer.name) == owner.program.paged.get(&buffer.name) || stage),
            "invalid shared buffer {}",
            buffer.name
        );
        // A paged buffer lends its page table where a flat one lends its region.
        let list = if stage {
            &mut shared.staged
        } else if owner.program.paged.contains_key(&buffer.name) {
            &mut shared.paged
        } else {
            &mut shared.flat
        };
        list.push(buffer.name.clone());
    }
    let flat = &shared.flat;
    borrower.files.retain(|name, _| !flat.contains(name));
    Ok(shared)
}

/// Load `artifact` onto decode's memory: each buffer it shares (`shared`) is lent as it loads,
/// so nothing shared is allocated or uploaded twice.
fn borrow(
    device: &Device,
    owner: &Executor,
    artifact: Artifact,
    shared: &Shared,
) -> Result<Executor> {
    let layout = artifact.program.layout(&artifact.program.default_env())?;
    let mut lent = BTreeMap::new();
    for name in &shared.flat {
        let view = owner.buffer(name)?;
        lent.insert(layout.buffers[name].region.clone(), (view.ptr, view.bytes));
    }
    let mut borrower = Executor::load_with(device, artifact, None, Some(lent))?;
    for name in &shared.paged {
        let (ptr, len) = owner.page_table(name)?;
        borrower.set_external(&Paging::table(name), ptr, len)?;
    }
    Ok(borrower)
}

/// The token after each of `rows` rows at `position`, which the drafter embeds as it writes its
/// cache: the prompt's, else `past`. Decode takes token zero there, whose cache row a later step
/// rewrites; a chunk takes [`CHUNK_PICK`], so the chunk that ends the prompt writes its last row
/// from the first generated token.
fn next_tokens(prompt: &[i64], position: usize, rows: usize, past: i64) -> Vec<u8> {
    (1..=rows)
        .flat_map(|row| {
            prompt
                .get(position + row)
                .copied()
                .unwrap_or(past)
                .to_le_bytes()
        })
        .collect()
}

/// Little-endian i64 words.
fn words(bytes: &[u8]) -> Vec<i64> {
    bytes
        .as_chunks::<TOKEN_BYTES>()
        .0
        .iter()
        .map(|word| i64::from_le_bytes(*word))
        .collect()
}

/// A token sampled from `request`'s row of `logits` at its temperature: the generated-token index
/// is one for the first token after the prompt.
fn sample_row(config: &Config, request: &Request, logits: &[u8]) -> Result<i64> {
    let logits: Vec<f32> = logits
        .as_chunks::<LOGIT_BYTES>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect();
    ensure!(logits.len() == config.vocab_size, "invalid logits size");
    sample(
        &logits,
        &request.sampling,
        (request.position + 1 - request.prompt.len()) as u64,
    )
}

/// `f` of every item, in item order, on as many threads as the process may run at once (its
/// affinity and its container's quota, not the machine's cores), each taking a run of the items:
/// a batched step's sampled rows. One item, or a run whose thread the system will not start, runs on
/// the calling thread.
fn on_cores<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    static CORES: OnceLock<usize> = OnceLock::new();
    let cores = *CORES.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    if items.len() <= 1 || cores == 1 {
        return items.iter().map(f).collect();
    }
    let run = items.len().div_ceil(cores.min(items.len()));
    std::thread::scope(|scope| {
        let f = &f;
        let threads: Vec<_> = items
            .chunks(run)
            .map(|run| {
                let thread = std::thread::Builder::new()
                    .spawn_scoped(scope, move || run.iter().map(f).collect::<Vec<R>>());
                thread.map_err(|_| run)
            })
            .collect();
        threads
            .into_iter()
            .flat_map(|thread| match thread {
                Ok(thread) => thread.join().expect("a sampling thread panicked"),
                Err(run) => run.iter().map(f).collect(),
            })
            .collect()
    })
}

/// `request`'s next token, which its next step embeds: a nonfinite logit leaves a greedy pick out
/// of range. An EOS stops it.
fn chosen(config: &Config, request: &mut Request, token: i64, ignore_eos: bool) -> Result<i64> {
    ensure!(
        token >= 0 && (token as usize) < config.vocab_size,
        "invalid selected token"
    );
    request.selected = token;
    request.stopped = !ignore_eos && config.eos_ids.contains(&token);
    Ok(token)
}

impl Generator {
    /// Load the pack at `root`; with `draft` off a pack's verify program stays unloaded and every
    /// step decodes one token. The request memory takes `memory`, and it must hold at least one
    /// region of the whole context with a drafting request's blocks.
    pub fn load(device: &Device, root: &Path, draft: bool, memory: Memory) -> Result<Self> {
        let root = &root.canonicalize()?;
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("manifest.json"))?)?;
        let config: Config = serde_json::from_value(manifest["key"]["generation"].clone())?;
        config.validate()?;
        // The device's free memory before this generator takes any: a utilization counts its own.
        let (free, _) = device.memory()?;

        let artifact = Artifact::load(root, PROGRAM)?;
        let (vocab, inputs) = (config.vocab_size as i64, config.inputs());

        // Fixed interface names and geometry are part of the generation contract. Check before GPU allocation.
        check_interface(&artifact, &inputs, 1, 1, vocab, &[])?;

        let mut prefill_artifacts = load_prefill(root, &config, vocab)?;
        let mut verify_artifact = (draft && config.drafts > 0)
            .then(|| load_verify(root, &config, vocab))
            .transpose()?;
        // A generator that drafts batches verify steps; a pack that drafts loaded with its drafter
        // off batches nothing.
        let mut batch_artifacts = match (&verify_artifact, config.drafts) {
            (Some(_), drafts) => load_batches(root, &config, vocab, drafts)?,
            (None, 0) => load_batches(root, &config, vocab, 0)?,
            (None, _) => Vec::new(),
        };
        let prefill_shared = prefill_artifacts
            .iter_mut()
            .map(|(_, p)| shared(&artifact, p, &config))
            .collect::<Result<Vec<_>>>()?;
        let verify_shared = verify_artifact
            .as_mut()
            .map(|v| shared(&artifact, v, &config))
            .transpose()?;
        let batch_shared = batch_artifacts
            .iter_mut()
            .map(|(_, b)| shared(&artifact, b, &config))
            .collect::<Result<Vec<_>>>()?;
        let layout = layout(&artifact, &config)?;

        // The buffers the pager holds keep every page at its home, read straight from the pack: the
        // resident pages in device memory, the rest in pinned host memory, and the device slots
        // their paging declares. One pager serves every program: decode loads with its tables
        // lent, and the others share them with decode's other buffers.
        let mut pager = Pager::default();
        let towers = match &config.vision {
            Some(vision) => Tower::artifacts(root, vision, &artifact)?,
            None => Vec::new(),
        };
        // The tower's pools are buffers of its programs; every other paged buffer is decode's.
        let owners: Vec<&Artifact> = std::iter::once(&artifact)
            .chain(towers.iter().map(|(_, tower)| tower))
            .collect();
        let (homes, held) = declare_pack(device, root, &manifest, &owners, &mut pager)?;
        check_held(
            std::iter::once(&artifact)
                .chain(prefill_artifacts.iter().map(|(_, p)| p))
                .chain(&verify_artifact)
                .chain(batch_artifacts.iter().map(|(_, b)| b)),
            &held,
            &config.memory().collect(),
        )?;
        let decoded: BTreeSet<String> = held
            .into_iter()
            .filter(|name| artifact.program.paged.contains_key(name))
            .collect();
        let mut lent = BTreeMap::new();
        for name in &decoded {
            lent.extend(pager.regions(name)?);
        }
        let mut executor = Executor::load_with(device, artifact, None, Some(lent))?;
        for name in &decoded {
            pager.bind(&mut executor, name)?;
        }
        let tables = Tables::bind(device, &mut executor, &config, 1)?;
        let tower = match &config.vision {
            Some(vision) => Some(Tower::load(device, vision, towers, &executor, &pager)?),
            None => None,
        };
        let mut prefill = prefill_artifacts
            .into_iter()
            .zip(&prefill_shared)
            .map(|((size, artifact), shared)| {
                let mut chunk = borrow(device, &executor, artifact, shared)?;
                let tables = Tables::bind(device, &mut chunk, &config, 1)?;
                Ok((size, chunk, tables))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut batches = batch_artifacts
            .into_iter()
            .zip(&batch_shared)
            .map(|((size, artifact), shared)| {
                let mut batch = borrow(device, &executor, artifact, shared)?;
                let tables = Tables::bind(device, &mut batch, &config, size)?;
                Ok((size, batch, tables))
            })
            .collect::<Result<Vec<_>>>()?;
        // The prefill chunks and the batched steps that stage their pages share the staging memory:
        // they run one at a time.
        let mut staging: Vec<_> = prefill
            .iter_mut()
            .zip(prefill_shared)
            .chain(batches.iter_mut().zip(batch_shared))
            .filter(|(_, shared)| !shared.staged.is_empty())
            .map(|((_, program, _), shared)| (program, shared.staged))
            .collect();
        pager.stage(device, &mut staging)?;

        let verify = verify_artifact
            .zip(verify_shared)
            .map(|(artifact, shared)| {
                ensure!(
                    shared.staged.is_empty(),
                    "only prefill chunks stage their pages"
                );
                let mut verify = borrow(device, &executor, artifact, &shared)?;
                let tables = Tables::bind(device, &mut verify, &config, 1)?;
                Ok((verify, tables))
            })
            .transpose()?;
        let drafts = verify.as_ref().map_or(0, |_| config.drafts);
        let blocks = 2 + drafts;
        // A pack with batched steps also holds their padded rows' region, taken first: one block,
        // and one position, or the positions a verify step reaches.
        let padded = !batches.is_empty();
        let padding_positions = verify_reach(drafts).max(1);
        let padding_bytes = if padded {
            layout.region_bytes(padding_positions, 1)
        } else {
            0
        };
        let window = layout.region_bytes(config.context_length, blocks) + padding_bytes;
        let bytes = match memory {
            Memory::Request => window,
            Memory::Bytes(bytes) => bytes,
            // As vLLM's: of the device's memory this fraction is the instance's, the programs
            // loaded above among it; other processes' memory is not.
            Memory::Utilization(fraction) => {
                let (left, total) = device.memory()?;
                ((total as f64 * fraction) as usize).saturating_sub(free.saturating_sub(left))
            }
        };
        ensure!(
            bytes >= window,
            "the request memory's {bytes} bytes cannot hold the window and one request's blocks \
             ({window} bytes)"
        );
        let mut memory = RequestMemory::new(device, layout, bytes)?;
        let padding = padded
            .then(|| -> Result<Request> {
                Ok(Request {
                    region: memory.admit(padding_positions, 1)?,
                    current: 0,
                    sampling: Sampling::default(),
                    position: 0,
                    prompt: vec![0],
                    selected: 0,
                    drafts: Vec::new(),
                    last: Last::Decode,
                    rows: None,
                    stopped: true,
                })
            })
            .transpose()?;

        Ok(Self {
            tower,
            image: None,
            prefill,
            verify,
            batches,
            padding,
            executor,
            tables,
            memory,
            _pager: pager,
            _homes: homes,
            config,
        })
    }

    /// Admit a request: take its region of the request memory, zeroed, so its first current
    /// block holds the zero state and its cache holds nothing another request wrote. The region
    /// holds the prompt, the output `budget` (the rest of the context when `None`) and, for a
    /// request that drafts, a verify step's reach, rounded up to the window step; a request that
    /// drafts owns a state block for each of a verify step's rows and one more, any other two.
    /// The prompt stays on the host.
    pub fn admit(
        &mut self,
        prompt: &[i64],
        sampling: Sampling,
        budget: Option<usize>,
    ) -> Result<Request> {
        self.config.validate_prompt(prompt)?;
        sampling.validate()?;
        let (positions, blocks) = self.region_of(prompt.len(), sampling, budget)?;
        let region = self.memory.admit(positions, blocks)?;
        Ok(Request {
            region,
            current: 0,
            sampling,
            position: 0,
            prompt: prompt.to_vec(),
            selected: 0,
            drafts: vec![0; self.config.drafts],
            last: Last::Decode,
            rows: self.tower.as_ref().map(|_| Rows::text(prompt.len())),
            stopped: false,
        })
    }

    /// The positions and blocks of the region [`admit`](Self::admit) takes.
    fn region_of(
        &self,
        prompt: usize,
        sampling: Sampling,
        budget: Option<usize>,
    ) -> Result<(usize, usize)> {
        let context = self.config.context_length;
        ensure!(prompt <= context, "generation exceeds context capacity");
        let budget = budget.unwrap_or(context - prompt);
        ensure!(
            budget <= context - prompt,
            "generation exceeds context capacity"
        );
        let drafting = self.verify.is_some() && sampling.temperature == 0.0;
        let drafts = if drafting { self.config.drafts } else { 0 };
        // A request that shares batched verify steps without drafting writes its padded rows' cache
        // past its position, as rejected rows are written.
        let reach = match drafting || self.verifies_batches() {
            true => verify_reach(self.config.drafts),
            false => 0,
        };
        let positions = (prompt + budget + reach)
            .next_multiple_of(WINDOW_STEP)
            .min(context);
        Ok((positions, drafts + 2))
    }

    /// Whether [`admit`](Self::admit) finds a free run for a request of `prompt` tokens now.
    pub fn fits(&self, prompt: usize, sampling: Sampling, budget: Option<usize>) -> bool {
        self.region_of(prompt, sampling, budget)
            .is_ok_and(|(positions, blocks)| self.memory.fits(positions, blocks))
    }

    /// Whether a request's image still holds the tower's rows: its prompt has not ended, so no
    /// other image is admitted.
    pub fn holds_image(&self) -> bool {
        self.image.is_some()
    }

    /// Whether the batched steps are verify steps.
    fn verifies_batches(&self) -> bool {
        self.verify.is_some() && !self.batches.is_empty()
    }

    /// Whether `request`'s next step is its own and no batched step's: a prefill chunk, any step
    /// of a prompt that carries an image, which runs to its end alone, or, where the batched steps
    /// are verify steps, a step whose reach passes the request's region.
    pub fn alone(&self, request: &Request) -> bool {
        let (position, length) = (request.position, request.prompt.len());
        let carried = !self.config.state.is_empty();
        let reach = position + verify_reach(self.config.drafts) > request.capacity();
        (self.image == Some(request.region.offset) && position < length)
            || (self.verifies_batches() && reach)
            || self
                .prefill
                .iter()
                .any(|(rows, ..)| chunk_fits(position, length, *rows, request.capacity(), carried))
    }

    /// The most requests one batched step holds: none without batched programs.
    pub fn batch_width(&self) -> usize {
        self.batches.last().map_or(0, |(rows, ..)| *rows)
    }

    /// Free the tower's rows once the prompt of the request that holds them has ended: no step
    /// past a prompt reads an image row.
    fn release_image(&mut self, request: &Request) {
        if self.image == Some(request.region.offset) && request.position >= request.prompt.len() {
            self.image = None;
        }
    }

    /// [`admit`](Self::admit) a request whose prompt carries `image`: the tower writes its rows,
    /// and every prompt token takes its M-RoPE position and, for an image token, its image row.
    pub fn admit_image(
        &mut self,
        prompt: &[i64],
        image: &Image,
        capture: bool,
        sampling: Sampling,
        budget: Option<usize>,
    ) -> Result<Request> {
        let tower = self
            .tower
            .as_ref()
            .context("the pack holds no vision tower")?;
        // The tower writes its rows over the image of the request that holds them, which reads
        // them at every step of its prefill: that prompt ends first.
        ensure!(
            self.image.is_none(),
            "another request's image is still held: end its prompt or retire it first"
        );
        let rows = Rows::image(prompt, image, tower.vision())?;
        let mut request = self.admit(prompt, sampling, budget)?;
        let encoded = self
            .tower
            .as_mut()
            .map_or(Ok(()), |t| t.encode(image, capture));
        if let Err(error) = encoded {
            self.retire(request);
            return Err(error);
        }
        request.rows = Some(rows);
        self.image = Some(request.region.offset);
        Ok(request)
    }

    /// Return `request`'s region to the request memory.
    pub fn retire(&mut self, request: Request) {
        if self.image == Some(request.region.offset) {
            self.image = None;
        }
        self.memory.retire(request.region);
    }

    /// The request memory's free bytes and the runs they lie in.
    pub fn free_memory(&self) -> (usize, usize) {
        self.memory.free()
    }

    /// Consume a prefill chunk, a verify step or one token on the decode program, and return the
    /// tokens it generated. The chunk rule (`chunk_fits`) says where a chunk is taken, at the widest
    /// width that fits, and the chunk that ends the prompt generates the first token; at temperature
    /// zero a pack's verify program takes every step from the prompt's last token on, where its rows
    /// fit the request's region; the decode step covers the rest.
    pub fn advance(
        &mut self,
        request: &mut Request,
        capture: bool,
        ignore_eos: bool,
    ) -> Result<Vec<i64>> {
        ensure!(!request.stopped, "generation is stopped");
        let (position, length) = (request.position, request.prompt.len());
        let (capacity, carried) = (request.capacity(), !self.config.state.is_empty());
        if let Some((index, rows, prefill, tables)) = self
            .prefill
            .iter_mut()
            .enumerate()
            .map(|(index, (rows, prefill, tables))| (index, *rows, prefill, &*tables))
            .find(|(_, rows, _, _)| chunk_fits(position, length, *rows, capacity, carried))
        {
            request.stopped = true;
            // The chunk's prompt tokens; a row past the prompt embeds token zero, and nothing reads
            // its cache row before the decode step rewrites it.
            let mut tokens = vec![0; rows * TOKEN_BYTES];
            let chunk = &request.prompt[position..length.min(position + rows)];
            for (slot, token) in tokens
                .as_chunks_mut::<TOKEN_BYTES>()
                .0
                .iter_mut()
                .zip(chunk)
            {
                slot.copy_from_slice(&token.to_le_bytes());
            }
            set_window(prefill, position, rows, self.config.context_length)?;
            tables.write_one(&self.memory, request)?;
            prefill.bind("position", &(position as i64).to_le_bytes())?;
            prefill.bind("tokens", &tokens)?;
            if self.config.drafts > 0 {
                prefill.bind(
                    "next_tokens",
                    &next_tokens(&request.prompt, position, rows, CHUNK_PICK),
                )?;
            }
            if let Some(image) = &request.rows {
                image.bind(prefill, position, rows)?;
            }
            prefill.advance(capture)?;
            request.current = (request.current + 1) % request.region.blocks;
            if position + rows == length {
                request.position = length;
                request.last = Last::Chunk(index);
                return Ok(vec![self.select(request, ignore_eos)?]);
            }
            request.position += rows.min(length - position - 1);
            request.stopped = false;
            return Ok(Vec::new());
        }
        self.decode(request, capture, ignore_eos)
    }

    /// A verify step where one is taken, at temperature zero from the prompt's last token on where
    /// its rows fit the request's region, else a decode step.
    fn decode(
        &mut self,
        request: &mut Request,
        capture: bool,
        ignore_eos: bool,
    ) -> Result<Vec<i64>> {
        if request.sampling.temperature == 0.0
            && request.position + 1 >= request.prompt.len()
            && request.position + verify_reach(self.config.drafts) <= request.capacity()
            && self.verify.is_some()
        {
            return self.verify(request, capture, ignore_eos);
        }
        Ok(self
            .step(request, capture, ignore_eos)?
            .into_iter()
            .collect())
    }

    /// One verify step: the target over the token it continues from and the last step's drafts,
    /// which takes the drafts its greedy choice confirms, all decided on the device, and the
    /// drafter's drafts for the next step. Each row's state goes into a block of its own, and the
    /// block after the last accepted row becomes current. The tokens are the target's picks
    /// through the last accepted row, up to the first EOS.
    fn verify(
        &mut self,
        request: &mut Request,
        capture: bool,
        ignore_eos: bool,
    ) -> Result<Vec<i64>> {
        request.stopped = true;
        let drafts = self.config.drafts;
        let first = request
            .prompt
            .get(request.position)
            .copied()
            .unwrap_or(request.selected);
        let tokens: Vec<u8> = std::iter::once(first)
            .chain(request.drafts.iter().copied())
            .flat_map(i64::to_le_bytes)
            .collect();
        let (verify, tables) = self.verify.as_mut().context("no verify program")?;
        set_window(
            verify,
            request.position,
            verify_reach(drafts),
            self.config.context_length,
        )?;
        tables.write_one(&self.memory, request)?;
        verify.bind("position", &(request.position as i64).to_le_bytes())?;
        verify.bind("tokens", &tokens)?;
        if let Some(rows) = &request.rows {
            rows.bind(verify, request.position, drafts + 1)?;
        }
        verify.advance(capture)?;
        let picks = words(&verify.output("token")?);
        let accepted = words(&verify.output("accepted")?)[0];
        ensure!(
            (0..=drafts as i64).contains(&accepted),
            "invalid accepted draft count"
        );
        request.current = (request.current + 1 + accepted as usize) % request.region.blocks;
        for (j, draft) in request.drafts.iter_mut().enumerate() {
            *draft = words(&verify.output(&format!("draft{}", j + 1))?)[0];
        }
        let vocab = self.config.vocab_size as i64;
        // A nonfinite logit leaves a pick, or a draft, out of range.
        ensure!(
            picks
                .iter()
                .chain(&request.drafts)
                .all(|t| (0..vocab).contains(t)),
            "invalid selected token"
        );
        let picked = &picks[..=accepted as usize];
        request.position += picked.len();
        self.release_image(request);
        request.selected = picked[picked.len() - 1];
        let stop = picked
            .iter()
            .position(|token| !ignore_eos && self.config.eos_ids.contains(token));
        let generated = picked[..stop.map_or(picked.len(), |at| at + 1)].to_vec();
        request.last = Last::Verify(generated.len());
        request.stopped = stop.is_some();
        Ok(generated)
    }

    /// Diagnostic single-token execution, including during prefill. A decode step takes the
    /// token the program selected, or samples one here from its logits, and hands it back for
    /// the next step.
    pub fn step(
        &mut self,
        request: &mut Request,
        capture: bool,
        ignore_eos: bool,
    ) -> Result<Option<i64>> {
        ensure!(
            !request.stopped && request.position < request.capacity(),
            "generation is stopped or its region is full"
        );
        request.stopped = true;
        // The prompt's token at this position while the prompt lasts, else the last selection.
        let position = request.position;
        let token = request
            .prompt
            .get(position)
            .copied()
            .unwrap_or(request.selected);
        request.last = Last::Decode;
        set_window(&mut self.executor, position, 1, self.config.context_length)?;
        self.tables.write_one(&self.memory, request)?;
        self.executor
            .bind("position", &(position as i64).to_le_bytes())?;
        self.executor.bind("tokens", &token.to_le_bytes())?;
        if self.config.drafts > 0 {
            self.executor
                .bind("next_tokens", &next_tokens(&request.prompt, position, 1, 0))?;
        }
        if let Some(rows) = &request.rows {
            rows.bind(&mut self.executor, position, 1)?;
        }
        self.executor.advance(capture)?;
        request.current = (request.current + 1) % request.region.blocks;
        request.position += 1;
        if request.position < request.prompt.len() {
            request.stopped = false;
            return Ok(None);
        }
        self.select(request, ignore_eos).map(Some)
    }

    /// One batched step: a token for each of `requests`, each its own row at its own position, at
    /// the narrowest batched width that holds them, the rows past them padding over the reserved
    /// region and block. A row embeds the prompt's token at its position while the prompt lasts,
    /// else the request's last selection, as a decode step does, and the step's window is its
    /// widest row's. A step of one request is the request's own decode or verify step.
    ///
    /// In a generator that drafts it is a batched verify step: each request takes `drafts + 1`
    /// rows from its position. One at temperature zero past its prompt's last token but one drafts
    /// as a verify step does, the rows its last step's drafts, and the host takes its picks through
    /// its last accepted row and its next drafts. Any other fills its first row and pads the rest:
    /// they write its cache past its position, as rejected rows do, and their states into the
    /// reserved block, and it advances one position as a decode step does. Returns each request's
    /// tokens: none for a row inside its prompt.
    pub fn batch(
        &mut self,
        requests: &mut [&mut Request],
        capture: bool,
        ignore_eos: bool,
    ) -> Result<Vec<Vec<i64>>> {
        if let [request] = requests {
            ensure!(!request.stopped, "generation is stopped");
            return Ok(vec![self.decode(request, capture, ignore_eos)?]);
        }
        let count = requests.len();
        let drafts = if self.verifies_batches() {
            self.config.drafts
        } else {
            0
        };
        let (per, reach) = (drafts + 1, verify_reach(drafts).max(1));
        let index = self
            .batches
            .iter()
            .position(|(rows, ..)| *rows >= count)
            .with_context(|| format!("no batched program holds {count} requests"))?;
        // A row embeds a text token: an image request's prompt runs to its end alone.
        ensure!(
            requests.iter().all(|request| !request.stopped
                && request.position + reach <= request.capacity()
                && request
                    .rows
                    .as_ref()
                    .is_none_or(|rows| rows.row(request.position).1 < 0)),
            "a request of the batch is stopped, its region is full or its next token is an image's"
        );
        let padding = self.padding.as_ref().context("no padding region")?;
        let (width, executor, tables) = &mut self.batches[index];
        let width = *width;
        let held: Vec<&Request> = requests
            .iter()
            .map(|request| &**request)
            .chain(std::iter::repeat_n(padding, width - count))
            .collect();
        // Which requests draft: at temperature zero, from the prompt's last token on.
        let drafting: Vec<bool> = requests
            .iter()
            .map(|r| {
                drafts > 0 && r.sampling.temperature == 0.0 && r.position + 1 >= r.prompt.len()
            })
            .collect();
        // Each request's position; the prompt's token at its first row while its prompt lasts, else
        // its last selection, then its drafts or padding; the token after each row, which the
        // drafter embeds, the prompt's while it lasts, else the row's own pick. A padded request
        // embeds token zero at position zero.
        let (mut positions, mut tokens, mut nexts, mut live) = (vec![], vec![], vec![], vec![]);
        for (row, request) in held.iter().enumerate() {
            if row >= count {
                positions.push(0);
                tokens.extend(std::iter::repeat_n(0, per));
                nexts.extend(std::iter::repeat_n(CHUNK_PICK, per));
                live.push(0);
                continue;
            }
            positions.push(request.position as i64);
            let first = request.prompt.get(request.position).copied();
            tokens.push(first.unwrap_or(request.selected));
            match drafting[row] {
                true => tokens.extend(&request.drafts),
                false => tokens.extend(std::iter::repeat_n(0, drafts)),
            }
            let next = request.prompt.get(request.position + 1).copied();
            nexts.push(next.unwrap_or(CHUNK_PICK));
            nexts.extend(std::iter::repeat_n(CHUNK_PICK, drafts));
            live.push(if drafting[row] { per } else { 1 });
        }
        let widest = held[..count].iter().map(|r| r.position).max().unwrap_or(0);
        set_window(executor, widest, reach, self.config.context_length)?;
        tables.write(&self.memory, &held, &live, Some(padding))?;
        let words_of =
            |values: &[i64]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        executor.bind("position", &words_of(&positions))?;
        executor.bind("tokens", &words_of(&tokens))?;
        if drafts > 0 {
            executor.bind("next_tokens", &words_of(&nexts))?;
        }
        if self.tower.is_some() {
            // A padded row rotates at position zero.
            let mrope: Vec<i64> = held
                .iter()
                .enumerate()
                .flat_map(|(row, request)| {
                    (0..per).flat_map(move |t| match (row < count, &request.rows) {
                        (true, Some(rows)) => rows.row(request.position + t).0,
                        _ => [0; 3],
                    })
                })
                .collect();
            executor.bind(STEP_INPUTS[0], &words_of(&mrope))?;
        }
        if executor.program().inputs.iter().any(|name| name == "count") {
            executor.bind("count", &(count as i64).to_le_bytes())?;
        }
        for request in requests.iter_mut() {
            request.stopped = true;
        }
        executor.advance(capture)?;
        let picks = words(&executor.output("token")?);
        let (accepted, drafted) = match drafts {
            0 => (Vec::new(), Vec::new()),
            _ => (
                words(&executor.output("accepted")?),
                (1..=drafts)
                    .map(|j| Ok(words(&executor.output(&format!("draft{j}"))?)))
                    .collect::<Result<Vec<_>>>()?,
            ),
        };
        let sampled = requests.iter().any(|r| r.sampling.temperature != 0.0);
        let logits = if sampled {
            executor.output("logits")?
        } else {
            Vec::new()
        };
        let (vocab, row_bytes) = (
            self.config.vocab_size as i64,
            self.config.vocab_size * LOGIT_BYTES,
        );
        let (mut generated, mut drawn) = (Vec::with_capacity(count), Vec::new());
        for (b, request) in requests.iter_mut().enumerate() {
            let row = b * per;
            if drafting[b] {
                let accepted = accepted[b];
                ensure!(
                    (0..=drafts as i64).contains(&accepted),
                    "invalid accepted draft count"
                );
                let accepted = accepted as usize;
                request.current = (request.current + 1 + accepted) % request.region.blocks;
                for (draft, column) in request.drafts.iter_mut().zip(&drafted) {
                    *draft = column[b];
                }
                let picked = &picks[row..=row + accepted];
                // A nonfinite logit leaves a pick, or a draft, out of range.
                ensure!(
                    picked
                        .iter()
                        .chain(&request.drafts)
                        .all(|t| (0..vocab).contains(t)),
                    "invalid selected token"
                );
                request.position += picked.len();
                request.selected = picked[picked.len() - 1];
                let stop = picked
                    .iter()
                    .position(|token| !ignore_eos && self.config.eos_ids.contains(token));
                let tokens = picked[..stop.map_or(picked.len(), |at| at + 1)].to_vec();
                request.last = Last::Batch {
                    index,
                    row,
                    rows: tokens.len(),
                };
                request.stopped = stop.is_some();
                generated.push(tokens);
                continue;
            }
            request.current = (request.current + 1) % request.region.blocks;
            request.position += 1;
            request.last = Last::Batch {
                index,
                row,
                rows: 1,
            };
            if request.position < request.prompt.len() {
                request.stopped = false;
                generated.push(Vec::new());
                continue;
            }
            if request.sampling.temperature == 0.0 {
                generated.push(vec![chosen(&self.config, request, picks[row], ignore_eos)?]);
            } else {
                // Sampled below, beside the step's other sampled rows.
                generated.push(Vec::new());
                drawn.push(b);
            }
        }
        // Each sampled row draws from its own request's seed and token index, so its token is the
        // same whichever core samples it and whatever its neighbours are.
        let tokens = on_cores(&drawn, |&b| {
            let row = b * per * row_bytes;
            sample_row(&self.config, &*requests[b], &logits[row..row + row_bytes])
        });
        for (b, token) in drawn.into_iter().zip(tokens) {
            generated[b] = vec![chosen(&self.config, requests[b], token?, ignore_eos)?];
        }
        for request in requests.iter() {
            self.release_image(request);
        }
        Ok(generated)
    }

    /// The token the program that took the token before the request's position generated: its
    /// greedy pick, or at positive temperature one sampled here from its logits. The next step
    /// embeds it.
    fn select(&mut self, request: &mut Request, ignore_eos: bool) -> Result<i64> {
        let executor = match request.last {
            Last::Chunk(index) => &self.prefill[index].1,
            _ => &self.executor,
        };
        let token = if request.sampling.temperature == 0.0 {
            // The program's own greedy pick; a nonfinite logit leaves it out of range.
            words(&executor.output("token")?)[0]
        } else {
            sample_row(&self.config, request, &executor.output("logits")?)?
        };
        self.release_image(request);
        chosen(&self.config, request, token, ignore_eos)
    }

    /// Diagnostic transfer only; a step at positive temperature downloads them anyway. A verify
    /// step's are the rows of the tokens it generated, a chunk's its last row's. They are the
    /// last step's, which must be `request`'s.
    pub fn logits(&self, request: &Request) -> Result<Vec<u8>> {
        match request.last {
            Last::Verify(rows) => {
                let (verify, _) = self.verify.as_ref().context("no verify program")?;
                let mut bytes = verify.output("logits")?;
                bytes.truncate(rows * self.config.vocab_size * LOGIT_BYTES);
                Ok(bytes)
            }
            Last::Chunk(index) => self.prefill[index].1.output("logits"),
            Last::Decode => self.executor.output("logits"),
            Last::Batch { index, row, rows } => {
                let bytes = self.batches[index].1.output("logits")?;
                let row_bytes = self.config.vocab_size * LOGIT_BYTES;
                Ok(bytes[row * row_bytes..(row + rows) * row_bytes].to_vec())
            }
        }
    }

    /// The logits of the requests of one `batch` call, each request's rows (`logits`) after the one
    /// before's: a batched step's output read once, and a step of one request's as `logits` reads
    /// it.
    pub fn batch_logits(&self, requests: &[&mut Request]) -> Result<Vec<u8>> {
        match requests {
            [request] => self.logits(request),
            [first, ..] => {
                let Last::Batch { index, .. } = first.last else {
                    anyhow::bail!("the requests did not run a batched step")
                };
                let bytes = self.batches[index].1.output("logits")?;
                let row_bytes = self.config.vocab_size * LOGIT_BYTES;
                let mut logits = Vec::new();
                for request in requests {
                    let Last::Batch { row, rows, .. } = request.last else {
                        anyhow::bail!("the requests did not run a batched step")
                    };
                    logits.extend_from_slice(&bytes[row * row_bytes..(row + rows) * row_bytes]);
                }
                Ok(logits)
            }
            [] => Ok(Vec::new()),
        }
    }

    /// Each generated token, with the time since the request started at which the host had it.
    /// The request is admitted with its output budget and retired at its end.
    pub fn generate(
        &mut self,
        prompt: &[i64],
        max_new_tokens: usize,
        capture: bool,
        sampling: Sampling,
    ) -> Result<Vec<(i64, Duration)>> {
        let started = Instant::now();
        let mut request = self.admit(prompt, sampling, Some(max_new_tokens))?;
        let mut tokens = Vec::new();
        let mut run = || -> Result<()> {
            while tokens.len() < max_new_tokens && !request.stopped {
                let generated = self.advance(&mut request, capture, false)?;
                let at = started.elapsed();
                tokens.extend(generated.into_iter().map(|token| (token, at)));
            }
            Ok(())
        };
        let ran = run();
        self.retire(request);
        ran?;
        tokens.truncate(max_new_tokens);
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The independent nucleus distribution of `values`: a stable sort by value, the smallest
    /// prefix reaching top-p, renormalized.
    fn reference_nucleus(values: &[f32], temperature: f64, top_p: f64) -> Vec<f64> {
        let n = values.len();
        let mut probabilities = vec![0.0; n];
        let maximum = values.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f64> = values
            .iter()
            .map(|&v| ((f64::from(v) - f64::from(maximum)) / temperature).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| values[b].partial_cmp(&values[a]).unwrap());
        let mut cumulative = 0.0;
        for &token in &order {
            cumulative += weights[token] / total;
            probabilities[token] = weights[token];
            if cumulative >= top_p {
                break;
            }
        }
        let mass: f64 = probabilities.iter().sum();
        probabilities.iter().map(|p| p / mass).collect()
    }

    #[test]
    fn sampling_matches_an_independent_nucleus_distribution() {
        // The reference sorts the tokens directly.
        let n = 257;
        let mut state = 928u64;
        let mut normal = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (state >> 11) as f64 * 2f64.powi(-53);
            (12.0 * (u - 0.5)) as f32 * 0.5
        };
        let random: Vec<f32> = (0..n).map(|_| normal()).collect();
        let zeros = vec![0.0f32; n];
        let edges: Vec<f32> = (0..n)
            .map(|i| [-65504.0f32, 65504.0, -0.0, 0.0][i % 4])
            .collect();
        // Distinct scores inside one FP16 bin stay apart in FP32.
        let close: Vec<f32> = (0..n)
            .map(|i| 20.078 + 0.004 * i as f32 / (n - 1) as f32)
            .collect();
        for logits in [random, zeros, edges, close] {
            let values = logits.clone();
            for (temperature, top_p) in [(0.7, 0.8), (2.0, 1.0), (1e-300, 0.01), (1e300, 0.5)] {
                let expected = reference_nucleus(&values, temperature, top_p);
                let draws = 1024;
                let mut counts = vec![0usize; n];
                for seed in 0..draws {
                    let sampling = Sampling {
                        temperature,
                        top_p,
                        seed,
                    };
                    let token = sample(&logits, &sampling, 1).unwrap() as usize;
                    assert!(expected[token] > 0.0, "{temperature} {top_p} drew {token}");
                    counts[token] += 1;
                }
                for token in 0..n {
                    let frequency = counts[token] as f64 / draws as f64;
                    let p = expected[token];
                    // Six binomial standard deviations plus one draw for rounding.
                    let bound = 6.0 * (p * (1.0 - p) / draws as f64).sqrt() + 1.0 / draws as f64;
                    assert!(
                        (frequency - p).abs() <= bound,
                        "{temperature} {top_p} token {token}: {frequency} vs {p}"
                    );
                }
            }
        }
        // The same seed and index select the same token; a nonfinite logit fails.
        let sampling = Sampling {
            temperature: 1.0,
            top_p: 0.9,
            seed: 77,
        };
        let logits: Vec<f32> = (0..n).map(|i| (i % 7) as f32 * 0.25).collect();
        assert_eq!(
            sample(&logits, &sampling, 3).unwrap(),
            sample(&logits, &sampling, 3).unwrap()
        );
        assert_ne!(
            sample(&logits, &sampling, 3).unwrap(),
            sample(
                &logits,
                &Sampling {
                    seed: 78,
                    ..sampling
                },
                3
            )
            .unwrap()
        );
        for invalid in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut bad = logits.clone();
            bad[3] = invalid;
            assert!(sample(&bad, &sampling, 1).is_err());
        }
    }

    #[test]
    fn rows_sampled_on_cores_are_the_rows_sampled_in_turn() {
        let vocab = 1000;
        let rows: Vec<(Vec<f32>, Sampling, u64)> = (0..37u64)
            .map(|r| {
                let logits = (0..vocab)
                    .map(|t| ((t as u64 * 7919 + r * 104_729) % 1013) as f32 / 97.0)
                    .collect();
                let sampling = Sampling {
                    temperature: 0.8,
                    top_p: if r % 2 == 0 { 1.0 } else { 0.9 },
                    seed: r,
                };
                (logits, sampling, r + 1)
            })
            .collect();
        let draw = |(logits, sampling, index): &(Vec<f32>, Sampling, u64)| {
            sample(logits, sampling, *index).unwrap()
        };
        let in_turn: Vec<i64> = rows.iter().map(draw).collect();
        for count in [0, 1, 2, 8, 37] {
            assert_eq!(on_cores(&rows[..count], draw), in_turn[..count]);
        }
    }

    #[test]
    fn validate_sampling_controls() {
        Sampling::default().validate().unwrap();
        Sampling {
            temperature: f64::MIN_POSITIVE,
            top_p: f64::MIN_POSITIVE,
            seed: u64::MAX,
        }
        .validate()
        .unwrap();
        for temperature in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(
                Sampling {
                    temperature,
                    ..Sampling::default()
                }
                .validate()
                .is_err()
            );
        }
        for top_p in [0.0, -1.0, 1.01, f64::NAN, f64::INFINITY] {
            assert!(
                Sampling {
                    top_p,
                    ..Sampling::default()
                }
                .validate()
                .is_err()
            );
        }
    }

    #[test]
    fn carried_state_takes_a_chunk_only_inside_the_prompt() {
        // Dense: a chunk is taken while a prompt token stays before the last and the chunk fits
        // the context, rows past the prompt included.
        assert!(chunk_fits(0, 2, 4, 8, false));
        assert!(chunk_fits(4, 8, 4, 8, false));
        assert!(!chunk_fits(5, 8, 4, 8, false));
        assert!(!chunk_fits(7, 8, 4, 8, false));
        // Carried: every row must be a prompt token, the last one included.
        assert!(!chunk_fits(0, 2, 4, 8, true));
        assert!(chunk_fits(0, 5, 4, 8, true));
        assert!(chunk_fits(0, 4, 4, 8, true));
        assert!(chunk_fits(4, 8, 4, 16, true));
        assert!(!chunk_fits(4, 7, 4, 16, true));
        assert!(!chunk_fits(7, 8, 4, 16, true));
    }

    #[test]
    fn the_drafter_embeds_the_prompt_token_after_each_row() {
        // Past the prompt a row's next token is unknown: decode's token zero, whose cache row a
        // later step rewrites, or the chunk's own pick.
        assert_eq!(words(&next_tokens(&[5, 6, 7, 8], 1, 3, 0)), [7, 8, 0]);
        assert_eq!(words(&next_tokens(&[5], 0, 1, 0)), [0]);
        assert_eq!(
            words(&next_tokens(&[5, 6, 7, 8], 0, 4, CHUNK_PICK)),
            [6, 7, 8, CHUNK_PICK]
        );
    }

    #[test]
    fn the_window_covers_every_position_a_step_reads() {
        assert_eq!(window(0, 1, MAX_CONTEXT), WINDOW_STEP as i64);
        assert_eq!(window(WINDOW_STEP - 1, 1, MAX_CONTEXT), WINDOW_STEP as i64);
        assert_eq!(window(WINDOW_STEP, 1, MAX_CONTEXT), 2 * WINDOW_STEP as i64);
        assert_eq!(
            window(WINDOW_STEP - 64, 64, MAX_CONTEXT),
            WINDOW_STEP as i64
        );
        assert_eq!(
            window(WINDOW_STEP - 63, 64, MAX_CONTEXT),
            2 * WINDOW_STEP as i64
        );
        // A context short of a step, or past the last whole step, caps it.
        assert_eq!(window(3, 1, 8), 8);
        assert_eq!(window(MAX_CONTEXT - 1, 1, MAX_CONTEXT), MAX_CONTEXT as i64);
    }

    #[test]
    fn a_step_attends_through_its_window_ranges_program() {
        // One layer's attention priced for a short and a long range of windows, split here at
        // 32,768 positions: each launch runs only in its range.
        let attend = |id: &str, first: i64, last: i64| {
            serde_json::json!({"node_id": id, "kernel": "attend", "args": ["q", "y"],
                "grid": [[1], [1], [1]], "block": [[32], [1], [1]],
                "size_range": [WINDOW, first, last], "cuda": {"tma": []}})
        };
        let plan = serde_json::json!({
            "format": 1, "backend": "cuda", "inputs": ["q"], "outputs": ["y"],
            "buffers": [
                {"name": "q", "shape": [4], "dtype": "f32", "role": "input"},
                {"name": "y", "shape": [4], "dtype": "f32", "role": "output"}
            ],
            "kernels": {"attend": {"binary_key": "ab"}},
            "launches": [attend("attend0", 1, 32767), attend("attend0-long", 32768, MAX_CONTEXT as i64)]
        });
        let program = crate::artifact::Program::parse(&plan.to_string()).unwrap();
        let attends = |position: usize, rows: usize| {
            let env = Env::from([(WINDOW.to_owned(), window(position, rows, MAX_CONTEXT))]);
            let ran = program.launches.iter().filter(|l| l.runs_at(&env).unwrap());
            ran.map(|l| l.node_id.as_str()).collect::<Vec<_>>()
        };
        // The window steps by 4,096 positions: a chunk ending at 28,672 attends over the short
        // range's last window, one more position over the long range's first.
        assert_eq!(attends(0, 64), ["attend0"]);
        assert_eq!(attends(28_672 - 64, 64), ["attend0"]);
        assert_eq!(attends(28_672 - 63, 64), ["attend0-long"]);
        assert_eq!(attends(197_632, 3), ["attend0-long"]);
        assert_eq!(attends(MAX_CONTEXT - 1, 1), ["attend0-long"]);
        // A launch's range names the window, which every step sets.
        assert!(program.launches[0].runs_at(&Env::new()).is_err());
    }

    #[test]
    fn reject_invalid_geometry_and_prompt_before_submission() {
        let mut config = Config {
            version: GENERATION_FORMAT,
            context_length: 8,
            vocab_size: 32,
            prefill_sizes: vec![],
            eos_ids: vec![31],
            cache: vec!["keys".into()],
            state: BTreeMap::from([
                ("state".into(), "state_next".into()),
                ("history".into(), "history_next".into()),
            ]),
            vision: None,
            drafts: 0,
            batch_sizes: vec![8, 16],
        };
        config.validate().unwrap();
        // A verify step's reach must stay inside the context.
        config.drafts = 3;
        config.validate().unwrap();
        config.drafts = 4;
        assert!(config.validate().is_err());
        config.drafts = 0;
        // A buffer of the request memory is one thing.
        config.cache.push("state_next".into());
        assert!(config.validate().is_err());
        config.cache.clear();
        config.state.clear();
        config.validate_prompt(&[0, 31]).unwrap();
        for prompt in [vec![], vec![-1], vec![32], vec![1; 9]] {
            assert!(config.validate_prompt(&prompt).is_err());
        }
        for sizes in [vec![1], vec![9], vec![4, 4], vec![2, 4]] {
            config.prefill_sizes = sizes;
            assert!(config.validate().is_err());
        }
        config.prefill_sizes = vec![4, 2];
        config.validate().unwrap();
        config.prefill_sizes.clear();
        // Batched widths are several rows, narrowest first.
        for sizes in [vec![1, 8], vec![16, 8], vec![8, 8]] {
            config.batch_sizes = sizes;
            assert!(config.validate().is_err());
        }
        config.batch_sizes.clear();
        config.context_length = MAX_CONTEXT + 1;
        assert!(config.validate().is_err());
        config.context_length = 8;
        config.eos_ids = vec![32];
        assert!(config.validate().is_err());
    }
}
