//! Persistent framed worker. stdout is reserved for control responses; tensors use binary files.

use anyhow::{Context, Result, ensure};
use emmy_runtime::{
    artifact::Artifact,
    cuda::{Device, Executor},
    generation::{Generator, Memory, Request as Generation, Sampling},
    vision::Image,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const PROTOCOL_VERSION: u32 = 1;
const FRAME_HEADER_BYTES: usize = size_of::<u64>();
const TOKEN_BYTES: usize = size_of::<i64>();
const MAX_CONTROL_FRAME_BYTES: u64 = 1024 * 1024;
const MILLISECONDS_PER_SECOND: f64 = 1000.0;
const GPU_ORDINAL: usize = 0;
const FAILURE_EXIT_CODE: i32 = 1;

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Command {
    Load {
        root: PathBuf,
        program: String,
    },
    Bind {
        inputs: BTreeMap<String, PathBuf>,
    },
    Run {
        warmup: u32,
        iterations: u32,
        capture: bool,
        outputs: BTreeMap<String, PathBuf>,
    },
    LoadGeneration {
        root: PathBuf,
        /// Whether a pack's verify program drafts at temperature zero; off, every step decodes one token.
        #[serde(default = "drafting")]
        draft: bool,
        /// The request memory's bytes; by default one request's at the whole context.
        memory: Option<usize>,
    },
    /// Admit a request and make it the one the steps take. The request they took before is
    /// retired, unless `keep` holds it for a later `request` to name.
    StartGeneration {
        prompt: PathBuf,
        #[serde(default)]
        sampling: Sampling,
        image: Option<ImageFiles>,
        /// The output budget its region holds; the rest of the context when absent.
        budget: Option<usize>,
        #[serde(default)]
        keep: bool,
    },
    /// A step of the request `request` names, which it makes the one later steps take, or of
    /// the one they take.
    GenerationStep {
        capture: bool,
        #[serde(default)]
        prefill: bool,
        logits: Option<PathBuf>,
        request: Option<u64>,
    },
    /// One batched step of the requests `requests` names, in that order: one row each, or a
    /// batched verify step's rows. `tokens` lists each request's tokens; `logits` receives each
    /// request's rows of them, the requests' order, a row inside its prompt included.
    GenerationBatch {
        requests: Vec<u64>,
        capture: bool,
        logits: Option<PathBuf>,
    },
    /// Retire the request `request` names.
    RetireGeneration {
        request: u64,
    },
    /// The request memory's free bytes and runs, and the device's free memory.
    GenerationMemory,
    Generate {
        prompt: PathBuf,
        max_new_tokens: usize,
        #[serde(default)]
        sampling: Sampling,
        capture: bool,
        output: PathBuf,
    },
    Release,
}

/// An image of a request as binary files: the tower's inputs by name, and every prompt token's
/// three M-RoPE positions (little-endian i64).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ImageFiles {
    tokens: usize,
    inputs: BTreeMap<String, PathBuf>,
    positions: PathBuf,
    #[serde(default)]
    capture: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    version: u32,
    command: Command,
}

fn read_frame(reader: &mut impl Read) -> Result<Option<Vec<u8>>> {
    let mut header = [0u8; FRAME_HEADER_BYTES];
    if reader.read(&mut header[..1])? == 0 {
        return Ok(None);
    }
    reader.read_exact(&mut header[1..])?;
    let size = u64::from_le_bytes(header);
    ensure!(
        size <= MAX_CONTROL_FRAME_BYTES,
        "control frame exceeds {MAX_CONTROL_FRAME_BYTES} bytes"
    );
    let mut bytes = vec![0; size as usize];
    reader.read_exact(&mut bytes)?;
    Ok(Some(bytes))
}

fn drafting() -> bool {
    true
}

fn read_tokens(path: &Path) -> Result<Vec<i64>> {
    let bytes = std::fs::read(path)?;
    let (tokens, remainder) = bytes.as_chunks::<TOKEN_BYTES>();
    ensure!(remainder.is_empty(), "invalid token payload size");
    Ok(tokens.iter().map(|&b| i64::from_le_bytes(b)).collect())
}

/// Persistent execution state. Programs drop before the device they use.
#[derive(Default)]
struct Worker {
    /// The requests admitted, by number, and the one the steps take.
    requests: BTreeMap<u64, Generation>,
    active: Option<u64>,
    admitted: u64,
    generator: Option<Generator>,
    executor: Option<Executor>,
    context: Option<Device>,
}

impl Worker {
    fn handle(&mut self, frame: &[u8]) -> Result<Value> {
        let request: Request = serde_json::from_slice(frame)?;
        ensure!(
            request.version == PROTOCOL_VERSION,
            "unsupported control protocol version"
        );
        match request.command {
            Command::Load { root, program } => self.load(&root, &program),
            Command::Bind { inputs } => self.bind(inputs),
            Command::Run {
                warmup,
                iterations,
                capture,
                outputs,
            } => self.run(warmup, iterations, capture, outputs),
            Command::LoadGeneration {
                root,
                draft,
                memory,
            } => self.load_generation(&root, draft, memory),
            Command::StartGeneration {
                prompt,
                sampling,
                image,
                budget,
                keep,
            } => self.start_generation(&prompt, sampling, image, budget, keep),
            Command::GenerationStep {
                capture,
                prefill,
                logits,
                request,
            } => self.generation_step(capture, prefill, logits, request),
            Command::GenerationBatch {
                requests,
                capture,
                logits,
            } => self.generation_batch(&requests, capture, logits),
            Command::RetireGeneration { request } => {
                let generator = self.generator.as_mut().context("no loaded generator")?;
                let retired = self.requests.remove(&request).context("no such request")?;
                generator.retire(retired);
                self.active = self.active.filter(|&active| active != request);
                Ok(json!({"retired": request}))
            }
            Command::GenerationMemory => {
                let generator = self.generator.as_ref().context("no loaded generator")?;
                let (free, runs) = generator.free_memory();
                let (device, _) = self.device()?.memory()?;
                Ok(json!({"free": free, "runs": runs, "device_free": device}))
            }
            Command::Generate {
                prompt,
                max_new_tokens,
                sampling,
                capture,
                output,
            } => self.generate(&prompt, max_new_tokens, sampling, capture, &output),
            Command::Release => {
                self.release();
                Ok(json!({"released": true}))
            }
        }
    }

    fn device(&mut self) -> Result<&Device> {
        match self.context {
            Some(ref device) => Ok(device),
            None => Ok(self.context.insert(Device::new(GPU_ORDINAL)?)),
        }
    }

    fn release(&mut self) {
        self.requests.clear();
        self.active = None;
        self.generator = None;
        self.executor = None;
    }

    fn load(&mut self, root: &Path, program: &str) -> Result<Value> {
        let started = Instant::now();
        let artifact = Artifact::load(root, program)?;
        let artifact_ms = started.elapsed().as_secs_f64() * MILLISECONDS_PER_SECOND;
        self.release();
        let started = Instant::now();
        let device = self.device()?;
        let context_ms = started.elapsed().as_secs_f64() * MILLISECONDS_PER_SECOND;
        let executor = Executor::load(device, artifact)?;
        let response = json!({"loaded": true, "artifact_ms": artifact_ms, "context_ms": context_ms,
            "load_times_ms": executor.load_times_ms});
        self.executor = Some(executor);
        Ok(response)
    }

    fn bind(&mut self, inputs: BTreeMap<String, PathBuf>) -> Result<Value> {
        let executor = self.executor.as_mut().context("no loaded program")?;
        for (name, path) in inputs {
            executor.bind(&name, &std::fs::read(path)?)?;
        }
        Ok(json!({"bound": true}))
    }

    fn run(
        &mut self,
        warmup: u32,
        iterations: u32,
        capture: bool,
        outputs: BTreeMap<String, PathBuf>,
    ) -> Result<Value> {
        let executor = self.executor.as_mut().context("no loaded program")?;
        let metrics = executor.execute(warmup, iterations, capture)?;
        let started = Instant::now();
        for (name, path) in outputs {
            std::fs::write(path, executor.output(&name)?)?;
        }
        Ok(
            json!({"time_ms": metrics.time_ms, "captured": capture, "metrics": metrics,
            "output_ms": started.elapsed().as_secs_f64() * MILLISECONDS_PER_SECOND}),
        )
    }

    fn load_generation(
        &mut self,
        root: &Path,
        draft: bool,
        memory: Option<usize>,
    ) -> Result<Value> {
        self.release();
        let memory = memory.map_or(Memory::Request, Memory::Bytes);
        self.generator = Some(Generator::load(self.device()?, root, draft, memory)?);
        Ok(json!({"loaded": true}))
    }

    fn start_generation(
        &mut self,
        prompt: &Path,
        sampling: Sampling,
        image: Option<ImageFiles>,
        budget: Option<usize>,
        keep: bool,
    ) -> Result<Value> {
        let generator = self.generator.as_mut().context("no loaded generator")?;
        if let Some(active) = self.active.take().filter(|_| !keep) {
            generator.retire(self.requests.remove(&active).context("no such request")?);
        }
        let prompt = read_tokens(prompt)?;
        let request = match image {
            None => generator.admit(&prompt, sampling, budget)?,
            Some(files) => {
                let positions = read_tokens(&files.positions)?;
                ensure!(positions.len() % 3 == 0, "invalid M-RoPE positions");
                let inputs = files
                    .inputs
                    .iter()
                    .map(|(name, path)| Ok((name.clone(), std::fs::read(path)?)))
                    .collect::<Result<_>>()?;
                let image = Image {
                    tokens: files.tokens,
                    inputs,
                    positions: positions.as_chunks::<3>().0.to_vec(),
                };
                generator.admit_image(&prompt, &image, files.capture, sampling, budget)?
            }
        };
        self.admitted += 1;
        self.requests.insert(self.admitted, request);
        self.active = Some(self.admitted);
        Ok(json!({"started": true, "request": self.admitted}))
    }

    fn generation_step(
        &mut self,
        capture: bool,
        prefill: bool,
        logits: Option<PathBuf>,
        request: Option<u64>,
    ) -> Result<Value> {
        let generator = self.generator.as_mut().context("no loaded generator")?;
        let id = request.or(self.active).context("no started generation")?;
        let request = self.requests.get_mut(&id).context("no such request")?;
        self.active = Some(id);
        let tokens = if prefill {
            generator.advance(request, capture, false)?
        } else {
            generator
                .step(request, capture, false)?
                .into_iter()
                .collect()
        };
        // The logits of each generated token's row: none for a chunk that generated none.
        if let Some(path) = logits
            && (!prefill || !tokens.is_empty())
        {
            std::fs::write(path, generator.logits(request)?)?;
        }
        Ok(json!({"tokens": tokens, "position": request.position()}))
    }

    fn generation_batch(
        &mut self,
        ids: &[u64],
        capture: bool,
        logits: Option<PathBuf>,
    ) -> Result<Value> {
        let generator = self.generator.as_mut().context("no loaded generator")?;
        let mut held: BTreeMap<u64, &mut Generation> = self
            .requests
            .iter_mut()
            .filter(|(id, _)| ids.contains(id))
            .map(|(id, request)| (*id, request))
            .collect();
        // Named twice, a request is missing the second time.
        let mut requests = ids
            .iter()
            .map(|id| held.remove(id).context("no such request"))
            .collect::<Result<Vec<_>>>()?;
        let tokens = generator.batch(&mut requests, capture, false)?;
        if let Some(path) = logits {
            std::fs::write(path, generator.batch_logits(&requests)?)?;
        }
        let positions: Vec<usize> = requests.iter().map(|r| r.position()).collect();
        Ok(json!({"tokens": tokens, "positions": positions}))
    }

    fn generate(
        &mut self,
        prompt: &Path,
        max_new_tokens: usize,
        sampling: Sampling,
        capture: bool,
        output: &Path,
    ) -> Result<Value> {
        // Its own request, admitted and retired around it, in place of the one the steps take.
        let generator = self.generator.as_mut().context("no loaded generator")?;
        if let Some(active) = self.active.take() {
            generator.retire(self.requests.remove(&active).context("no such request")?);
        }
        let tokens =
            generator.generate(&read_tokens(prompt)?, max_new_tokens, capture, sampling)?;
        let bytes: Vec<u8> = tokens.iter().flat_map(|(t, _)| t.to_le_bytes()).collect();
        std::fs::write(output, bytes)?;
        let token_ms: Vec<f64> = tokens
            .iter()
            .map(|(_, at)| at.as_secs_f64() * MILLISECONDS_PER_SECOND)
            .collect();
        Ok(json!({"generated_tokens": tokens.len(), "token_ms": token_ms}))
    }
}

fn main() -> Result<()> {
    ensure!(
        std::env::args().len() == 1,
        "worker accepts no arguments; select a GPU with CUDA_VISIBLE_DEVICES"
    );
    let mut input = std::io::stdin().lock();
    let mut output = std::io::stdout().lock();
    let mut worker = Worker::default();
    while let Some(frame) = read_frame(&mut input)? {
        let response = worker.handle(&frame);
        let failed = response.is_err();
        let value = match response {
            Ok(value) => json!({"version": PROTOCOL_VERSION, "result": value}),
            Err(error) => {
                json!({"version": PROTOCOL_VERSION, "error": format!("{error:#}"), "retire": true})
            }
        };
        let bytes = serde_json::to_vec(&value)?;
        output.write_all(&(bytes.len() as u64).to_le_bytes())?;
        output.write_all(&bytes)?;
        output.flush()?;
        if failed {
            // A CUDA fault may poison the context. Do not wait on or reuse its allocations.
            std::process::exit(FAILURE_EXIT_CODE);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn framing_rejects_truncation_and_oversized_metadata() {
        assert!(read_frame(&mut &[][..]).unwrap().is_none());
        assert!(read_frame(&mut &[1][..]).is_err());
        assert!(read_frame(&mut &((MAX_CONTROL_FRAME_BYTES + 1).to_le_bytes())[..]).is_err());
        let bytes = [3u64.to_le_bytes().as_slice(), b"ab"].concat();
        assert!(read_frame(&mut bytes.as_slice()).is_err());
    }

    #[test]
    fn protocol_reads_operations_and_rejects_unknown_fields() {
        assert!(
            serde_json::from_value::<Request>(
                json!({"version":PROTOCOL_VERSION,"command":{"op":"release"}})
            )
            .is_ok()
        );
        assert!(
            serde_json::from_value::<Request>(
                json!({"version":PROTOCOL_VERSION,"command":{"op":"release"},"extra":true})
            )
            .is_err()
        );
    }
}
