//! One thread owns text processing and CUDA state. Channel closure cancels future steps.
use crate::{
    api::{ApiError, Job, Output, Request},
    text::{Decoder, Text},
    vision::Processor,
};
use anyhow::{Result, anyhow, ensure};
use emmy_runtime::{
    cuda::Device,
    generation::{Generator, Memory, Request as GenerationRequest},
    vision::Image,
};
use std::{
    collections::VecDeque,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::mpsc;

const OUTPUT_POLL: Duration = Duration::from_millis(5);

pub struct Worker {
    generator: Generator,
    text: Text,
    /// A pack that answers images: the processor that prepares them for its tower.
    images: Option<Processor>,
    context: usize,
    eos: Vec<i64>,
}
impl Worker {
    /// Load the pack at `root`, serving requests of at most `context` tokens: the pack's own when
    /// `None`; with `draft` off a pack's drafter stays unloaded. The request memory takes `memory`.
    pub fn load(root: &Path, context: Option<usize>, draft: bool, memory: Memory) -> Result<Self> {
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("manifest.json"))?)?;
        let config = &manifest["key"]["generation"];
        let capacity = config["context_length"].as_u64().unwrap_or(0) as usize;
        let context = context.unwrap_or(capacity);
        anyhow::ensure!(
            context > 0 && context <= capacity,
            "invalid context capacity"
        );
        let eos = serde_json::from_value(config["eos_ids"].clone())?;
        let text = Text::load(root)?;
        let images = Processor::load(root, serde_json::from_value(config["vision"].clone())?)?;
        let generator = Generator::load(&Device::new(0)?, root, draft, memory)?;
        Ok(Self {
            generator,
            text,
            images,
            context,
            eos,
        })
    }

    /// Serve the jobs until the channel closes or shutdown: the scheduler. Accepted requests
    /// wait in arrival order and are admitted while the request memory holds the oldest, so
    /// none is skipped. Each turn runs either the oldest running request's own step (a prefill
    /// chunk, or a step of a prompt that carries an image) or one batched turn of every other
    /// running request, alternating while both wait. A request whose output is full sits out
    /// until its client reads, and a request that ends, is cancelled or whose client leaves is
    /// retired, its region freed, before its admission is released.
    ///
    /// A thread of its own prepares each arrived prompt, an image's download included, so a slow
    /// preparation holds back only the requests that arrived after it.
    pub fn run(
        self,
        mut jobs: mpsc::Receiver<Job>,
        ready: Arc<AtomicBool>,
        shutdown: Arc<AtomicBool>,
    ) {
        let Self {
            generator,
            text,
            images,
            context,
            eos,
        } = self;
        let prepare = Prepare {
            text: &text,
            images: images.as_ref(),
            context,
        };
        let (accepted, prepared) = std::sync::mpsc::channel::<Waiting>();
        std::thread::scope(|scope| {
            let shutdown = &shutdown;
            scope.spawn(move || {
                while let Some(job) = jobs.blocking_recv() {
                    let Some(w) = prepare.accept(job, shutdown) else {
                        continue;
                    };
                    // The scheduler has stopped: it failed, or the server shuts down.
                    if let Err(std::sync::mpsc::SendError(w)) = accepted.send(w) {
                        send(&w.job, Output::Error(ApiError::unavailable()), shutdown);
                    }
                }
            });
            schedule(generator, prepared, &text, &eos, &ready, shutdown);
        });
    }
}

/// The scheduler over the prepared requests `prepared` gives, in arrival order, until it closes
/// or shutdown ([`Worker::run`]).
fn schedule(
    mut generator: Generator,
    prepared: std::sync::mpsc::Receiver<Waiting>,
    text: &Text,
    eos: &[i64],
    ready: &AtomicBool,
    shutdown: &AtomicBool,
) {
    let mut waiting: VecDeque<Waiting> = VecDeque::new();
    let mut running: Vec<Running> = Vec::new();
    // Finished requests whose last outputs wait for room in their channel.
    let mut closing: Vec<(Job, VecDeque<Output>)> = Vec::new();
    let mut alone_next = true;
    ready.store(true, Ordering::Release);
    loop {
        let idle = waiting.is_empty() && running.is_empty() && closing.is_empty();
        if idle {
            match prepared.recv() {
                Ok(w) => waiting.push_back(w),
                Err(_) => break,
            }
        }
        waiting.extend(prepared.try_iter());
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        let step = (|| -> Result<bool> {
            waiting.retain(|w| !cancelled(&w.job, shutdown));
            for r in extract(&mut running, |r| cancelled(&r.job, shutdown)) {
                generator.retire(r.request);
            }
            closing.retain_mut(|(job, held)| flush(job, held, shutdown) == Flush::Pending);
            admit(&mut generator, &mut waiting, &mut running, text, eos)?;
            for r in &mut running {
                flush(&r.job, &mut r.held, shutdown);
            }
            let states: Vec<_> = running
                .iter()
                .map(|r| (r.held.is_empty(), generator.alone(&r.request)))
                .collect();
            let Some(next) = turn(&states, alone_next) else {
                return Ok(false);
            };
            let stepped = match next {
                Turn::Alone(index) => {
                    alone_next = false;
                    let r = &mut running[index];
                    let tokens =
                        generator.advance(&mut r.request, true, r.job.request.ignore_eos)?;
                    vec![(index, tokens)]
                }
                Turn::Together(indices) => {
                    alone_next = true;
                    together(&mut generator, &mut running, &indices)?
                }
            };
            for (index, tokens) in stepped {
                running[index].deliver(tokens)?;
            }
            for r in extract(&mut running, |r| r.done) {
                generator.retire(r.request);
                let (job, mut held) = (r.job, r.held);
                if flush(&job, &mut held, shutdown) == Flush::Pending {
                    closing.push((job, held));
                }
            }
            Ok(true)
        })();
        match step {
            Ok(true) => (),
            Ok(false) => std::thread::sleep(OUTPUT_POLL),
            Err(error) => {
                // No retry and no new work after any execution/text-decoding failure.
                eprintln!("native request failed: {error:#}");
                ready.store(false, Ordering::Release);
                // Synchronize/release device state before the jobs release admission.
                drop(generator);
                let jobs = running.into_iter().map(|r| r.job);
                let jobs = jobs.chain(waiting.into_iter().map(|w| w.job));
                fail(
                    jobs.chain(closing.into_iter().map(|(job, _)| job)),
                    shutdown,
                );
                return;
            }
        }
    }
    ready.store(false, Ordering::Release);
    for r in running {
        generator.retire(r.request);
    }
}

/// What prepares an accepted request's prompt: the tokenizer and template, the image processor of
/// a pack that answers images, and the context a request must fit.
struct Prepare<'a> {
    text: &'a Text,
    images: Option<&'a Processor>,
    context: usize,
}

impl Prepare<'_> {
    /// A request's prompt tokens, and its image when a message carries one: the tower's inputs
    /// and the prompt's M-RoPE positions, its placeholder grown to the image's tokens.
    fn prompt(&self, r: &Request) -> Result<(Vec<i64>, Option<Image>)> {
        let (ids, image) = if let Some(messages) = &r.messages {
            let urls: Vec<&str> = messages.iter().flat_map(|m| m.images()).collect();
            let ids = self.text.encode(&self.text.render(messages)?, true)?;
            if let Some(&url) = urls.first() {
                let processor = self
                    .images
                    .ok_or_else(|| anyhow!("this model serves no images"))?;
                ensure!(urls.len() == 1, "a request carries one image at most");
                let (ids, image) = processor.expand(&ids, processor.prepare(url)?)?;
                (ids, Some(image))
            } else {
                (ids, None)
            }
        } else {
            (
                self.text
                    .encode(r.prompt.as_deref().unwrap_or_default(), false)?,
                None,
            )
        };
        ensure!(
            !ids.is_empty() && ids.len() <= self.context && r.budget() <= self.context - ids.len(),
            "prompt and output budget must fit the context"
        );
        Ok((ids, image))
    }

    /// Prepare an arrived job's prompt and tell its client it started; an invalid request is
    /// answered here, and one with no output budget finishes here.
    fn accept(&self, job: Job, shutdown: &AtomicBool) -> Option<Waiting> {
        let started = Instant::now();
        let (ids, image) = match self.prompt(&job.request) {
            Ok(prompt) => prompt,
            Err(e) => {
                send(
                    &job,
                    Output::Error(ApiError::invalid(e.to_string())),
                    shutdown,
                );
                return None;
            }
        };
        if !send(&job, Output::Started(ids.len()), shutdown) {
            return None;
        }
        if job.request.budget() == 0 {
            let finished = Output::Finished {
                completion_tokens: 0,
                reason: "length",
            };
            send(&job, finished, shutdown);
            return None;
        }
        Some(Waiting {
            job,
            ids,
            image,
            prepared: started.elapsed(),
        })
    }
}

/// An accepted request that waits for its region: its job and its prepared prompt.
struct Waiting {
    job: Job,
    ids: Vec<i64>,
    image: Option<Image>,
    prepared: Duration,
}

/// An admitted request: its job, its request record, its text decoder and the outputs that wait
/// for room in its channel.
struct Running<'a> {
    job: Job,
    request: GenerationRequest,
    decoder: Decoder<'a>,
    held: VecDeque<Output>,
    done: bool,
}

impl Running<'_> {
    /// Take a step's tokens: the output budget takes only the leading ones of a verify step's,
    /// and an EOS or a stop string ends the request, its last text and finish held to send.
    fn deliver(&mut self, tokens: Vec<i64>) -> Result<()> {
        let budget = self.job.request.budget();
        for token in tokens {
            if self.decoder.token_count() == budget || self.decoder.stopped() {
                break;
            }
            let text = self.decoder.push(token)?;
            if !text.is_empty() {
                self.held.push_back(Output::Text(text));
            }
        }
        if self.decoder.token_count() == budget || self.decoder.stopped() {
            let text = self.decoder.finish()?;
            if !text.is_empty() {
                self.held.push_back(Output::Text(text));
            }
            self.held.push_back(Output::Finished {
                completion_tokens: self.decoder.token_count(),
                reason: self.decoder.reason(),
            });
            self.done = true;
        }
        Ok(())
    }
}

/// Admit waiting requests in arrival order while the request memory holds the oldest; one that
/// carries an image also waits while another image's prompt holds the tower.
fn admit<'a>(
    generator: &mut Generator,
    waiting: &mut VecDeque<Waiting>,
    running: &mut Vec<Running<'a>>,
    text: &'a Text,
    eos: &'a [i64],
) -> Result<()> {
    while let Some(w) = waiting.front() {
        let r = &w.job.request;
        let (sampling, budget) = (r.sampling(), Some(r.budget()));
        if (w.image.is_some() && generator.holds_image())
            || !generator.fits(w.ids.len(), sampling, budget)
        {
            break;
        }
        // The request leaves the queue once admitted: a failed admission leaves it to be told.
        let request = match &w.image {
            Some(image) => {
                let started = Instant::now();
                let request = generator.admit_image(&w.ids, image, true, sampling, budget)?;
                // What an image costs before prefill: the adapter's processing and the tower's run.
                eprintln!(
                    "image: {} tokens, prepared in {:.1} ms, tower {:.1} ms",
                    image.tokens,
                    w.prepared.as_secs_f64() * 1e3,
                    started.elapsed().as_secs_f64() * 1e3
                );
                request
            }
            None => generator.admit(&w.ids, sampling, budget)?,
        };
        let w = waiting.pop_front().expect("a waiting request");
        let r = &w.job.request;
        let eos = if r.ignore_eos { &[][..] } else { eos };
        let decoder = Decoder::new(&text.tokenizer, eos, r.stops());
        running.push(Running {
            job: w.job,
            request,
            decoder,
            held: VecDeque::new(),
            done: false,
        });
    }
    Ok(())
}

/// One batched turn over the running requests at `indices`, in arrival order: batched steps of
/// at most the widest batched program's requests, a group of one, or every group of a generator
/// with no batched programs, taking its own step. Returns each request's tokens. The text
/// decoder owns each request's EOS, so a batched step stops none.
fn together(
    generator: &mut Generator,
    running: &mut [Running],
    indices: &[usize],
) -> Result<Vec<(usize, Vec<i64>)>> {
    let width = generator.batch_width().max(1);
    let mut stepped = Vec::with_capacity(indices.len());
    for group in indices.chunks(width) {
        if let [index] = group {
            let r = &mut running[*index];
            let tokens = generator.advance(&mut r.request, true, r.job.request.ignore_eos)?;
            stepped.push((*index, tokens));
            continue;
        }
        let mut requests: Vec<&mut GenerationRequest> = running
            .iter_mut()
            .enumerate()
            .filter(|(index, _)| group.contains(index))
            .map(|(_, r)| &mut r.request)
            .collect();
        let tokens = generator.batch(&mut requests, true, true)?;
        stepped.extend(
            group
                .iter()
                .zip(tokens)
                .map(|(&index, token)| (index, token.into_iter().collect())),
        );
    }
    Ok(stepped)
}

/// What the scheduler runs next.
#[derive(Debug, PartialEq)]
enum Turn {
    /// The step of the running request at this index that is its own.
    Alone(usize),
    /// A batched turn of the running requests at these indices.
    Together(Vec<usize>),
}

/// The next turn, from each running request's `(ready, alone)` in arrival order: whether its
/// output has room, and whether its next step is its own. The oldest ready request whose step is
/// its own takes it, or every ready one whose step is not shares a batched turn; while both wait
/// they alternate, `alone_next` saying whose turn it is. `None` when no request is ready.
fn turn(states: &[(bool, bool)], alone_next: bool) -> Option<Turn> {
    let alone = states.iter().position(|&(ready, alone)| ready && alone);
    let together: Vec<usize> = (0..states.len())
        .filter(|&index| states[index] == (true, false))
        .collect();
    match alone {
        Some(index) if alone_next || together.is_empty() => Some(Turn::Alone(index)),
        _ if !together.is_empty() => Some(Turn::Together(together)),
        _ => None,
    }
}

/// Remove the items `predicate` picks from `items`, keeping the order of the rest.
fn extract<T>(items: &mut Vec<T>, predicate: impl Fn(&T) -> bool) -> Vec<T> {
    let (picked, kept) = std::mem::take(items).into_iter().partition(predicate);
    *items = kept;
    picked
}

#[derive(Debug, PartialEq)]
enum Flush {
    /// Every held output is sent, or the client has left.
    Done,
    /// The channel is full: the rest stay held.
    Pending,
}

/// Send the held outputs while the channel has room.
fn flush(job: &Job, held: &mut VecDeque<Output>, shutdown: &AtomicBool) -> Flush {
    while let Some(item) = held.pop_front() {
        if cancelled(job, shutdown) {
            held.clear();
            return Flush::Done;
        }
        match job.output.try_send(item) {
            Ok(()) => (),
            Err(mpsc::error::TrySendError::Closed(_)) => {
                held.clear();
                return Flush::Done;
            }
            Err(mpsc::error::TrySendError::Full(item)) => {
                held.push_front(item);
                return Flush::Pending;
            }
        }
    }
    Flush::Done
}
/// Tell every job the server failed: each takes its error once its channel has room, so a
/// client that does not read holds back no other's.
fn fail(jobs: impl Iterator<Item = Job>, shutdown: &AtomicBool) {
    let error = || VecDeque::from([Output::Error(ApiError::unavailable())]);
    let mut failing: Vec<_> = jobs.map(|job| (job, error())).collect();
    loop {
        failing.retain_mut(|(job, held)| flush(job, held, shutdown) == Flush::Pending);
        if failing.is_empty() {
            return;
        }
        std::thread::sleep(OUTPUT_POLL);
    }
}
fn cancelled(job: &Job, shutdown: &AtomicBool) -> bool {
    job.output.is_closed() || shutdown.load(Ordering::Acquire)
}
fn send(job: &Job, mut item: Output, shutdown: &AtomicBool) -> bool {
    loop {
        if cancelled(job, shutdown) {
            return false;
        }
        match job.output.try_send(item) {
            Ok(()) => return true,
            Err(mpsc::error::TrySendError::Closed(_)) => return false,
            Err(mpsc::error::TrySendError::Full(value)) => {
                item = value;
                std::thread::sleep(OUTPUT_POLL);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::Request;
    use tokio::sync::Semaphore;

    #[test]
    fn turns_alternate_and_keep_arrival_order() {
        // (ready, alone): two prompts with chunks left, two requests past theirs.
        let states = [(true, false), (true, true), (true, false), (true, true)];
        assert_eq!(turn(&states, true), Some(Turn::Alone(1)));
        assert_eq!(turn(&states, false), Some(Turn::Together(vec![0, 2])));
        // With one kind waiting it runs whatever the alternation says.
        assert_eq!(
            turn(&[(true, false), (true, false)], true),
            Some(Turn::Together(vec![0, 1]))
        );
        assert_eq!(
            turn(&[(true, true), (true, true)], false),
            Some(Turn::Alone(0))
        );
        // A request whose output is full sits out; the next prompt takes the chunk.
        let states = [(false, true), (true, true), (false, false)];
        assert_eq!(turn(&states, false), Some(Turn::Alone(1)));
        assert_eq!(turn(&[(false, true), (false, false)], true), None);
        assert_eq!(turn(&[], true), None);
    }

    #[test]
    fn a_failure_reaches_every_client_while_one_does_not_read() {
        let semaphore = Arc::new(Semaphore::new(2));
        let job = |capacity| {
            let (output, receiver) = mpsc::channel(capacity);
            let request = r#"{"model":"test","prompt":"hi"}"#;
            let job = Job {
                request: serde_json::from_str::<Request>(request).unwrap(),
                output,
                _permit: semaphore.clone().try_acquire_owned().unwrap(),
            };
            (job, receiver)
        };
        // The first client's channel is full and it does not read; the second's has room.
        let ((full, mut unread), (open, mut reading)) = (job(1), job(1));
        full.output
            .try_send(Output::Started(1))
            .unwrap_or_else(|_| panic!("empty channel"));
        let shutdown = Arc::new(AtomicBool::new(false));
        let flag = shutdown.clone();
        let worker = std::thread::spawn(move || fail([full, open].into_iter(), &flag));
        assert!(matches!(reading.blocking_recv(), Some(Output::Error(_))));
        assert!(matches!(unread.blocking_recv(), Some(Output::Started(1))));
        assert!(matches!(unread.blocking_recv(), Some(Output::Error(_))));
        worker.join().unwrap();
        assert_eq!(semaphore.available_permits(), 2);
    }

    #[test]
    fn bounded_output_cancels_without_releasing_admission_early() {
        let semaphore = Arc::new(Semaphore::new(1));
        let (output, receiver) = mpsc::channel(1);
        let job = Job {
            request: serde_json::from_str::<Request>(r#"{"model":"test","prompt":"hi"}"#).unwrap(),
            output,
            _permit: semaphore.clone().try_acquire_owned().unwrap(),
        };
        job.output
            .try_send(Output::Started(1))
            .unwrap_or_else(|_| panic!("empty channel"));
        let shutdown = Arc::new(AtomicBool::new(false));
        let flag = shutdown.clone();
        let worker = std::thread::spawn(move || {
            assert!(!send(&job, Output::Text("blocked".into()), &flag));
            assert_eq!(job._permit.num_permits(), 1);
        });
        assert_eq!(semaphore.available_permits(), 0);
        drop(receiver);
        worker.join().unwrap();
        assert_eq!(semaphore.available_permits(), 1);
    }
}
