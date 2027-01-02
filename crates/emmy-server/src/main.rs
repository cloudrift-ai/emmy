use anyhow::Result;
use clap::Parser;
use emmy_runtime::generation::Memory;
use emmy_server::{
    api::{App, router},
    worker::Worker,
};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::sync::{Semaphore, mpsc};

const DEFAULT_PORT: u16 = 8000;
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Parser)]
#[command(version, about = "Native Emmy text server")]
struct Args {
    #[arg(long)]
    artifact: PathBuf,
    #[arg(long)]
    model: String,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = DEFAULT_PORT)]
    port: u16,
    /// The longest prompt plus output budget a request may take; default: the pack's context.
    #[arg(long)]
    max_model_len: Option<usize>,
    /// Decode one token a step, leaving a pack's drafter unloaded.
    #[arg(long)]
    no_draft: bool,
    /// The most requests accepted at once; a request above them is answered busy.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    max_num_seqs: u32,
    /// Above one request, the fraction of the device's memory the request memory fills once the
    /// programs are loaded, as vLLM means it.
    #[arg(long, default_value_t = 0.9)]
    gpu_memory_utilization: f64,
    /// Above one request, the request memory's bytes in place of the utilization, as vLLM's
    /// `--kv-cache-memory-bytes` sizes its cache.
    #[arg(long)]
    kv_cache_memory_bytes: Option<usize>,
}
#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    anyhow::ensure!(
        args.gpu_memory_utilization > 0.0 && args.gpu_memory_utilization <= 1.0,
        "--gpu-memory-utilization must be in (0, 1]"
    );
    // One request at a time keeps today's footprint: one region of the whole context.
    anyhow::ensure!(
        args.max_num_seqs > 1 || args.kv_cache_memory_bytes.is_none(),
        "--kv-cache-memory-bytes sizes the request memory above one request"
    );
    let memory = match (args.max_num_seqs, args.kv_cache_memory_bytes) {
        (1, _) => Memory::Request,
        (_, Some(bytes)) => Memory::Bytes(bytes),
        (_, None) => Memory::Utilization(args.gpu_memory_utilization),
    };
    let active = args.max_num_seqs as usize;
    let (jobs, receiver) = mpsc::channel(active);
    let ready = Arc::new(AtomicBool::new(false));
    let shutdown = Arc::new(AtomicBool::new(false));
    let app = App {
        model: args.model,
        jobs,
        admission: Arc::new(Semaphore::new(active)),
        ready: ready.clone(),
        shutdown: shutdown.clone(),
    };
    let worker_ready = ready.clone();
    let worker_shutdown = shutdown.clone();
    let worker = std::thread::spawn(move || {
        let _readiness = Readiness(worker_ready.clone());
        match Worker::load(&args.artifact, args.max_model_len, !args.no_draft, memory) {
            Ok(worker) => worker.run(receiver, worker_ready, worker_shutdown),
            Err(e) => eprintln!("native startup failed: {e:#}"),
        }
    });
    let listener = tokio::net::TcpListener::bind((args.host.as_str(), args.port)).await?;
    let signal = async move {
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .expect("signal handler");
        tokio::select! { _ = tokio::signal::ctrl_c() => (), _ = terminate.recv() => () }
        shutdown.store(true, Ordering::Release);
        ready.store(false, Ordering::Release);
        // A stuck driver operation cannot be cancelled safely in-process.
        tokio::spawn(async {
            tokio::time::sleep(SHUTDOWN_TIMEOUT).await;
            std::process::exit(1);
        });
    };
    axum::serve(listener, router(app))
        .with_graceful_shutdown(signal)
        .await?;
    tokio::task::spawn_blocking(move || worker.join())
        .await?
        .map_err(|_| anyhow::anyhow!("runtime thread panicked"))?;
    Ok(())
}

struct Readiness(Arc<AtomicBool>);
impl Drop for Readiness {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}
