//! Keys of the kernels of a file, one JSON line each: with every trip free, and over every cell.
use emmy_ir::fingerprint::{self, Buffers, Cells, Kernel};
use emmy_ir::text::parse_body;
use emmy_ir::Name;
use serde_json::{Value, json};
fn run() {
    let args: Vec<String> = std::env::args().collect();
    let every = args.get(2).is_some_and(|a| a == "every");
    for line in std::fs::read_to_string(&args[1]).unwrap().lines() {
        let k: Value = serde_json::from_str(line).unwrap();
        let mut buffers = Buffers::new();
        if let Some(held) = k["buffers"].as_object() {
            for (n, t) in held { if let Ok(t) = t.as_str().unwrap().parse() { buffers.insert(Name::new(n), t); } }
        }
        let ask = |cells| match parse_body(k["body"].as_str().unwrap()).and_then(|b| fingerprint::key_of(Kernel::of(&b, &buffers, 4_000_000, cells))) {
            Ok(f) => f.text(), Err(e) => format!("refused: {e}") };
        let t = std::time::Instant::now();
        println!("{}", json!({"at": k["at"], "key": ask(Cells::Free), "s": t.elapsed().as_secs_f64(), "every": if every { ask(Cells::Every) } else { String::new() }}));
    }
}
fn main() { std::thread::Builder::new().stack_size(1 << 30).spawn(run).unwrap().join().unwrap(); }
