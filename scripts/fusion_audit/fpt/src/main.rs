//! Scratch: the key of stored kernels, timed, with what its runs cost.
use emmy_ir::fingerprint::{self, Buffers, Cells, Kernel, probe};
use emmy_ir::text::parse_body;
use emmy_ir::Name;
use serde_json::{Value, json};
use std::time::Instant;

const LIMIT: u64 = 2_000_000;

/// The key of `body` as the setting asks for it.
fn told(setting: &str, body: &emmy_ir::body::Body, buffers: &Buffers) -> emmy_ir::Result<fingerprint::Fingerprint> {
    let nest;
    let body = if setting.contains("digits=1") { nest = fingerprint::in_digits(body)?; &nest } else { body };
    let limit = setting.split(',').find_map(|p| p.strip_prefix("limit=")).map_or(LIMIT, |l| l.parse().unwrap());
    let told = |kernel: Kernel| fingerprint::key_of(kernel);
    let kept = || told(Kernel::of(body, buffers, LIMIT, Cells::Kept));
    let free = || told(Kernel::of(body, buffers, LIMIT, Cells::Free));
    if setting.contains("over=free-first") {
        // Every trip free, and every cell of a short kernel where that is not told.
        free().or_else(|refused| fingerprint::or_kept(body, buffers, 10_000, &told).map_err(|_| refused))
    } else if setting.contains("over=free") {
        free()
    } else if setting.contains("over=kept-first") {
        // The kept cells where they are told, else every cell.
        kept().or_else(|_| fingerprint::or_kept(body, buffers, limit, &told))
    } else if setting.contains("over=final") {
        // Every cell of a short kernel, else the kept cells. No long run over every cell.
        fingerprint::or_kept(body, buffers, 10_000, &told).or_else(|_| kept())
    } else if setting.contains("over=best") {
        // The kept cells, and every cell of a short kernel where they are not told.
        let kept = kept();
        kept.or_else(|refused| fingerprint::or_kept(body, buffers, 10_000, &told).map_err(|_| refused))
    } else if setting.contains("over=short-first") {
        // Every cell of a short kernel, else the kept cells where they are told, else every cell.
        fingerprint::or_kept(body, buffers, 10_000, &told).or_else(|_| fingerprint::or_kept(body, buffers, limit, &told))
    } else if setting.contains("over=kept") {
        kept()
    } else {
        fingerprint::or_kept(body, buffers, limit, &told)
    }
}

/// The two keys of each pair of a file, under each setting.
fn pairs(file: &str, wanted: &[String]) {
    for line in std::fs::read_to_string(file).unwrap().lines() {
        let pair: Value = serde_json::from_str(line).unwrap();
        for setting in wanted {
            probe::set(settings(setting));
            let key = |side: &str| match parse_body(pair[side].as_str().unwrap()) {
                Ok(body) => told(setting, &body, &Buffers::new()).map_or_else(|why| format!("refused: {why}"), |found| found.text()),
                Err(why) => format!("refused: not read: {why}"),
            };
            println!("{}", json!({"at": pair["at"], "setting": setting, "a": key("a"), "b": key("b")}));
        }
    }
}

/// The fingerprint of each kernel of a file with its buffers told by their names, under each setting.
fn named(file: &str, wanted: &[String]) {
    for line in std::fs::read_to_string(file).unwrap().lines() {
        let k: Value = serde_json::from_str(line).unwrap();
        let mut out = vec![];
        for setting in wanted {
            probe::set(settings(setting));
            let mut buffers = Buffers::new();
            if let Some(held) = k["buffers"].as_object() {
                for (name, ty) in held { buffers.insert(Name::new(name), ty.as_str().unwrap().parse().unwrap()); }
            }
            let cells = if setting.contains("over=free") { Cells::Free } else if setting.contains("over=kept") { Cells::Kept } else { Cells::Every };
            if setting.contains("symbols=1") {
                let found = parse_body(k["body"].as_str().unwrap()).and_then(|body| {
                    let body = if setting.contains("digits=1") { fingerprint::in_digits(&body)? } else { body };
                    let places: Vec<(Name, usize)> = fingerprint::named_sizes(&body)?.into_iter().zip(0..).collect();
                    let kernel = Kernel { places: &places, ..Kernel::of(&body, &buffers, LIMIT, Cells::Free) };
                    fingerprint::symbols_under(kernel, &fingerprint::by_name, String::new())
                });
                out.push(found.map_or_else(|why| format!("refused: {why}"), |f| f.key.text()));
                continue;
            }
            out.push(match parse_body(k["body"].as_str().unwrap()).and_then(|b| if setting.contains("digits=1") { fingerprint::in_digits(&b) } else { Ok(b) }) {
                Ok(body) => fingerprint::fingerprint_of(Kernel::of(&body, &buffers, LIMIT, cells), &fingerprint::by_name).map_or_else(|why| format!("refused: {why}"), |f| f.text()),
                Err(why) => format!("refused: not read: {why}"),
            });
        }
        println!("{}", json!({"at": k["at"], "keys": out}));
    }
}

/// Each kernel of a file in its other forms, one JSON line each: as it stands, written out, and in normal form.
fn forms(file: &str) {
    use emmy_ir::{normalize, text::body_text};
    for line in std::fs::read_to_string(file).unwrap().lines() {
        let k: Value = serde_json::from_str(line).unwrap();
        let Ok(body) = parse_body(k["body"].as_str().unwrap()) else { continue };
        let text = |of: emmy_ir::Result<emmy_ir::body::Body>| of.and_then(|b| body_text(&b)).ok();
        println!("{}", json!({"at": k["at"], "written": text(normalize::written_out(&body)), "normal": text(normalize::normalize_body(&body)), "digits": text(normalize::loops_in_their_digits(&body)), "calls": text(normalize::expand_calls(&body))}));
    }
}

/// The symbolic key of kernels, with its size: all of a file, or those asked for.
fn symbolic(file: &str, setting: &str, wanted: &[String], print: bool) {
    let wanted: Vec<u64> = wanted.iter().map(|a| a.parse().unwrap()).collect();
    for line in std::fs::read_to_string(file).unwrap().lines() {
        let k: Value = serde_json::from_str(line).unwrap();
        let at = k["at"].as_u64().unwrap();
        if !wanted.is_empty() && !wanted.contains(&at) { continue; }
        let mut buffers = Buffers::new();
        let mut set = settings(setting);
        if let Some(held) = k["buffers"].as_object() {
            for (name, ty) in held { if let Ok(ty) = ty.as_str().unwrap().parse() { buffers.insert(Name::new(name), ty); } }
        }
        if let Some(held) = k["shapes"].as_object() {
            for (name, shape) in held {
                let of = shape.as_array().unwrap().iter().map(|n| n.as_i64().map_or("?".to_string(), |n| n.to_string()));
                set.shapes.insert(Name::new(name), of.collect::<Vec<_>>().join("x"));
            }
        }
        probe::set(set);
        let start = Instant::now();
        let found = parse_body(k["body"].as_str().unwrap()).and_then(|body| {
            let body = if setting.contains("digits=1") { fingerprint::in_digits(&body)? } else { body };
            fingerprint::symbolic(Kernel::of(&body, &buffers, LIMIT, Cells::Free))
        });
        let seconds = start.elapsed().as_secs_f64();
        match found {
            Err(why) => println!("{}", json!({"at": at, "refused": why.to_string()})),
            Ok(found) => {
                if print { println!("{}", found.text); }
                let sizes: Vec<Value> = found.sizes.iter().map(|s| json!({"atoms": s.atoms, "products": s.products, "sums": s.sums, "terms": s.terms, "longest": s.longest, "bytes": s.bytes, "multiplied": s.multiplied, "degree": s.degree, "out": s.out.map(|o| if o.is_finite() { o } else { 1e300 }), "kinds": s.kinds})).collect();
                println!("{}", json!({"at": at, "key": found.key.text(), "bytes": found.text.len(), "seconds": seconds, "numbering": found.seconds[0], "symbols": found.seconds[1], "sizes": sizes}));
            }
        }
    }
}

fn main() {
    // A long chain of sums is walked by calls in calls.
    std::thread::Builder::new().stack_size(1 << 30).spawn(run).unwrap().join().unwrap();
}

fn run() {
    let args: Vec<String> = std::env::args().collect();
    if args[1] == "symbolic" { return symbolic(&args[2], &args[3], &args[4..], false); }
    if args[1] == "text" { return symbolic(&args[2], &args[3], &args[4..], true); }
    if args[1] == "digits" {
        for line in std::fs::read_to_string(&args[2]).unwrap().lines() {
            let k: Value = serde_json::from_str(line).unwrap();
            let body = parse_body(k["body"].as_str().unwrap());
            let read = body.and_then(|b| emmy_ir::normalize::expand_calls(&b)).and_then(|b| fingerprint::in_digits(&b));
            println!("{}", match read.and_then(|b| emmy_ir::text::body_text(&b)) { Ok(b) => json!({"at": k["at"], "digits": b}), Err(e) => json!({"at": k["at"], "error": e.to_string()}) });
        }
        return;
    }
    if args[1] == "forms" { return forms(&args[2]); }
    if args[1] == "named" { return named(&args[2], &args[3..]); }
    if args[1] == "pairs" { return pairs(&args[2], &args[3..]); }
    let settings = settings(&args[2]);
    let wanted: Vec<usize> = args[3..].iter().map(|a| a.parse().unwrap()).collect();
    for line in std::fs::read_to_string(&args[1]).unwrap().lines() {
        let k: Value = serde_json::from_str(line).unwrap();
        let at = k["at"].as_u64().unwrap() as usize;
        if !wanted.contains(&at) { continue; }
        let body = match parse_body(k["body"].as_str().unwrap()) { Ok(b) => b, Err(e) => { println!("{}", json!({"at": at, "refused": format!("parse: {e}")})); continue; } };
        let mut buffers = Buffers::new();
        for (name, ty) in k["buffers"].as_object().unwrap() {
            if args[2].contains("types=0") { continue; }
            if let Ok(ty) = ty.as_str().unwrap().parse() { buffers.insert(Name::new(name), ty); }
        }
        let mut settings = settings.clone();
        if args[2].contains("shapes=1") {
            for (name, shape) in k["shapes"].as_object().unwrap() {
                let of = shape.as_array().unwrap().iter().map(|n| n.as_i64().map_or("?".to_string(), |n| n.to_string()));
                settings.shapes.insert(Name::new(name), of.collect::<Vec<_>>().join("x"));
            }
        }
        probe::set(settings);
        probe::met_steps();
        let mut over = "every";
        let start = Instant::now();
        let mut kept_at = 0.0;
        let found = told(&args[2], &body, &buffers);
        let seconds = start.elapsed().as_secs_f64();
        let ran = probe::taken();
        if ran.iter().any(|r| !r.every) { over = "kept"; kept_at = ran.iter().filter(|r| r.every).map(|r| r.seconds).sum(); }
        let runs: Vec<Value> = ran.iter().map(|r| json!([format!("{:?}", r.purpose), r.number, r.every, r.second, r.seconds, r.statements, r.cells, r.passes, r.told])).collect();
        let _ = Cells::Every;
        println!("{}", match found {
            Ok(f) => json!({"at": at, "key": f.text(), "over": over, "seconds": seconds, "every_first": kept_at, "tested": f.tested, "by_steps": probe::met_steps(), "runs": runs}),
            Err(e) => json!({"at": at, "refused": e.to_string(), "over": over, "seconds": seconds, "runs": runs}),
        });
    }
}

fn settings(text: &str) -> probe::Settings {
    let mut out = probe::Settings::default();
    for part in text.split(',') {
        let Some((name, value)) = part.split_once('=') else { continue };
        match name {
            "rows" => out.rows = value.split('.').map(|r| r.parse().unwrap()).collect(),
            "plain" => out.plain = value.parse().unwrap(),
            "skip" => out.skip = value == "1",
            "reuse" => out.reuse = value == "1",
            "labels" => out.labels = match value { "tied" => probe::Labels::Tied, "place" => probe::Labels::Place, _ => probe::Labels::Rounds },
            "whole" => out.free_whole = value.parse().unwrap(),
            "sizes" => out.free_sizes = value == "free",
            "lanes" => out.lanes = value == "1",
            "one" => out.free_plain = value == "1",
            "symbols" => out.symbols = value == "1",
            "order" => out.symbols_order = value == "1",
            "digits" => {}
            "shapes" => {}
            "types" => {}
            "limit" => {}
            "over" => {}
            _ => panic!("no setting {name}"),
        }
    }
    out
}
