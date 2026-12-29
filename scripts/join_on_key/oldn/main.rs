//! Scratch: the written-out form of the last commit that joined nests, for each kernel of a file.
use emmy_ir::{normalize, text::{body_text, parse_body}};
use serde_json::{Value, json};
fn main() {
    let file = std::env::args().nth(1).unwrap();
    for line in std::fs::read_to_string(file).unwrap().lines() {
        let k: Value = serde_json::from_str(line).unwrap();
        let of = parse_body(k["body"].as_str().unwrap()).and_then(|b| normalize::written_out(&b)).and_then(|b| body_text(&b));
        println!("{}", match of { Ok(t) => json!({"at": k["at"], "body": t}), Err(e) => json!({"at": k["at"], "refused": e.to_string()}) });
    }
}
