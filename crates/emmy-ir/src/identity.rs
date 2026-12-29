//! A kernel's identity: the exact key of its body, and the buffers of the kernel in the order of the roles they fill.
//!
//! The key is a hash of the body's text with every name replaced by the order it is first met in, without the size
//! hints, and with the type of each buffer by its role. So it follows no name, and it is a fact of the body alone:
//! two bodies of one computation that are written differently have two keys. What finds a body of the same
//! computation is the fingerprint ([`crate::fingerprint`]), which is taken only to look a kernel up.

use std::collections::{HashMap, HashSet};

use crate::body::Body;
use crate::statement::Statement;
use crate::text::print::{body_text, subroutines};
use crate::{Name, Result};

/// The key of a kernel's body.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Identity(u128);

impl Identity {
    pub fn hex(&self) -> String {
        format!("{:032x}", self.0)
    }
}

/// A kernel's identity: its key and its external buffers in the order of their roles (`arguments[i]` fills role `i`),
/// which is the order the body's text first names them in.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Identified {
    pub key: Identity,
    pub arguments: Vec<Name>,
}

/// The identity of `body`. `colors` types each external buffer, so two bodies over buffers of other types have two
/// keys.
pub fn canonicalize_identity(
    body: &Body,
    colors: Option<&HashMap<Name, String>>,
) -> Result<Identified> {
    identified(body, colors, false)
}

/// The identity of `body` as a value inside a kernel: every name it binds is replaced, and every name it reads from
/// around it keeps its own, a coordinate or a size. Two values of one kernel are the same value only at the same
/// coordinates and sizes, so `X[i, k]` and `X[j, k]` under loops over `i` and `j` are two. For a whole kernel no
/// name comes from around it, and [`canonicalize_identity`] is the key.
pub fn canonicalize_value(body: &Body) -> Result<Identified> {
    identified(body, None, true)
}

/// The identity of `body`: with `inside`, the names it reads from around it stand as they are.
fn identified(
    body: &Body,
    colors: Option<&HashMap<Name, String>>,
    inside: bool,
) -> Result<Identified> {
    let mut names: HashSet<Name> = HashSet::new();
    let mut external: HashSet<Name> = HashSet::new();
    let mut bound: HashSet<Name> = HashSet::new();
    let binds = |held: &Body, bound: &mut HashSet<Name>| {
        bound.extend(held.defined().iter().copied());
        bound.extend(held.axis_names().iter().copied());
    };
    named(body, &mut names, &mut external);
    binds(body, &mut bound);
    for sub in subroutines(body)? {
        names.insert(sub.name);
        names.extend(sub.params());
        external.extend(sub.buffers.iter().copied());
        named(&sub.body, &mut names, &mut external);
        binds(&sub.body, &mut bound);
        bound.insert(sub.name);
        bound.extend(sub.params());
    }
    names.extend(external.iter().copied());
    if inside {
        names.retain(|name| bound.contains(name) || external.contains(name));
    }
    let (text, buffers) = renamed(&body_text(body)?, &names);
    let arguments: Vec<Name> = (buffers.iter())
        .map(|buffer| Name::new(buffer))
        .filter(|buffer| external.contains(buffer))
        .collect();
    let mut hasher = blake3::Hasher::new();
    hasher.update(text.as_bytes());
    for buffer in &arguments {
        let color = colors.and_then(|colors| colors.get(buffer));
        hasher.update(b"\n");
        hasher.update(color.map_or("", String::as_str).as_bytes());
    }
    let mut key = [0u8; 16];
    key.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
    Ok(Identified {
        key: Identity(u128::from_be_bytes(key)),
        arguments,
    })
}

/// The names `body` holds, at any depth, and its external buffers.
pub(crate) fn named(body: &Body, names: &mut HashSet<Name>, external: &mut HashSet<Name>) {
    names.extend(body.defined().iter().copied());
    names.extend(body.free().iter().copied());
    names.extend(body.axis_names().iter().copied());
    let (reads, writes) = body.buffers();
    external.extend(reads.iter().chain(writes).copied());
    for held in body.loops() {
        if let Statement::Loop(l) = &**held.stmt() {
            names.extend(l.axis.extent.expression.free_vars());
            for end in l.range.iter().flat_map(|(first, last)| [first, last]) {
                names.extend(end.free_vars());
            }
        }
    }
}

/// `text` with each name replaced by the order it is first met in, and without the size hints; and the buffers in
/// the order they are first met in. A buffer is told from a value by where it stands, ahead of an index or among
/// the buffers a call binds, so a value under the name of a buffer is another name.
pub(crate) fn renamed(text: &str, names: &HashSet<Name>) -> (String, Vec<String>) {
    let chars: Vec<char> = text.chars().collect();
    let (mut out, mut at) = (String::with_capacity(text.len()), 0);
    let (mut values, mut buffers): (Vec<String>, Vec<String>) = (Vec::new(), Vec::new());
    // The word before this one, and whether the text stands in the buffers of a call.
    let (mut before, mut callee, mut binding) = (String::new(), false, false);
    let word = |c: char| c.is_alphanumeric() || c == '_';
    while at < chars.len() {
        let c = chars[at];
        let start = at;
        if c.is_ascii_digit() {
            // A number, which ends ahead of the two dots of a range.
            while at < chars.len() && chars[at].is_ascii_digit() {
                at += 1;
            }
            if at + 1 < chars.len() && chars[at] == '.' && chars[at + 1].is_ascii_digit() {
                at += 1;
                while at < chars.len() && chars[at].is_ascii_digit() {
                    at += 1;
                }
            }
            if at < chars.len() && (chars[at] == 'e' || chars[at] == 'E') {
                let mut end = at + 1;
                if end < chars.len() && (chars[end] == '+' || chars[end] == '-') {
                    end += 1;
                }
                if end < chars.len() && chars[end].is_ascii_digit() {
                    at = end;
                    while at < chars.len() && chars[at].is_ascii_digit() {
                        at += 1;
                    }
                }
            }
            out.extend(&chars[start..at]);
            continue;
        }
        if c == '~' && chars.get(at + 1).is_some_and(char::is_ascii_digit) {
            // A size hint.
            at += 1;
            while at < chars.len() && chars[at].is_ascii_digit() {
                at += 1;
            }
            continue;
        }
        let quoted = c == '`';
        if !(quoted || c.is_alphabetic() || c == '_') {
            match c {
                '[' if callee => (callee, binding) = (false, true),
                ']' => binding = false,
                _ => {}
            }
            out.push(c);
            at += 1;
            continue;
        }
        let raw: String = match quoted {
            true => {
                at += 1;
                let from = at;
                while at < chars.len() && chars[at] != '`' {
                    at += 1;
                }
                at += 1;
                chars[from..at - 1].iter().collect()
            }
            false => {
                while at < chars.len() && word(chars[at]) {
                    at += 1;
                }
                chars[start..at].iter().collect()
            }
        };
        let next = chars.get(at).copied();
        let indexed = next == Some('[');
        // An operation stands ahead of its operands, and only the name of a subroutine does so too.
        let is_name =
            quoted || (names.contains(&Name::new(&raw)) && (next != Some('(') || before == "sub"));
        // The subroutine a call or a seed names: its buffers follow it.
        let a_callee = before == "call" || before == "seed";
        if !is_name {
            // A subroutine under the name of its content keeps that name.
            callee = a_callee;
            before = raw.clone();
            out.push_str(&raw);
            continue;
        }
        let (table, letter) = match (binding || indexed) && !a_callee {
            true => (&mut buffers, 'b'),
            false => (&mut values, 'n'),
        };
        let number = match table.iter().position(|held| *held == raw) {
            Some(number) => number,
            None => {
                table.push(raw.clone());
                table.len() - 1
            }
        };
        out.push(letter);
        out.push_str(&number.to_string());
        callee = a_callee;
        before = String::new();
    }
    (out, buffers)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::parse_body;

    #[test]
    fn the_buffers_a_call_or_a_seed_binds_are_buffers() {
        // Bound to a subroutine that keeps its name, a buffer is the buffer the body loads, and no value.
        let names: HashSet<Name> = ["W", "U", "w", "v", "i"].map(Name::new).into();
        let of = |seed: &str| {
            let text = format!(
                "sub s(i in 0..8) -> v seed s_0a[{seed}]:\n  w = load W[i]\n  v = call s_0b[U, W](i)"
            );
            renamed(&text, &names).0
        };
        assert_ne!(of("W"), of("U"));
        assert!(
            of("U").contains("seed s_0a[b0]") && of("U").contains("call s_0b[b0, b1]"),
            "{}",
            of("U")
        );
    }

    /// A value inside a kernel keeps the names it reads from around it: the same load at two coordinates, or at
    /// two sizes, is two values, where a whole kernel under either name is one kernel.
    #[test]
    fn a_value_inside_a_kernel_keeps_the_names_it_reads_from_around_it() {
        let value = |text: &str| canonicalize_value(&parse_body(text).unwrap()).unwrap().key;
        let whole = |text: &str| {
            canonicalize_identity(&parse_body(text).unwrap(), None)
                .unwrap()
                .key
        };
        let row =
            |at: &str| format!("for k in 0..8:\n  x = load X[{at}, k]\n  s <- add(s, x) over k\n");
        assert_ne!(value(&row("i")), value(&row("j")));
        assert_eq!(whole(&row("i")), whole(&row("j")));
        // A name the value binds itself is no part of it, and neither is the name of its buffer.
        assert_eq!(
            value(&row("i")),
            value(&row("i").replace("k", "m").replace("X[", "Y["))
        );
        assert_ne!(value(&row("i")), value(&row("i").replace("0..8", "0..N")));
        let sized = |size: &str| row("i").replace("0..8", &format!("0..{size}"));
        assert_ne!(value(&sized("N")), value(&sized("M")));
    }

    fn of(text: &str) -> Identified {
        canonicalize_identity(&parse_body(text).unwrap(), None).unwrap()
    }

    fn key(text: &str) -> String {
        of(text).key.hex()
    }

    /// The key follows no name and no size hint, and tells two bodies apart.
    #[test]
    fn the_key_is_of_the_body_and_follows_no_name() {
        let plain = "for i in 0..8:\n  x = load X[i]\n  y = exp(x)\n  O[i] = y\n";
        assert_eq!(
            key(
                "for row in 0..8:\n  value = load input[row]\n  out = exp(value)\n  output[row] = out\n"
            ),
            key(plain)
        );
        assert_ne!(
            key("for i in 0..8:\n  x = load X[i]\n  y = sin(x)\n  O[i] = y\n"),
            key(plain)
        );
        assert_ne!(
            key("for i in 0..9:\n  x = load X[i]\n  y = exp(x)\n  O[i] = y\n"),
            key(plain)
        );
        assert_ne!(
            key("for i in 0..8:\n  f16 x = load X[i]\n  y = exp(x)\n  O[i] = y\n"),
            key(plain)
        );
        // A value under the name of a buffer is another name, and a name read twice is one.
        assert_eq!(
            key("for i in 0..8:\n  X = load X[i]\n  O = exp(X)\n  O[i] = O\n"),
            key(plain)
        );
        assert_ne!(
            key("for i in 0..8:\n  x = load X[i]\n  y = exp(x)\n  X[i] = y\n"),
            key(plain)
        );
        let sized = "for i in 0..size~32:\n  x = load X[i]\n  O[i] = x\n";
        assert_eq!(
            key("for i in 0..length~64:\n  x = load X[i]\n  O[i] = x\n"),
            key(sized)
        );
        // Two spellings of one computation are two bodies: the fingerprint, not the key, finds one from the other.
        assert_ne!(
            key("for i in 0..8:\n  x = load X[7 - i]\n  y = exp(x)\n  O[7 - i] = y\n"),
            key(plain)
        );
    }

    /// The buffers stand in the order the text first names them in, and their types are part of the key.
    #[test]
    fn the_buffers_are_in_the_order_of_first_use_and_typed_by_role() {
        let text = "for i in 0..4:\n  a = load A[i]\n  b = load B[i]\n  s = a - b\n  O[i] = s\n";
        let found = of(text);
        let names: Vec<&str> = found.arguments.iter().map(Name::as_str).collect();
        assert_eq!(names, ["A", "B", "O"]);
        let typed = |a: &str, b: &str| {
            let colors: HashMap<Name, String> = [("A", a), ("B", b), ("O", "f32")]
                .map(|(buffer, color)| (Name::new(buffer), color.to_string()))
                .into();
            canonicalize_identity(&parse_body(text).unwrap(), Some(&colors))
                .unwrap()
                .key
        };
        assert_eq!(typed("f16", "f32"), typed("f16", "f32"));
        assert_ne!(typed("f16", "f32"), typed("f32", "f16"));
        // A subroutine and its call are named by first use too.
        let called = |sub: &str, buffer: &str| {
            key(&format!(
                "sub {sub}(p in 0..4) -> v:\n  x = load {buffer}[p]\n  v = exp(x)\nfor i in 0..4:\n  y = call {sub}[{buffer}](i)\n  O[i] = y\n"
            ))
        };
        assert_eq!(called("s_one", "X"), called("other", "Input"));
    }
}
