//! Which buffer is which, read off the symbols, and the text of what a kernel stores.
//!
//! A buffer has no name in a key, so it needs a place in an order that follows none. It has a colour in its stead: a hash
//! of what is known of it that a renaming keeps. At first that is its declared type and whether the kernel stores it. A
//! named size has one too. The kernel is read once, its buffers told apart by labels of any kind and their hashes made of
//! the colours. A pass from what is stored down to the loads gives every buffer the places it stands in, all buffers at
//! once, and they are part of its next colour. That is taken again until no more colours are told apart. Buffers that are
//! still tied are tried: each goes first once, and the least text is the key ([`Orders::least`]).
//!
//! The text is written of a reading under colours that all differ, with each buffer under its place in the order of those.
//! It says all that the stored values are made of, so two kernels with one text are one kernel, buffer 1 of the one being
//! buffer 1 of the other. A buffer that no stored value reaches is not in it.

use std::cell::Cell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write;

use super::model::{Code, Value, mix};
use super::ratio::Q;
use super::symbol::{self, Colours, Free, Node, at, table};
use crate::hash::WordMap;
use crate::{Error, Name, Result};

/// One store: its buffer, its values, and the rest of what says which cells they are for.
pub(super) struct Stored {
    pub output: Name,
    pub values: Vec<Value>,
    pub cells: String,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Part {
    Sum(u32),
    Term(u32),
    Node(u32),
}

/// A part that others are made of: which one, its role, and by what number it is taken.
struct Edge<To> {
    to: To,
    role: u64,
    by: Option<Q>,
}

/// The parts that the stored values reach, each behind those it is made of.
struct Graph {
    parts: Vec<Part>,
    edges: Vec<Vec<Edge<usize>>>,
    /// What a part says beside its edges.
    own: Vec<Vec<u64>>,
    /// The label of the buffer or the size a part is.
    named: Vec<Option<u64>>,
    found: WordMap<Part, usize>,
}

fn q_hash(q: &Q) -> u64 {
    let mut words = Vec::new();
    q.words(&mut words);
    mix(3200, &words)
}

/// What a part is made of, what it says beside that, and the label of the buffer or the size it is.
type Made = (Vec<Edge<Part>>, Vec<u64>, Option<u64>);

fn made_of(part: Part) -> Made {
    let edge = |to, role, by| Edge { to, role, by };
    // The place of an operand is its role.
    let placed = |of: &[u32]| -> Vec<Edge<Part>> {
        let placed = of.iter().zip(1..);
        placed
            .map(|(of, at)| edge(Part::Sum(*of), at, None))
            .collect()
    };
    table(|t| match part {
        Part::Sum(sum) => {
            let held = &t.sum_of(sum).0;
            let terms = held.terms.iter();
            let terms = terms.map(|(term, by)| edge(Part::Term(*term), 0, Some(by.clone())));
            (terms.collect(), vec![1, q_hash(&held.literal)], None)
        }
        Part::Term(term) => {
            let factors = t.term_of(term).0.iter();
            let factors = factors.map(|(node, times)| edge(Part::Node(*node), *times, None));
            (factors.collect(), vec![2], None)
        }
        Part::Node(node) => match &t.node_of(node).0 {
            Node::Free(Free::Size(label)) => (Vec::new(), vec![3], Some(*label)),
            // Its hash follows no name.
            Node::Free(_) => (Vec::new(), t.node_of(node).1.hash.to_vec(), None),
            Node::Load(label, place) => (placed(place), vec![4], Some(*label)),
            Node::Op(name, of) if name.as_str() == symbol::EQUAL => {
                let of = of.iter().map(|of| edge(Part::Sum(*of), 0, None));
                (of.collect(), vec![5, Code::of(name.as_str()).0], None)
            }
            Node::Op(name, of) => (placed(of), vec![5, Code::of(name.as_str()).0], None),
            Node::Most(of, literal) => {
                let of = of.iter().map(|of| edge(Part::Sum(*of), 0, None));
                let literal = literal.map(|literal| edge(Part::Sum(literal), 1, None));
                (of.chain(literal).collect(), vec![6], None)
            }
            Node::Sum(sum) => (vec![edge(Part::Sum(*sum), 0, None)], vec![7], None),
            Node::Whole(factors) => {
                let of = factors.iter();
                let of = of.map(|(term, times)| edge(Part::Term(*term), *times, None));
                (of.collect(), vec![8], None)
            }
            Node::Fold(fold, level, of) => {
                let own = [&[9, *level], &fold.words()[..]].concat();
                (placed(of), own, None)
            }
        },
    })
}

impl Graph {
    fn of(stored: &[Stored]) -> Graph {
        let mut graph = Graph {
            parts: Vec::new(),
            edges: Vec::new(),
            own: Vec::new(),
            named: Vec::new(),
            found: WordMap::default(),
        };
        let roots = stored.iter().flat_map(|item| &item.values);
        let mut open: Vec<(Part, bool)> = roots.map(|root| (Part::Sum(at(root)), false)).collect();
        open.reverse();
        while let Some((part, ready)) = open.pop() {
            if graph.found.contains_key(&part) {
                continue;
            }
            let (to, own, named) = made_of(part);
            if !ready {
                open.push((part, true));
                open.extend(to.iter().rev().map(|edge| (edge.to, false)));
                continue;
            }
            let edges = to.into_iter().map(|edge| Edge {
                to: graph.found[&edge.to],
                role: edge.role,
                by: edge.by,
            });
            let edges = edges.collect();
            graph.found.insert(part, graph.parts.len());
            graph.parts.push(part);
            graph.edges.push(edges);
            graph.own.push(own);
            graph.named.push(named);
        }
        graph
    }

    /// One round: the colour of each buffer and size from its old one and from every place it stands in.
    fn round(&self, colours: &Colours, stored: &[Stored], label: &dyn Fn(Name) -> u64) -> Colours {
        let count = self.parts.len();
        // From the parts up. A sum that no hash tells from itself turned is `even`, and a product with such a factor has a
        // sign that says nothing.
        let mut hash = vec![0u64; count];
        let mut even = vec![false; count];
        let mut unsure = vec![false; count];
        let by_hash = |by: &Option<Q>, turned: bool, unsure: bool| match (by, unsure, turned) {
            (None, ..) => 0,
            (Some(by), true, _) => q_hash(&by.abs()),
            (Some(by), false, true) => q_hash(&-by),
            (Some(by), false, false) => q_hash(by),
        };
        // A product turns with each of its factors that does.
        let odd = |at: usize, unsure: &[bool]| {
            let turns = |edge: &&Edge<usize>| unsure[edge.to] && edge.role % 2 == 1;
            self.edges[at].iter().filter(turns).count() % 2 == 1
        };
        for at in 0..count {
            let mut own = self.own[at].clone();
            own.extend(self.named[at].map(|label| colours[&label]));
            let gathered = |turned: bool| {
                self.edges[at].iter().fold(0u64, |sum, edge| {
                    let by = by_hash(&edge.by, turned, unsure[edge.to]);
                    sum.wrapping_add(mix(3201, &[edge.role, hash[edge.to], by]))
                })
            };
            let forward = gathered(false);
            own.push(forward);
            match self.parts[at] {
                Part::Sum(sum) => {
                    let whole = table(|t| t.sum_of(sum).0.literal.is_zero());
                    even[at] = whole && gathered(true) == forward;
                }
                Part::Term(_) => unsure[at] = odd(at, &unsure),
                Part::Node(node) => {
                    unsure[at] = match table(|t| t.node_of(node).0.clone()) {
                        Node::Sum(_) => even[self.edges[at][0].to],
                        Node::Whole(_) => odd(at, &unsure),
                        _ => false,
                    };
                }
            }
            hash[at] = mix(3202, &own);
        }
        // From what is stored down.
        let mut around = vec![0u64; count];
        let mut next = Colours::default();
        for item in stored {
            let values = item
                .values
                .iter()
                .map(|value| self.found[&Part::Sum(at(value))]);
            let mut words: Vec<u64> = values.clone().map(|at| hash[at]).collect();
            words.extend(item.cells.bytes().map(u64::from));
            let whole = mix(3203, &words);
            let output = label(item.output);
            for (place, at) in values.enumerate() {
                let said = mix(3204, &[whole, colours[&output], place as u64]);
                around[at] = around[at].wrapping_add(said);
            }
            let held = next.entry(output).or_default();
            *held = held.wrapping_add(mix(3205, &[whole]));
        }
        // A sum that no hash tells from itself turned may stand here both ways, or one way twice: that follows the labels.
        // So the places of the two are put together, where the first of them is reached.
        let first_of = |at: usize| -> usize {
            let Part::Sum(sum) = self.parts[at] else {
                return at;
            };
            let turned = table(|t| {
                let value = t.value(sum);
                symbol::at(&t.by_number(&value, &-&Q::ONE))
            });
            self.found
                .get(&Part::Sum(turned))
                .map_or(at, |other| at.min(*other))
        };
        for at in (0..count).rev() {
            if even[at] && first_of(at) < at {
                around[first_of(at)] = around[first_of(at)].wrapping_add(around[at]);
                continue;
            }
            let said = mix(3206, &[around[at], hash[at]]);
            if let Some(label) = self.named[at] {
                let held = next.entry(label).or_default();
                *held = held.wrapping_add(said);
            }
            for edge in &self.edges[at] {
                let by = by_hash(&edge.by, false, even[at] || unsure[edge.to]);
                let told = mix(3207, &[said, edge.role, by]);
                around[edge.to] = around[edge.to].wrapping_add(told);
            }
        }
        let next = next.into_iter();
        next.map(|(label, said)| (label, mix(3208, &[colours[&label], said])))
            .collect()
    }

    /// The lines of all the parts, behind each other, with what `names` calls each buffer and size.
    fn text(&self, names: &dyn Fn(u64) -> String, out: &mut String) {
        for (place, part) in self.parts.iter().enumerate() {
            let line = table(|t| match part {
                Part::Term(_) => None,
                Part::Sum(sum) if single(t, *sum).is_some() => None,
                Part::Sum(sum) => {
                    let held = &t.sum_of(*sum).0;
                    let mut terms: Vec<String> = (held.terms.iter())
                        .map(|(term, by)| match by.is_one() {
                            true => self.product(t, *term),
                            false => format!("{by}*{}", self.product(t, *term)),
                        })
                        .collect();
                    if terms.is_empty() || !held.literal.is_zero() {
                        terms.push(held.literal.to_string());
                    }
                    Some(terms.join(" + "))
                }
                Part::Node(node) => {
                    let values = |of: &[u32]| {
                        let of: Vec<String> = of.iter().map(|sum| self.value(t, *sum)).collect();
                        of.join(", ")
                    };
                    Some(match &t.node_of(*node).0 {
                        Node::Free(free) => match free {
                            Free::Trip(level) => format!("trip {level}"),
                            Free::State(level, at) => format!("state {level} {at}"),
                            Free::Cell(at) => format!("cell {at}"),
                            Free::Step(at) => format!("step {at}"),
                            Free::Size(label) => format!("size {}", names(*label)),
                            Free::Endless => "endless".into(),
                        },
                        Node::Load(label, place) => {
                            format!("load {}[{}]", names(*label), values(place))
                        }
                        Node::Op(name, of) => format!("{name}({})", values(of)),
                        Node::Most(of, literal) => {
                            let literal = literal.map(|of| format!("; {}", self.value(t, of)));
                            format!("greatest({}{})", values(of), literal.unwrap_or_default())
                        }
                        Node::Sum(sum) => format!("({})", self.value(t, *sum)),
                        Node::Whole(factors) => {
                            let of: Vec<String> = (factors.iter())
                                .map(|(term, times)| {
                                    format!("({})^{times}", self.product(t, *term))
                                })
                                .collect();
                            format!("whole {}", of.join("*"))
                        }
                        Node::Fold(fold, level, of) => {
                            let at = match fold {
                                symbol::Fold::Carried(at, sure) => format!(" {at} {sure}"),
                                _ => String::new(),
                            };
                            format!("{}{at} over {level}({})", fold.name(), values(of))
                        }
                    })
                }
            });
            if let Some(line) = line {
                writeln!(out, "v{place} = {line}").expect("a text");
            }
        }
    }

    /// The name of the value `sum`: that of its one node, where it is one.
    fn value(&self, t: &symbol::Table, sum: u32) -> String {
        let part = single(t, sum).map_or(Part::Sum(sum), Part::Node);
        format!("v{}", self.found[&part])
    }

    fn product(&self, t: &symbol::Table, term: u32) -> String {
        let factors = t.term_of(term).0.iter().map(|(node, times)| {
            let at = self.found[&Part::Node(*node)];
            match times {
                1 => format!("v{at}"),
                _ => format!("v{at}^{times}"),
            }
        });
        factors.collect::<Vec<String>>().join("*")
    }
}

/// The node that the value `sum` is alone.
fn single(t: &symbol::Table, sum: u32) -> Option<u32> {
    t.single(&t.value(sum))
}

/// The text of `stored`, with what `names` calls each buffer and size by its label.
pub(super) fn text(
    mut stored: Vec<Stored>,
    label: &dyn Fn(Name) -> u64,
    names: &dyn Fn(u64) -> String,
) -> String {
    stored.sort_by_cached_key(|item| {
        let words: Vec<_> = item.values.iter().map(|value| value.word).collect();
        (names(label(item.output)), item.cells.clone(), words)
    });
    let graph = Graph::of(&stored);
    let mut out = String::new();
    graph.text(names, &mut out);
    table(|t| {
        for item in &stored {
            let values = item.values.iter().map(|value| graph.value(t, at(value)));
            let values = values.collect::<Vec<String>>().join(", ");
            let output = names(label(item.output));
            writeln!(out, "store {output} {}: {values}", item.cells).expect("a text");
        }
    });
    out
}

/// A key: the text, and the buffers and the sizes in the order of their numbers in it.
#[derive(Clone, Debug)]
pub(super) struct Order {
    pub text: String,
    pub stores: usize,
    pub buffers: Vec<Name>,
    pub sizes: Vec<Name>,
}

/// What reads the kernel under labels and colours and gives what its symbols say ([`super::read_symbols`]).
pub(super) type Reader<'a> =
    &'a dyn Fn(&dyn Fn(Name) -> u64, &Colours, &mut dyn FnMut(Vec<Stored>)) -> Result<()>;

/// The most readings of one kernel. A kernel of buffers that nothing tells apart takes about a third of their number to the
/// third: this is room for sixteen, and no kernel of a golden takes thirty readings.
const READINGS: usize = 1_500;

/// A search for the order of the buffers and the sizes of one kernel.
pub(super) struct Orders<'a> {
    /// The readings taken so far.
    pub taken: Cell<usize>,
    pub reader: Reader<'a>,
    /// The buffers and behind them the sizes, each labelled by its place, and how many are buffers.
    pub names: Vec<Name>,
    pub buffers: usize,
    /// What the key says of each buffer beside what is stored: its declared type.
    pub declared: &'a dyn Fn(Name) -> String,
}

/// What one reading of a kernel says: the text where no two colours are one, else the next colours, and whether a form in
/// it was a choice between two of one colour.
enum Told {
    Text(Order),
    Colours(Colours, bool),
}

fn distinct(colours: &Colours) -> usize {
    colours.values().collect::<BTreeSet<_>>().len()
}

impl Orders<'_> {
    fn read(&self, colours: &Colours) -> Result<Told> {
        let labels: HashMap<Name, u64> = self.names.iter().copied().zip(0..).collect();
        let label = |name: Name| labels[&name];
        self.taken.set(self.taken.get() + 1);
        if self.taken.get() > READINGS {
            return Err(Error::NotTold(
                "the fingerprint is not told: too many buffers that nothing tells apart".into(),
            ));
        }
        let mut told = None;
        (self.reader)(&label, colours, &mut |stored| {
            let graph = Graph::of(&stored);
            let next = graph.round(colours, &stored, &label);
            let reached: Colours = next.keys().map(|label| (*label, colours[label])).collect();
            told = Some(match distinct(&reached) == reached.len() {
                true => Told::Text(self.written(&reached, stored, &label)),
                false => self.refined(graph, next, &stored, &label),
            });
        })?;
        Ok(told.expect("a reading"))
    }

    /// `held`, the colours one round over `graph` gave, taken on until no more are told apart.
    fn refined(
        &self,
        graph: Graph,
        mut held: Colours,
        stored: &[Stored],
        label: &dyn Fn(Name) -> u64,
    ) -> Told {
        while distinct(&held) < held.len() {
            let next = graph.round(&held, stored, label);
            if distinct(&next) == distinct(&held) {
                break;
            }
            held = next;
        }
        let doubted = |part: &Part| matches!(part, Part::Node(node) if symbol::is_doubted(*node));
        Told::Colours(held, graph.parts.iter().any(doubted))
    }

    fn written(
        &self,
        colours: &Colours,
        stored: Vec<Stored>,
        label: &dyn Fn(Name) -> u64,
    ) -> Order {
        let mut order: Vec<(u64, u64)> = colours.iter().map(|(label, of)| (*of, *label)).collect();
        order.sort_unstable();
        let (buffers, sizes): (Vec<u64>, Vec<u64>) = (order.into_iter().map(|(_, label)| label))
            .partition(|label| (*label as usize) < self.buffers);
        let place = |of: &[u64], label: u64| of.iter().position(|held| *held == label);
        let names = |label: u64| match place(&buffers, label) {
            Some(at) => format!("b{}", at + 1),
            None => format!("n{}", place(&sizes, label).expect("a size") + 1),
        };
        let named = |of: &[u64]| of.iter().map(|label| self.names[*label as usize]).collect();
        let order = Order {
            text: String::new(),
            stores: stored.len(),
            buffers: named(&buffers),
            sizes: named(&sizes),
        };
        let heads = order.buffers.iter().zip(1..);
        let heads = heads.map(|(name, at)| format!("b{at} {}\n", (self.declared)(*name)));
        Order {
            text: heads.collect::<String>() + &text(stored, label, &names),
            ..order
        }
    }

    /// What `colours` says at each place of `order`.
    fn coloured(&self, order: &Order, colours: &Colours) -> Vec<u64> {
        let names = order.buffers.iter().chain(&order.sizes);
        let label = |name: &Name| self.names.iter().position(|held| held == name);
        names
            .map(|name| colours[&(label(name).expect("a name") as u64)])
            .collect()
    }

    /// The texts over the orders of what ties under `colours`, one of each two that a renaming takes to each other: where two
    /// that tie give one text, and its places have the same colours in both. `first` takes the first of each that tie and no
    /// other.
    fn all(&self, mut colours: Colours, first: bool) -> Result<Vec<Order>> {
        // What a reading reaches, for another one may reach a buffer or a size that this one does not: it keeps its colour.
        let reached = loop {
            let (next, doubt) = match self.read(&colours)? {
                Told::Text(order) => return Ok(vec![order]),
                Told::Colours(next, doubt) => (next, doubt),
            };
            let held: Colours = next.keys().map(|label| (*label, colours[label])).collect();
            // Where a form was a choice between two of one colour, what was read says nothing more of the colours.
            if doubt {
                break held;
            }
            colours.extend(&next);
            if distinct(&next) == distinct(&held) {
                break next;
            }
        };
        let mut tied: Vec<(u64, u64)> = (reached.iter())
            .filter(|(_, of)| reached.values().filter(|other| other == of).count() >= 2)
            .map(|(label, of)| (*of, *label))
            .collect();
        tied.sort_unstable();
        let least = tied[0].0;
        let mut found: Vec<Order> = Vec::new();
        let mut seen: HashSet<(String, Vec<u64>)> = HashSet::new();
        for (_, label) in tied.iter().filter(|(of, _)| *of == least) {
            let mut own = colours.clone();
            own.insert(*label, mix(801, &[least]));
            if first {
                return self.all(own, true);
            }
            if !found.is_empty() {
                let one = self.all(own.clone(), true)?.remove(0);
                let coloured = self.coloured(&one, &own);
                if seen.contains(&(one.text, coloured)) {
                    continue;
                }
            }
            for order in self.all(own.clone(), false)? {
                seen.insert((order.text.clone(), self.coloured(&order, &own)));
                found.push(order);
            }
        }
        Ok(found)
    }

    /// The order that gives the least text, from what each buffer and size starts as.
    pub fn least(&self, colours: Colours) -> Result<Order> {
        let found = self.all(colours, false)?.into_iter();
        Ok(found
            .min_by(|one, two| one.text.cmp(&two.text))
            .expect("an order"))
    }
}

#[cfg(test)]
mod tests {
    use crate::fingerprint::{Buffers, Cells, Kernel, labelled};
    use crate::text::parse_body;

    fn text(of: &str) -> String {
        let body = parse_body(of).unwrap_or_else(|why| panic!("{why}:\n{of}"));
        let found = labelled(Kernel::of(&body, &Buffers::new(), 1_000_000, Cells::Free));
        found.unwrap_or_else(|why| panic!("{why}:\n{of}")).text
    }

    /// `of` under the names `names`, of one letter each, for the letters `a` to `f` of its buffers.
    fn named(of: &str, names: &str) -> String {
        let mut out = of.to_string();
        for (from, to) in ('a'..).zip(names.chars()) {
            out = out.replace(&format!("load ${from}"), &format!("load {to}"));
        }
        text(&out)
    }

    /// Buffers in another order are one kernel, two that change places among symmetric ones too, and a buffer read in the
    /// place of another is another kernel.
    #[test]
    fn an_order_follows_no_name() {
        let product = "for i in 0..12:\n  a = load $a[i]\n  b = load $b[i]\n  c = load $c[i]\n  d = load $d[i]\n  p = a - b\n  q = c - d\n  r = p * q\n  O[i] = r\n";
        let base = named(product, "ABCD");
        for names in ["DACB", "CDAB", "BADC", "ACBD"] {
            assert_eq!(base, named(product, names), "{names}");
        }
        // Two that share a colour for a while do not cancel.
        for names in ["ABAB", "ABCA"] {
            assert_ne!(base, named(product, names), "{names}");
        }
        let square = "a = load $a[0]\nb = load $b[0]\nd = a - b\ns = d * d\ne = exp(LAST)\nz = s + e\nO[0] = z\n";
        assert_eq!(
            named(&square.replace("LAST", "a"), "AB"),
            named(&square.replace("LAST", "b"), "AB")
        );
        // A multiple of a sum is the sum as a factor, whichever of two buffers is taken twice.
        let half = "a = load $a[0]\nb = load $b[0]\nc = load $c[0]\nw = SUM\nO[0] = w\n";
        assert_eq!(
            named(&half.replace("SUM", "(a + 2.0 * b) * exp(c)"), "ABC"),
            named(
                &half.replace("SUM", "(a + 0.5 * b) * (2.0 * exp(c))"),
                "ABC"
            )
        );
        // A test that asks whether two are equal has no order of its sides.
        let equal = "a = load $a[0]\nb = load $b[0]\nc = load $c[0]\nv = a == b ? c : 1.0\nw = exp(b)\nO[0] = v\nP[0] = w\n";
        for names in ["BAC", "CAB", "ACB"] {
            assert_eq!(named(equal, "ABC"), named(equal, names), "{names}");
        }
    }

    /// Two buffers that trade places only with their loop turned: that one order of them gives one text does not make one the
    /// other, so both are tried.
    #[test]
    fn a_symmetry_is_taken_where_it_maps_the_two() {
        let nest = "for i in 0..100:\n  for k in 0..N:\n    for j in 0..N:\n      a = load $a[k]\n      b = load $b[j]\n      c = load $c[99 - k]\n      d = load $d[j]\n      p = a - b\n      q = p + c\n      r = q * d\n      y = r * r\n      s <- add(s, y) over j\n    t <- add(t, s) over k\n  O[i] = t\n";
        let base = named(nest, "ABCD");
        for names in ["CBAD", "DCBA", "BADC", "CDAB"] {
            assert_eq!(base, named(nest, names), "{names}");
        }
        assert_ne!(base, named(nest, "ABAD"));
    }

    /// A reading under other colours may reach a size that the one ahead of it did not.
    #[test]
    fn a_size_that_one_reading_does_not_reach_keeps_its_colour() {
        let of = |n: &str, m: &str| {
            text(&format!(
                "for a in {n}..{n} + {m}:\n  for b in a + 1..{n}:\n    x = load X[a, b]\n    y = load Y[a, b]\n    v = min(b, min(b, a)) <= b ? x : y\n    O[a, 3 * {n} - b] = v\nw = load W[{n}, {m}]\nQ[0] = w\n"
            ))
        };
        assert_eq!(of("N", "M"), of("M", "N"));
    }

    /// Which side the smaller of two of one colour is asked from says nothing, though a test of it is settled from one side.
    #[test]
    fn a_test_of_the_smaller_of_two_sizes_follows_no_name() {
        let of = |n: &str, m: &str| {
            text(&format!(
                "for b in 0..{n}:\n  x = load X[b]\n  y = load Y[b]\n  v = {n} < min({m}, {n}) ? x : y\n  s <- maximum(s, v) over b\nO[0] = s\nw = load W[{n}, {m}]\nQ[0] = w\n"
            ))
        };
        assert_eq!(of("N", "M"), of("M", "N"));
    }

    /// Sixteen buffers that nothing tells apart have a key, and thirty are refused by name.
    #[test]
    fn many_buffers_that_are_all_alike_are_refused() {
        let sum = |count: usize| {
            let loads: String = (0..count)
                .map(|at| format!("x{at} = load B{at}[0]\n"))
                .collect();
            let names: Vec<String> = (0..count).map(|at| format!("x{at}")).collect();
            let body = parse_body(&format!("{loads}s = {}\nO[0] = s\n", names.join(" + ")));
            labelled(Kernel::of(
                &body.unwrap(),
                &Buffers::new(),
                1_000_000,
                Cells::Free,
            ))
        };
        assert!(sum(16).is_ok());
        let why = sum(30).unwrap_err().to_string();
        assert!(
            why.ends_with("too many buffers that nothing tells apart"),
            "{why}"
        );
    }

    /// Sizes are placed as buffers are, and a size is told from another by where it stands.
    #[test]
    fn a_size_has_a_place_and_no_name() {
        let of = |n: &str, m: &str, last: &str| {
            text(&format!(
                "for i in 0..{n}:\n  for j in 0..{last}:\n    x = load X[i, j, {m}]\n    s <- add(s, x) over j\n  O[i] = s\n"
            ))
        };
        assert_eq!(of("N", "M", "K"), of("K", "N", "M"));
        assert_ne!(of("N", "M", "K"), of("N", "M", "M"));
        assert_eq!(of("N", "M", "N * N * M"), of("M", "N", "M * M * N"));
        assert_ne!(of("N", "M", "(M + 7) // 16"), of("N", "M", "(M + 8) // 16"));
        assert_ne!(of("N", "M", "min(M, 20000000)"), of("N", "M", "M"));
        assert_eq!(of("N", "M", "(M + 32) // 32"), of("N", "M", "M // 32 + 1"));
        assert_eq!(
            of("N", "M", "min(M + 3, 10)"),
            of("N", "M", "min(M, 7) + 3")
        );
    }
}
