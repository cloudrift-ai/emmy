//! PROTOTYPE for an experiment, not for a merge: which buffer is which, read off the symbols.
//!
//! A buffer has no name in a key, so it needs a place in an order that follows none. It has a colour in its stead: a
//! hash of what is known of it that a renaming keeps. At first that is its declared type and shape and whether the
//! kernel stores it. The kernel is read once, its buffers told apart by labels of any kind and their hashes made of
//! the colours. A pass from what is stored down to the loads then gives every buffer the places it stands in, all
//! buffers at once, and they are part of its next colour. That is taken again until no more colours are told apart.
//! What no stored value reaches is dead.

use std::collections::{BTreeSet, HashMap};

use num_traits::{Signed, Zero};

use super::model::{Value, mix};
use super::symbol::{Colours, Node, Q, SIZE, at, q_words, table};

/// What a store of the symbols says: the label of its buffer, its values, and the rest as a text with no label.
pub(super) struct Stored {
    pub label: u64,
    pub values: Vec<Value>,
    pub text: String,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Part {
    Sum(u32),
    Term(u32),
    Node(u32),
}

/// A part that others are made of: which one, how often or by what number it is taken, and its role.
struct Edge {
    to: usize,
    role: u64,
    by: Option<Q>,
}

/// The parts that the stored values reach, each behind those it is made of.
struct Graph {
    parts: Vec<Part>,
    edges: Vec<Vec<Edge>>,
    /// What a part says beside its edges.
    own: Vec<Vec<u64>>,
    /// The buffer or the size a part is, by its label.
    named: Vec<Option<(bool, u64)>>,
}

fn q_hash(q: &Q) -> u64 {
    let mut words = Vec::new();
    q_words(q, &mut words);
    mix(3200, &words)
}

impl Graph {
    fn of(roots: &[u32]) -> (Graph, HashMap<Part, usize>) {
        let mut graph = Graph {
            parts: Vec::new(),
            edges: Vec::new(),
            own: Vec::new(),
            named: Vec::new(),
        };
        let mut found: HashMap<Part, usize> = HashMap::new();
        let mut open: Vec<(Part, bool)> =
            roots.iter().map(|root| (Part::Sum(*root), false)).collect();
        while let Some((part, ready)) = open.pop() {
            if found.contains_key(&part) {
                continue;
            }
            let (to, own, named) = Graph::made_of(part);
            if !ready {
                open.push((part, true));
                open.extend(to.iter().map(|(to, ..)| (*to, false)));
                continue;
            }
            let edges = (to.into_iter())
                .map(|(to, role, by)| Edge {
                    to: found[&to],
                    role,
                    by,
                })
                .collect();
            found.insert(part, graph.parts.len());
            graph.parts.push(part);
            graph.edges.push(edges);
            graph.own.push(own);
            graph.named.push(named);
        }
        (graph, found)
    }

    #[allow(clippy::type_complexity)]
    fn made_of(part: Part) -> (Vec<(Part, u64, Option<Q>)>, Vec<u64>, Option<(bool, u64)>) {
        // The order of the operands counts where the role is their place.
        let placed = |of: &[u32]| -> Vec<(Part, u64, Option<Q>)> {
            (of.iter().zip(1..))
                .map(|(of, at)| (Part::Sum(*of), at, None))
                .collect()
        };
        table(|t| match part {
            Part::Sum(sum) => {
                let held = &t.sums[sum as usize].0;
                let terms = held.terms.iter();
                let terms = terms.map(|(term, by)| (Part::Term(*term), 0, Some(by.clone())));
                (terms.collect(), vec![1, q_hash(&held.literal)], None)
            }
            Part::Term(term) => {
                let held = &t.terms[term as usize].0;
                let factors = held.iter();
                let factors = factors.map(|(node, times)| (Part::Node(*node), *times, None));
                (factors.collect(), vec![2], None)
            }
            Part::Node(node) => match &t.nodes[node as usize].0 {
                Node::Made(SIZE, words) => (Vec::new(), vec![3, SIZE], Some((false, words[0]))),
                Node::Made(seed, words) => {
                    let own = [&[3, *seed], &words[..]].concat();
                    (Vec::new(), own, None)
                }
                Node::Load(label, place) => (placed(place), vec![4], Some((true, *label))),
                Node::Op(code, of) => (placed(of), vec![5, *code], None),
                Node::Most(of, literal) => {
                    let mut to: Vec<_> = (of.iter()).map(|of| (Part::Sum(*of), 0, None)).collect();
                    to.extend(literal.map(|literal| (Part::Sum(literal), 1, None)));
                    (to, vec![6], None)
                }
                Node::Sum(sum) => (vec![(Part::Sum(*sum), 0, None)], vec![7], None),
                Node::Whole(factors) => {
                    let to = (factors.iter())
                        .map(|(term, times)| (Part::Term(*term), *times, None))
                        .collect();
                    (to, vec![8], None)
                }
            },
        })
    }

    /// One round: the colour of each named part from its old one and from every place it stands in.
    fn round(&self, colours: &Colours, stored: &[Stored], roots: &[Vec<usize>]) -> Colours {
        let count = self.parts.len();
        let colour = |(buffer, label): (bool, u64)| match buffer {
            true => colours.buffers[&label],
            false => colours.sizes[&label],
        };
        // From the parts up. A sum that no hash tells from itself turned is `even`, and a product with such a factor
        // has a sign that says nothing.
        let mut hash = vec![0u64; count];
        let mut even = vec![false; count];
        let mut unsure = vec![false; count];
        let by_hash = |by: &Q, turned: bool, unsure: bool| match (unsure, turned) {
            (true, _) => q_hash(&by.abs()),
            (false, true) => q_hash(&-by),
            (false, false) => q_hash(by),
        };
        for at in 0..count {
            let mut own = self.own[at].clone();
            own.extend(self.named[at].map(colour));
            let gathered = |turned: bool| {
                self.edges[at].iter().fold(0u64, |sum, edge| {
                    let by =
                        (edge.by.as_ref()).map_or(0, |by| by_hash(by, turned, unsure[edge.to]));
                    sum.wrapping_add(mix(3201, &[edge.role, hash[edge.to], by]))
                })
            };
            own.push(gathered(false));
            match self.parts[at] {
                Part::Sum(sum) => {
                    let literal = table(|t| t.sums[sum as usize].0.literal.clone());
                    even[at] = literal.is_zero() && gathered(true) == own[2];
                }
                Part::Term(_) => {
                    unsure[at] = (self.edges[at].iter()).fold(false, |odd, edge| {
                        odd ^ (unsure[edge.to] && edge.role % 2 == 1)
                    });
                }
                Part::Node(_) => unsure[at] = self.own[at][0] == 7 && even[self.edges[at][0].to],
            }
            hash[at] = mix(3202, &own);
        }
        // From what is stored down.
        let mut around = vec![0u64; count];
        let mut next: HashMap<(bool, u64), u64> = HashMap::new();
        for (item, values) in stored.iter().zip(roots) {
            let mut words: Vec<u64> = values.iter().map(|at| hash[*at]).collect();
            words.extend(item.text.bytes().map(u64::from));
            let whole = mix(3203, &words);
            for (place, at) in values.iter().enumerate() {
                let said = mix(3204, &[whole, colours.buffers[&item.label], place as u64]);
                around[*at] = around[*at].wrapping_add(said);
            }
            let held = next.entry((true, item.label)).or_default();
            *held = held.wrapping_add(mix(3205, &[whole]));
        }
        for at in (0..count).rev() {
            let said = mix(3206, &[around[at], hash[at]]);
            if let Some(name) = self.named[at] {
                let held = next.entry(name).or_default();
                *held = held.wrapping_add(said);
            }
            for edge in &self.edges[at] {
                let by = (edge.by.as_ref())
                    .map_or(0, |by| by_hash(by, false, even[at] || unsure[edge.to]));
                let told = mix(3207, &[said, edge.role, by]);
                around[edge.to] = around[edge.to].wrapping_add(told);
            }
        }
        let mut out = Colours::default();
        for (name, said) in next {
            let told = mix(3208, &[colour(name), said]);
            match name.0 {
                true => out.buffers.insert(name.1, told),
                false => out.sizes.insert(name.1, told),
            };
        }
        out
    }
}

/// How many colours there are.
pub(super) fn distinct(colours: &Colours) -> usize {
    let of = |held: &HashMap<u64, u64>| held.values().collect::<BTreeSet<_>>().len();
    of(&colours.buffers) + of(&colours.sizes)
}

/// `colours` taken as far as the symbols of this table tell them apart, for the buffers and the sizes that `stored`
/// reaches, and how many rounds that took.
pub(super) fn refined(colours: &Colours, stored: &[Stored]) -> (Colours, usize) {
    let roots: Vec<u32> = (stored.iter())
        .flat_map(|item| item.values.iter().map(at))
        .collect();
    let (graph, found) = Graph::of(&roots);
    let roots: Vec<Vec<usize>> = (stored.iter())
        .map(|item| {
            (item.values.iter())
                .map(|value| found[&Part::Sum(at(value))])
                .collect()
        })
        .collect();
    let mut held = graph.round(colours, stored, &roots);
    let mut rounds = 1;
    loop {
        let count = distinct(&held);
        if count == held.buffers.len() + held.sizes.len() {
            return (held, rounds);
        }
        let next = graph.round(&held, stored, &roots);
        rounds += 1;
        if distinct(&next) == count {
            return (held, rounds);
        }
        held = next;
    }
}
