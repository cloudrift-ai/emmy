//! The identity: the number of what a kernel stores, its buffers keyed by use.

use std::collections::{HashMap, HashSet};

use super::values::numbered;
use super::{Chains, Key, Number, Numbering, Param, Tag};
use crate::Name;
use crate::body::Body;

/// Every resource's forward cone at statement grain: the sorted numbers of every statement that reads, directly or
/// through others, a statement touching it.
fn downstream(numbering: &Numbering) -> HashMap<Name, Vec<Key>> {
    let mut consumers: HashMap<usize, Vec<usize>> = HashMap::new();
    for (stmt, sources) in numbering.sources.iter().enumerate() {
        for &source in sources {
            consumers.entry(source).or_default().push(stmt);
        }
    }
    let number = |stmt: usize| -> Key {
        match &numbering.numbers[stmt] {
            Some((number, _)) => Key::Num(number.clone()),
            None => numbering.blocks[stmt]
                .as_ref()
                .map_or(Key::None, |(header, _)| header.clone()),
        }
    };
    let mut out = HashMap::new();
    for (name, statements) in &numbering.touching {
        let mut seen: HashSet<usize> = statements.iter().copied().collect();
        let mut stack: Vec<usize> = statements.clone();
        while let Some(current) = stack.pop() {
            for &consumer in consumers.get(&current).map_or(&[][..], |v| &v[..]) {
                if seen.insert(consumer) {
                    stack.push(consumer);
                }
            }
        }
        let mut numbers: Vec<Key> = seen.into_iter().map(number).collect();
        numbers.sort();
        out.insert(*name, numbers);
    }
    out
}

type Cells = HashMap<Name, Key>;

/// Each buffer's color (its type as the caller spells it), when the identity is typed.
pub type Colors<'a> = Option<&'a HashMap<Name, String>>;

fn paint(colors: Colors, name: &Name) -> Key {
    colors
        .and_then(|c| c.get(name))
        .map_or(Key::None, |text| Key::str(text))
}

/// How a buffer or state is spelled in a payload during one numbering: fixed by its rank, or open with its cell of
/// use.
struct Keyed<'a> {
    colors: Colors<'a>,
    rank: &'a HashMap<Name, usize>,
    cell: &'a Cells,
}

impl Keyed<'_> {
    fn key(&self, name: &Name) -> Key {
        if let Some(r) = self.rank.get(name) {
            return Key::tuple([
                Key::tag(Tag::Fixed),
                Key::Int(*r as i64),
                paint(self.colors, name),
            ]);
        }
        Key::tuple([
            Key::tag(Tag::Open),
            paint(self.colors, name),
            self.cell.get(name).cloned().unwrap_or(Key::None),
        ])
    }
}

fn partition(cells: &Cells) -> Vec<Vec<Name>> {
    let mut groups: HashMap<&Key, Vec<Name>> = HashMap::new();
    for (name, value) in cells {
        groups.entry(value).or_default().push(*name);
    }
    let mut out: Vec<Vec<Name>> = groups
        .into_values()
        .map(|mut group| {
            group.sort();
            group
        })
        .collect();
    out.sort();
    out
}

/// Number until the open resources' cells stop splitting: each is colored by its type and by everything downstream
/// of it. `cell` is updated in place.
fn cells(
    body: &Body,
    colors: Colors,
    rank: &HashMap<Name, usize>,
    cell: &mut Cells,
    chains: Chains,
) -> Numbering {
    let number = |cell: &Cells| {
        numbered(
            body,
            &|name| Keyed { colors, rank, cell }.key(name),
            chains,
            false,
        )
    };
    let mut numbering = number(cell);
    loop {
        let down = downstream(&numbering);
        let fresh: Cells = numbering
            .buffers
            .iter()
            .filter(|name| !rank.contains_key(*name))
            .map(|name| {
                // Shared: a cell is as long as the body, and every read of the buffer keys it.
                let cell = Key::tuple([
                    paint(colors, name),
                    Key::Tuple(down.get(name).cloned().unwrap_or_default()),
                ]);
                (*name, Key::Param(Param::new(cell)))
            })
            .collect();
        if partition(&fresh) == partition(cell) {
            return numbering;
        }
        *cell = fresh;
        numbering = number(cell);
    }
}

/// Every buffer's and carried state's role at a glance: the rank of its cell of use among the cells.
pub fn roles(body: &Body, colors: Colors) -> HashMap<Name, usize> {
    let mut cell: Cells = HashMap::new();
    cells(body, colors, &HashMap::new(), &mut cell, Chains::Flat);
    let mut values: Vec<&Key> = cell.values().collect();
    values.sort();
    values.dedup();
    cell.iter()
        .map(|(name, value)| (*name, values.iter().position(|v| *v == value).unwrap_or(0)))
        .collect()
}

/// The key of a name by its `role`, or by its spelling where it has none.
pub fn role_key(role: &HashMap<Name, usize>) -> impl Fn(&Name) -> Key + '_ {
    |name| match role.get(name) {
        Some(role) => Key::Int(*role as i64),
        None => Key::Str(*name),
    }
}

/// A body, how its numberings read it, and the names its buffers and states go by.
struct Tied<'a> {
    body: &'a Body,
    colors: Colors<'a>,
    chains: Chains,
    names: Vec<Name>,
}

/// One order of a body's buffers and the number the body has under it.
type Order = (Number, HashMap<Name, usize>);

impl Tied<'_> {
    /// The least number the body takes over the orders of its buffers that `rank` and their cells of use leave open,
    /// and that order; with no `seen`, the first such order there is. Buffers of one cell are tied: those the body has
    /// the least number with when fixed next are tried, the others told apart as far as that tells, and the least
    /// result stands. Two orders of one number are one body, so a tied buffer whose first order
    /// has the number of an order `seen` before is a buffer tried before over again, and is not tried.
    fn least(
        &self,
        mut rank: HashMap<Name, usize>,
        cell: Cells,
        seen: Option<&mut Vec<Number>>,
    ) -> Order {
        let open = self.names.iter().filter(|name| !rank.contains_key(*name));
        let mut open: Vec<Name> = open.copied().collect();
        open.sort_by(|a, b| cell[a].cmp(&cell[b]).then_with(|| a.cmp(b)));
        for tied in open.chunk_by(|a, b| cell[a] == cell[b]) {
            if let [one] = tied {
                rank.insert(*one, rank.len());
                continue;
            }
            let fixed = tied.iter().map(|name| {
                let mut rank = rank.clone();
                rank.insert(*name, rank.len());
                let keyed = Keyed {
                    colors: self.colors,
                    rank: &rank,
                    cell: &cell,
                };
                let numbering = numbered(self.body, &|name| keyed.key(name), self.chains, false);
                (numbering.number(), rank)
            });
            let fixed: Vec<Order> = fixed.collect();
            let lowest = fixed.iter().map(|(so_far, _)| so_far).min();
            let mut lowest = fixed.iter().filter(|(so_far, _)| Some(so_far) == lowest);
            let next = |(_, rank): &Order, seen: Option<&mut Vec<Number>>| {
                let mut cell = cell.clone();
                cells(self.body, self.colors, rank, &mut cell, self.chains);
                self.least(rank.clone(), cell, seen)
            };
            let head = lowest.next().expect("a tie has a member");
            let Some(seen) = seen else {
                return next(head, None);
            };
            let mut least = next(head, Some(&mut *seen));
            seen.push(least.0.clone());
            for other in lowest {
                let first = next(other, None);
                if seen.contains(&first.0) {
                    continue;
                }
                seen.push(first.0);
                let found = next(other, Some(&mut *seen));
                seen.push(found.0.clone());
                if found.0 < least.0 {
                    least = found;
                }
            }
            return least;
        }
        let keyed = Keyed {
            colors: self.colors,
            rank: &rank,
            cell: &cell,
        };
        let numbering = numbered(self.body, &|name| keyed.key(name), self.chains, false);
        #[cfg(test)]
        coarse::ORDERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        (numbering.number(), rank)
    }
}

/// A body compared from coarse to fine, to measure what each step tells and costs.
#[cfg(test)]
pub(crate) mod coarse {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant;

    use super::*;
    use crate::numbering::{hash_parts, params_key};

    /// The full orders the tie step has numbered a body under.
    pub static ORDERS: AtomicUsize = AtomicUsize::new(0);

    pub struct Levels {
        /// The statements as a set, every buffer alike, and how many buffers there are.
        pub alike: Number,
        /// The buffers as a set, each by its cell of use, and the statements as a set under those.
        pub by_use: Number,
        /// The body under the one order of its buffers.
        pub ordered: Number,
        /// The sizes of the groups of buffers their cells of use leave tied.
        pub tied: Vec<usize>,
        pub orders: usize,
        pub seconds: [f64; 3],
    }

    fn statements(numbering: &Numbering) -> Key {
        let mut keys: Vec<Key> = (0..numbering.refs.len())
            .map(|at| match (&numbering.numbers[at], &numbering.blocks[at]) {
                (Some((number, params)), _) => {
                    Key::tuple([Key::Num(number.clone()), params_key(params)])
                }
                (None, Some((header, params))) => Key::tuple([header.clone(), params_key(params)]),
                (None, None) => Key::None,
            })
            .collect();
        keys.sort();
        Key::Tuple(keys)
    }

    pub fn levels(body: &Body) -> Levels {
        let start = Instant::now();
        let numbering = numbered(body, &|_| Key::None, Chains::Flat, false);
        let buffers = Key::Int(numbering.buffers.len() as i64);
        let alike = hash_parts([buffers, statements(&numbering)]);
        let first = start.elapsed().as_secs_f64();

        let start = Instant::now();
        let mut cell: Cells = HashMap::new();
        let numbering = cells(body, None, &HashMap::new(), &mut cell, Chains::Flat);
        let mut inputs: Vec<Key> = cell.values().cloned().collect();
        inputs.sort();
        let by_use = hash_parts([Key::Tuple(inputs), statements(&numbering)]);
        let tied: Vec<usize> = partition(&cell)
            .iter()
            .map(Vec::len)
            .filter(|size| *size > 1)
            .collect();
        let second = start.elapsed().as_secs_f64();

        let start = Instant::now();
        let before = ORDERS.load(Ordering::Relaxed);
        let (ordered, _) = digest(body, None, Chains::Flat);
        Levels {
            alike,
            by_use,
            ordered,
            tied,
            orders: ORDERS.load(Ordering::Relaxed) - before,
            seconds: [first, second, start.elapsed().as_secs_f64()],
        }
    }
}

/// The body's identity and its external buffers in role order.
pub fn digest(body: &Body, colors: Colors, chains: Chains) -> (Number, Vec<Name>) {
    let mut cell: Cells = HashMap::new();
    let numbering = cells(body, colors, &HashMap::new(), &mut cell, chains);
    let tied = Tied {
        body,
        colors,
        chains,
        names: numbering.buffers,
    };
    let (number, rank) = tied.least(HashMap::new(), cell, Some(&mut Vec::new()));
    let mut buffers = tied.names;
    buffers.sort_by_key(|name| rank[name]);
    (number, buffers)
}
