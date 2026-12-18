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

/// How a buffer or state is spelled in a payload during one numbering: fixed by its rank, picked out, or open with
/// its cell of use.
struct Keyed<'a> {
    colors: Colors<'a>,
    rank: &'a HashMap<Name, usize>,
    cell: &'a Cells,
    pick: Option<&'a Name>,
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
        let tag = if self.pick == Some(name) {
            Tag::Pick
        } else {
            Tag::Open
        };
        Key::tuple([
            Key::tag(tag),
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
            &|name| {
                Keyed {
                    colors,
                    rank,
                    cell,
                    pick: None,
                }
                .key(name)
            },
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

/// The body's identity and its external buffers in role order.
pub fn digest(body: &Body, colors: Colors, chains: Chains) -> (Number, Vec<Name>) {
    let mut rank: HashMap<Name, usize> = HashMap::new();
    let mut cell: Cells = HashMap::new();
    let numbering = cells(body, colors, &rank, &mut cell, chains);
    let names = numbering.buffers.clone();
    while rank.len() < names.len() {
        // One round ranks every cell in cell order: a singleton outright, a tie by the certificates of its members
        // under this round's coloring; only a member interchangeable with another sends the round back to refine.
        let mut unranked: Vec<Name> = names
            .iter()
            .filter(|name| !rank.contains_key(*name))
            .cloned()
            .collect();
        unranked.sort_by(|a, b| cell[a].cmp(&cell[b]).then_with(|| a.cmp(b)));
        let mut position = 0;
        while position < unranked.len() {
            let value = cell[&unranked[position]].clone();
            let mut group: Vec<Name> = Vec::new();
            while position < unranked.len() && cell[&unranked[position]] == value {
                group.push(unranked[position]);
                position += 1;
            }
            if group.len() == 1 {
                let r = rank.len();
                rank.insert(group[0], r);
                continue;
            }
            let picked: HashMap<Name, Number> = group
                .iter()
                .map(|name| {
                    let keyed = Keyed {
                        colors,
                        rank: &rank,
                        cell: &cell,
                        pick: Some(name),
                    };
                    let numbering = numbered(body, &|n| keyed.key(n), chains, false);
                    (*name, numbering.number())
                })
                .collect();
            // Two that are alike picked out may still differ in what the pick tells of the others: the body with
            // this one fixed next, and every other told apart as far as that tells.
            let certificate: HashMap<Name, (Number, Option<Number>)> = group
                .iter()
                .map(|name| {
                    let alike = group
                        .iter()
                        .filter(|other| picked[*other] == picked[name])
                        .count()
                        > 1;
                    let fixed = alike.then(|| {
                        let mut rank = rank.clone();
                        rank.insert(*name, rank.len());
                        let mut cell = cell.clone();
                        cells(body, colors, &rank, &mut cell, chains).number()
                    });
                    (*name, (picked[name].clone(), fixed))
                })
                .collect();
            group.sort_by(|a, b| certificate[a].cmp(&certificate[b]).then_with(|| a.cmp(b)));
            for name in &group {
                let r = rank.len();
                rank.insert(*name, r);
                if group
                    .iter()
                    .filter(|other| certificate[*other] == certificate[name])
                    .count()
                    > 1
                {
                    break; // interchangeable with another: fix this one and refine before looking at the rest
                }
            }
        }
        if rank.len() < names.len() {
            cells(body, colors, &rank, &mut cell, chains);
        }
    }
    let keyed = Keyed {
        colors,
        rank: &rank,
        cell: &cell,
        pick: None,
    };
    let final_numbering = numbered(body, &|n| keyed.key(n), chains, false);
    let tree = final_numbering.number();
    let mut buffers = final_numbering.buffers.clone();
    buffers.sort_by_key(|name| rank[name]);
    (tree, buffers)
}
