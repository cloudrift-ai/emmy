//! The rule of `peel.py` made fast: the same cut of a finite set of integer cells into boxes. `cut.py` builds and calls it.
//!
//! A cell is one integer, its digits the cell's numbers with room to spare, so the integers stand in the order of the
//! cells and a step added to a cell is a sum of integers. With the least cell left as corner, a box is its steps from
//! it. The steps a box may be moved by and stay inside, `open`, hold every further edge and every step of those edges
//! together, so they are all the search goes on among, and their number bounds how far the box may grow.

use std::cmp::Reverse;

const NONE: u32 = u32::MAX;
/// What a test of independence costs beside the look at one step.
const APART: u64 = 100;
type Key = (Reverse<u64>, usize, Vec<u32>, Vec<Reverse<u32>>);

/// Integer rows, each with the place it leads at, to tell whether one more vector is independent of them.
type Rows = Vec<(usize, Vec<i128>)>;

fn gcd(a: i128, b: i128) -> i128 {
    if b == 0 { a.abs() } else { gcd(b, a % b) }
}

fn apart(rows: &Rows, mut vector: Vec<i128>) -> Option<Rows> {
    for (at, row) in rows {
        if vector[*at] != 0 {
            let (a, b) = (row[*at], vector[*at]);
            vector = vector.iter().zip(row).map(|(x, y)| a * x - b * y).collect();
            let by = vector.iter().fold(0, |by, x| gcd(by, *x)).max(1);
            vector.iter_mut().for_each(|x| *x /= by);
        }
    }
    let at = vector.iter().position(|x| *x != 0)?;
    let mut rows = rows.clone();
    rows.push((at, vector));
    Some(rows)
}

struct Search {
    /// The steps from the corner to the cells left, ascending, nought first, and the vector each is.
    steps: Vec<i128>,
    vectors: Vec<Vec<i128>>,
    /// For a step, each step with it added, by its place; made where it is first asked.
    moved: Vec<Option<Vec<u32>>>,
    most: usize,
    best: Option<Key>,
    budget: u64,
}

impl Search {
    fn moved(&mut self, by: u32) {
        if self.moved[by as usize].is_some() {
            return;
        }
        let (step, mut at) = (self.steps[by as usize], 0);
        let mut row = Vec::with_capacity(self.steps.len());
        for from in &self.steps {
            while at < self.steps.len() && self.steps[at] < from + step {
                at += 1;
            }
            let met = at < self.steps.len() && self.steps[at] == from + step;
            row.push(if met { at as u32 } else { NONE });
        }
        self.moved[by as usize] = Some(row);
    }

    fn offer(&mut self, sides: &[(u32, u32)], count: u64) {
        let edges = sides.iter().map(|side| side.0).collect();
        let extents = sides.iter().map(|side| Reverse(side.1)).collect();
        let key = (Reverse(count), sides.len(), edges, extents);
        if self.best.as_ref().is_none_or(|best| key < *best) {
            self.best = Some(key);
        }
    }

    /// How long each of `open` goes on by the edge `by` inside `open`, one for a step that does not.
    fn runs(&mut self, open: &[u32], by: u32) -> Vec<u32> {
        self.moved(by);
        self.budget = self.budget.saturating_sub((self.steps.len() + open.len()) as u64);
        let row = self.moved[by as usize].as_ref().unwrap();
        let mut runs = vec![0; self.steps.len()];
        for step in open.iter().rev() {
            let next = row[*step as usize];
            runs[*step as usize] = 1 + if next == NONE { 0 } else { runs[next as usize] };
        }
        runs
    }

    /// Boxes to measure the others by: from the edge `first`, each next edge the least step open.
    fn greedy(&mut self, open: &[u32], first: u32) {
        let (mut open, mut sides, mut count) = (open.to_vec(), Vec::new(), 1u64);
        let (mut rows, mut next) = (Rows::new(), Some(first));
        while let Some(by) = next {
            let Some(with) = apart(&rows, self.vectors[by as usize].clone()) else { break };
            rows = with;
            let runs = self.runs(&open, by);
            let extent = runs[0];
            count *= u64::from(extent);
            sides.push((by, extent));
            self.offer(&sides, count);
            if sides.len() == self.most {
                break;
            }
            open.retain(|step| runs[*step as usize] >= extent);
            let free = |step: &&u32| **step > by && apart(&rows, self.vectors[**step as usize].clone()).is_some();
            next = open.iter().find(free).copied();
        }
    }

    fn search(&mut self, open: &[u32], sides: &mut Vec<(u32, u32)>, count: u64, rows: &Rows) {
        let last = sides.last().map_or(0, |side| side.0);
        let left = self.most - sides.len();
        // The last edge there may be: only how long it goes on is asked.
        if left == 1 {
            self.budget = self.budget.saturating_sub((self.steps.len() + 4 * open.len()) as u64);
            let mut held = vec![false; self.steps.len()];
            open.iter().for_each(|step| held[*step as usize] = true);
            for by in open.iter().copied().filter(|by| *by > last) {
                self.moved(by);
                let row = self.moved[by as usize].as_ref().unwrap();
                let (mut extent, mut at) = (1, row[0]);
                while at != NONE && held[at as usize] {
                    (extent, at) = (extent + 1, row[at as usize]);
                }
                self.budget = self.budget.saturating_sub(u64::from(extent));
                let at = count * u64::from(extent);
                let least = self.best.as_ref().map_or(0, |best| best.0.0);
                if extent < 2 || at < least {
                    continue;
                }
                self.budget = self.budget.saturating_sub(APART);
                if apart(rows, self.vectors[by as usize].clone()).is_none() {
                    continue;
                }
                sides.push((by, extent));
                self.offer(sides, at);
                sides.pop();
            }
            return;
        }
        let mut tries = Vec::new();
        for by in open.iter().copied().filter(|by| *by > last) {
            if self.budget == 0 {
                return;
            }
            self.budget = self.budget.saturating_sub(APART);
            if apart(rows, self.vectors[by as usize].clone()).is_none() {
                continue;
            }
            let runs = self.runs(open, by);
            let extent = runs[0];
            let mut more = vec![0u64; extent as usize + 1];
            for step in open.iter().filter(|step| **step > by) {
                more[runs[*step as usize].min(extent) as usize] += 1;
            }
            let mut past = 0;
            for extent in (2..=extent).rev() {
                past += more[extent as usize];
                let at = count * u64::from(extent);
                sides.push((by, extent));
                self.offer(sides, at);
                sides.pop();
                if past > 0 {
                    // No box holds more cells than are left.
                    let bound = (at * (past + 1)).min(self.steps.len() as u64);
                    tries.push((Reverse(bound), by, Reverse(extent)));
                }
            }
        }
        tries.sort();
        for (Reverse(bound), by, Reverse(extent)) in tries {
            let (least, edges) = self.best.as_ref().map_or((0, 0), |best| (best.0.0, best.1));
            if self.budget == 0 || bound < least {
                return;
            }
            if bound == least && sides.len() + 2 > edges {
                continue;
            }
            let runs = self.runs(open, by);
            let still: Vec<u32> = open.iter().copied().filter(|step| runs[*step as usize] >= extent).collect();
            let rows = apart(rows, self.vectors[by as usize].clone()).unwrap();
            sides.push((by, extent));
            self.search(&still, sides, count * u64::from(extent), &rows);
            sides.pop();
        }
    }

    /// The box the steps are, all of them, by its proved one set of edges: the least step the edges so far do not reach
    /// is an edge.
    fn whole(&mut self) -> Option<Vec<(u32, u32)>> {
        let count = self.steps.len();
        let (mut made, mut reached, mut sides, mut rows) = (vec![0u32], vec![false; count], Vec::new(), Rows::new());
        reached[0] = true;
        for by in 1..count {
            if reached[by] {
                continue;
            }
            rows = apart(&rows, self.vectors[by].clone())?;
            self.moved(by as u32);
            let row = self.moved[by].take()?;
            let (mut extent, mut layer) = (1, made.clone());
            while row[layer[0] as usize] != NONE {
                for step in layer.iter_mut() {
                    *step = row[*step as usize];
                    if *step == NONE || reached[*step as usize] {
                        return None;
                    }
                    reached[*step as usize] = true;
                }
                made.extend(&layer);
                extent += 1;
            }
            sides.push((by as u32, extent));
        }
        (sides.len() <= self.most).then_some(sides)
    }
}

/// Cut the `count` distinct cells at `cells`, `width` numbers each and in their order, into boxes of at most `most` edges.
/// Each box is written to `out` as the place of its corner, how many edges it has, and each edge as the place of the
/// cell one step along it and its extent. Gives how many numbers it wrote, less than nought where `budget` ran out.
///
/// # Safety
/// `cells` holds `count * width` numbers and `out` has room for `4 * count` of them.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cut(cells: *const i64, count: usize, width: usize, most: usize, budget: u64, out: *mut i64) -> i64 {
    let flat = unsafe { std::slice::from_raw_parts(cells, count * width) };
    let cells: Vec<&[i64]> = flat.chunks(width).collect();
    let mut codes = vec![0i128; count];
    let mut weight = 1i128;
    for at in (0..width).rev() {
        let low = cells.iter().map(|cell| cell[at]).min().unwrap();
        let high = cells.iter().map(|cell| cell[at]).max().unwrap();
        for (code, cell) in codes.iter_mut().zip(&cells) {
            *code += weight * i128::from(cell[at] - low);
        }
        weight = weight.checked_mul(6 * i128::from(high - low) + 7).expect("the cells fit an integer");
    }
    let (mut left, mut wrote): (Vec<usize>, Vec<i64>) = ((0..count).collect(), Vec::new());
    let mut budget = budget;
    while !left.is_empty() {
        let corner = left[0];
        let vector = |at: &usize| cells[*at].iter().zip(cells[corner]).map(|(x, y)| i128::from(x - y)).collect();
        let mut search = Search {
            steps: left.iter().map(|at| codes[*at] - codes[corner]).collect(),
            vectors: left.iter().map(vector).collect(),
            moved: vec![None; left.len()],
            most: most.min(width),
            best: None,
            budget,
        };
        let sides = match search.whole() {
            Some(sides) => sides,
            None => {
                let open: Vec<u32> = (0..left.len() as u32).collect();
                for first in 1..left.len() as u32 {
                    if search.budget > 0 {
                        search.greedy(&open, first);
                    }
                }
                search.search(&open, &mut Vec::new(), 1, &Rows::new());
                if search.budget == 0 {
                    return -1;
                }
                let (_, _, edges, extents) = search.best.take().unwrap();
                edges.into_iter().zip(extents.into_iter().map(|extent| extent.0)).collect()
            }
        };
        budget = search.budget;
        wrote.extend([corner as i64, sides.len() as i64]);
        let mut gone = vec![0i128];
        for (by, extent) in &sides {
            wrote.extend([left[*by as usize] as i64, i64::from(*extent)]);
            let step = search.steps[*by as usize];
            gone = (0..i128::from(*extent)).flat_map(|k| gone.iter().map(move |at| at + k * step)).collect();
        }
        gone.sort_unstable();
        let steps = search.steps;
        left = left.iter().zip(&steps).filter(|(_, step)| gone.binary_search(step).is_err()).map(|(at, _)| *at).collect();
    }
    unsafe { std::ptr::copy_nonoverlapping(wrote.as_ptr(), out, wrote.len()) };
    wrote.len() as i64
}
