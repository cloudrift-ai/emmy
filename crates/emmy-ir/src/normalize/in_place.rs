//! A kernel as the one body the rule reads: every recurrence and its seed in place.
//!
//! A kernel written out calls its recurrences alone. Each stands here as the kernel that stores it: its step under
//! loops over its parameters with one store of its result, and so its seed. A read of a recurrence is a load of what
//! its nest stores, whether the step reads itself a step back (`Recur`) or another place calls it. A value the step
//! computes and the rest of the kernel reads is then one value read twice, and the rule makes it one subroutine.
//!
//! Read back, each nest is its recurrence again. A subroutine the rule made that a step reaches and that reads the
//! step's state is a value of the step: it reads the state by `Recur`, the step calls it with no recurrence named,
//! and a call of it from outside the step names the recurrence.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::calls::object;
use super::canonical_subroutine;
use super::subroutines::{nest, unnest};
use crate::axis::Axis;
use crate::body::{Body, Subroutine};
use crate::field::{Exprs, SubroutineRef};
use crate::statement::{Call, Load, Recur, Statement};
use crate::{Error, Name, Result};

/// The recurrences a kernel reaches and their seeds, each read as a nest of the kernel.
pub(super) struct InPlace {
    /// The subroutines, in the order the kernel reaches them, and the place of each by the object it is.
    held: Vec<Arc<Subroutine>>,
    at: HashMap<usize, usize>,
    /// The seed of each recurrence, by their places.
    seeds: HashMap<usize, usize>,
    /// The buffer the nest of each stores and every read of it loads.
    buffers: HashMap<Name, usize>,
    /// The nest each name belongs to that a nest defines or binds: the names of two nests are spelled apart.
    owner: HashMap<Name, usize>,
}

fn buffer(index: usize) -> Name {
    Name::from(format!("_held{index}").as_str())
}

fn load(name: Name, index: usize, at: &Exprs) -> Arc<Statement> {
    Arc::new(Statement::Load(Load {
        names: Arc::from([name]),
        input: buffer(index),
        index: at.clone(),
        dtype: None,
        carried: Name::from(""),
    }))
}

impl InPlace {
    /// The reading of `body`, a kernel written out, and the one body it is: the nests ahead of its own statements.
    pub(super) fn of(body: &Body) -> Result<(InPlace, Body)> {
        let mut reading = InPlace {
            held: Vec::new(),
            at: HashMap::new(),
            seeds: HashMap::new(),
            buffers: HashMap::new(),
            owner: HashMap::new(),
        };
        reading.reach(body)?;
        if reading.held.is_empty() {
            return Ok((reading, body.clone()));
        }
        let mut stmts: Vec<Arc<Statement>> = Vec::new();
        for index in 0..reading.held.len() {
            let sub = reading.held[index].clone();
            let read = reading.loads(&sub.body, sub.is_recurrence().then_some(index))?;
            let mut apart: HashMap<Name, Name> = HashMap::new();
            let named = read.defined().iter().chain(read.defined_states());
            let bound = read
                .axis_names()
                .iter()
                .chain(sub.axes.iter().map(|axis| &axis.name));
            for name in named.chain(bound) {
                let spelled = Name::from(format!("{name}__{index}").as_str());
                apart.insert(*name, spelled);
                reading.owner.insert(spelled, index);
            }
            let alone = Subroutine::new(
                sub.name,
                sub.axes
                    .iter()
                    .map(|axis| axis.renamed(&mut |name| apart.get(&name).copied()))
                    .collect(),
                Body::new(
                    read.stmts()
                        .iter()
                        .map(|stmt| Statement::rename(stmt, &apart))
                        .collect(),
                ),
                apart[&sub.result],
                None,
            )?;
            reading.buffers.insert(buffer(index), index);
            stmts.extend(nest(&alone, buffer(index).as_ref()).stmts().iter().cloned());
        }
        stmts.extend(reading.loads(body, None)?.stmts().iter().cloned());
        Ok((reading, Body::new(stmts)))
    }

    fn reach(&mut self, body: &Body) -> Result<()> {
        for stmt in body.iter_stmts() {
            if let Statement::Call(call) = &*stmt {
                if !call.target.is_recurrence() || call.recur.is_some() {
                    return Err(Error::Value(format!(
                        "the rule reads a kernel written out, which calls {} that is no recurrence",
                        call.target.name
                    )));
                }
                self.enter(&call.target.0)?;
            }
        }
        Ok(())
    }

    fn enter(&mut self, sub: &Arc<Subroutine>) -> Result<usize> {
        if let Some(found) = self.at.get(&object(sub)) {
            return Ok(*found);
        }
        let index = self.held.len();
        self.at.insert(object(sub), index);
        self.held.push(sub.clone());
        self.reach(&sub.body)?;
        if let Some(seed) = &sub.seed {
            let seed = self.enter(seed)?;
            self.seeds.insert(index, seed);
        }
        Ok(index)
    }

    /// `body` with each read of a recurrence a load of what its nest stores; `own` is the recurrence `body` is the
    /// step of.
    fn loads(&self, body: &Body, own: Option<usize>) -> Result<Body> {
        body.try_map_stmts(&mut |stmt| {
            Ok(Some(match &**stmt {
                Statement::Recur(recur) => {
                    let own = own.ok_or_else(|| {
                        Error::Value("a subroutine that is no recurrence reads itself".into())
                    })?;
                    load(recur.name, own, &recur.args)
                }
                Statement::Call(call) => {
                    load(call.name, self.at[&object(&call.target.0)], &call.args)
                }
                _ => stmt.clone(),
            }))
        })
    }

    /// The nest a statement at the root of the one body belongs to; `None` for the kernel's own.
    fn owner_of(&self, stmt: &Statement) -> Option<usize> {
        match stmt {
            Statement::Write(write) => self.buffers.get(&write.output).copied(),
            Statement::Loop(l) => self.owner.get(&l.axis.name).copied(),
            _ => self.owner.get(stmt.defines().first()?).copied(),
        }
    }

    /// The kernel `placed` is: the one body with the rule's subroutines made, read back.
    pub(super) fn back(&self, placed: &Body) -> Result<Body> {
        let mut nests: Vec<Vec<Arc<Statement>>> = vec![Vec::new(); self.held.len()];
        let mut own: Vec<Arc<Statement>> = Vec::new();
        for stmt in placed.stmts() {
            match self.owner_of(stmt) {
                Some(index) => nests[index].push(stmt.clone()),
                None => own.push(stmt.clone()),
            }
        }
        let nests: Vec<Body> = nests.into_iter().map(Body::new).collect();
        // The subroutines the rule made, and the recurrences each reads, itself or through the ones it calls.
        let mut made = Made::default();
        for stmt in placed.iter_stmts() {
            made.enter(&stmt, self);
        }
        // A value of a step: a subroutine the step reaches that reads the step's state.
        let mut open: HashMap<usize, usize> = HashMap::new();
        for (index, sub) in self.held.iter().enumerate() {
            if !sub.is_recurrence() {
                continue;
            }
            let mut reached = HashSet::new();
            for stmt in nests[index].iter_stmts() {
                made.reached(&stmt, &mut reached);
            }
            for value in reached
                .into_iter()
                .filter(|value| made.reads[value].contains(&index))
            {
                if open
                    .insert(value, index)
                    .is_some_and(|other| other != index)
                {
                    return Err(Error::Value(
                        "a value of a step reads the state of two recurrences".into(),
                    ));
                }
            }
        }
        let mut back = Back {
            reading: self,
            nests,
            open,
            held: HashMap::new(),
            made: HashMap::new(),
        };
        back.body(&Body::new(own), None)
    }
}

/// The subroutines the rule made, by the object each is.
#[derive(Default)]
struct Made {
    /// The recurrences each reads: the ones its statements load, and the ones the subroutines it calls read.
    reads: HashMap<usize, HashSet<usize>>,
    calls: HashMap<usize, Vec<usize>>,
}

impl Made {
    fn enter(&mut self, stmt: &Statement, reading: &InPlace) -> HashSet<usize> {
        match stmt {
            Statement::Load(load) => reading
                .buffers
                .get(&load.input)
                .copied()
                .into_iter()
                .collect(),
            Statement::Call(call) => {
                let key = object(&call.target.0);
                if !self.reads.contains_key(&key) {
                    let (mut reads, mut calls) = (HashSet::new(), Vec::new());
                    for stmt in call.target.body.iter_stmts() {
                        reads.extend(self.enter(&stmt, reading));
                        if let Statement::Call(inner) = &*stmt {
                            calls.push(object(&inner.target.0));
                        }
                    }
                    self.reads.insert(key, reads);
                    self.calls.insert(key, calls);
                }
                self.reads[&key].clone()
            }
            _ => HashSet::new(),
        }
    }

    /// The subroutines `stmt` reaches, into `out`.
    fn reached(&self, stmt: &Statement, out: &mut HashSet<usize>) {
        let Statement::Call(call) = stmt else {
            return;
        };
        let mut pending = vec![object(&call.target.0)];
        while let Some(value) = pending.pop() {
            if out.insert(value) {
                pending.extend(self.calls[&value].iter().copied());
            }
        }
    }
}

/// The one body read back: each nest its recurrence or seed, each load of a nest's buffer a read of it.
struct Back<'a> {
    reading: &'a InPlace,
    nests: Vec<Body>,
    /// The values of a step, each with the recurrence it is a value of.
    open: HashMap<usize, usize>,
    held: HashMap<usize, Arc<Subroutine>>,
    made: HashMap<usize, Arc<Subroutine>>,
}

impl Back<'_> {
    /// `body` with its reads read back; `own` is the recurrence `body` is the step of, or a value of a step of.
    fn body(&mut self, body: &Body, own: Option<usize>) -> Result<Body> {
        body.try_map_stmts(&mut |stmt| {
            Ok(Some(match &**stmt {
                Statement::Load(load) => match self.reading.buffers.get(&load.input) {
                    Some(index) if own == Some(*index) => Arc::new(Statement::Recur(Recur {
                        name: load.names[0],
                        args: load.index.clone(),
                    })),
                    Some(index) => Arc::new(Statement::Call(Call {
                        name: load.names[0],
                        target: SubroutineRef(self.recurrence(*index)?),
                        args: load.index.clone(),
                        recur: None,
                    })),
                    None => stmt.clone(),
                },
                Statement::Call(call) => {
                    let key = object(&call.target.0);
                    let recur = match self.open.get(&key).copied() {
                        Some(index) if own != Some(index) => {
                            Some(SubroutineRef(self.recurrence(index)?))
                        }
                        _ => None,
                    };
                    Arc::new(Statement::Call(Call {
                        target: SubroutineRef(self.value(&call.target.0)?),
                        recur,
                        ..call.clone()
                    }))
                }
                _ => stmt.clone(),
            }))
        })
    }

    /// The subroutine nest `index` is.
    fn recurrence(&mut self, index: usize) -> Result<Arc<Subroutine>> {
        if let Some(found) = self.held.get(&index) {
            return Ok(found.clone());
        }
        let given = self.reading.held[index].clone();
        let mut flat: Vec<Arc<Statement>> = Vec::new();
        let mut around: Vec<Arc<Axis>> = Vec::new();
        let stored = buffer(index);
        let store = unnest(
            &self.nests[index].clone(),
            &mut flat,
            &mut around,
            &|name| *name == stored,
        )?
        .filter(|_| around.len() == given.axes.len())
        .ok_or_else(|| Error::Value("a recurrence read in place lost its nest".into()))?;
        let own = given.is_recurrence().then_some(index);
        let body = self.body(&Body::new(flat), own)?;
        let seed = match self.reading.seeds.get(&index) {
            Some(seed) => Some(self.recurrence(*seed)?),
            None => None,
        };
        let found = canonical_subroutine(&Subroutine::new(
            given.name,
            around.into(),
            body,
            store.values[0],
            seed,
        )?)?;
        self.held.insert(index, found.clone());
        Ok(found)
    }

    /// `sub`, a subroutine the rule made, with its reads read back.
    fn value(&mut self, sub: &Arc<Subroutine>) -> Result<Arc<Subroutine>> {
        let key = object(sub);
        if let Some(found) = self.made.get(&key) {
            return Ok(found.clone());
        }
        let body = self.body(&sub.body, self.open.get(&key).copied())?;
        let found = match body.ptr_eq(&sub.body) {
            true => sub.clone(),
            false => canonical_subroutine(&Subroutine::new(
                sub.name,
                sub.axes.clone(),
                body,
                sub.result,
                None,
            )?)?,
        };
        self.made.insert(key, found.clone());
        Ok(found)
    }
}

#[cfg(test)]
mod tests {
    use crate::normalize::testing::*;
    use crate::normalize::{normalize_body, steps_written_out, written_out};

    /// A state over four cells, each step a sum over the state before. The step computes the sum once for its four
    /// cells, and the output reads the same sum of every step.
    const SHARED: &str = "sub zero(j in 0..4) -> z:
  let f32 z = 0.0
sub S(c in 0..3, j in 0..4) -> s seed zero[]:
  for k in 0..4:
    back = recur(c - 1, k)
    w = load W[c, k]
    p = back * w
    acc <- add(acc, p) over k
  x = load X[c, j]
  s = acc + x
for c in 0..3:
  for i in 0..4:
    for k in 0..4:
      st = call S[W, X](c - 1, k)
      w = load W[c, k]
      p = st * w
      acc <- add(acc, p) over k
    q = load Q[c, i]
    o = acc * q
    out[c, i] = o";

    #[test]
    fn a_value_a_step_and_the_rest_of_the_kernel_read_is_one_subroutine() {
        let normal = normalize_body(&body(SHARED)).unwrap();
        let spelled = text(&normal);
        // One value of the step: it reads the state a step back, the step calls it, and the output calls it naming
        // the recurrence.
        assert_eq!(spelled.matches("recur(").count(), 1, "{spelled}");
        assert_eq!(spelled.matches(") recur s_").count(), 1, "{spelled}");
        assert_eq!(spelled.matches("acc0 <- ").count(), 1, "{spelled}");
        // The form is final, from the kernel written out and from the one the cut reads.
        let again = normalize_body(&written_out(&normal).unwrap()).unwrap();
        assert!(again == normal, "{spelled}\n{}", text(&again));
        let closed = steps_written_out(&normal).unwrap();
        assert!(!text(&closed).contains(") recur s_"), "{}", text(&closed));
        assert_eq!(
            text(&closed).matches("recur(").count(),
            1,
            "{}",
            text(&closed)
        );
        assert!(
            normalize_body(&closed).unwrap() == normal,
            "{}",
            text(&closed)
        );
    }
}
