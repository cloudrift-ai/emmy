//! A kernel as the one body the rule reads: every recurrence and its seed in place.
//!
//! A kernel written out calls its recurrences alone. Each stands here as the kernel that stores it: its step under
//! loops over its parameters with one store of its result, and so its seed. A read of a recurrence is a load of what
//! its nest stores, whether the step reads itself a step back (`Recur`) or another place calls it. A value the step
//! computes and the rest of the kernel reads is then one value read twice, and the rule makes it one subroutine.
//!
//! Read back, each nest is its recurrence again, and a subroutine the rule made is bound at each of its calls
//! (`Subroutine::bound`): a state it reads as a buffer is the state of the step that holds the call, or that of its
//! recurrence. One a step reaches that reads the step's state is a value of the step, and where the kernel's own
//! statements call it, the call names the recurrence. A seed that only passes on a value the rule made, at the cells
//! of its recurrence in some order, is that value: the recurrence starts from it, over its cells in the order the
//! value takes them.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::calls::object;
use super::canonical_subroutine;
use super::subroutines::{nest, unnest};
use crate::axis::Axis;
use crate::body::{Body, Seed, Source, Subroutine};
use crate::expr::Expression;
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
    Load::of(name, buffer(index), at.clone(), None)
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
        if let Some(seed) = sub.seed.as_ref().and_then(Seed::value) {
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

    /// Whether `value` reads `buffer` inside the step that stores it; `None` where `buffer` is no state of a
    /// recurrence but one the kernel is given.
    pub(super) fn in_its_step(&self, value: Name, buffer: Name) -> Option<bool> {
        let state = self.buffers.get(&buffer)?;
        Some(self.owner.get(&value) == Some(state))
    }

    /// The value the seed at `index`, whose nest is `nest`, only passes on, and the places of the recurrence it is
    /// passed, its step first: `None` where the seed computes, or passes on a value at other places than its cells.
    fn passed_on(&self, index: usize, nest: &Body) -> Result<Option<Passed>> {
        let stored = buffer(index);
        let (flat, around, store) = unnest(nest, &|name| *name == stored)?;
        let [only] = &flat[..] else { return Ok(None) };
        let Statement::Call(call) = &**only else {
            return Ok(None);
        };
        // A recurrence and what it starts from are over one range of cells.
        let place = |(arg, over): (&Expression, &Arc<Axis>)| {
            around
                .iter()
                .position(|axis| arg.as_var() == Some(&axis.name) && axis.extent == over.extent)
        };
        let cells = call.args.iter().zip(call.target.axes.iter()).map(place);
        let cells: Option<Vec<usize>> = cells.collect();
        Ok(cells
            .filter(|cells| call.name == store.values[0] && cells.len() == around.len())
            .filter(|cells| (0..cells.len()).all(|cell| cells.contains(&cell)))
            .map(|cells| Passed {
                value: call.target.0.clone(),
                places: std::iter::once(0)
                    .chain(cells.iter().map(|cell| cell + 1))
                    .collect(),
            }))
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
            passed: HashMap::new(),
            held: HashMap::new(),
        };
        for (index, seed) in &self.seeds {
            if let Some(found) = self.passed_on(*seed, &back.nests[*seed])? {
                back.passed.insert(*index, found);
            }
        }
        back.body(&Body::new(own), None, true)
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

/// A value the seed of a recurrence only passes on, and the places of the recurrence in the order the value takes them.
struct Passed {
    value: Arc<Subroutine>,
    places: Vec<usize>,
}

/// The one body read back: each nest its recurrence or seed, each load of a nest's buffer a read of it.
struct Back<'a> {
    reading: &'a InPlace,
    nests: Vec<Body>,
    /// The values of a step, each with the recurrence it is a value of.
    open: HashMap<usize, usize>,
    /// The recurrences whose seed only passes on a value.
    passed: HashMap<usize, Passed>,
    held: HashMap<usize, Arc<Subroutine>>,
}

impl Back<'_> {
    /// `held`, one item for each place of recurrence `index`, in the order the recurrence takes its places.
    fn taken<T: Clone>(&self, index: usize, held: &[T]) -> Vec<T> {
        match self.passed.get(&index) {
            Some(passed) => passed
                .places
                .iter()
                .map(|place| held[*place].clone())
                .collect(),
            None => held.to_vec(),
        }
    }

    /// `body` with its reads read back; `own` is the recurrence `body` is the step of, and `kernel` says that `body`
    /// is the kernel's own statements.
    fn body(&mut self, body: &Body, own: Option<usize>, kernel: bool) -> Result<Body> {
        body.try_map_stmts(&mut |stmt| {
            Ok(Some(match &**stmt {
                Statement::Load(load) => match self.reading.buffers.get(&load.input) {
                    Some(index) if own == Some(*index) => Arc::new(Statement::Recur(Recur {
                        name: load.names[0],
                        args: self.taken(*index, &load.index).into(),
                    })),
                    Some(index) => Arc::new(Statement::Call(Call {
                        name: load.names[0],
                        target: SubroutineRef(self.recurrence(*index)?),
                        args: self.taken(*index, &load.index).into(),
                        recur: None,
                    })),
                    None => stmt.clone(),
                },
                Statement::Call(call) => {
                    // A value of a step the kernel's own statements call stays that value, and the call names the
                    // recurrence.
                    let step = self.open.get(&object(&call.target.0)).copied();
                    let step = step.filter(|_| kernel);
                    let recur = step.map(|index| self.recurrence(index)).transpose()?;
                    Arc::new(Statement::Call(Call {
                        target: SubroutineRef(self.value(&call.target.0, own.or(step))?),
                        recur: recur.map(SubroutineRef),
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
        let stored = buffer(index);
        let (flat, around, store) = unnest(&self.nests[index], &|name| *name == stored)?;
        if around.len() != given.axes.len() {
            return Err(Error::Value(
                "a recurrence read in place lost its nest".into(),
            ));
        }
        let own = given.is_recurrence().then_some(index);
        let body = self.body(&Body::new(flat), own, false)?;
        let passed = self.passed.get(&index).map(|passed| passed.value.clone());
        // A number is no nest: it stays the seed.
        let seed = match (passed, self.reading.seeds.get(&index)) {
            (Some(value), _) => Some(Seed::Value(self.value(&value, None)?)),
            (None, Some(seed)) => Some(Seed::Value(self.recurrence(*seed)?)),
            (None, None) => given.seed.clone(),
        };
        let found = canonical_subroutine(&Subroutine::new(
            given.name,
            self.taken(index, &around).into(),
            body,
            store.values[0],
            seed,
        )?)?;
        self.held.insert(index, found.clone());
        Ok(found)
    }

    /// `sub`, a subroutine the rule made, bound as a call reads it: each state it reads as a buffer is the state of
    /// the step `own` where that is the step the call stands in or is read for, and that of its recurrence else.
    fn value(&mut self, sub: &Arc<Subroutine>, own: Option<usize>) -> Result<Arc<Subroutine>> {
        let mut to = Vec::with_capacity(sub.sources().len());
        for source in sub.sources() {
            let state = match source {
                Source::Buffer(name) => self.reading.buffers.get(name).copied(),
                _ => None,
            };
            to.push(match state {
                Some(index) if own == Some(index) => Source::Own,
                Some(index) => Source::State(SubroutineRef(self.recurrence(index)?)),
                None => source.clone(),
            });
        }
        canonical_subroutine(&sub.bound(&to)?)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::body::{Source, Subroutine};
    use crate::normalize::testing::*;
    use crate::normalize::{canonical_subroutine, normalize_body, steps_written_out};
    use crate::statement::Statement;

    /// Two recurrences seeded with two numbers whose steps are one step, the state before divided by its sum.
    const TWO: &str = "sub A(c in 0..3, j in 0..4) -> s seed 1.0:
  for k in 0..4:
    b = recur(c - 1, k)
    acc <- add(acc, b) over k
  x = recur(c - 1, j)
  s = x / acc
sub B(c in 0..3, j in 0..4) -> s seed 2.0:
  for k in 0..4:
    b = recur(c - 1, k)
    acc <- add(acc, b) over k
  x = recur(c - 1, j)
  s = x / acc
";

    /// The subroutines the kernel's own statements call, in order.
    fn called(body: &crate::body::Body) -> Vec<Arc<Subroutine>> {
        let calls = body
            .iter_stmts()
            .into_iter()
            .filter_map(|stmt| match &*stmt {
                Statement::Call(call) => Some(call.target.0.clone()),
                _ => None,
            });
        calls.collect()
    }

    #[test]
    fn the_step_of_two_recurrences_is_one_subroutine_bound_to_the_state_of_each() {
        let kernel =
            "for j in 0..4:\n  a = call A[](2, j)\n  b = call B[](2, j)\n  o = a + b\n  out[j] = o";
        let normal = normalize_body(&body(&format!("{TWO}{kernel}"))).unwrap();
        let spelled = text(&normal);
        // One step, which reads the state it is bound to, and each recurrence is one call of it bound to its own.
        assert_eq!(spelled.matches("-> v0:").count(), 1, "{spelled}");
        assert_eq!(spelled.matches("[recur](p0, p1)").count(), 2, "{spelled}");
        let [one, other] = &called(&normal)[..] else {
            panic!("{spelled}")
        };
        let steps = [called(&one.body), called(&other.body)];
        assert!(Arc::ptr_eq(&steps[0][0], &steps[1][0]), "{spelled}");
        assert_eq!(steps[0][0].sources(), [Source::Own]);
        // The form is final, and with the steps written out the kernel is the one with the step in each recurrence.
        assert!(written_out_afresh(&spelled) == normal, "{spelled}");
        let closed = steps_written_out(&normal).unwrap();
        assert_eq!(
            text(&closed).matches("recur(").count(),
            4,
            "{}",
            text(&closed)
        );
        assert!(
            normalize_body(&closed).unwrap() == normal,
            "{}",
            text(&closed)
        );
    }

    #[test]
    fn a_state_read_outside_its_step_is_bound_like_a_buffer() {
        // The kernel folds the last state of each recurrence, and a row of a buffer, against one weight.
        let fold = |name: &str, read: &str| {
            format!(
                "  for k in 0..4:\n    {read}\n    w{name} = load W[i, k]\n    p{name} = x{name} * w{name}\n    {name} <- add({name}, p{name}) over k\n"
            )
        };
        let kernel = format!(
            "for i in 0..4:\n{}{}{}  o = s * t\n  q = o * u\n  out[i] = q",
            fold("s", "xs = call A[](2, k)"),
            fold("t", "xt = call B[](2, k)"),
            fold("u", "xu = load X[2, k]"),
        );
        let normal = normalize_body(&body(&format!("{TWO}{kernel}"))).unwrap();
        let spelled = text(&normal);
        // One fold, bound by each call: three objects of one name, each reading what it is bound to.
        let folds: Vec<Arc<Subroutine>> = called(&normal);
        assert_eq!(folds.len(), 3, "{spelled}");
        assert!(
            folds.iter().all(|fold| fold.name == folds[0].name),
            "{spelled}"
        );
        let bound = |fold: &Subroutine| match &fold.sources()[..] {
            [Source::State(held), Source::Buffer(weight)] => format!("{}, {weight}", held.name),
            [Source::Buffer(row), Source::Buffer(weight)] => format!("{row}, {weight}"),
            other => panic!("{other:?}"),
        };
        let mut states: Vec<String> = folds.iter().map(|fold| bound(fold)).collect();
        states.sort();
        assert_eq!(states.len(), 3);
        assert_eq!(states[0], "X, W", "{spelled}");
        // Bound to what another is bound to, each is that one.
        for fold in &folds {
            for other in &folds {
                let bound = canonical_subroutine(&fold.bound(other.sources()).unwrap()).unwrap();
                assert!(Arc::ptr_eq(&bound, other));
            }
        }
        assert!(written_out_afresh(&spelled) == normal, "{spelled}");
    }

    /// A state over four cells, each step a sum over the state before. The step computes the sum once for its four
    /// cells, and the output reads the same sum of every step.
    const SHARED: &str = "sub S(c in 0..3, j in 0..4) -> s seed 0.0:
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
        let again = written_out_afresh(&text(&normal));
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
