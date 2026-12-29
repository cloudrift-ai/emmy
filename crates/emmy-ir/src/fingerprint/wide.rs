//! PROTOTYPE for an experiment, not for a merge: a loop run with each operation taken over many cells at once.
//!
//! The numbers are those of the run cell by cell. A lane is one trip of each loop around a statement. A name holds a
//! value for each lane, or one for all, and an operation goes over its lanes in one go: the names are looked up, and
//! the expression is walked, once for them all. A product takes one inverse for all its lanes. What this does not
//! cover ([`Run::fits`]) is run cell by cell.

use std::rc::Rc;

use super::*;
use crate::fingerprint::model::times_all;

/// The most lanes taken at once.
const LANES: usize = 1024;

/// What a name holds in the lanes of a frame.
#[derive(Clone)]
enum Col {
    One(Typed),
    Many(Rc<Vec<Typed>>),
    /// The trip of a loop, or a place made of trips: a 32-bit whole number.
    Whole(Rc<Vec<i64>>),
}

impl Col {
    fn at(&self, lane: usize) -> Typed {
        match self {
            Col::One(typed) => *typed,
            Col::Many(held) => held[lane],
            Col::Whole(held) => trip_value(held[lane]),
        }
    }

    fn picked(&self, lanes: &[u32]) -> Col {
        match self {
            Col::One(_) => self.clone(),
            Col::Many(held) => {
                Col::Many(Rc::new(lanes.iter().map(|at| held[*at as usize]).collect()))
            }
            Col::Whole(held) => {
                Col::Whole(Rc::new(lanes.iter().map(|at| held[*at as usize]).collect()))
            }
        }
    }
}

fn trip_value(at: i64) -> Typed {
    Typed::of(Value::whole(at), Ty::Of(DType::I32))
}

/// The lanes of one loop, each a trip of it in a lane of the frame around, or some lanes of the frame around.
struct Frame {
    lanes: usize,
    around: Rc<Vec<u32>>,
    cols: WordMap<Name, Col>,
    folds: WordMap<Name, Vec<Slot>>,
}

/// Where a run over lanes stands: the frames from the outermost in, and the names around them all.
struct At<'e> {
    env: &'e mut Env,
    types: Types,
    frames: Vec<Frame>,
}

impl At<'_> {
    fn lanes(&self) -> usize {
        self.frames.last().expect("a frame").lanes
    }

    fn put(&mut self, name: Name, col: Col) {
        self.frames
            .last_mut()
            .expect("a frame")
            .cols
            .insert(name, col);
    }

    /// The lane of the frame `to` that each lane of the innermost frame stands in.
    fn lanes_in(&self, to: usize) -> Rc<Vec<u32>> {
        let mut at = self.frames.len() - 1;
        let mut held = self.frames[at].around.clone();
        while at - 1 > to {
            at -= 1;
            let around = &self.frames[at].around;
            held = Rc::new(held.iter().map(|lane| around[*lane as usize]).collect());
        }
        held
    }
}

/// What a kept trip gives a fold: with its place from the first trip, with its place from the last, and the last one.
type Placed = (Value, Value, Option<Typed>);

impl Run<'_> {
    /// Runs the loop `l` over lanes, if that covers it: whether it did.
    pub(super) fn over_lanes(&mut self, l: &Loop, env: &mut Env, types: &Types) -> Result<bool> {
        let at = l as *const Loop as usize;
        let fits = match self.made.fits.get(&at) {
            Some(fits) => *fits,
            None => {
                let mut bound: HashSet<Name> = l.body.defined().iter().copied().collect();
                bound.extend(l.body.axis_names().iter().copied());
                bound.insert(l.axis.name);
                let fits = self.fits(l, &bound, &mut HashSet::new())?;
                self.made.fits.insert(at, fits);
                fits
            }
        };
        if !fits {
            return Ok(false);
        }
        let mut here = At {
            env,
            types: types.clone(),
            frames: vec![Frame {
                lanes: 1,
                around: Rc::new(vec![0]),
                cols: WordMap::default(),
                folds: WordMap::default(),
            }],
        };
        let held = self.lanes_of(l, &mut here)?;
        for (name, slots) in held {
            env.insert(name, slots.into_iter().next().expect("one lane"));
        }
        Ok(true)
    }

    fn fits(
        &mut self,
        l: &Loop,
        bound: &HashSet<Name>,
        seeded: &mut HashSet<Name>,
    ) -> Result<bool> {
        if l.step.is_some() || l.axis.window.is_some() {
            return Ok(false);
        }
        if self.kept {
            let within = |e: &Expression| e.free_vars().iter().any(|name| bound.contains(name));
            let ends = match &l.range {
                Some((first, last)) => within(first) || within(last),
                None => within(&l.axis.extent.expression),
            };
            let tests = self.told.cuts.get(&(l as *const Loop as usize));
            let own = |test: &Expression| {
                test.free_vars()
                    .iter()
                    .all(|name| *name == l.axis.name || !bound.contains(name))
            };
            if ends || !tests.is_none_or(|tests| tests.iter().all(own)) {
                return Ok(false);
            }
        }
        let mut seeded = seeded.clone();
        if l.seed {
            for name in l.body.escaping_states() {
                let mut updates = 0;
                for stmt in l.body.iter_stmts() {
                    match &*stmt {
                        Statement::Accum(a) if a.name == name => {
                            updates += 1;
                            if a.base.is_some_and(|base| base != name)
                                || a.value.free_vars().contains(&name)
                            {
                                return Ok(false);
                            }
                        }
                        other => {
                            let mut reads = other.deps();
                            reads
                                .extend(other.own_expressions().iter().flat_map(|e| e.free_vars()));
                            if reads.contains(&name) && !matches!(other, Statement::Loop(_)) {
                                return Ok(false);
                            }
                        }
                    }
                }
                if updates != 1 {
                    return Ok(false);
                }
                seeded.insert(name);
            }
        }
        self.body_fits(&l.body, bound, &mut seeded)
    }

    fn body_fits(
        &mut self,
        body: &Body,
        bound: &HashSet<Name>,
        seeded: &mut HashSet<Name>,
    ) -> Result<bool> {
        if self.order(body, &Env::default())?.is_some() {
            return Ok(false);
        }
        for stmt in body.stmts() {
            let fits = match &**stmt {
                Statement::Loop(l) => self.fits(l, bound, seeded)?,
                Statement::Load(load) => {
                    !self.stores.contains(&load.input) && load.index.len() <= PLACE
                }
                Statement::Write(write) => !write.atomic,
                Statement::Accum(accum) => seeded.contains(&accum.name),
                Statement::Assign(_) | Statement::Let(_) | Statement::Select(_) => true,
                Statement::Call(call) => {
                    let sub = &call.target.0;
                    let mut own: HashSet<Name> = sub.body.defined().iter().copied().collect();
                    own.extend(sub.body.axis_names().iter().copied());
                    own.extend(sub.params());
                    call.recur.is_none()
                        && sub.seed.is_none()
                        && call.args.len() <= ARGS
                        && self.body_fits(&sub.body, &own, &mut HashSet::new())?
                }
                _ => false,
            };
            if !fits {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The loop `l` in every lane of the innermost frame: the folds it seeded, where that frame is the outermost, and
    /// else they are left in the frame as values.
    fn lanes_of(&mut self, l: &Loop, here: &mut At) -> Result<Vec<(Name, Vec<Slot>)>> {
        let lanes = here.lanes();
        let mut seeded: Vec<Name> = Vec::new();
        if l.seed {
            let started = l.body.escaping_states();
            for held in l.body.accums() {
                let Statement::Accum(accum) = &**held.stmt() else {
                    continue;
                };
                if started.contains(&accum.name) && !seeded.contains(&accum.name) {
                    let slot = self.nothing_folded(accum, &here.types)?;
                    let frame = here.frames.last_mut().expect("a frame");
                    frame.folds.insert(accum.name, vec![slot; lanes]);
                    seeded.push(accum.name);
                }
            }
        }
        let read = "a range that reads a loaded value";
        let (first, last) = match &l.range {
            Some((first, last)) => (
                self.wholes(first, here, read)?,
                self.wholes(last, here, read)?,
            ),
            None => (
                Whole::One(0),
                self.wholes(
                    &l.axis.extent.expression,
                    here,
                    "a size that reads a loaded value",
                )?,
            ),
        };
        let one = match (&first, &last) {
            (Whole::One(first), Whole::One(last)) => Some((*first, *last)),
            _ => None,
        };
        let sampled = self.kept && one.is_none_or(|(first, last)| last - first > WHOLE);
        let stretches = match (sampled, one) {
            (true, Some((first, last))) => self.stretches(l, first, last, here.env)?,
            (true, None) => return outside("a kept range that follows a lane"),
            (false, _) => Vec::new(),
        };
        let long = |(from, upto): (i64, i64)| sampled && upto - from > WHOLE;
        let folds = match stretches.iter().any(|held| long(*held)) {
            true => (self.made.folds.entry(l as *const Loop as usize))
                .or_insert_with(|| Arc::new(folds_over(l)))
                .clone(),
            false => Arc::new(Vec::new()),
        };
        let nothing: Placed = (Value::whole(0), Value::whole(0), None);
        let mut told: Vec<Vec<Placed>> = vec![vec![nothing; lanes * stretches.len()]; folds.len()];
        let mut some = Gathered::default();
        for lane in 0..lanes {
            if sampled {
                for (nth, (from, upto)) in stretches.iter().copied().enumerate() {
                    let kept = [from, from + 1, upto - 2, upto - 1];
                    let every: Vec<i64> = match long((from, upto)) {
                        true => kept.to_vec(),
                        false => (from..upto).collect(),
                    };
                    for at in every {
                        some.push(lane, at, nth);
                        if some.trips.len() == LANES {
                            self.some(l, here, &mut some, &stretches, &folds, &mut told)?;
                        }
                    }
                }
                continue;
            }
            for at in first.at(lane)..last.at(lane) {
                some.push(lane, at, 0);
                if some.trips.len() == LANES {
                    self.some(l, here, &mut some, &stretches, &folds, &mut told)?;
                }
            }
        }
        if !some.trips.is_empty() {
            self.some(l, here, &mut some, &stretches, &folds, &mut told)?;
        }
        for lane in 0..lanes {
            for (nth, (from, upto)) in stretches.iter().copied().enumerate() {
                if !long((from, upto)) {
                    continue;
                }
                for (accum, told) in folds.iter().zip(&told) {
                    let (ahead, behind, last) = told[lane * stretches.len() + nth];
                    let last = last.expect("a stretch has kept trips");
                    let counted = |side: Value| {
                        let of = [side, Value::whole(upto - from)];
                        self.model.applied(Code::of("kept trips"), &of)
                    };
                    let marked = Typed::of(counted(ahead).plus(&counted(behind)), last.ty);
                    self.fold_in(accum, here, &[lane as u32], &mut |_| marked)?;
                }
            }
        }
        let mut out = Vec::new();
        for name in seeded {
            let frame = here.frames.last_mut().expect("a frame");
            let slots = frame.folds.remove(&name).expect("a fold that was seeded");
            if here.frames.len() == 1 && here.lanes() == 1 {
                out.push((name, slots.clone()));
            }
            let held: Vec<Typed> = slots.iter().map(|slot| self.value_of(slot)).collect();
            here.put(name, Col::Many(Rc::new(held)));
        }
        Ok(out)
    }

    /// The body of `l` in the lanes of `some`, and what its kept trips give the folds.
    fn some(
        &mut self,
        l: &Loop,
        here: &mut At,
        some: &mut Gathered,
        stretches: &[(i64, i64)],
        folds: &Arc<Vec<Accum>>,
        told: &mut [Vec<Placed>],
    ) -> Result<()> {
        let Gathered { lanes, trips, nth } = std::mem::take(some);
        let (lanes, trips) = (Rc::new(lanes), Rc::new(trips));
        let mut frame = Frame {
            lanes: trips.len(),
            around: lanes.clone(),
            cols: WordMap::default(),
            folds: WordMap::default(),
        };
        frame.cols.insert(l.axis.name, Col::Whole(trips.clone()));
        for accum in folds.iter() {
            let slot = self.nothing_folded(accum, &here.types)?;
            frame.folds.insert(accum.name, vec![slot; trips.len()]);
        }
        here.frames.push(frame);
        self.lanes_body(&l.body, here)?;
        let mut frame = here.frames.pop().expect("the frame of the loop");
        for (accum, told) in folds.iter().zip(told) {
            let slots = frame.folds.remove(&accum.name).expect("a fold of the loop");
            let parts: Vec<Typed> = slots.iter().map(|slot| self.value_of(slot)).collect();
            for (at, part) in parts.iter().enumerate() {
                let (from, upto) = stretches[nth[at] as usize];
                if upto - from <= WHOLE {
                    self.fold_in(accum, here, &lanes[at..=at], &mut |_| *part)?;
                    continue;
                }
                let placed = |place: i64| {
                    let of = [part.value, Value::whole(place)];
                    self.model.applied(Code::of("kept trip"), &of)
                };
                let held = &mut told[lanes[at] as usize * stretches.len() + nth[at] as usize];
                held.0 = held.0.plus(&placed(trips[at] - from));
                held.1 = held.1.plus(&placed(upto - 1 - trips[at]));
                held.2 = Some(*part);
            }
        }
        Ok(())
    }

    /// Folds `term` of each of `lanes` of the innermost frame into the fold that is open for it.
    fn fold_in(
        &mut self,
        accum: &Accum,
        here: &mut At,
        lanes: &[u32],
        term: &mut dyn FnMut(usize) -> Typed,
    ) -> Result<()> {
        let open = here
            .frames
            .iter()
            .rposition(|frame| frame.folds.contains_key(&accum.name));
        let open = open.expect("a fold that a loop around it seeds");
        let within = match open + 1 == here.frames.len() {
            true => None,
            false => Some(here.lanes_in(open)),
        };
        let stated = here.types.get(&accum.name).copied();
        let mut slots = (here.frames[open].folds.remove(&accum.name)).expect("the fold");
        for (nth, lane) in lanes.iter().enumerate() {
            let at = within
                .as_ref()
                .map_or(*lane, |within| within[*lane as usize]) as usize;
            let held = std::mem::replace(&mut slots[at], Slot::Value(Typed::whole(0)));
            slots[at] = self.fold_slot(accum, held, term(nth), stated)?;
        }
        here.frames[open].folds.insert(accum.name, slots);
        Ok(())
    }

    fn lanes_body(&mut self, body: &Body, here: &mut At) -> Result<()> {
        let lanes = here.lanes();
        for stmt in body.stmts() {
            if self.left < lanes as u64 {
                return outside(TOO_LONG);
            }
            self.left -= lanes as u64;
            match &**stmt {
                Statement::Loop(l) => {
                    self.lanes_of(l, here)?;
                }
                Statement::Assign(Assign { name, value, .. })
                | Statement::Let(Let { name, value, .. }) => {
                    let stated = here.types.get(name).copied();
                    let mut col = self.col(value, here, stated)?;
                    if let Some(stated) = stated {
                        col = self.all_converted(col, stated)?;
                    }
                    here.put(*name, col);
                }
                Statement::Load(load) => self.lanes_load(load, here)?,
                Statement::Accum(accum) => {
                    let term = self.col(&accum.value, here, None)?;
                    let each: Vec<u32> = (0..lanes as u32).collect();
                    self.fold_in(accum, here, &each, &mut |lane| term.at(lane))?;
                }
                Statement::Write(write) => self.lanes_store(write, here)?,
                Statement::Select(select) => self.lanes_select(select, here)?,
                Statement::Call(call) => {
                    let col = self.lanes_call(call, here)?;
                    here.put(call.name, col);
                }
                _ => unreachable!("a statement that fits"),
            }
        }
        Ok(())
    }

    fn named(&mut self, name: &Name, here: &mut At) -> Result<Col> {
        let last = here.frames.len() - 1;
        for at in (0..=last).rev() {
            let Some(col) = here.frames[at].cols.get(name) else {
                continue;
            };
            if at == last || matches!(col, Col::One(_)) {
                return Ok(col.clone());
            }
            if here.frames[at].lanes == 1 {
                return Ok(Col::One(col.at(0)));
            }
            let col = col.picked(&here.lanes_in(at));
            here.put(*name, col.clone());
            return Ok(col);
        }
        let held = Col::One(self.read(here.env, name)?);
        here.frames[0].cols.insert(*name, held.clone());
        Ok(held)
    }

    /// [`Run::eval`] in every lane.
    fn col(&mut self, e: &Expression, here: &mut At, top: Option<DType>) -> Result<Col> {
        match &**e {
            Expr::Var(name) => self.named(name, here),
            Expr::Ternary(test, yes, no) => self.lanes_choice(test, yes, no, here, top),
            Expr::Cast(target, inner) => {
                let inner = self.col(inner, here, None)?;
                if matches!(
                    (&inner, cast_dtype(target)),
                    (Col::Whole(_), Some(DType::I32))
                ) {
                    return Ok(inner);
                }
                self.each(here.lanes(), &[inner], &mut |run, given| {
                    run.cast(target, given[0])
                })
            }
            Expr::Apply(op, operands) => {
                let known = op.known();
                if known == Some(Operation::Where) && operands.len() == 3 {
                    return self.lanes_choice(&operands[0], &operands[1], &operands[2], here, top);
                }
                let mut given = Vec::with_capacity(operands.len());
                for operand in operands.iter() {
                    given.push(self.col(operand, here, None)?);
                }
                if op.copies() && given.len() == 1 {
                    return Ok(given.remove(0));
                }
                if let Some(whole) =
                    known.map_or(Ok(None), |op| wholes_of(op, &given, here.lanes()))?
                {
                    return Ok(whole);
                }
                if let Some(col) = self.at_once(op, known, &given, here.lanes(), top)? {
                    return Ok(col);
                }
                self.each(here.lanes(), &given, &mut |run, given| {
                    let mut out = run.operated(op, known, given, top)?;
                    out.drawn |= given.iter().any(|operand| operand.drawn);
                    Ok(out)
                })
            }
            _ => Ok(Col::One(self.eval(e, here.env, top)?)),
        }
    }

    /// `of` in each lane, or once where every operand is one value.
    fn each(
        &mut self,
        lanes: usize,
        given: &[Col],
        of: &mut dyn FnMut(&mut Self, &[Typed]) -> Result<Typed>,
    ) -> Result<Col> {
        let mut held: Vec<Typed> = given.iter().map(|col| col.at(0)).collect();
        if given.iter().all(|col| matches!(col, Col::One(_))) {
            return Ok(Col::One(of(self, &held)?));
        }
        let mut out = Vec::with_capacity(lanes);
        for lane in 0..lanes {
            for (held, col) in held.iter_mut().zip(given) {
                *held = col.at(lane);
            }
            out.push(of(self, &held)?);
        }
        Ok(Col::Many(Rc::new(out)))
    }

    /// A sum, a difference or a product of two values whose lanes are all of one kind: the type is worked out in the
    /// first lane, and the numbers in all of them together.
    fn at_once(
        &mut self,
        op: &ElementwiseOp,
        known: Option<Operation>,
        given: &[Col],
        lanes: usize,
        top: Option<DType>,
    ) -> Result<Option<Col>> {
        use Operation as O;
        let kind = match (known, given.len()) {
            (Some(O::Add | O::Sum), 2) | (Some(O::Subtract | O::Sub), 2) => Collection::Sum,
            (Some(O::Multiply | O::Prod), 2) | (Some(O::Square), 1) => Collection::Product,
            _ => return Ok(None),
        };
        if given.iter().all(|col| matches!(col, Col::One(_)))
            || given.iter().any(|col| matches!(col, Col::Whole(_)))
        {
            return Ok(None);
        }
        let firsts: Vec<Typed> = given.iter().map(|col| col.at(0)).collect();
        let alike = |one: &Typed, other: &Typed| {
            one.ty == other.ty
                && one.held == other.held
                && one.drawn == other.drawn
                && one.collected.map(|held| held.0) == other.collected.map(|held| held.0)
                && one.value.is_literal() == other.value.is_literal()
        };
        for (first, col) in firsts.iter().zip(given) {
            if let Col::Many(held) = col
                && !held.iter().all(|other| alike(first, other))
            {
                return Ok(None);
            }
        }
        if firsts.iter().all(|first| first.value.is_literal()) {
            return Ok(None);
        }
        let mut like = self.operated(op, known, &firsts, top)?;
        like.drawn |= firsts.iter().any(|first| first.drawn);
        let Ty::Of(dtype) = like.ty else {
            return Ok(None);
        };
        let rounds = !exact(dtype);
        if like.value.is_literal() || (rounds && like.collected.is_none()) {
            return Ok(None);
        }
        let part = |at: usize| -> Vec<Value> {
            let of = |typed: &Typed| match rounds {
                true => typed.part(like.ty, kind),
                false => typed.value,
            };
            match &given[at] {
                Col::One(typed) => vec![of(typed); lanes],
                Col::Many(held) => held.iter().map(of).collect(),
                Col::Whole(_) => unreachable!("no whole numbers here"),
            }
        };
        let left = part(0);
        let right = if given.len() == 2 {
            part(1)
        } else {
            left.clone()
        };
        let exacts: Vec<Value> = match known {
            Some(O::Add | O::Sum) => left.iter().zip(&right).map(|(x, y)| x.plus(y)).collect(),
            Some(O::Subtract | O::Sub) => {
                left.iter().zip(&right).map(|(x, y)| x.minus(y)).collect()
            }
            _ => times_all(&left, &right),
        };
        if exacts.iter().any(Value::is_literal) {
            return Ok(None);
        }
        let code = rounding(dtype);
        let out = exacts.into_iter().map(|exact| match rounds {
            true => Typed {
                value: self.model.applied(code, &[exact]),
                collected: Some((kind, exact)),
                ..like
            },
            false => Typed {
                value: exact,
                ..like
            },
        });
        Ok(Some(Col::Many(Rc::new(out.collect()))))
    }

    fn all_converted(&mut self, col: Col, to: DType) -> Result<Col> {
        let stands = |typed: &Typed| {
            typed.ty == Ty::Of(to) && typed.held.is_some() && !typed.value.is_literal()
        };
        match &col {
            Col::Whole(_) if to == DType::I32 => return Ok(col),
            Col::Many(held) if held.iter().all(stands) => return Ok(col),
            _ => {}
        }
        let lanes = match &col {
            Col::One(_) => 1,
            Col::Many(held) => held.len(),
            Col::Whole(held) => held.len(),
        };
        self.each(lanes, &[col], &mut |run, given| run.converted(given[0], to))
    }

    fn lanes_choice(
        &mut self,
        test: &Expression,
        yes: &Expression,
        no: &Expression,
        here: &mut At,
        top: Option<DType>,
    ) -> Result<Col> {
        let test = self.col(test, here, None)?;
        let lanes = here.lanes();
        let loaded = |typed: &Typed| self.no_side && on_a_loaded_value(typed);
        let all = match &test {
            Col::One(_) => 1,
            _ => lanes,
        };
        let open = (0..all).filter(|lane| loaded(&test.at(*lane))).count();
        if open == all {
            let (yes, no) = (self.col(yes, here, top)?, self.col(no, here, top)?);
            return self.each(lanes, &[test, yes, no], &mut |run, given| {
                run.chosen(&given[0], given[1], given[2])
            });
        }
        if open > 0 {
            return outside("lanes that are not all open");
        }
        let holds: Vec<bool> = (0..all)
            .map(|lane| self.truth(&test.at(lane)))
            .collect::<Result<_>>()?;
        let told = |run: &mut Self, typed: Typed, lane: usize| {
            let test = test.at(lane);
            let mut out = typed;
            out.drawn |= test.drawn || !test.value.is_literal();
            out.reads = run.reads.join(out.reads, test.reads);
            out
        };
        if holds.iter().all(|held| *held == holds[0]) {
            let taken = self.col(if holds[0] { yes } else { no }, here, top)?;
            if (0..all).all(|lane| !test.at(lane).drawn && test.at(lane).value.is_literal()) {
                return Ok(taken);
            }
            let out: Vec<Typed> = (0..lanes)
                .map(|lane| told(self, taken.at(lane), lane.min(all - 1)))
                .collect();
            return Ok(Col::Many(Rc::new(out)));
        }
        let mut out = vec![Typed::whole(0); lanes];
        for (side, e) in [(true, yes), (false, no)] {
            let some: Vec<u32> = (0..lanes as u32)
                .filter(|lane| holds[*lane as usize] == side)
                .collect();
            here.frames.push(Frame {
                lanes: some.len(),
                around: Rc::new(some.clone()),
                cols: WordMap::default(),
                folds: WordMap::default(),
            });
            let col = self.col(e, here, top);
            here.frames.pop();
            let col = col?;
            for (nth, lane) in some.iter().enumerate() {
                out[*lane as usize] = told(self, col.at(nth), *lane as usize);
            }
        }
        // A place that is whole in every lane stays one.
        let place = |typed: &Typed| {
            typed.ty == Ty::Of(DType::I32) && typed.held == Some(DType::I32) && !typed.drawn
        };
        if out
            .iter()
            .all(|typed| place(typed) && typed.value.as_whole().is_some())
        {
            let whole = out.iter().filter_map(|typed| typed.value.as_whole());
            return Ok(Col::Whole(Rc::new(whole.collect())));
        }
        Ok(Col::Many(Rc::new(out)))
    }

    /// [`Run::place`] in every lane.
    fn wholes(&mut self, e: &Expression, here: &mut At, what: &str) -> Result<Whole> {
        let whole = |typed: &Typed| match typed.value.as_whole() {
            Some(at) if !typed.drawn => Ok(at),
            _ => outside(what),
        };
        Ok(match self.col(e, here, None)? {
            Col::One(typed) => Whole::One(whole(&typed)?),
            Col::Whole(held) => Whole::Many(held),
            Col::Many(held) => Whole::Many(Rc::new(held.iter().map(whole).collect::<Result<_>>()?)),
        })
    }

    fn lanes_load(&mut self, load: &Load, here: &mut At) -> Result<()> {
        let seed = mix(105, &[(self.seed)(load.input), self.run]);
        let mut index = Vec::with_capacity(load.index.len());
        for e in load.index.iter() {
            index.push(self.col(e, here, None)?);
        }
        let one = index.iter().all(|col| matches!(col, Col::One(_)));
        let lanes = if one { 1 } else { here.lanes() };
        let declared = self.buffers.get(&load.input).copied();
        for (nth, name) in load.names.iter().enumerate() {
            let stated = load.dtype.or(here.types.get(name).copied());
            let dtype = declared.or(stated).unwrap_or(DType::F32);
            let mut out = Vec::with_capacity(lanes);
            for lane in 0..lanes {
                let mut place = [0i64; PLACE];
                let mut whole = true;
                for (at, col) in index.iter().enumerate() {
                    let held = match col {
                        Col::Whole(held) => Some(held[lane]),
                        other => other.at(lane).value.as_whole(),
                    };
                    match held {
                        Some(held) => place[at] = held,
                        None => whole = false,
                    }
                }
                let value = match whole {
                    true => {
                        if let Some(last) = place[..index.len()].last_mut() {
                            *last += nth as i64;
                        }
                        self.came_in(seed, &place[..index.len()], dtype)
                    }
                    false if dtype.is_whole() && !self.no_side => {
                        return outside(
                            "a whole number loaded at an index that is no whole number",
                        );
                    }
                    false => {
                        let mut operands: Vec<Value> =
                            index.iter().map(|col| col.at(lane).value).collect();
                        operands.push(Value::whole(nth as i64));
                        self.model.applied(Code(seed), &operands)
                    }
                };
                let mut typed = Typed::of(value, Ty::Of(dtype));
                typed.drawn = dtype.is_whole();
                if let Some(stated) = stated.filter(|stated| *stated != dtype) {
                    typed = self.converted(typed, stated)?;
                }
                out.push(typed);
            }
            let col = match one {
                true => Col::One(out[0]),
                false => Col::Many(Rc::new(out)),
            };
            here.put(*name, col);
        }
        Ok(())
    }

    fn lanes_store(&mut self, write: &Write, here: &mut At) -> Result<()> {
        let lanes = here.lanes();
        let digits = self
            .told
            .digits
            .get(&(write as *const Write as usize))
            .cloned();
        let mut kept = vec![true; lanes];
        for (loops, cells) in digits.iter().flatten() {
            let mut at = vec![0i64; lanes];
            for (name, by) in loops {
                let col = self.named(name, here)?;
                for (lane, at) in at.iter_mut().enumerate() {
                    *at += by
                        * col
                            .at(lane)
                            .value
                            .as_whole()
                            .expect("a loop is at a whole number");
                }
            }
            for (kept, at) in kept.iter_mut().zip(at) {
                *kept &= !(at >= ENDS && at < cells - ENDS);
            }
        }
        let mut index = Vec::with_capacity(write.index.len());
        for e in write.index.iter() {
            index.push(self.wholes(e, here, "a store at a loaded index")?);
        }
        for (nth, name) in write.values.iter().enumerate() {
            let mut col = self.named(name, here)?;
            if let Some(declared) = self.buffers.get(&write.output) {
                col = self.all_converted(col, *declared)?;
            }
            for lane in (0..lanes).filter(|lane| kept[*lane]) {
                let mut place: Vec<i64> = index.iter().map(|held| held.at(lane)).collect();
                if let Some(last) = place.last_mut() {
                    *last += nth as i64;
                }
                self.keep((write.output, place), col.at(lane).value, 0, false)?;
            }
        }
        Ok(())
    }

    fn lanes_select(&mut self, select: &Select, here: &mut At) -> Result<()> {
        let mut given = Vec::with_capacity(2 * select.branches.len());
        for branch in select.branches.iter() {
            given.push(self.col(&branch.select, here, None)?);
            given.push(self.named(&branch.value, here)?);
        }
        let stated = here.types.get(&select.name).copied();
        let col = self.each(here.lanes(), &given, &mut |run, given| {
            let mut taken = None;
            let mut open: Vec<(Typed, Typed)> = Vec::new();
            for branch in given.chunks(2) {
                let (test, value) = (branch[0], branch[1]);
                if run.no_side && on_a_loaded_value(&test) {
                    open.push((test, value));
                    continue;
                }
                if run.truth(&test)? {
                    let mut value = value;
                    value.drawn |= test.drawn || !test.value.is_literal();
                    taken = Some(value);
                    break;
                }
            }
            if taken.is_none() {
                taken = open.pop().map(|(_, value)| value);
            }
            while let (Some(behind), Some((test, value))) = (taken, open.pop()) {
                taken = Some(run.chosen(&test, value, behind)?);
            }
            let Some(typed) = taken else {
                return Err(Error::Value(format!(
                    "no branch of {} is taken",
                    select.name
                )));
            };
            stated.map_or(Ok(typed), |stated| run.converted(typed, stated))
        })?;
        here.put(select.name, col);
        Ok(())
    }

    fn lanes_call(&mut self, call: &Call, here: &mut At) -> Result<Col> {
        let sub = &call.target.0;
        let mut args = Vec::with_capacity(call.args.len());
        for e in call.args.iter() {
            args.push(self.wholes(e, here, "a call at a loaded place")?);
        }
        let one = args.iter().all(|arg| matches!(arg, Whole::One(_)));
        let lanes = if one { 1 } else { here.lanes() };
        let place = |lane: usize| {
            let mut place = [0i64; ARGS];
            for (held, arg) in place.iter_mut().zip(&args) {
                *held = arg.at(lane);
            }
            place
        };
        // Each place is computed once in a run.
        let id = object(sub);
        let mut known = self.at_places.remove(&id).unwrap_or_default();
        let mut missing: Vec<[i64; ARGS]> = Vec::new();
        for lane in 0..lanes {
            known.entry(place(lane)).or_insert_with(|| {
                missing.push(place(lane));
                Typed::whole(0)
            });
        }
        let types = (self.made.types.entry(id))
            .or_insert_with(|| Arc::new(value_types(&sub.body)))
            .clone();
        for places in missing.chunks(LANES) {
            let mut env = self.sized();
            let mut frame = Frame {
                lanes: places.len(),
                around: Rc::new(vec![0; places.len()]),
                cols: WordMap::default(),
                folds: WordMap::default(),
            };
            for (at, param) in sub.params().into_iter().enumerate() {
                let held = places.iter().map(|place| place[at]).collect();
                frame.cols.insert(param, Col::Whole(Rc::new(held)));
            }
            // A frame of its own around it, so that its places are no lane that stands alone.
            let outer = Frame {
                lanes: 1,
                around: Rc::new(vec![0]),
                cols: WordMap::default(),
                folds: WordMap::default(),
            };
            let mut within = At {
                env: &mut env,
                types: types.clone(),
                frames: vec![outer, frame],
            };
            self.lanes_body(&sub.body, &mut within)?;
            let result = self.named(&sub.result, &mut within)?;
            for (at, place) in places.iter().enumerate() {
                known.insert(*place, result.at(at));
            }
        }
        let col = match one {
            true => Col::One(known[&place(0)]),
            false => Col::Many(Rc::new(
                (0..lanes).map(|lane| known[&place(lane)]).collect(),
            )),
        };
        self.at_places.insert(id, known);
        Ok(col)
    }
}

/// The most coordinates of a load, and the most arguments of a call, that lanes hold.
const PLACE: usize = 12;
pub(super) const ARGS: usize = 6;

/// A whole number in every lane.
enum Whole {
    One(i64),
    Many(Rc<Vec<i64>>),
}

impl Whole {
    fn at(&self, lane: usize) -> i64 {
        match self {
            Whole::One(at) => *at,
            Whole::Many(held) => held[lane],
        }
    }
}

/// Lanes being gathered: the lane of the frame around, the trip, and the stretch it is of.
#[derive(Default)]
struct Gathered {
    lanes: Vec<u32>,
    trips: Vec<i64>,
    nth: Vec<u32>,
}

impl Gathered {
    fn push(&mut self, lane: usize, trip: i64, nth: usize) {
        self.lanes.push(lane as u32);
        self.trips.push(trip);
        self.nth.push(nth as u32);
    }
}

/// `op` on places, in every lane: what [`Run::operated`] gives whole numbers that no load gave, one of them at 32
/// bits. `None` where it is no such operation.
fn wholes_of(op: Operation, given: &[Col], lanes: usize) -> Result<Option<Col>> {
    use Operation as O;
    if op.is_comparison()
        || matches!(op, O::LogicalAnd | O::LogicalOr)
        || !given.iter().any(|col| matches!(col, Col::Whole(_)))
    {
        return Ok(None);
    }
    let mut held: Vec<Whole> = Vec::with_capacity(given.len());
    for col in given {
        held.push(match col {
            Col::Whole(held) => Whole::Many(held.clone()),
            Col::One(typed)
                if !typed.drawn
                    && typed.ty.is_whole()
                    && matches!(typed.held, None | Some(DType::I32)) =>
            {
                match typed.value.as_whole() {
                    Some(at) => Whole::One(at),
                    None => return Ok(None),
                }
            }
            _ => return Ok(None),
        });
    }
    let mut out = Vec::with_capacity(lanes);
    let mut operands = vec![0i64; held.len()];
    for lane in 0..lanes {
        for (operand, held) in operands.iter_mut().zip(&held) {
            *operand = held.at(lane);
        }
        let value = match (op, &operands[..]) {
            (O::Add | O::Sum, [x, y]) => x.checked_add(*y),
            (O::Multiply | O::Prod, [x, y]) => x.checked_mul(*y),
            _ => None,
        };
        let value = match value {
            Some(value) => value,
            None => match op.on_whole(&operands)? {
                Some(value) => value,
                None => return Ok(None),
            },
        };
        out.push(DType::I32.wrapped(value));
    }
    Ok(Some(Col::Whole(Rc::new(out))))
}
