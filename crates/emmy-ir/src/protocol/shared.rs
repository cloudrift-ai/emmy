//! What the shared statement types answer beyond their fields: a reduction's seed, a
//! sum's terms and its binary form, the literal a statement binds.

use std::sync::Arc;

use crate::Name;
use crate::axis::{Axis, Range};
use crate::body::{Body, Subroutine};
use crate::dtype::DType;
use crate::expr::Expression;
use crate::field::{Exprs, SubroutineRef};
use crate::statement::*;

/// The seeded accumulators a reduce loop declares in its enclosing scope: the `Accum` targets of its immediate body.
pub fn seeded_accumulators(stmt: &Statement) -> Vec<Name> {
    let (body, seed) = match stmt {
        Statement::Loop(l) => (&l.body, l.seed),
        _ => return vec![],
    };
    if !seed {
        return vec![];
    }
    body.stmts()
        .iter()
        .filter_map(|s| match &**s {
            Statement::Accum(a) => Some(a.name),
            _ => None,
        })
        .collect()
}

impl Load {
    /// The load of one cell of `input`, of type `dtype`, or what the buffer says.
    pub fn of(name: Name, input: Name, index: Exprs, dtype: Option<DType>) -> Arc<Statement> {
        Arc::new(Statement::Load(Load {
            names: Arc::from([name]),
            input,
            index,
            dtype,
            carried: Name::from(""),
        }))
    }
}

impl Call {
    /// The call of `target` at `args`, from outside every step.
    pub fn of(name: Name, target: &Arc<Subroutine>, args: Exprs) -> Arc<Statement> {
        Arc::new(Statement::Call(Call {
            name,
            target: SubroutineRef(target.clone()),
            args,
            recur: None,
        }))
    }
}

impl Loop {
    /// The loop over the whole of `axis`.
    pub fn over(axis: Arc<Axis>, body: Body) -> Arc<Statement> {
        Arc::new(Statement::Loop(Loop {
            axis,
            body,
            unroll: false,
            seed: true,
            unrolled: false,
            range: None,
            step: None,
        }))
    }

    /// Where the axis walks: its range, `0..extent` when the loop states none.
    pub fn walk(&self) -> Range {
        match &self.range {
            Some((start, end)) => Range {
                start: start.clone(),
                end: end.clone(),
            },
            None => Range::whole(&self.axis),
        }
    }

    /// How far the axis moves each trip: the step, one when the loop states none.
    pub fn stride(&self) -> Expression {
        self.step.clone().unwrap_or_else(|| Expression::int(1))
    }

    /// The one value the axis takes when the loop is known to take exactly one trip: `0` for a loop of extent one
    /// without a range, the start of a range whose end is one past it. `None` for any other loop.
    pub fn one_trip(&self) -> Option<Expression> {
        match &self.range {
            None => (self.axis.extent.as_static() == Some(1)).then(|| Expression::int(0)),
            Some((start, end)) => Range {
                start: start.clone(),
                end: end.clone(),
            }
            .trips()
            .filter(|trips| *trips == 1)
            .map(|_| start.clone()),
        }
    }

    /// A loop is a reduce loop iff it carries something: an `Accum` in its immediate body, or one deeper that folds
    /// over its axis (the outer loop of a fold over several).
    pub fn is_reduce(&self) -> bool {
        let mut folds = (self.body.stmts().iter()).any(|s| matches!(**s, Statement::Accum(_)));
        self.body.walk(&mut |here| {
            folds |= matches!(&**here.stmt(), Statement::Accum(a) if a.axes.contains(&self.axis.name));
        });
        folds
    }
}

impl Accum {
    /// The value the accumulator starts from: the op's neutral element as a kernel seeds it, `0.0` when it has none.
    pub fn init(&self) -> Expression {
        Expression::float(self.op.seed().unwrap_or(0.0))
    }
}
