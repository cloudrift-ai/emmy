//! How the values of a body depend on a state it reads: the one reading behind the split of a carried state's steps,
//! which compose where the next state is affine in the last one, and behind the split of a sum, whose parts add up
//! where what is stored is linear in the total.

use std::collections::HashMap;

use crate::Name;
use crate::expr::{Expr, Expression};
use crate::statement::Statement;

/// A value taken apart as `a * state + b`, neither `a` nor `b` read from the state. A value free of the state has no
/// first part, one linear in it no second, one affine in it both, and a zero neither.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Depends {
    /// Whether it has the part the state is in.
    pub state: bool,
    /// Whether it has the part the state is not in.
    pub rest: bool,
    /// Whether `a` varies with the coordinate the reader asks about, or `b` where there is no `a`.
    pub varies: bool,
}

impl Depends {
    pub const ZERO: Depends = Depends {
        state: false,
        rest: false,
        varies: false,
    };
    pub const FREE: Depends = Depends {
        rest: true,
        ..Depends::ZERO
    };
    pub const LINEAR: Depends = Depends {
        state: true,
        ..Depends::ZERO
    };

    fn sum(values: &[Depends]) -> Depends {
        let state = values.iter().any(|v| v.state);
        Depends {
            state,
            rest: values.iter().any(|v| v.rest),
            varies: values.iter().any(|v| v.varies && v.state == state),
        }
    }

    fn product(values: &[Depends]) -> Option<Depends> {
        if values.iter().filter(|v| v.state).count() > 1 {
            return None;
        }
        let zero = values.contains(&Depends::ZERO);
        Some(Depends {
            state: !zero && values.iter().any(|v| v.state),
            rest: values.iter().all(|v| v.rest),
            varies: !zero && values.iter().any(|v| v.varies),
        })
    }
}

/// What is known of the names of a body, read statement by statement in order. `None` is a value that is no `a * state
/// + b`: a product of two reads of the state, a maximum with one. A name that is not known is a coordinate or a size.
#[derive(Clone, Debug, Default)]
pub struct Reading {
    pub known: HashMap<Name, Option<Depends>>,
    /// The coordinate whose part in `a` is asked for (`Depends::varies`).
    pub kept: Option<Name>,
}

impl Reading {
    pub fn name(&self, name: &Name) -> Option<Depends> {
        self.known.get(name).copied().unwrap_or(Some(Depends {
            varies: Some(*name) == self.kept,
            ..Depends::FREE
        }))
    }

    pub fn value(&self, value: &Expression) -> Option<Depends> {
        match &**value {
            Expr::Var(name) => self.name(name),
            Expr::Literal(number) if number.value.as_f64() == 0.0 => Some(Depends::ZERO),
            Expr::Apply(op, args) => {
                let args: Vec<Depends> =
                    args.iter().map(|a| self.value(a)).collect::<Option<_>>()?;
                match (op.name(), args.as_slice()) {
                    ("add" | "subtract" | "copy" | "negative", _) => Some(Depends::sum(&args)),
                    ("multiply", _) => Depends::product(&args),
                    ("divide", [over, by]) if !by.state => Some(Depends {
                        varies: over.varies || by.varies,
                        ..*over
                    }),
                    _ => Reading::free(args.into_iter().map(Some)),
                }
            }
            _ => self.coordinates([value]),
        }
    }

    /// A value computed any way at all from `parts`, which is free of the state where each of them is.
    fn free(parts: impl IntoIterator<Item = Option<Depends>>) -> Option<Depends> {
        parts.into_iter().try_fold(Depends::FREE, |all, part| {
            part.filter(|p| !p.state).map(|p| Depends {
                varies: all.varies || p.varies,
                ..all
            })
        })
    }

    fn coordinates<'a>(&self, read: impl IntoIterator<Item = &'a Expression>) -> Option<Depends> {
        let names = read.into_iter().flat_map(|e| e.free_vars());
        Reading::free(names.map(|name| self.name(&name)))
    }

    /// Reads one statement. A load of the state is the caller's to name ahead: a name that is known stays as it is.
    pub fn read(&mut self, stmt: &Statement) {
        let found = match stmt {
            // A whole number of a sum is no sum of whole numbers.
            Statement::Assign(a) if a.dtype.is_some_and(|dtype| dtype.is_whole()) => {
                Reading::free([self.value(&a.value)])
            }
            Statement::Assign(a) => self.value(&a.value),
            Statement::Let(bound) => self.value(&bound.value),
            Statement::Load(load) => self.coordinates(load.index.iter()),
            Statement::Select(select) => {
                let tests = self.coordinates(select.branches.iter().map(|b| &b.select));
                let values: Option<Vec<Depends>> = select
                    .branches
                    .iter()
                    .map(|b| self.name(&b.value))
                    .collect();
                tests.zip(values).map(|(tests, values)| {
                    let chosen = Depends::sum(&values);
                    Depends {
                        varies: chosen.varies || tests.varies,
                        ..chosen
                    }
                })
            }
            Statement::Accum(accum) if accum.base.is_none() => {
                let value = self.value(&accum.value);
                match accum.op.name() {
                    "add" => value,
                    _ => Reading::free([value]),
                }
            }
            _ => None,
        };
        let mut define = |stmt: &Statement| {
            for name in stmt.defines() {
                self.known.entry(name).or_insert(found);
            }
        };
        define(stmt);
        for body in stmt.nested() {
            body.walk(&mut |inner| define(inner));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::testing::body;

    /// How each value of `text`, a line a statement, depends on `s`.
    fn read(text: &str) -> HashMap<Name, Option<Depends>> {
        let mut reading = Reading {
            known: HashMap::from([(Name::from("s"), Some(Depends::LINEAR))]),
            kept: Some(Name::from("j")),
        };
        for stmt in body(text).stmts() {
            reading.read(stmt);
        }
        reading.known
    }

    fn last(text: &str) -> Option<Depends> {
        read(text)[&Name::from("v")]
    }

    const AFFINE: Depends = Depends {
        state: true,
        rest: true,
        varies: false,
    };

    #[test]
    fn a_sum_and_a_product_keep_what_the_state_is_multiplied_by_apart_from_the_rest() {
        assert_eq!(
            last("a = load A[i]\nb = s * a\nv = b - s\n"),
            Some(Depends::LINEAR)
        );
        assert_eq!(last("a = load A[i]\nb = s * a\nv = b + a\n"), Some(AFFINE));
        assert_eq!(last("a = load A[i]\nv = s / a\n"), Some(Depends::LINEAR));
        assert_eq!(last("a = load A[i]\nv = exp(a)\n"), Some(Depends::FREE));
        for neither in ["v = s * s\n", "a = load A[i]\nv = a / s\n", "v = exp(s)\n"] {
            assert_eq!(last(neither), None, "{neither}");
        }
    }

    #[test]
    fn a_zero_adds_nothing_to_either_part() {
        let kept = "let f32 z = 0.0\nv = select:\n  s when i < 4\n  z when true\n";
        assert_eq!(last(kept), Some(Depends::LINEAR));
        let one = "let f32 z = 1.0\nv = select:\n  s when i < 4\n  z when true\n";
        assert_eq!(last(one), Some(AFFINE));
        let chosen = "a = load A[i]\nv = select:\n  s when s < 4\n  a when true\n";
        assert_eq!(last(chosen), None);
    }

    #[test]
    fn a_whole_number_of_the_state_is_neither() {
        assert_eq!(last("i32 v = s\n"), None);
        assert_eq!(last("i32 a = s\nf32 v = a\n"), None);
        assert_eq!(last("f16 v = s\n"), Some(Depends::LINEAR));
        assert_eq!(last("a = load A[i]\ni32 v = a\n"), Some(Depends::FREE));
    }

    #[test]
    fn a_reduction_of_linear_terms_is_linear_and_what_a_loop_defines_is_not_read() {
        let added = "for k in 0..4:\n  a = load A[k]\n  p = s * a\n  v <- add(v, p) over k\n";
        let at_a_step = body(added).stmts()[0].nested()[0].clone();
        let mut reading = Reading::default();
        reading.known.insert(Name::from("s"), Some(Depends::LINEAR));
        at_a_step.stmts().iter().for_each(|stmt| reading.read(stmt));
        assert_eq!(reading.known[&Name::from("v")], Some(Depends::LINEAR));
        assert_eq!(last(added), None);
    }

    #[test]
    fn what_the_state_is_multiplied_by_is_told_apart_by_the_kept_coordinate() {
        let varies = |text| last(text).expect("affine").varies;
        assert!(varies("a = load A[j]\nv = s * a\n"));
        assert!(!varies("a = load A[j]\nv = s + a\n"));
        assert!(varies("v = select:\n  s when j < 4\n  s when true\n"));
    }
}
