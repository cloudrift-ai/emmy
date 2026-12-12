//! Making a value a subroutine: the value with everything only it reads, down to the loads and to the calls of other
//! subroutines, over the coordinate expressions it reads of what is bound outside it. The inverse of expanding a call
//! ([`super::calls`]): the call written out again stands where the value stood, since each of its statements goes
//! back to the outermost loop that binds what it reads.
//!
//! A parameter is an expression, not a coordinate: a key head read at `h / 2` is a value over the key heads, and a
//! column read at `2 * c + 1` a value over the columns. So values that are one computation at other coordinates are
//! one subroutine, called at each of them, and its parameters span what the calls read between them. A parameter the
//! others give (a flat index beside its row and its column) is computed in the body and is no parameter.
//!
//! What a value reads beside its other readers is copied, not moved: a load or a constant is read again where the
//! subroutine needs it, and a value two places read is a subroutine of its own before either of them is outlined.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use super::repeated::under;
use super::{affine_terms, canonical_subroutine, extend_simplify_ctx, inner_ctx, with_bodies};
use crate::axis::{Axis, Dim, SYMBOLIC_AXIS_HI};
use crate::body::{Body, Subroutine};
use crate::elementwise::{ElementwiseOp, Operation};
use crate::expr::{Expr, ExprClass, Expression, SimplifyCtx, affine_form};
use crate::field::{Axes, Exprs, Rewriter, SubroutineRef};
use crate::numbering::{Chains, Key, Number, Param, spelled_key, value_numbers};
use crate::statement::{Accum, Call, Loop, Roles, Statement};
use crate::{Name, Result};

/// Where a search for a value's definition ended.
enum Search {
    Absent,
    /// It stands where no subroutine can take it from: under a condition, or in a loop that does not seed it.
    Guarded,
    /// The place, in the innermost scope, of the statement that defines it: for a reduction, the loop that folds it.
    At(usize),
}

/// The accumulation of `name` that `l` folds: it stands in the loop's body, or in a loop of that body which folds
/// it over this loop's axis too.
pub(super) fn folded(l: &Loop, name: Name) -> Option<&Accum> {
    l.body.stmts().iter().find_map(|stmt| match &**stmt {
        Statement::Accum(a) if a.name == name => Some(a),
        Statement::Loop(inner) => folded(inner, name).filter(|a| a.axes.contains(&l.axis.name)),
        _ => None,
    })
}

/// The statement of `scope`, or of a loop in it, that defines `name`; `loops` gains the loops around it, outermost
/// first, each with its place in the scope that holds it.
fn locate(scope: &Body, name: Name, loops: &mut Vec<(usize, Arc<Statement>)>) -> Search {
    for (index, stmt) in scope.stmts().iter().enumerate() {
        match &**stmt {
            Statement::Loop(l) => {
                if folded(l, name).is_some() {
                    // A loop that does not seed its accumulators folds onto what they held before it: no value of
                    // the coordinates alone.
                    return if l.seed {
                        Search::At(index)
                    } else {
                        Search::Guarded
                    };
                }
                loops.push((index, stmt.clone()));
                match locate(&l.body, name, loops) {
                    Search::Absent => loops.pop(),
                    found => return found,
                };
            }
            _ if stmt.defines().contains(&name) => return Search::At(index),
            _ if stmt
                .nested()
                .iter()
                .any(|child| child.defined().contains(&name)) =>
            {
                return Search::Guarded;
            }
            _ => {}
        }
    }
    Search::Absent
}

/// `stmt`, a loop that folds `name`, without that accumulation; `None` where another statement of the loop reads
/// the accumulator while it runs, which no value read after the loop stands for.
pub(super) fn without_accum(stmt: &Arc<Statement>, name: Name) -> Option<Arc<Statement>> {
    let mut running = false;
    let bodies = stmt
        .nested()
        .iter()
        .map(|child| {
            child.map_stmts(&mut |inner| match &**inner {
                Statement::Accum(a) if a.name == name => None,
                _ => {
                    running |= inner.nested().is_empty() && inner.deps().contains(&name);
                    Some(inner.clone())
                }
            })
        })
        .collect();
    (!running).then(|| with_bodies(stmt, bodies))
}

/// The extent a parameter stands in for while sites are compared: one no coordinate expression reaches, so that no
/// simplification reads a site's own range.
const ANY_EXTENT: i64 = 1 << 40;

/// One value of a body as a subroutine would hold it: where it is defined, what it is computed from with every
/// expression it reads of the coordinates outside it a parameter, and those expressions.
#[derive(Clone)]
struct Site {
    name: Name,
    /// The value's cone with each outside expression a parameter `_q<n>`.
    cone: Body,
    /// The expressions, in the order the cone states them.
    params: Vec<Expression>,
    /// The extent each parameter needs here ([`Site::extent`]), where it has one.
    extents: Vec<Option<Dim>>,
    /// The coordinates around the value, and their ranges.
    axes: HashMap<Name, Arc<Axis>>,
    ctx: SimplifyCtx,
    /// The place of each buffer the body reads, in the order the body first reads them.
    ranks: Arc<HashMap<Name, usize>>,
}

impl Site {
    /// The extent a parameter that is `expression` here needs: its own axis where it is a bare coordinate, else one
    /// past the largest value the expression takes, which is its range where that is exact
    /// ([`Expression::exact_range`]). A parameter spans the cells its sites read and no more: the subroutine stored
    /// over a cell past them would load past its buffers. `None` where it has none to stand over: it reads a
    /// symbolic coordinate, it runs below zero, or its range is not known to be exact.
    fn extent(&self, expression: &Expression) -> Option<Dim> {
        if let Some(coordinate) = expression.as_var() {
            return Some(self.axes[coordinate].extent.clone());
        }
        let symbolic = |name: &Name| self.axes[name].extent.as_static().is_none();
        if expression.free_vars().iter().any(symbolic) {
            return None;
        }
        let range = expression.exact_range(&self.ctx)?;
        (range.lo >= 0 && range.hi < ANY_EXTENT as i128).then(|| Dim::static_(range.hi as i64 + 1))
    }

    /// The number of the site's value and the coordinate expressions it is read at, where each parameter is what
    /// `stands` says, loops over `around` stand around the cone, and `buffer` spells a buffer. The numbering reads
    /// what a value is computed from, and not where its statements stand or what they are called: it is what the
    /// normal form shares equal values by.
    fn numbered(
        &self,
        stands: &HashMap<Name, Expression>,
        around: &[Name],
        buffer: &dyn Fn(&Name) -> Key,
    ) -> Option<Content> {
        let around: Vec<Arc<Axis>> = around
            .iter()
            .map(|name| Axis::new(name, Dim::static_(ANY_EXTENT), None))
            .collect();
        let framed = under(&substituted(&self.cone, stands), &around);
        let numbering = value_numbers(&framed, buffer, Chains::Flat);
        let mut found = None;
        framed.walk(&mut |here| {
            if here.stmt().defines().contains(&self.name) {
                found = numbering
                    .ordinal_of(here)
                    .and_then(|ordinal| numbering.instance(ordinal))
                    .cloned();
            }
        });
        found
    }

    /// What tells the site's computation from another: its value's number over its parameters, each a coordinate
    /// of any extent, and over the buffers it reads. Two sites of one key are one subroutine at other arguments.
    fn content(&self) -> Option<Content> {
        let around: Vec<Name> = (0..self.params.len()).map(parameter).collect();
        self.numbered(&HashMap::new(), &around, &spelled_key)
    }

    /// What the parameter at `place` is to the site's computation: the number of the value where that parameter is
    /// the outer coordinate and one other coordinate stands for all the rest, with every buffer left unnamed. Two
    /// sites of one computation give their parameters the same roles.
    fn role(&self, place: usize) -> Option<Content> {
        let singled = [Name::from("_self"), Name::from("_rest")];
        let stands: HashMap<Name, Expression> = (0..self.params.len())
            .map(|other| {
                let stand = singled[usize::from(other != place)];
                (parameter(other), Expression::var(&stand))
            })
            .collect();
        self.numbered(&stands, &singled, &|_| Key::None)
    }

    /// The site with its parameters in the order of their roles ([`Site::role`]). The order the cone states them in
    /// follows where its statements stand and how its operands were ranked in the kernel,
    /// which differs between two sites of one computation. Parameters of one role, the two operands' rows of a
    /// product of two matrices, are told apart by the buffers they index, in the order the body first reads those:
    /// the content does not tell the two orders apart, and the sites of one kernel have to agree on one.
    fn ordered(self) -> Site {
        let count = self.params.len();
        let mut order: Vec<usize> = (0..count).collect();
        if count > 1 {
            // Roles are compared by what they hold, which is the same in every process: a name hashes by where it
            // is kept, and no order may follow that.
            let roles: Vec<_> = (0..count).map(|place| self.role(place)).collect();
            let indexed = |place: &usize| {
                let name = parameter(*place);
                let mut buffers: Vec<usize> = self
                    .cone
                    .iter_stmts()
                    .iter()
                    .filter(|stmt| stmt.nested().is_empty())
                    .filter(|stmt| {
                        stmt.own_expressions()
                            .iter()
                            .any(|expression| expression.free_vars().contains(&name))
                    })
                    .flat_map(|stmt| stmt.external_reads())
                    .filter_map(|buffer| self.ranks.get(&buffer).copied())
                    .collect();
                buffers.sort_unstable();
                buffers
            };
            order.sort_by(|left, right| {
                roles[*left]
                    .cmp(&roles[*right])
                    .then_with(|| indexed(left).cmp(&indexed(right)))
            });
        }
        if order.iter().enumerate().all(|(place, held)| place == *held) {
            return self;
        }
        let moved: HashMap<Name, Expression> = order
            .iter()
            .enumerate()
            .map(|(place, held)| (parameter(*held), Expression::var(&parameter(place))))
            .collect();
        Site {
            cone: substituted(&self.cone, &moved),
            params: order
                .iter()
                .map(|held| self.params[*held].clone())
                .collect(),
            extents: order
                .iter()
                .map(|held| self.extents[*held].clone())
                .collect(),
            ..self
        }
    }
}

/// `body` with each name of `at` the expression it maps to, at any depth, all at once: a parameter may take the name
/// another had.
fn substituted(body: &Body, at: &HashMap<Name, Expression>) -> Body {
    body.rebuilt(
        body.stmts()
            .iter()
            .map(|stmt| Statement::substitute(stmt, at))
            .collect(),
    )
}

/// The name of the `position`th expression a cone reads of the outside, while a subroutine is built.
fn parameter(position: usize) -> Name {
    Name::new(&format!("_q{position}"))
}

/// The name of the `place`th parameter the subroutine keeps, spelled apart from the expressions it is chosen among;
/// its canonical form names them `p<n>`.
fn kept_parameter(place: usize) -> Name {
    Name::new(&format!("_p{place}"))
}

/// A value's cone, scope by scope, and the loops around its definition.
type Cone = (Body, Vec<Arc<Statement>>);

/// What tells a value from another computation ([`Site::content`]).
pub(super) type Content = (Number, Vec<Param>);

/// A body with some of its values calls, and each subroutine made with the values that are calls of it.
type Outlined = (Body, Vec<(Arc<Subroutine>, Vec<Name>)>);

/// The cone of the value `name` of `body` ([`Cone`]); `None` where the value is no subroutine (see
/// [`outline_values`]).
fn cone_of(body: &Body, name: Name, around: &[Arc<Axis>]) -> Result<Option<Cone>> {
    let mut loops = Vec::new();
    let Search::At(at) = locate(body, name, &mut loops) else {
        return Ok(None);
    };
    let mut scopes = vec![body.clone()];
    for (_, stmt) in &loops {
        scopes.extend(stmt.nested());
    }
    // The value's cone, scope by scope from the innermost: what it reads of each scope ahead of the loop that leads
    // on to it.
    let mut needed = vec![name];
    let mut parts = Vec::with_capacity(scopes.len());
    for (depth, scope) in scopes.iter().enumerate().rev() {
        let end = loops.get(depth).map_or(at + 1, |(index, _)| *index);
        let part = scope.slice(0, end).cone(&needed)?;
        needed.extend(part.free().iter().copied());
        parts.push(part);
    }
    let cone = Body::new(
        parts
            .iter()
            .rev()
            .flat_map(|part| part.stmts().iter().cloned())
            .collect(),
    );
    let defining = &scopes[loops.len()].stmts()[at];
    let running =
        matches!(**defining, Statement::Loop(_)) && without_accum(defining, name).is_none();
    let recurs = cone
        .iter_stmts()
        .iter()
        .any(|stmt| matches!(**stmt, Statement::Recur(_)));
    let bound: HashSet<Name> = around
        .iter()
        .map(|axis| axis.name)
        .chain(loops.iter().flat_map(|(_, stmt)| stmt.binds_axes()))
        .collect();
    // A name the body defines and the cone does not hold is a value in the making: an accumulator of a loop around.
    let unfinished = cone
        .free()
        .iter()
        .any(|read| !bound.contains(read) && body.defined().contains(read));
    // So is an accumulation the cone holds beside the value and not under a loop of its own: the value stands in
    // the loop that folds it and reads it as far as that loop has run, which is no value of the coordinates alone.
    let carried = parts.iter().any(|part| {
        part.stmts()
            .iter()
            .any(|stmt| matches!(**stmt, Statement::Accum(_)))
    });
    // And so is an accumulation a later loop goes on folding: the value after its first loop is part of one
    // accumulation, which the kernel holds whole.
    let continued = scopes[loops.len()].stmts()[at + 1..]
        .iter()
        .any(|stmt| matches!(&**stmt, Statement::Loop(later) if folded(later, name).is_some()));
    if running || recurs || unfinished || carried || continued {
        return Ok(None);
    }
    Ok(Some((
        cone,
        loops.into_iter().map(|(_, stmt)| stmt).collect(),
    )))
}

/// What turns a cone's reads of the coordinates outside it into parameters.
struct Abstraction<'a> {
    /// The coordinates bound outside the cone.
    outside: &'a HashSet<Name>,
    /// The loops of the cone around the statement at hand: a name one of them binds is the cone's own there, whatever
    /// loop outside spells its axis alike.
    own: Vec<Name>,
    /// Whether a parameter is a whole expression over the outside, or each coordinate alone.
    whole: bool,
    params: Vec<Expression>,
}

impl Abstraction<'_> {
    fn outside(&self, name: &Name) -> bool {
        self.outside.contains(name) && !self.own.contains(name)
    }

    fn param(&mut self, expression: &Expression) -> Expression {
        let position = self
            .params
            .iter()
            .position(|held| held == expression)
            .unwrap_or_else(|| {
                self.params.push(expression.clone());
                self.params.len() - 1
            });
        Expression::var(&parameter(position))
    }

    /// `expression` with every maximal part that reads the outside coordinates alone a parameter. In a sum that
    /// reads the cone's own names too, the terms that read the outside alone are one parameter together.
    fn lift(&mut self, expression: &Expression) -> Expression {
        let free = expression.free_vars();
        if !free.iter().any(|name| self.outside(name)) {
            return expression.clone();
        }
        // A test is no coordinate: what it compares is. A subroutine over a test would be stored at one, and no
        // index is a comparison.
        let test = matches!(
            &**expression,
            Expr::Apply(ElementwiseOp::Known(op), _)
                if op.is_comparison()
                    || matches!(op, Operation::LogicalAnd | Operation::LogicalOr)
        );
        if matches!(**expression, Expr::Var(_))
            || (self.whole && !test && free.iter().all(|name| self.outside(name)))
        {
            return self.param(expression);
        }
        if self.whole
            && let Some((anchor, own)) = affine_form(expression, &|name| !self.outside(&name))
            && !own.is_empty()
            && anchor.free_vars().iter().any(|name| self.outside(name))
        {
            return own
                .into_iter()
                .fold(self.param(&anchor), |sum, (name, coefficient)| {
                    let term = match coefficient {
                        1 => Expression::var(&name),
                        other => Expression::binary(
                            Operation::Multiply,
                            Expression::int(other),
                            Expression::var(&name),
                        ),
                    };
                    Expression::binary(Operation::Add, sum, term)
                });
        }
        expression.map_children(&mut |child| self.lift(child))
    }

    /// `body`, a scope of the cone, with its reads of the outside parameters. A loop's own range is read outside it.
    fn scope(&mut self, body: &Body) -> Body {
        let stmts = body
            .stmts()
            .iter()
            .map(|stmt| {
                let fields = stmt.rewrite_fields(self);
                let stmt = if fields.same(stmt) {
                    stmt.clone()
                } else {
                    Arc::new(fields)
                };
                let nested = stmt.nested();
                if nested.is_empty() {
                    return stmt;
                }
                let bound = stmt.binds_axes();
                self.own.extend(bound.iter().copied());
                let bodies = nested.iter().map(|child| self.scope(child)).collect();
                self.own.truncate(self.own.len() - bound.len());
                with_bodies(&stmt, bodies)
            })
            .collect();
        body.rebuilt(stmts)
    }
}

impl Rewriter for Abstraction<'_> {
    fn expression(&mut self, _roles: Roles, expression: &Expression) -> Expression {
        self.lift(expression)
    }
}

/// The value `name` of `body` as a site, its parameters whole expressions or, with `whole` off, the bare coordinates;
/// `None` where it is no subroutine.
fn site(body: &Body, name: Name, around: &[Arc<Axis>], whole: bool) -> Result<Option<Site>> {
    Ok(cone_of(body, name, around)?.map(|cone| site_over(body, name, around, &cone, whole)))
}

/// The value `name` of `body`, whose cone and the loops around it are `found` ([`cone_of`]), as a site: its
/// parameters whole expressions or, with `whole` off, the bare coordinates. The cone is the same for both readings.
fn site_over(body: &Body, name: Name, around: &[Arc<Axis>], found: &Cone, whole: bool) -> Site {
    let (cone, loops) = found;
    let mut axes: HashMap<Name, Arc<Axis>> = around
        .iter()
        .map(|axis| (axis.name, axis.clone()))
        .collect();
    let mut ctx = around.iter().fold(SimplifyCtx::empty(), |ctx, axis| {
        extend_simplify_ctx(&ctx, axis)
    });
    for stmt in loops {
        axes.extend(stmt.bound_axes().into_iter().map(|axis| (axis.name, axis)));
        ctx = inner_ctx(&ctx, stmt);
    }
    let outside: HashSet<Name> = axes.keys().copied().collect();
    let mut abstraction = Abstraction {
        outside: &outside,
        own: Vec::new(),
        whole,
        params: Vec::new(),
    };
    let cone = abstraction.scope(cone);
    let ranks = body.buffers().0.iter().copied().zip(0..).collect();
    let mut site = Site {
        name,
        cone,
        params: abstraction.params,
        extents: Vec::new(),
        axes,
        ctx,
        ranks: Arc::new(ranks),
    };
    site.extents = site
        .params
        .iter()
        .map(|expression| site.extent(expression))
        .collect();
    site
}

/// The subroutine of `cone` over parameters of `extents`, each named by `named`, called after its value and not yet
/// by its content.
fn subroutine(
    cone: &Body,
    result: Name,
    extents: &[Dim],
    named: fn(usize) -> Name,
) -> Result<Arc<Subroutine>> {
    let axes: Axes = extents
        .iter()
        .enumerate()
        .map(|(position, extent)| Axis::new(&named(position), extent.clone(), None))
        .collect();
    Subroutine::new(result, axes, cone.clone(), result, None)
}

/// Whether two index expressions are one value under `ctx`: one sum of the same terms, however each is written.
fn alike(left: &Expression, right: &Expression, ctx: &SimplifyCtx) -> bool {
    let terms = |expression: &Expression| {
        let simplified = expression.simplify(ctx).ok()?;
        let form = affine_terms(&simplified, ExprClass::Index);
        let mut sum: BTreeMap<String, i64> = BTreeMap::new();
        for (coefficient, operand) in form.terms {
            *sum.entry(operand.text()).or_default() += coefficient as i64;
        }
        sum.retain(|_, coefficient| *coefficient != 0);
        Some((sum, form.offset as i64))
    };
    matches!((terms(left), terms(right)), (Some(ours), Some(theirs)) if ours == theirs)
}

/// The multiple and the offset every one of `sites` reads its parameter at `position` as, and what each multiplies:
/// `None` where they do not agree on one, or the parameter is read as it is.
fn scaled(sites: &[Site], position: usize) -> Option<(i64, i64, Vec<Expression>)> {
    let mut common: Option<(i64, i64)> = None;
    let mut cores = Vec::with_capacity(sites.len());
    for site in sites {
        let simplified = site.params[position].simplify(&site.ctx).ok()?;
        let form = affine_terms(&simplified, ExprClass::Index);
        let [(scale, core)] = &form.terms[..] else {
            return None;
        };
        let read = (*scale as i64, form.offset as i64);
        if common.is_some_and(|held| held != read) {
            return None;
        }
        common = Some(read);
        cores.push(core.clone());
    }
    let (scale, offset) = common?;
    (scale != 1 || offset != 0).then_some((scale, offset, cores))
}

/// An index expression as a quotient by a positive integer: what is divided, and by what.
fn divided(expression: &Expression) -> Option<(&Expression, i64)> {
    let (op, dividend, by) = expression.as_binary()?;
    let by = by.int_literal().filter(|by| *by > 0)?;
    op.is_division().then_some((dividend, by))
}

/// What `asked` may be the quotient of `other` by: where both are quotients of one dividend, what is left of the
/// divisor (a row's group of eight is its group of four, halved), and each multiple `other` holds a term at (a row
/// is its flat index over 128 columns, divided by 128). The caller holds each to every site, which is where the
/// rest of a flat index is seen to stay under the divisor.
fn quotients(asked: &Expression, other: &Expression, ctx: &SimplifyCtx) -> Vec<i64> {
    let mut by: Vec<i64> = Vec::new();
    if let (Some((dividend, whole)), Some((theirs, less))) = (divided(asked), divided(other))
        && theirs == dividend
        && less < whole
        && whole % less == 0
    {
        by.push(whole / less);
    }
    if let Ok(simplified) = other.simplify(ctx) {
        for (scale, _) in affine_terms(&simplified, ExprClass::Index).terms {
            let scale = scale as i64;
            if scale > 1 && !by.contains(&scale) {
                by.push(scale);
            }
        }
    }
    by
}

/// `expression` over the parameters of `site` at `places`: each part of it that is one of their expressions is that
/// parameter, and `from` takes the ones it reads. `None` where a coordinate is left over that no parameter is.
fn over(
    expression: &Expression,
    site: &Site,
    places: &[usize],
    from: &mut Vec<usize>,
) -> Option<Expression> {
    if let Some(place) = places
        .iter()
        .find(|place| site.params[**place] == *expression)
    {
        from.push(*place);
        return Some(Expression::var(&parameter(*place)));
    }
    if expression.as_var().is_some() {
        return None;
    }
    let mut left = false;
    let rebuilt = expression.map_children(&mut |child| {
        over(child, site, places, from).unwrap_or_else(|| {
            left = true;
            child.clone()
        })
    });
    (!left).then_some(rebuilt)
}

/// The parameters of `sites` the others give, each with what gives it over the others: `(position, expression over
/// the parameters)`. A parameter is given where the same expression of the others gives it at every site. That
/// expression is read off one site: the parameter with each part that is another parameter there named so (a flat
/// index beside its row and its column, a head's group beside the head, the test of a chunk beside the chunk), or
/// its quotient of another parameter ([`quotients`]: a row's group of eight beside its group of four, a row beside
/// a flat index of it). The parameter of the largest extent goes first, so the subroutine is over the fewest cells.
fn given(sites: &[&Site], extents: &[Dim]) -> Vec<(usize, Expression)> {
    let count = extents.len();
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by_key(|position| {
        std::cmp::Reverse((
            extents[*position].as_static().unwrap_or(i64::MAX),
            *position,
        ))
    });
    let mut dropped: Vec<(usize, Expression)> = Vec::new();
    // The parameters that give another: they stay.
    let mut giving: HashSet<usize> = HashSet::new();
    for candidate in order {
        if giving.contains(&candidate) {
            continue;
        }
        let kept = |position: &usize| {
            *position != candidate && !dropped.iter().any(|(gone, _)| gone == position)
        };
        let holds = |gives: &Expression| {
            sites.iter().all(|site| {
                let at: HashMap<Name, Expression> = (0..count)
                    .map(|position| (parameter(position), site.params[position].clone()))
                    .collect();
                alike(&gives.substitute(&at), &site.params[candidate], &site.ctx)
            })
        };
        let found = sites.iter().find_map(|reference| {
            let asked = &reference.params[candidate];
            let over_others = || {
                let others: Vec<usize> = (0..count).filter(kept).collect();
                let mut from = Vec::new();
                let gives = over(asked, reference, &others, &mut from)?;
                Some((gives, from))
            };
            let quotient = || {
                (0..count).filter(kept).find_map(|position| {
                    quotients(asked, &reference.params[position], &reference.ctx)
                        .into_iter()
                        .map(|by| {
                            Expression::binary(
                                Operation::Divide,
                                Expression::var(&parameter(position)),
                                Expression::int(by),
                            )
                        })
                        .find(|gives| holds(gives))
                        .map(|gives| (gives, vec![position]))
                })
            };
            over_others()
                .filter(|(gives, _)| holds(gives))
                .or_else(quotient)
        });
        if let Some((gives, from)) = found {
            giving.extend(from);
            dropped.push((candidate, gives));
        }
    }
    dropped
}

/// The values of some sites as calls of one subroutine: the sites, by their place among the names asked for, the
/// subroutine's body over its parameters `_p<n>`, its result, the extent of each parameter, and each site's
/// arguments.
struct Part {
    sites: Vec<usize>,
    cone: Body,
    result: Name,
    extents: Vec<Dim>,
    args: Vec<Exprs>,
}

/// How many cells a subroutine over `extents` has; a symbolic extent counts as its bound.
fn cells(extents: &[Dim]) -> u128 {
    extents.iter().fold(1u128, |product, extent| {
        let extent = extent.as_static().map_or(SYMBOLIC_AXIS_HI, i128::from);
        product.saturating_mul(extent.max(1) as u128)
    })
}

/// The subroutines `found` are calls of, where each of the names asked for is a site or none. Sites are one
/// subroutine where their values, the outside expressions parameters in the order of their roles, number alike
/// ([`Site::content`]). Each parameter is then what its sites multiply and add to alike ([`scaled`]), spans what
/// they read of it, and is computed in the body where the others give it ([`given`]).
/// `None` where the first name is no site, a parameter has no extent to stand over, or two sites of one subroutine
/// read a parameter over extents that do not compare.
fn planned(found: Vec<Option<Site>>) -> Result<Option<Vec<Part>>> {
    if found.first().is_none_or(Option::is_none) {
        return Ok(None);
    }
    let several = found.iter().flatten().count() > 1;
    let mut sites: Vec<Option<Site>> = Vec::with_capacity(found.len());
    let mut alike: Vec<(Option<Content>, Vec<usize>)> = Vec::new();
    for (index, site) in found.into_iter().enumerate() {
        let Some(site) = site else {
            sites.push(None);
            continue;
        };
        let site = site.ordered();
        // One site is its own computation; several are one where their values number alike. A value with no
        // number is its own.
        let content = match several {
            true => site.content(),
            false => None,
        };
        sites.push(Some(site));
        let held = alike
            .iter_mut()
            .find(|(held, _)| content.is_some() && *held == content);
        match held {
            Some((_, sites)) => sites.push(index),
            None => alike.push((content, vec![index])),
        }
    }
    let found = sites;
    let mut parts = Vec::with_capacity(alike.len());
    for (_, indices) in alike {
        let mut sites: Vec<Site> = indices
            .iter()
            .filter_map(|index| found[*index].clone())
            .collect();
        // A parameter every site reads as one multiple of an expression plus one offset is that expression, and the
        // body multiplies and adds: a group read at sixteen times its number is a value over the groups.
        let mut cone = sites[0].cone.clone();
        for position in 0..sites[0].params.len() {
            let Some((scale, offset, cores)) = scaled(&sites, position) else {
                continue;
            };
            let read = Expression::binary(
                Operation::Add,
                Expression::binary(
                    Operation::Multiply,
                    Expression::int(scale),
                    Expression::var(&parameter(position)),
                ),
                Expression::int(offset),
            );
            cone = substituted(&cone, &HashMap::from([(parameter(position), read)]));
            for (site, core) in sites.iter_mut().zip(cores) {
                site.extents[position] = site.extent(&core);
                site.params[position] = core;
            }
        }
        let sites: Vec<&Site> = sites.iter().collect();
        let first = sites[0];
        // Each parameter spans what the sites read between them.
        let Some(mut extents) = first.extents.iter().cloned().collect::<Option<Vec<Dim>>>() else {
            return Ok(None);
        };
        for other in &sites[1..] {
            for (extent, theirs) in extents.iter_mut().zip(&other.extents) {
                let Some(theirs) = theirs else {
                    return Ok(None);
                };
                match (extent.as_static(), theirs.as_static()) {
                    (Some(ours), Some(more)) if more > ours => *extent = theirs.clone(),
                    (Some(_), Some(_)) => {}
                    _ if *extent == *theirs => {}
                    _ => return Ok(None),
                }
            }
        }
        let dropped = given(&sites, &extents);
        let kept: Vec<usize> = (0..extents.len())
            .filter(|position| !dropped.iter().any(|(gone, _)| gone == position))
            .collect();
        // Each parameter under the place it keeps, and each one given as what gives it over those.
        let places: HashMap<Name, Expression> = kept
            .iter()
            .enumerate()
            .map(|(place, position)| {
                (
                    parameter(*position),
                    Expression::var(&kept_parameter(place)),
                )
            })
            .collect();
        let rename: HashMap<Name, Expression> = (0..extents.len())
            .map(|position| {
                let value = match dropped.iter().find(|(gone, _)| *gone == position) {
                    None => places[&parameter(position)].clone(),
                    Some((_, gives)) => gives.substitute(&places),
                };
                (parameter(position), value)
            })
            .collect();
        let cone = substituted(&cone, &rename);
        let kept_extents: Vec<Dim> = kept
            .iter()
            .map(|position| extents[*position].clone())
            .collect();
        parts.push(Part {
            cone,
            result: first.name,
            args: sites
                .iter()
                .map(|site| {
                    kept.iter()
                        .map(|position| site.params[*position].clone())
                        .collect()
                })
                .collect(),
            extents: kept_extents,
            sites: indices,
        });
    }
    Ok(Some(parts))
}

/// `body` with the values `names`, which number as one computation at other coordinates, calls of subroutines, and
/// each subroutine with the values that are calls of it, the first value's first: each value with everything it
/// reads, down to the loads and to the calls of other
/// subroutines, over what it reads of the coordinates bound outside it. What only the values read leaves `body`,
/// which keeps what `roots` and its stores still read. `around` are the coordinates bound around `body`: the
/// parameters of the subroutine it is the body of, none for a kernel's own.
///
/// The parameters are the expressions the values read of those coordinates, or the coordinates themselves:
/// whichever leaves fewer values where they are (see `kept`), then whichever gives subroutines of fewer cells
/// between them, the expressions where the two tie. A key head read at `h / 2` is a value over the key heads, and a
/// column read at `2 * c + 1` beside `2 * c` one value over the columns; a value that reads one coordinate through
/// two expressions is over that coordinate.
///
/// Each subroutine is canonical: named by its content, its parameters in the order of their roles in it
/// ([`Site::ordered`]), which is one order for every site of one computation wherever its statements stand in
/// `body`.
/// [`value_subroutine`] is the layer under this one, the making alone.
///
/// `kept` says whether the values that would be calls of one subroutine are to be: the rule asks whether they are
/// repeated work between them, and a value that is not stays where it is.
///
/// `None` where no value is made a subroutine: the first stands under a condition, it is an accumulator another
/// statement reads while it runs or a later loop goes on folding, it reads such an accumulator as far as its loop
/// has run, it reads a recurrence a step back, which only the recurrence's own body does, or `kept` keeps none.
pub(super) fn outline_values(
    body: &Body,
    names: &[Name],
    around: &[Arc<Axis>],
    roots: &[Name],
    kept: &dyn Fn(&[Name]) -> Result<bool>,
) -> Result<Option<Outlined>> {
    let values =
        |part: &Part| -> Vec<Name> { part.sites.iter().map(|index| names[*index]).collect() };
    // The parts of the reading chosen, the values it leaves where they are counted, and its cells.
    let mut chosen: Option<(Vec<Part>, usize, u128)> = None;
    // A value's cone is the same for both readings of its parameters.
    let cones = names
        .iter()
        .map(|name| cone_of(body, *name, around))
        .collect::<Result<Vec<_>>>()?;
    for whole in [true, false] {
        let found: Vec<Option<Site>> = names
            .iter()
            .zip(&cones)
            .map(|(name, cone)| Some(site_over(body, *name, around, cone.as_ref()?, whole)))
            .collect();
        let bare = found
            .iter()
            .flatten()
            .flat_map(|site| site.params.iter())
            .all(|parameter| parameter.as_var().is_some());
        if let Some(parts) = planned(found)? {
            // A value `kept` leaves where it is costs its cells all the same, so the cells are every part's. The
            // reading that leaves fewer values behind comes first: one that makes each value a part of its own
            // names no repeated work where the other makes them one subroutine.
            let total = parts.iter().fold(0u128, |total, part| {
                total.saturating_add(cells(&part.extents))
            });
            let mut held = Vec::with_capacity(parts.len());
            let mut left = 0;
            for part in parts {
                if kept(&values(&part))? {
                    held.push(part);
                } else {
                    left += part.sites.len();
                }
            }
            if chosen
                .as_ref()
                .is_none_or(|(_, fewest, cells)| (left, total) < (*fewest, *cells))
            {
                chosen = Some((held, left, total));
            }
        }
        // Values that read the coordinates as they are have one reading.
        if bare {
            break;
        }
    }
    let Some((parts, _, _)) = chosen.filter(|(parts, _, _)| !parts.is_empty()) else {
        return Ok(None);
    };
    let mut rewritten = body.clone();
    let mut made = Vec::with_capacity(parts.len());
    for part in &parts {
        let target = canonical_subroutine(&subroutine(
            &part.cone,
            part.result,
            &part.extents,
            kept_parameter,
        )?)?;
        for (index, args) in part.sites.iter().zip(&part.args) {
            let call = Arc::new(Statement::Call(Call {
                name: names[*index],
                target: SubroutineRef(target.clone()),
                args: args.clone(),
            }));
            rewritten = called(&rewritten, names[*index], call);
        }
        made.push((target, values(part)));
    }
    Ok(Some((rewritten.pruned(roots)?, made)))
}

/// The value `name` of `body` as the outline reads it where it is a subroutine over the expressions it reads, for
/// telling it from another computation: two values of one are made one subroutine, called at each.
pub(super) fn reading(body: &Body, name: Name, around: &[Arc<Axis>]) -> Result<Option<Reading>> {
    Ok(site(body, name, around, true)?.map(Reading))
}

/// One value as the outline reads it ([`reading`]).
pub(super) struct Reading(Site);

impl Reading {
    /// How many statements the value is computed with and how many parameters it reads: two values of one
    /// computation agree on both, and this is read off the value with no numbering.
    pub(super) fn size(&self) -> (usize, usize) {
        (self.0.cone.statement_count(), self.0.params.len())
    }

    /// What tells the value from another computation ([`Site::content`]).
    pub(super) fn content(&self) -> Option<Content> {
        self.0.clone().ordered().content()
    }
}

/// The value `name` of `body` as a subroutine over the coordinates it reads of the loops around it, and those
/// coordinates: the value with everything it reads, down to the loads and to the calls of other subroutines. `None`
/// where it is no subroutine ([`outline_values`]).
///
/// It is the first layer of [`outline_values`], the making alone: the parameters are the bare coordinates in the
/// order the value's statements state them, nothing is compared with another value, and the subroutine is called
/// after its value and not by its content. What is written out again at once takes this layer, as each loop of a
/// region fusion joins is: the canonical parameters and the name cost the normal form of the subroutine, which a
/// kernel that keeps it pays once.
pub fn value_subroutine(
    body: &Body,
    name: Name,
    around: &[Arc<Axis>],
) -> Result<Option<(Arc<Subroutine>, Exprs)>> {
    let Some(site) = site(body, name, around, false)? else {
        return Ok(None);
    };
    // A bare coordinate stands over its own axis.
    let extents: Vec<Dim> = site.extents.iter().flatten().cloned().collect();
    let target = subroutine(&site.cone, site.name, &extents, parameter)?;
    Ok(Some((target, site.params.into())))
}

/// [`outline_values`] of one value.
pub fn outline_value(
    body: &Body,
    name: Name,
    around: &[Arc<Axis>],
    roots: &[Name],
) -> Result<Option<(Body, Arc<Subroutine>)>> {
    Ok(outline_values(body, &[name], around, roots, &|_| Ok(true))?
        .and_then(|(kept, made)| Some((kept, made.into_iter().next()?.0))))
}

/// `body` with `call` where the value `name` was defined: in place of its definition, or ahead of the loop that
/// folded it, which loses that accumulation.
fn called(body: &Body, name: Name, call: Arc<Statement>) -> Body {
    let mut loops = Vec::new();
    let Search::At(at) = locate(body, name, &mut loops) else {
        return body.clone();
    };
    let mut scopes = vec![body.clone()];
    for (_, stmt) in &loops {
        scopes.extend(stmt.nested());
    }
    let innermost = &scopes[loops.len()];
    let defining = &innermost.stmts()[at];
    let mut stmts = innermost.stmts()[..at].to_vec();
    stmts.push(call);
    if matches!(**defining, Statement::Loop(_)) {
        stmts.extend(without_accum(defining, name));
    }
    stmts.extend(innermost.stmts()[at + 1..].iter().cloned());
    let mut rewritten = Body::new(stmts);
    for (depth, (index, stmt)) in loops.iter().enumerate().rev() {
        let mut stmts = scopes[depth].stmts().to_vec();
        stmts[*index] = with_bodies(stmt, vec![rewritten]);
        rewritten = Body::new(stmts);
    }
    rewritten
}

#[cfg(test)]
mod tests {
    use super::{outline_value, value_subroutine};
    use crate::Name;
    use crate::identity::canonicalize_identity;
    use crate::normalize::testing::*;
    use crate::normalize::written_out;
    use crate::statement::Statement;

    /// `given` with `name` outlined, as text, beside `given` written out; the outlined body written out again is
    /// the kernel it was. Two reductions that read buffers of one role stand in the order
    /// they were given in, so the two are held to one identity and not to one text.
    fn outlined(given: &str, name: &str) -> (String, String) {
        let normal = written_out(&body(given)).unwrap();
        let (kept, made) = outline_value(&normal, Name::from(name), &[], &[])
            .unwrap()
            .unwrap_or_else(|| panic!("{name} is not outlined in\n{}", text(&normal)));
        assert!(made.canonical.is_some(), "{}", text(&kept));
        // The layer under it makes the same value a subroutine and names nothing.
        let (raw, at) = value_subroutine(&normal, Name::from(name), &[])
            .unwrap()
            .unwrap();
        assert!(raw.canonical.is_none() && at.len() == raw.axes.len());
        let key = |body| canonicalize_identity(body, false, None).unwrap().key;
        let back = written_out(&kept).unwrap();
        assert_eq!(key(&back), key(&normal), "{}", text(&kept));
        (text(&kept), text(&normal))
    }

    #[test]
    fn a_value_two_statements_read_is_a_subroutine_over_the_coordinates_it_reads() {
        let (kept, normal) = outlined(
            "for i in 0..4:
  for j in 0..8:
    x = load X[i, j]
    y = exp(x)
    a = y + 1.0
    b = y * a
    out[i, j] = b",
            "v0",
        );
        assert!(normal.contains("v0 = exp(in0)"), "{normal}");
        // Which parameter comes first is their roles' to say.
        assert!(
            kept.contains("(p0 in 0..4, p1 in 0..8) -> v0:")
                || kept.contains("(p0 in 0..8, p1 in 0..4) -> v0:"),
            "{kept}"
        );
        assert!(kept.contains("v0 = call s_"), "{kept}");
        // What only the value read left with it.
        assert_eq!(kept.matches("load X[").count(), 1, "{kept}");
    }

    #[test]
    fn a_reduction_leaves_the_loop_it_shared_with_another() {
        // Two sums over one range are one loop in the normal form, and they read one load.
        let (kept, normal) = outlined(
            "for i in 0..4:
  for j in 0..8:
    for k in 0..16:
      x = load X[i, k]
      g = load G[j, k]
      u = load U[j, k]
      p = x * g
      s <- add(s, p) over k
      q = x * u
      t <- add(t, q) over k
    r = s * t
    out[i, j] = r",
            "acc0",
        );
        assert_eq!(normal.matches("for ").count(), 3, "{normal}");
        // The subroutine holds its own loop and its own read of the shared operand; the kernel keeps the other sum.
        assert_eq!(kept.matches("load X[").count(), 2, "{kept}");
        assert_eq!(kept.matches(" <- add(").count(), 2, "{kept}");
        assert!(kept.contains("acc0 = call s_"), "{kept}");
    }

    #[test]
    fn a_value_a_loop_repeats_is_a_subroutine_over_the_inner_coordinate() {
        // The column's sum reads the column alone, and stands under the loop over rows.
        let (kept, _) = outlined(
            "for i in 0..4:
  for j in 0..8:
    for k in 0..16:
      w = load W[j, k]
      s <- add(s, w) over k
    x = load X[i, j]
    y = x * s
    out[i, j] = y",
            "acc0",
        );
        assert!(kept.contains("(p0 in 0..8) -> acc0:"), "{kept}");
        assert!(kept.contains("](a1)"), "{kept}");
    }

    #[test]
    fn what_a_value_reads_of_an_outer_scope_goes_with_it() {
        // The row's sum stands above the loop over columns, and only the outlined value reads it.
        let (kept, normal) = outlined(
            "for i in 0..4:
  for k in 0..16:
    w = load W[i, k]
    s <- add(s, w) over k
  for j in 0..8:
    x = load X[i, j]
    y = x * s
    z = exp(y)
    a = z + y
    out[i, j] = a",
            "v0",
        );
        assert!(normal.contains("v0 = acc0 * in1"), "{normal}");
        assert!(kept.starts_with("sub s_"), "{kept}");
        // The kernel keeps no loop over the reduce axis: the sum left with its one reader.
        let kernel = kept.split("\nfor ").last().unwrap();
        assert!(!kernel.contains(" <- add("), "{kept}");
    }

    #[test]
    fn a_parameter_is_the_expression_the_value_reads_and_not_the_coordinate() {
        // The statistic of a key head, read by every query head of its pair at `i / 2`, is over the key heads; and
        // the loop it sums over spells its axis as the loop around the product does.
        let (kept, _) = outlined(
            "for i in 0..4:
  for j in 0..8:
    for k in 0..16:
      x = load K[i / 2, j, k]
      sq = x * x
      s <- add(s, sq) over k
    r = rsqrt(s)
    for k in 0..16:
      q = load Q[i, k]
      y = load K[i / 2, j, k]
      n = y * r
      p = q * n
      d <- add(d, p) over k
    out[i, j] = d",
            "v1",
        );
        // Which parameter comes first is their roles' to say.
        assert!(
            kept.contains("(p0 in 0..2, p1 in 0..8) -> v1:") && kept.contains("](a0 / 2, a1)")
                || kept.contains("(p0 in 0..8, p1 in 0..2) -> v1:")
                    && kept.contains("](a1, a0 / 2)"),
            "{kept}"
        );
    }

    #[test]
    fn a_parameter_the_others_give_is_computed_in_the_body() {
        // The flat index is the row and the column again: the subroutine is over those two.
        let (kept, _) = outlined(
            "for i in 0..4:
  for j in 0..8:
    for k in 0..16:
      x = load X[i, k, j]
      b = load B[8 * i + j + 3]
      y = x + b
      s <- add(s, y) over k
    e = exp(s)
    a = e + s
    out[i, j] = a",
            "acc0",
        );
        // Over the row and the column, whichever of the two its roles put first.
        assert!(
            kept.contains("(p0 in 0..4, p1 in 0..8) -> acc0:")
                && kept.contains("load B[8 * p0 + p1 + 3]")
                || kept.contains("(p0 in 0..8, p1 in 0..4) -> acc0:")
                    && kept.contains("load B[8 * p1 + p0 + 3]"),
            "{kept}"
        );
    }

    #[test]
    fn a_row_beside_a_flat_index_of_it_is_the_quotient_of_the_index() {
        // The flat index gives the row: the column it adds stays under the eight it is multiplied by. The subroutine
        // is over the flat index alone, the 32 cells its call reads, and not over 32 by 4.
        let (kept, _) = outlined(
            "for i in 0..4:
  for j in 0..8:
    for k in 0..16:
      x = load X[8 * i + j, k]
      w = load W[i, k]
      y = x * w
      s <- add(s, y) over k
    e = exp(s)
    a = e + s
    out[i, j] = a",
            "acc0",
        );
        assert!(kept.contains("(p0 in 0..32) -> acc0:"), "{kept}");
        assert!(kept.contains("load W[p0 / 8, a1]"), "{kept}");
    }

    #[test]
    fn a_value_under_a_condition_or_read_while_it_folds_is_no_subroutine() {
        let guarded = body(
            "for i in 0..4:
  x = load X[i]
  if x:
    y = exp(x)
    out[i] = y",
        );
        assert!(
            outline_value(&guarded, Name::from("y"), &[], &[])
                .unwrap()
                .is_none()
        );
        let absent = outline_value(&guarded, Name::from("nothing"), &[], &[]).unwrap();
        assert!(absent.is_none());
    }

    #[test]
    fn a_call_the_value_reads_stays_a_call_of_the_subroutine() {
        let given = body(
            "sub zero(i in 0..8) -> z:
  z = load start[i]
sub walk(t in 0..4, i in 0..8) -> v seed zero[start]:
  old = recur(t - 1, i)
  w = load W[t, i]
  v = old * w
for t in 0..4:
  for i in 0..8:
    v = call walk[W, start](t, i)
    y = exp(v)
    a = y + 1.0
    b = y * a
    out[t, i] = b",
        );
        let normal = written_out(&given).unwrap();
        let value = normal
            .iter_stmts()
            .iter()
            .find_map(|stmt| match &**stmt {
                Statement::Assign(a) if a.value.text().starts_with("exp(") => Some(a.name),
                _ => None,
            })
            .unwrap();
        let (kept, target) = outline_value(&normal, value, &[], &[]).unwrap().unwrap();
        // The recurrence is called from the subroutine alone.
        assert!(
            target
                .body
                .iter_stmts()
                .iter()
                .any(|stmt| matches!(**stmt, Statement::Call(_)))
        );
        assert_eq!(text(&kept).matches("call s_").count(), 2, "{}", text(&kept));
    }
}
