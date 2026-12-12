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
use crate::expr::{Expr, ExprClass, Expression, Interval, SimplifyCtx, affine_form};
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
    let spelled = |expression: &Expression| {
        let (terms, offset) = terms(expression, ctx).ok()?;
        let terms: Vec<(String, i64)> = terms
            .into_iter()
            .map(|(scale, operand)| (operand.text(), scale))
            .collect();
        Some((terms, offset))
    };
    matches!((spelled(left), spelled(right)), (Some(ours), Some(theirs)) if ours == theirs)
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

/// The terms of the index `expression`, like terms as one, and its offset: `(multiple, what is multiplied)` each.
fn terms(expression: &Expression, ctx: &SimplifyCtx) -> Result<(Vec<(i64, Expression)>, i64)> {
    let form = affine_terms(&expression.simplify(ctx)?, ExprClass::Index);
    let mut sum: BTreeMap<String, (i64, Expression)> = BTreeMap::new();
    for (scale, operand) in form.terms {
        sum.entry(operand.text()).or_insert((0, operand)).0 += scale as i64;
    }
    let terms = sum.into_values().filter(|(scale, _)| *scale != 0);
    Ok((terms.collect(), form.offset as i64))
}

/// The sum of `terms` and `offset`.
fn sum_of(terms: impl IntoIterator<Item = (i64, Expression)>, offset: i64) -> Expression {
    let sum = terms
        .into_iter()
        .map(|(scale, operand)| match scale {
            1 => operand,
            scale => Expression::binary(Operation::Multiply, Expression::int(scale), operand),
        })
        .reduce(|sum, term| Expression::binary(Operation::Add, sum, term));
    match (sum, offset) {
        (None, offset) => Expression::int(offset),
        (Some(sum), 0) => sum,
        (Some(sum), offset) => Expression::binary(Operation::Add, sum, Expression::int(offset)),
    }
}

/// The index `expression` less `amount`, as one sum: its terms, and its offset less the amount.
fn less(expression: &Expression, amount: i64, ctx: &SimplifyCtx) -> Result<Expression> {
    let (terms, offset) = terms(expression, ctx)?;
    Ok(sum_of(terms, offset - amount))
}

/// The coordinates the parameters of `site` at `places` tell, each as what tells it over its parameter. A flat index
/// tells its row and its column: where one term of a parameter is a multiple of a coordinate and the rest of the
/// sum stays under the multiple, the coordinate is the parameter less its offset, divided by the multiple (a row
/// is its flat index over 128 columns divided by 128, and a column a shifted column less the shift); and where
/// the last term is a coordinate that stays under every other multiple, it is the remainder.
fn told(site: &Site, places: &[usize]) -> HashMap<Name, Expression> {
    let mut out: HashMap<Name, Expression> = HashMap::new();
    for place in places {
        let Ok(simplified) = site.params[*place].simplify(&site.ctx) else {
            continue;
        };
        let form = affine_terms(&simplified, ExprClass::Index);
        let from_zero = match form.offset as i64 {
            0 => Expression::var(&parameter(*place)),
            offset => Expression::binary(
                Operation::Subtract,
                Expression::var(&parameter(*place)),
                Expression::int(offset),
            ),
        };
        // The sum of the terms but the one at `skipped`, and where it ranges.
        let rest = |skipped: usize| {
            let terms = form.terms.iter().enumerate();
            terms
                .filter(|(at, _)| *at != skipped)
                .map(|(_, (scale, operand))| {
                    Expression::binary(
                        Operation::Multiply,
                        Expression::int(*scale as i64),
                        operand.clone(),
                    )
                })
                .reduce(|sum, term| Expression::binary(Operation::Add, sum, term))
                .map_or(Some(Interval::new(0, 0)), |sum| sum.exact_range(&site.ctx))
        };
        for (at, (scale, operand)) in form.terms.iter().enumerate() {
            let (Some(coordinate), scale) = (operand.as_var(), *scale as i64) else {
                continue;
            };
            let Some(beside) = rest(at) else {
                continue;
            };
            let tells = if scale >= 1 && beside.lo >= 0 && beside.hi < scale as i128 {
                Some(match scale {
                    1 => from_zero.clone(),
                    scale => Expression::binary(
                        Operation::Divide,
                        from_zero.clone(),
                        Expression::int(scale),
                    ),
                })
            } else {
                // The least multiple of the other terms: the coordinate is what is left under it.
                let under = form
                    .terms
                    .iter()
                    .enumerate()
                    .filter(|(other, _)| *other != at)
                    .map(|(_, (other, _))| *other as i64)
                    .min()
                    .filter(|under| {
                        scale == 1
                            && form.terms.iter().enumerate().all(|(other, (multiple, _))| {
                                other == at || (*multiple as i64) % under == 0
                            })
                            && site
                                .axes
                                .get(coordinate)
                                .and_then(|axis| axis.extent.as_static())
                                .is_some_and(|extent| extent <= *under)
                    });
                under.map(|under| {
                    Expression::binary(
                        Operation::Remainder,
                        from_zero.clone(),
                        Expression::int(under),
                    )
                })
            };
            if let Some(tells) = tells {
                out.entry(*coordinate).or_insert(tells);
            }
        }
    }
    out
}

/// `expression` over the parameters of `site` at `places`: each part of it that is one of their expressions is that
/// parameter, and a coordinate one of them tells is what tells it (`told`). `None` where a coordinate is left over
/// that no parameter gives.
fn over(
    expression: &Expression,
    site: &Site,
    places: &[usize],
    told: &HashMap<Name, Expression>,
) -> Option<Expression> {
    if let Some(place) = places
        .iter()
        .find(|place| site.params[**place] == *expression)
    {
        return Some(Expression::var(&parameter(*place)));
    }
    if let Some(coordinate) = expression.as_var() {
        return told.get(coordinate).cloned();
    }
    let mut left = false;
    let rebuilt = expression.map_children(&mut |child| {
        over(child, site, places, told).unwrap_or_else(|| {
            left = true;
            child.clone()
        })
    });
    (!left).then_some(rebuilt)
}

/// Whether two index expressions are one value under `ctx`: they are spelled as one sum ([`alike`]), or their
/// difference is no sum at all in every case of its selects, which tells one select from another spelling of it.
fn one_value(left: &Expression, right: &Expression, ctx: &SimplifyCtx) -> bool {
    alike(left, right, ctx)
        || Expression::binary(Operation::Subtract, left.clone(), right.clone())
            .in_every_case(ctx, &mut |difference, under| {
                alike(difference, &Expression::int(0), under)
            })
}

/// The parameters of `sites` the others give, each with what gives it over the ones kept: `(position, expression
/// over the parameters)`. A parameter is given where the same expression of the others gives it at every site. That
/// expression is read off one site: the parameter with each part that is another parameter there named so (a flat
/// index beside its row and its column, a head's group beside the head, the test of a chunk beside the chunk) and
/// each coordinate another parameter tells recovered from it ([`told`]: a row beside a flat index of it, a padded
/// row beside the row shifted), or its quotient of another parameter (a row's group of eight beside its group of
/// four). The parameter of the largest extent goes first, so the subroutine is over the fewest cells; one that
/// gave another and is given in turn passes what gives it on.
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
    for candidate in order {
        let others: Vec<usize> = (0..count)
            .filter(|position| {
                *position != candidate && !dropped.iter().any(|(gone, _)| gone == position)
            })
            .collect();
        let holds = |gives: &Expression| {
            sites.iter().all(|site| {
                let at: HashMap<Name, Expression> = (0..count)
                    .map(|position| (parameter(position), site.params[position].clone()))
                    .collect();
                one_value(&gives.substitute(&at), &site.params[candidate], &site.ctx)
            })
        };
        let found = sites.iter().find_map(|reference| {
            let asked = &reference.params[candidate];
            let quotient = || {
                let (dividend, by) = divided(asked)?;
                others.iter().find_map(|position| {
                    let (theirs, less) = divided(&reference.params[*position])?;
                    (theirs == dividend && less < by && by % less == 0).then(|| {
                        Expression::binary(
                            Operation::Divide,
                            Expression::var(&parameter(*position)),
                            Expression::int(by / less),
                        )
                    })
                })
            };
            over(asked, reference, &others, &told(reference, &others))
                .filter(holds)
                .or_else(|| quotient().filter(holds))
        });
        if let Some(gives) = found {
            let through = HashMap::from([(parameter(candidate), gives.clone())]);
            for (_, earlier) in dropped.iter_mut() {
                *earlier = earlier.substitute(&through);
            }
            dropped.push((candidate, gives));
        }
    }
    dropped
}

/// Each parameter of `sites` as what counts its values from zero in ones, where every site agrees, with `cone`
/// computing the rest. A parameter every site reads as one multiple of an expression plus one offset is that
/// expression: a group read at sixteen times its number is a value over the groups. And a parameter is read from
/// the least value its sites take: a column that starts at 2048 at every site is what is added to 2048, and the
/// subroutine holds no cell under it.
fn from_zero_in_ones(sites: &mut [Site], cone: &mut Body) -> Result<()> {
    for position in 0..sites[0].params.len() {
        if let Some((scale, offset, cores)) = scaled(sites, position) {
            let read = sum_of([(scale, Expression::var(&parameter(position)))], offset);
            *cone = substituted(cone, &HashMap::from([(parameter(position), read)]));
            for (site, core) in sites.iter_mut().zip(cores) {
                site.extents[position] = site.extent(&core);
                site.params[position] = core;
            }
        }
        let least = sites
            .iter()
            .map(|site| Some(site.params[position].exact_range(&site.ctx)?.lo))
            .collect::<Option<Vec<i128>>>()
            .and_then(|least| least.into_iter().min())
            .and_then(|least| i64::try_from(least).ok());
        let Some(least) = least.filter(|least| *least > 0) else {
            continue;
        };
        let read = sum_of([(1, Expression::var(&parameter(position)))], least);
        *cone = substituted(cone, &HashMap::from([(parameter(position), read)]));
        for site in sites.iter_mut() {
            let from_least = less(&site.params[position], least, &site.ctx)?;
            site.extents[position] = site.extent(&from_least);
            site.params[position] = from_least;
        }
    }
    Ok(())
}

/// Each parameter of `sites` less the terms of it the others give, which `cone` then computes: a flat index beside
/// the head whose group it holds (`128 * (h / 3) + c` beside `h`) is the column `c`, and the subroutine stands over
/// the heads and the columns and not over every group's columns at every head. The terms are read off one site,
/// each over the other parameters (`over`), and what is left is the parameter where it has an extent at every site
/// and a smaller one. The parameter of the largest extent goes first, and one the others give whole is left as it
/// is.
fn less_what_is_given(sites: &mut [Site], cone: &mut Body) -> Result<()> {
    let count = sites[0].params.len();
    let extent =
        |site: &Site, position: usize| site.extents[position].as_ref().and_then(Dim::as_static);
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by_key(|position| std::cmp::Reverse((extent(&sites[0], *position), *position)));
    for candidate in order {
        let others: Vec<usize> = (0..count).filter(|other| *other != candidate).collect();
        let found = sites.iter().find_map(|reference| {
            let (held, _) = terms(&reference.params[candidate], &reference.ctx).ok()?;
            let told = told(reference, &others);
            // One the others give whole is theirs to compute ([`given`]).
            if over(&reference.params[candidate], reference, &others, &told).is_some() {
                return None;
            }
            let mut gives: Vec<Expression> = Vec::new();
            let mut left: Vec<(i64, Expression)> = Vec::new();
            for (scale, operand) in held {
                match over(&operand, reference, &others, &told) {
                    Some(given) => gives.push(sum_of([(scale, given)], 0)),
                    None => left.push((scale, operand)),
                }
            }
            let gives = gives
                .into_iter()
                .reduce(|sum, term| Expression::binary(Operation::Add, sum, term))?;
            (!left.is_empty()).then_some(gives)
        });
        let Some(gives) = found else {
            continue;
        };
        // What is left of the parameter at each site, where that is a smaller parameter at every one.
        let mut lesser: Vec<(Expression, Dim)> = Vec::with_capacity(sites.len());
        for site in sites.iter() {
            let at: HashMap<Name, Expression> = (0..count)
                .map(|position| (parameter(position), site.params[position].clone()))
                .collect();
            let rest = Expression::binary(
                Operation::Subtract,
                site.params[candidate].clone(),
                gives.substitute(&at),
            );
            let rest = less(&rest, 0, &site.ctx)?;
            let (Some(now), Some(before)) = (site.extent(&rest), extent(site, candidate)) else {
                break;
            };
            if now.as_static().is_none_or(|now| now >= before) {
                break;
            }
            lesser.push((rest, now));
        }
        if lesser.len() < sites.len() {
            continue;
        }
        let whole = Expression::binary(
            Operation::Add,
            gives,
            Expression::var(&parameter(candidate)),
        );
        *cone = substituted(cone, &HashMap::from([(parameter(candidate), whole)]));
        for (site, (rest, now)) in sites.iter_mut().zip(lesser) {
            site.params[candidate] = rest;
            site.extents[candidate] = Some(now);
        }
    }
    Ok(())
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
        let mut cone = sites[0].cone.clone();
        from_zero_in_ones(&mut sites, &mut cone)?;
        less_what_is_given(&mut sites, &mut cone)?;
        from_zero_in_ones(&mut sites, &mut cone)?;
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
    fn a_flat_index_beside_its_row_is_the_column() {
        // The row gives the flat index's multiple of eight, so the index is its column: the subroutine is over the
        // rows and the columns, the 32 cells its call reads, and not over 32 flat cells at each of 4 rows.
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
        assert!(
            kept.contains("(p0 in 0..8, p1 in 0..4) -> acc0:")
                && kept.contains("load X[8 * p1 + p0, a2]")
                || kept.contains("(p0 in 0..4, p1 in 0..8) -> acc0:")
                    && kept.contains("load X[8 * p0 + p1, a2]"),
            "{kept}"
        );
    }

    #[test]
    fn a_parameter_starts_at_the_least_value_it_is_read_at() {
        // The weight's row starts at 32: the subroutine is over the 32 rows read, and the body adds the 32.
        let (kept, _) = outlined(
            "for i in 0..4:
  for j in 0..8:
    for k in 0..16:
      w = load W[8 * i + j + 32, k]
      s <- add(s, w) over k
    e = exp(s)
    a = e + s
    out[i, j] = a",
            "acc0",
        );
        assert!(kept.contains("(p0 in 0..32) -> acc0:"), "{kept}");
        assert!(kept.contains("load W[p0 + 32, a1]"), "{kept}");
        assert!(kept.contains("](8 * a0 + a1)"), "{kept}");
    }

    #[test]
    fn a_flat_index_beside_what_gives_its_group_is_the_column() {
        // The projection's row is read at the head's group of three and a column, beside the head: the head gives
        // the group, so the subroutine is over the heads and the 128 columns, and not over 2048 rows at each head.
        let (kept, _) = outlined(
            "for h in 0..48:
  for c in 0..128:
    for k in 0..8:
      x = load X[h, k]
      w = load W[128 * (h / 3) + c, k]
      y = x * w
      s <- add(s, y) over k
    e = exp(s)
    a = e + s
    out[h, c] = a",
            "acc0",
        );
        assert!(
            kept.contains("(p0 in 0..48, p1 in 0..128) -> acc0:")
                || kept.contains("(p0 in 0..128, p1 in 0..48) -> acc0:"),
            "{kept}"
        );
        assert!(
            kept.contains("load W[128 * (p0 / 3) + p1, a2]")
                || kept.contains("load W[128 * (p1 / 3) + p0, a2]"),
            "{kept}"
        );
    }

    #[test]
    fn a_parameter_that_gave_another_is_given_in_turn() {
        // Two loads read one clamped group at two multiples: one parameter, which the head and the row give. The
        // subroutine is over those two, and the group is computed in its body.
        let (kept, _) = outlined(
            "for a in 0..3072:
  for c in 0..64:
    for k in 0..8:
      x = load X[a / 64, k]
      y = load Y[128 * ((c < 16 ? a / 64 : 0) / 3), k]
      z = load Z[16 * ((c < 16 ? a / 64 : 0) / 3), k]
      w = load W[c, k]
      p = x * y
      q = p * z
      r = q * w
      s <- add(s, r) over k
    e = exp(s)
    o = e + s
    out[a, c] = o",
            "acc0",
        );
        assert!(
            kept.contains("(p0 in 0..48, p1 in 0..64) -> acc0:")
                || kept.contains("(p0 in 0..64, p1 in 0..48) -> acc0:"),
            "{kept}"
        );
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
