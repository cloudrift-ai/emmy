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

use super::{affine_terms, canonical_subroutine, extend_simplify_ctx, inner_ctx, with_bodies};
use crate::axis::{Axis, Dim, SYMBOLIC_AXIS_HI};
use crate::body::{Body, Subroutine};
use crate::elementwise::Operation;
use crate::expr::{Expr, ExprClass, Expression, SimplifyCtx, affine_form};
use crate::field::{Axes, Exprs, Rewriter, SubroutineRef};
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
struct Site {
    name: Name,
    /// The value's cone with each outside expression a parameter `_q<n>`.
    cone: Body,
    /// The expressions, in the order the cone reads them.
    params: Vec<Expression>,
    /// The extent each parameter needs here: its own axis where it is a bare coordinate, else one past the largest
    /// value the expression takes.
    extents: Vec<Dim>,
    /// The ranges of the coordinates around the value.
    ctx: SimplifyCtx,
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

/// The cone of the value `name` of `body`, scope by scope, and the loops around its definition; `None` where the
/// value is no subroutine (see [`outline_values`]).
#[allow(clippy::type_complexity)]
fn cone_of(
    body: &Body,
    name: Name,
    around: &[Arc<Axis>],
) -> Result<Option<(Body, Vec<Arc<Statement>>)>> {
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
    if running || recurs || unfinished {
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
        if matches!(**expression, Expr::Var(_))
            || (self.whole && free.iter().all(|name| self.outside(name)))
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
/// `None` where it is no subroutine, or where a whole expression has no extent to stand over (it reads a symbolic
/// coordinate, or it runs below zero).
fn site(body: &Body, name: Name, around: &[Arc<Axis>], whole: bool) -> Result<Option<Site>> {
    let Some((cone, loops)) = cone_of(body, name, around)? else {
        return Ok(None);
    };
    let mut axes: HashMap<Name, Arc<Axis>> = around
        .iter()
        .map(|axis| (axis.name, axis.clone()))
        .collect();
    let mut ctx = around.iter().fold(SimplifyCtx::empty(), |ctx, axis| {
        extend_simplify_ctx(&ctx, axis)
    });
    for stmt in &loops {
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
    let cone = abstraction.scope(&cone);
    let params = abstraction.params;
    let mut extents = Vec::with_capacity(params.len());
    for expression in &params {
        extents.push(match expression.as_var() {
            Some(coordinate) => axes[coordinate].extent.clone(),
            None => {
                let symbolic = expression
                    .free_vars()
                    .iter()
                    .any(|name| !axes[name].extent.is_static());
                match expression.range(&ctx) {
                    Some(range) if !symbolic && range.lo >= 0 && range.hi < ANY_EXTENT as i128 => {
                        Dim::static_(range.hi as i64 + 1)
                    }
                    _ => return Ok(None),
                }
            }
        });
    }
    Ok(Some(Site {
        name,
        cone,
        params,
        extents,
        ctx,
    }))
}

/// The subroutine of `cone` over parameters of `extents`, each named by `named`. It is called after its value, not
/// by its content: the normal form names it ([`canonical_subroutine`]).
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

/// The parameters of `sites` the others give, each with what gives it over the others: `(position, expression over
/// the parameters)`. A parameter is given where, at a site that reads the others it needs as bare coordinates, it is
/// an expression of those coordinates, and the same expression of the others gives it at every site: a flat index
/// beside its row and its column, a head's group beside the head. The parameter of the largest extent goes first, so
/// the subroutine is over the fewest cells.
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
        let found = sites.iter().find_map(|reference| {
            if reference.params[candidate].as_var().is_some() {
                return None;
            }
            // The candidate over the parameters that are bare coordinates here.
            let mut over: HashMap<Name, Expression> = HashMap::new();
            let mut from = Vec::new();
            for name in reference.params[candidate].free_vars() {
                let position = (0..count)
                    .filter(kept)
                    .find(|position| reference.params[*position].as_var() == Some(&name))?;
                over.insert(name, Expression::var(&parameter(position)));
                from.push(position);
            }
            let gives = reference.params[candidate].substitute(&over);
            sites
                .iter()
                .all(|site| {
                    let at: HashMap<Name, Expression> = (0..count)
                        .map(|position| (parameter(position), site.params[position].clone()))
                        .collect();
                    alike(&gives.substitute(&at), &site.params[candidate], &site.ctx)
                })
                .then_some((gives, from))
        });
        if let Some((gives, from)) = found {
            giving.extend(from);
            dropped.push((candidate, gives));
        }
    }
    dropped
}

/// The values of some sites as calls of one subroutine: the sites, by their place among the names asked for, the
/// subroutine, and each site's arguments.
struct Part {
    sites: Vec<usize>,
    target: Arc<Subroutine>,
    args: Vec<Exprs>,
}

/// How many cells a subroutine over `extents` has; a symbolic extent counts as its bound.
fn cells(extents: &[Dim]) -> u128 {
    extents.iter().fold(1u128, |product, extent| {
        let extent = extent.as_static().map_or(SYMBOLIC_AXIS_HI, i128::from);
        product.saturating_mul(extent.max(1) as u128)
    })
}

/// The subroutines `found` are calls of, where each of the names asked for is a site or none, and how many cells
/// they have between them. Sites are one subroutine where their cones, the outside expressions parameters, are one
/// canonical subroutine; each parameter then spans what its sites read, and one the others give is computed in the
/// body. `None` where the first name is no site, or two sites of one subroutine read a parameter over extents that
/// do not compare.
fn planned(found: &[Option<Site>]) -> Result<Option<(Vec<Part>, u128)>> {
    if found.first().is_none_or(Option::is_none) {
        return Ok(None);
    }
    // The sites of each computation. One site is its own; several are told apart by their canonical forms over
    // parameters of any extent.
    let several = found.iter().flatten().count() > 1;
    let mut alike: Vec<(Option<Arc<Subroutine>>, Vec<usize>)> = Vec::new();
    for (index, site) in found.iter().enumerate() {
        let Some(site) = site else { continue };
        let content = match several {
            false => None,
            true => {
                let any: Vec<Dim> = site
                    .params
                    .iter()
                    .map(|_| Dim::static_(ANY_EXTENT))
                    .collect();
                Some(canonical_subroutine(&subroutine(
                    &site.cone, site.name, &any, parameter,
                )?)?)
            }
        };
        let held = alike.iter_mut().find(
            |(held, _)| matches!((held, &content), (Some(held), Some(content)) if Arc::ptr_eq(held, content)),
        );
        match held {
            Some((_, sites)) => sites.push(index),
            None => alike.push((content, vec![index])),
        }
    }
    let mut parts = Vec::with_capacity(alike.len());
    let mut total = 0u128;
    for (_, indices) in alike {
        let sites: Vec<&Site> = indices
            .iter()
            .filter_map(|index| found[*index].as_ref())
            .collect();
        let first = sites[0];
        // Each parameter spans what the sites read between them.
        let mut extents = first.extents.clone();
        for other in &sites[1..] {
            for (extent, theirs) in extents.iter_mut().zip(&other.extents) {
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
        let cone = first
            .cone
            .map_stmts(&mut |stmt| Some(Statement::substitute(stmt, &rename)));
        let kept_extents: Vec<Dim> = kept
            .iter()
            .map(|position| extents[*position].clone())
            .collect();
        total = total.saturating_add(cells(&kept_extents));
        parts.push(Part {
            target: subroutine(&cone, first.name, &kept_extents, kept_parameter)?,
            args: sites
                .iter()
                .map(|site| {
                    kept.iter()
                        .map(|position| site.params[*position].clone())
                        .collect()
                })
                .collect(),
            sites: indices,
        });
    }
    Ok(Some((parts, total)))
}

/// `body` with the values `names`, which number as one computation at other coordinates, calls of subroutines, and
/// the subroutine of the first: each value with everything it reads, down to the loads and to the calls of other
/// subroutines, over what it reads of the coordinates bound outside it. What only the values read leaves `body`,
/// which keeps what `roots` and its stores still read. `around` are the coordinates bound around `body`: the
/// parameters of the subroutine it is the body of, none for a kernel's own.
///
/// The parameters are the expressions the values read of those coordinates, or the coordinates themselves:
/// whichever gives subroutines of fewer cells between them, the expressions where the two tie. A key head read at
/// `h / 2` is a value over the key heads, and a column read at `2 * c + 1` beside `2 * c` one value over the columns;
/// a value that reads one coordinate through two expressions is over that coordinate.
///
/// A subroutine made here is not named by its content. The normal form names the subroutines of every body it
/// forms, and [`canonical_subroutine`] names one: a subroutine that is written out again, as each loop of a region
/// fusion joins is, is never named.
///
/// `None` where the first value is no subroutine: it stands under a condition, it is an accumulator another
/// statement reads while it runs, or it reads a recurrence a step back, which only the recurrence's own body does.
pub fn outline_values(
    body: &Body,
    names: &[Name],
    around: &[Arc<Axis>],
    roots: &[Name],
) -> Result<Option<(Body, Arc<Subroutine>)>> {
    let mut chosen: Option<(Vec<Part>, u128)> = None;
    for whole in [true, false] {
        let found = names
            .iter()
            .map(|name| site(body, *name, around, whole))
            .collect::<Result<Vec<_>>>()?;
        // An expression with no extent to stand over leaves the coordinates for every site.
        if whole && found.iter().any(Option::is_none) {
            continue;
        }
        if let Some(plan) = planned(&found)?
            && chosen.as_ref().is_none_or(|held| plan.1 < held.1)
        {
            chosen = Some(plan);
        }
        // Values that read the coordinates as they are have one reading.
        let mut read = found.iter().flatten().flat_map(|site| site.params.iter());
        if read.all(|parameter| parameter.as_var().is_some()) {
            break;
        }
    }
    let Some((parts, _)) = chosen else {
        return Ok(None);
    };
    let mut rewritten = body.clone();
    for part in &parts {
        for (index, args) in part.sites.iter().zip(&part.args) {
            let call = Arc::new(Statement::Call(Call {
                name: names[*index],
                target: SubroutineRef(part.target.clone()),
                args: args.clone(),
            }));
            rewritten = called(&rewritten, names[*index], call);
        }
    }
    Ok(Some((rewritten.pruned(roots)?, parts[0].target.clone())))
}

/// [`outline_values`] of one value.
pub fn outline_value(
    body: &Body,
    name: Name,
    around: &[Arc<Axis>],
    roots: &[Name],
) -> Result<Option<(Body, Arc<Subroutine>)>> {
    outline_values(body, &[name], around, roots)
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
    use super::outline_value;
    use crate::Name;
    use crate::identity::canonicalize_identity;
    use crate::normalize::testing::*;
    use crate::normalize::{canonical_calls, written_out};
    use crate::statement::Statement;

    /// `given` with `name` outlined and the subroutine named, as text, beside `given` written out; the outlined
    /// body written out again is the kernel it was. Two reductions that read buffers of one role stand in the order
    /// they were given in, so the two are held to one identity and not to one text.
    fn outlined(given: &str, name: &str) -> (String, String) {
        let normal = written_out(&body(given)).unwrap();
        let (kept, made) = outline_value(&normal, Name::from(name), &[], &[])
            .unwrap()
            .unwrap_or_else(|| panic!("{name} is not outlined in\n{}", text(&normal)));
        // The outline names nothing: the normal form does.
        assert!(made.canonical.is_none(), "{}", text(&kept));
        let key = |body| canonicalize_identity(body, false, None).unwrap().key;
        let back = written_out(&kept).unwrap();
        assert_eq!(key(&back), key(&normal), "{}", text(&kept));
        (text(&canonical_calls(&kept).unwrap()), text(&normal))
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
        assert!(kept.contains("(p0 in 0..4, p1 in 0..8) -> v0:"), "{kept}");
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
        assert!(kept.contains("(p0 in 0..2, p1 in 0..8) -> v1:"), "{kept}");
        assert!(kept.contains("](a0 / 2, a1)"), "{kept}");
        assert!(kept.contains("load K[p0, p1, a2]"), "{kept}");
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
        assert!(kept.contains("(p0 in 0..4, p1 in 0..8) -> acc0:"), "{kept}");
        assert!(kept.contains("load B[8 * p0 + p1 + 3]"), "{kept}");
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
        let kept = text(&canonical_calls(&kept).unwrap());
        assert_eq!(kept.matches("call s_").count(), 2, "{kept}");
    }
}
