//! `Fold::fuse`: a dependent reduce fused onto the reduce it reads, by a recipe. The ONE generic algorithm over the
//! declarative recipes.
//!
//! The pivot is found among the term's operands: a reduce folding the recipe's pivot ⊕, or a fold this recipe already
//! fused. The pivot's state is the lift param bound to it; the score is the value of the lift that is the pivot's own
//! per-element map, the two compared as terms with every name fixed ([`crate::same`]); and what remains of the lift
//! with that value's statements cut out, its params in role order, must be a channel's pattern, parameter for
//! parameter. A click gives the role-to-name map, and the fused fold is the recipe instantiated by renaming. Which
//! recipe to try, and where, is the pass's decision.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use emmy_ir::axis::Axis;
use emmy_ir::body::Body;
use emmy_ir::elementwise::ElementwiseOp;
use emmy_ir::expr::{Expr, Expression};
use emmy_ir::protocol::Rewrite;
use emmy_ir::statement::{Roles, Statement};
use emmy_ir::{Error, Name, Result};

use crate::fold::{Fold, Parts, Seed};
use crate::lambda::Lambda;
use crate::readings::reduce_canon;
use crate::rewrite::TermRewrite;
use crate::same::{Same, same_lambdas, told};
use crate::twist::{Recipe, Twist};

/// The kernel's axes by name, and the symbolic extents the launch binds.
pub struct Scope<'a> {
    pub axes: &'a [Arc<Axis>],
    pub extents: &'a HashSet<Name>,
}

impl Scope<'_> {
    fn axis(&self, name: Name) -> Result<&Arc<Axis>> {
        self.axes
            .iter()
            .rev()
            .find(|axis| axis.name == name)
            .ok_or_else(|| Error::Key(format!("'{name}'")))
    }
}

fn renamed(stmt: &Arc<Statement>, names: &HashMap<Name, Name>) -> Arc<Statement> {
    let rename = |_: Roles, name: Name| names.get(&name).copied();
    let rewrite = Rewrite {
        rename: &rename,
        sigma: &HashMap::new(),
        axis_fn: None,
    };
    Statement::rewrite(stmt, &rewrite)
}

fn assigned(stmt: &Statement) -> Option<(Name, &Expression)> {
    match stmt {
        Statement::Assign(assign) => Some((assign.name, &assign.value)),
        _ => None,
    }
}

/// `params` cut into one group per edge: the positional binding, one param per result component.
fn slots(params: &[Name], edges: &[Fold]) -> Vec<Vec<Name>> {
    let mut cursor = 0;
    edges
        .iter()
        .map(|edge| {
            let width = edge.exposes().len();
            let slot = params[cursor..cursor + width].to_vec();
            cursor += width;
            slot
        })
        .collect()
}

/// One value of a fold's lift asked whether it is the score of the fold's pivot: what the fusion answers, by the
/// comparison of two terms with names fixed ([`crate::same`]), and what the keys of the two answer ([`Fold::key`]),
/// with why where the keys do not tell.
pub struct Asked {
    pub name: Name,
    pub fused: bool,
    pub key: std::result::Result<bool, String>,
}

impl Fold {
    /// The values of this fold's lift that may be the score of `pivot`: every parameter but the axis and the
    /// pivot's states, and every value the lift defines.
    fn candidates(&self, pivot: &Fold) -> Vec<Name> {
        let lift = self.lift();
        let of_pivot = |param: &Name| {
            (self.bindings().iter())
                .any(|b| b.param == *param && self.operands()[b.operand].ptr_eq(pivot))
        };
        (lift.params()[1..].iter())
            .filter(|param| !of_pivot(param))
            .copied()
            .chain(lift.body().stmts().iter().flat_map(|stmt| stmt.defines()))
            .collect()
    }

    /// The value `name` of this fold's lift as a term of its own: the fold's axis is a free coordinate of it, read
    /// as `axis`. It holds the operands and the coordinates the value reads and no other, so its free coordinates
    /// are the value's.
    fn value_along(&self, name: Name, axis: Name) -> Result<Fold> {
        let lift = self.lift();
        let own = lift.params()[0];
        let cone = lift.cone(name)?;
        let reads = |param: &Name| cone.params().contains(param);
        let kept: Vec<Arc<Statement>> = (lift.body().stmts().iter())
            .filter(|stmt| cone.body().stmts().contains(stmt))
            .cloned()
            .collect();
        // An operand the value reads keeps every parameter it binds, at its place; then the coordinates read, the
        // axis last.
        let bound = self.bindings();
        let mut operands = Vec::new();
        let mut params = Vec::new();
        for (at, operand) in self.operands().iter().enumerate() {
            let own: Vec<Name> = (bound.iter().filter(|binding| binding.operand == at))
                .map(|binding| binding.param)
                .collect();
            if own.iter().any(reads) {
                operands.push(operand.clone());
                params.extend(own);
            }
        }
        let free = lift.params()[1 + bound.len()..]
            .iter()
            .filter(|param| reads(param));
        params.extend(free.copied());
        if reads(&own) {
            params.push(own);
        }
        let mut value = Lambda::new(params, &Body::new(kept), vec![name])?;
        if own != axis {
            if lift.params().contains(&axis) {
                return Err(Error::NotTold(format!(
                    "a term has no key: its axis read as `{axis}`, a name its lift has"
                )));
            }
            value = value.rename(&HashMap::from([(own, axis)]))?;
            let sigma = HashMap::from([(own, Expression::new(Expr::Var(axis)))]);
            for operand in &mut operands {
                *operand = operand.rewrite(&TermRewrite {
                    sigma: sigma.clone(),
                    ..TermRewrite::default()
                })?;
            }
        }
        Fold::new(Parts {
            operands,
            lift: Some(value),
            ..Parts::default()
        })
    }

    /// Whether the value `name` of this fold's lift is the score of `pivot`: the two compared with every name
    /// fixed, this fold's axis being the pivot's once the two are fused.
    fn is_score(&self, name: Name, pivot: &Fold, same: &mut Same) -> Result<bool> {
        let two = || Error::Value("a fused pair is two reduces".into());
        let axes = (self.axis().ok_or_else(two)?, pivot.axis().ok_or_else(two)?);
        let score = pivot.lift().results()[0];
        told(same.values((self, name), (pivot, score), &[axes]))
    }

    /// Each value of this fold's lift that a fusion onto `pivot` asks about, with the two answers ([`Asked`]).
    /// `buffers` and `stored` are what a key reads of the kernel ([`Fold::key`]).
    pub fn score_asked(
        &self,
        pivot: &Fold,
        scope: &Scope,
        buffers: &emmy_ir::fingerprint::Buffers,
        stored: &HashSet<Name>,
    ) -> Result<Vec<Asked>> {
        let two = || Error::Value("a fused pair is two reduces".into());
        let axis = pivot.axis().ok_or_else(two)?;
        let key = |term: Result<Fold>| term?.key(scope.axes, scope.extents, buffers, stored);
        let theirs = key(pivot.value_along(pivot.lift().results()[0], axis));
        let mut same = Same::of([scope.axes; 2]);
        let mut asked = Vec::new();
        for name in self.candidates(pivot) {
            let keys = match (key(self.value_along(name, axis)), &theirs) {
                (Ok(mine), Ok(theirs)) => Ok(mine == *theirs),
                (Err(refused), _) => Err(refused.to_string()),
                (_, Err(refused)) => Err(refused.to_string()),
            };
            asked.push(Asked {
                name,
                fused: self.is_score(name, pivot, &mut same)?,
                key: keys,
            });
        }
        Ok(asked)
    }

    /// This reduce fused onto the reduce it reads, by `recipe`: one fold carrying both states under the recipe's
    /// twisted ⊕, or `None` when no channel of the recipe clicks.
    pub fn fuse(&self, recipe: &Recipe, scope: &Scope) -> Result<Option<Fold>> {
        let Some(view) = self.as_reduction()? else {
            return Ok(None);
        };
        if self.observe().is_some() || view.ops.is_none() || view.states.len() != 1 {
            return Ok(None);
        }
        for pivot in self.operands() {
            let Some(pview) = pivot.as_reduction()? else {
                continue;
            };
            if pivot.observe().is_some() {
                continue;
            }
            match &pview.ops {
                Some(ops) => {
                    if pview.states.len() != 1
                        || reduce_canon(ops[0].name()) != recipe.pivot().name()
                    {
                        continue;
                    }
                }
                // A twisted pivot must already carry THIS recipe: another one's carrier is not its pivot. A recipe
                // whose ⊕ is one lambda has a fixed number of states, so its carrier takes no further one.
                None => {
                    let joins = |twist: &Twist| twist.recipe == *recipe && recipe.combine.is_none();
                    if !pivot.twist().is_some_and(joins) {
                        continue;
                    }
                }
            }
            let (mine, theirs) = (scope.axis(view.axis)?, scope.axis(pview.axis)?);
            if mine.extent != theirs.extent || mine.window != theirs.window {
                continue;
            }
            // The carrier walks one axis once: two folds fuse where they walk the same part of it. A range reads
            // the coordinates around its fold, never the axis, so the two spell it alike.
            if self.range() != pivot.range() {
                continue;
            }
            if let Some(fused) = self.twisted(pivot, recipe, scope)? {
                return Ok(Some(fused));
            }
        }
        Ok(None)
    }

    /// A channel's pattern as this fold spells it. A param past the pivot that is no role of the recipe's lift is the
    /// number of elements folded: the carrier counts them itself and holds no such operand, so the pattern reads the
    /// literal. The lambda's normal form spells a division by it as the traced mean's is spelled: the product by the
    /// reciprocal where that is exact, the division otherwise. `None` where the number is not known here.
    fn spelled(&self, recipe: &Recipe, pattern: &Lambda, scope: &Scope) -> Result<Option<Lambda>> {
        let (kept, extras) = pattern.params().split_at(2);
        let (extras, counts): (Vec<Name>, Vec<Name>) = extras
            .iter()
            .partition(|param| recipe.lift.params().contains(param));
        if counts.is_empty() {
            return Ok(Some(pattern.clone()));
        }
        let Some(count) = self.axis().map(|axis| scope.axis(axis)).transpose()? else {
            return Ok(None);
        };
        let (None, Some(count)) = (self.range(), count.extent.as_static()) else {
            return Ok(None);
        };
        let literal = Expression::float(count as f64);
        let sigma: HashMap<Name, Expression> =
            counts.into_iter().map(|n| (n, literal.clone())).collect();
        let body = pattern
            .body()
            .map_each(&mut |stmt| Statement::substitute(stmt, &sigma));
        let params = [kept, &extras].concat();
        Lambda::new(params, &body, pattern.results().to_vec()).map(Some)
    }

    fn twisted(&self, pivot: &Fold, recipe: &Recipe, scope: &Scope) -> Result<Option<Fold>> {
        let missing = || Error::Value("a fused pair is two reduces".into());
        let view = self.as_reduction()?.ok_or_else(missing)?;
        let pview = pivot.as_reduction()?.ok_or_else(missing)?;
        let (old, new) = (view.axis, pview.axis);
        let lift = self.lift();
        let bound: Vec<(Name, &Fold)> = self
            .bindings()
            .iter()
            .map(|b| (b.param, &self.operands()[b.operand]))
            .collect();
        let edge_of = |param: &Name| bound.iter().rfind(|(p, _)| p == param).map(|(_, e)| *e);
        let pivot_params: Vec<Name> = bound
            .iter()
            .filter(|(_, edge)| edge.ptr_eq(pivot))
            .map(|(p, _)| *p)
            .collect();
        let g = pivot_params[0];
        let mut same = Same::of([scope.axes; 2]);
        for x in self.candidates(pivot) {
            // The value may read coordinates free: this fold's own axis is the pivot's once fused, so the two are
            // compared with the two axes as one, while the residual below is cut by the value's own statements.
            if !self.is_score(x, pivot, &mut same)? {
                continue;
            }
            let found = lift.cone(x)?;
            // What remains of the lift with the score cut out, closed over what it still reads: `(score, pivot,
            // *extras)` in role order, the extras operand-bound values.
            let cut = found.body().stmts();
            let residual: Vec<Arc<Statement>> = lift
                .body()
                .stmts()
                .iter()
                .filter(|stmt| !cut.contains(stmt))
                .cloned()
                .collect();
            let rest = Lambda::closing(vec![x, g], &Body::new(residual), lift.results().to_vec())?;
            let extras = &rest.params()[2..];
            if extras
                .iter()
                .any(|p| edge_of(p).is_none() || pivot_params.contains(p))
            {
                continue;
            }
            // A channel whose base ⊕ is this fold's and whose pattern is what remains.
            let plus = reduce_canon(view.ops.as_ref().ok_or_else(missing)?[0].name());
            let mut matched = None;
            for (index, channel) in recipe.channels.iter().enumerate() {
                if let Some(pattern) = &channel.pattern
                    && recipe.base[1 + index].name() == plus
                    && let Some(pattern) = self.spelled(recipe, pattern, scope)?
                    && told(same_lambdas(&rest, &pattern))?
                {
                    matched = Some((index, pattern));
                    break;
                }
            }
            let Some((matched, pattern)) = matched else {
                continue;
            };
            // Instantiate: every operand an extra binds joins, its axis spelled as the pivot's.
            let mut extra_edges: Vec<Fold> = Vec::new();
            for (param, edge) in &bound {
                if extras.contains(param) && !extra_edges.contains(*edge) {
                    extra_edges.push((*edge).clone());
                }
            }
            let extra_params: Vec<Name> = extra_edges
                .iter()
                .flat_map(|edge| {
                    bound
                        .iter()
                        .filter(move |(_, e)| e.ptr_eq(edge))
                        .map(|(p, _)| *p)
                })
                .collect();
            if old != new {
                for edge in &mut extra_edges {
                    let axes = edge
                        .bound_axes()
                        .into_iter()
                        .filter(|axis| axis.name == old)
                        .map(|axis| {
                            let spelled = Arc::new(Axis {
                                name: new,
                                ..(*axis).clone()
                            });
                            (axis, spelled)
                        })
                        .collect();
                    *edge = edge.rewrite(&TermRewrite {
                        sigma: HashMap::from([(old, Expression::new(Expr::Var(new)))]),
                        axes,
                        ..TermRewrite::default()
                    })?;
                }
            }
            // The carrier's states: the pivot's, then every channel in recipe order — the matched one is this fold's
            // own state, one without a pattern a state the recipe adds. The contribution stored is the recipe's
            // authored INJECTION: the singleton in the carrier's own state space. Seeds are the carrier's.
            let state = view.states[0];
            let score_name = pivot.lift().results()[0];
            let mut added: Vec<(Name, usize, Seed)> = recipe
                .channels
                .iter()
                .enumerate()
                .filter(|(index, channel)| *index == matched || channel.pattern.is_none())
                .map(|(index, channel)| {
                    if index == matched {
                        (state, index, self.init()[0].clone())
                    } else {
                        (
                            Name::new(&format!("{state}__{}", channel.name)),
                            index,
                            Seed::Float(channel.init),
                        )
                    }
                })
                .collect();
            let mut roles: HashMap<Name, Name> =
                HashMap::from([(recipe.lift.params()[0], score_name)]);
            if pattern.params().len() - 2 != extras.len() {
                return Err(Error::Value(
                    "a channel's pattern binds one role per extra".into(),
                ));
            }
            roles.extend(
                pattern.params()[2..]
                    .iter()
                    .copied()
                    .zip(extras.iter().copied()),
            );
            let arity: usize = pivot.operands().iter().map(|e| e.exposes().len()).sum();
            let mut held: Vec<(Fold, Vec<Name>)> = pivot
                .operands()
                .iter()
                .cloned()
                .zip(slots(
                    &pivot.lift().params()[1..1 + arity],
                    pivot.operands(),
                ))
                .chain(
                    extra_edges
                        .iter()
                        .cloned()
                        .zip(slots(&extra_params, &extra_edges)),
                )
                .collect();
            let mut body: Vec<Arc<Statement>> = pivot.lift().body().stmts().to_vec();
            let mut results: Vec<Name> = pivot.lift().results().to_vec();
            let mut inits: Vec<Seed> = pivot.init().to_vec();
            for (name, index, init) in added.clone() {
                let mut taken: HashSet<Name> =
                    body.iter().flat_map(|stmt| stmt.defines()).collect();
                taken.extend(held.iter().flat_map(|(_, slot)| slot.iter().copied()));
                let injection = &recipe.channels[index].injection;
                let mut names: HashMap<Name, Name> = HashMap::new();
                for param in injection.params() {
                    let role = roles
                        .get(param)
                        .ok_or_else(|| Error::Key(format!("'{param}'")))?;
                    names.insert(*param, *role);
                }
                // Statement by statement, so a channel BINDS what the body already computes rather than spelling it
                // again: softmax's denominator and its expectation share the whole weight prefix.
                let mut have: HashMap<Expression, Name> = body
                    .iter()
                    .filter_map(|stmt| assigned(stmt))
                    .map(|(name, value)| (value.clone(), name))
                    .collect();
                for stmt in injection.body().stmts() {
                    let own = *stmt.name().ok_or_else(|| {
                        Error::Value("an injection statement defines one name".into())
                    })?;
                    let spelled = renamed(stmt, &names);
                    if let Some((_, value)) = assigned(&spelled)
                        && let Some(prior) = have.get(value)
                    {
                        names.insert(own, *prior);
                        continue;
                    }
                    let fresh = if taken.contains(&own) {
                        Name::new(&format!("{name}__{own}"))
                    } else {
                        own
                    };
                    names.insert(own, fresh);
                    let spelled = renamed(stmt, &names);
                    if let Some((_, value)) = assigned(&spelled) {
                        have.insert(value.clone(), fresh);
                    }
                    body.push(spelled);
                    taken.insert(fresh);
                }
                if let Some(slot) = pview.states.iter().position(|s| *s == name) {
                    let mut bound_roles = roles.clone();
                    bound_roles.insert(recipe.lift.params()[0], x);
                    let spelling: HashMap<Name, Name> = injection
                        .names()
                        .into_iter()
                        .map(|read| {
                            let to = bound_roles
                                .get(&read)
                                .copied()
                                .unwrap_or_else(|| Name::new(&format!("{name}__{read}")));
                            (read, to)
                        })
                        .collect();
                    let injected = injection.rename(&spelling)?;
                    let mut stmts = found.body().stmts().to_vec();
                    stmts.extend(injected.body().stmts().iter().cloned());
                    let mut parts = self.parts();
                    parts.lift = Some(Lambda::closing(
                        lift.params().to_vec(),
                        &Body::new(stmts),
                        injected.results().to_vec(),
                    )?);
                    let contributing = Fold::new(parts)?;
                    // A shared dependent can reach the pivot again through another score cone. Reuse its state only
                    // when both copies inject the same value into the same channel.
                    let agrees = slot != 0
                        && pivot
                            .twist()
                            .is_some_and(|twist| twist.channels[slot - 1] == index)
                        && pivot.init()[slot] == init
                        && told(Same::of([scope.axes; 2]).values(
                            (pivot, pivot.lift().results()[slot]),
                            (&contributing, injected.results()[0]),
                            &[(new, old)],
                        ))?;
                    if !agrees {
                        return Err(Error::Value(format!(
                            "conflicting definitions of twisted state '{name}'"
                        )));
                    }
                    added.retain(|(kept, at, _)| !(*kept == name && *at == index));
                    continue;
                }
                results.push(names[&injection.results()[0]]);
                inits.push(init);
            }
            if added.is_empty() {
                return Ok(Some(pivot.clone()));
            }
            // An operand the lift no longer names is nobody's: the recipe's own contribution replaced the statements
            // that read it.
            let mut read: HashSet<Name> = body.iter().flat_map(|stmt| stmt.deps()).collect();
            read.extend(results.iter().copied());
            held.retain(|(_, slot)| slot.iter().any(|p| read.contains(p)));
            // B SECOND. A leads by canonical form; a bilinear channel's other factor must follow it, because staging
            // and both atom tiers take B from `operands[1]`. An operand with no free coordinates is no channel's
            // factor at all, so it sorts behind the streamed value.
            if held.is_empty() {
                return Err(Error::Value("a fused carrier reads no operand".into()));
            }
            held[1..].sort_by_key(|(edge, _)| edge.free_axes().is_empty());
            // The carrier is the RECIPE's own vector: the pivot, then the channels in the order the recipe declares
            // them, whatever order the tree happened to fuse them in.
            let channels: Vec<usize> = pivot
                .twist()
                .map(|twist| twist.channels.clone())
                .unwrap_or_default()
                .into_iter()
                .chain(added.iter().map(|(_, index, _)| *index))
                .collect();
            let mut order: Vec<usize> = (0..channels.len()).collect();
            order.sort_by_key(|slot| channels[*slot]);
            fn by_channel<T: Clone>(order: &[usize], all: &[T]) -> Vec<T> {
                std::iter::once(all[0].clone())
                    .chain(order.iter().map(|slot| all[1 + slot].clone()))
                    .collect()
            }
            let states: Vec<Name> = pview
                .states
                .iter()
                .copied()
                .chain(added.iter().map(|(name, _, _)| *name))
                .collect();
            let ops: Vec<ElementwiseOp> = pivot
                .ops()
                .ok_or_else(missing)?
                .into_iter()
                .chain(
                    added
                        .iter()
                        .map(|(_, index, _)| recipe.base[1 + index].clone()),
                )
                .collect();
            let channelled = by_channel(&order, &results);
            let mut wanted = channelled.clone();
            let mut kept = HashSet::new();
            wanted.retain(|name| kept.insert(*name));
            let members: Vec<Arc<Statement>> = Body::new(body)
                .backward_cone(&wanted)
                .0
                .iter()
                .map(|here| here.stmt().clone())
                .collect();
            let params: Vec<Name> = std::iter::once(new)
                .chain(held.iter().flat_map(|(_, slot)| slot.iter().copied()))
                .chain(pivot.lift().params()[1 + arity..].iter().copied())
                .collect();
            return Fold::new(Parts {
                operands: held.into_iter().map(|(edge, _)| edge).collect(),
                lift: Some(Lambda::new(params, &Body::new(members), channelled)?),
                init: by_channel(&order, &inits),
                base: Some(Lambda::componentwise(
                    &by_channel(&order, &ops),
                    &by_channel(&order, &states),
                )?),
                twist: Some(Twist {
                    recipe: recipe.clone(),
                    channels: order.iter().map(|slot| channels[*slot]).collect(),
                }),
                range: pivot.range().cloned(),
                ..Parts::default()
            })
            .map(Some);
        }
        Ok(None)
    }
}
