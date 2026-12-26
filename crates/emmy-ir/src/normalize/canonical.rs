//! The canonical order: sequential names, a dependency-valid statement order with commutative operand order from the
//! value numbering, and integer expressions canonicalized by lexical binding order.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::definitions::fresh;
use super::simplify::sides_turned;
use super::{refilled, with_bodies};
use crate::body::{Body, free_names, unique};
use crate::dtype::DType;
use crate::elementwise::{AffineRole, Operation};
use crate::expr::{
    Constraint, Expr, ExprClass, Expression, IntegerPolyhedron, LitType, true_quotient,
};
use crate::field::Rewriter;
use crate::numbering::{Chains, Key, Numbering, role_key, roles, spelled_key, value_numbers};
use crate::order::ordering_constraints_within;
use crate::statement::*;
use crate::types::{computes, type_under, value_types};
use crate::{Name, Result};

// --- sequential names -----------------------------------------------------------------------------------

fn ssa_prefix(stmt: &Statement) -> &'static str {
    match stmt {
        Statement::Load(_) => "in",
        Statement::Accum(_) | Statement::Init(_) => "acc",
        _ => "v",
    }
}

struct Counters {
    counts: HashMap<Name, usize>,
    reserved: HashSet<Name>,
    /// The spellings taken so far where binders keep their names ([`distinct_names`]); `None` names sequentially.
    kept: Option<HashSet<Name>>,
}

impl Counters {
    /// The name of a new binder spelled `old`: the next sequential name under `prefix`, or, where binders keep their
    /// names, `old` itself for the first binder of the spelling and `old_1`, `old_2`, … for the later ones.
    fn fresh(&mut self, old: &Name, prefix: &'static str) -> Name {
        let Some(taken) = &mut self.kept else {
            loop {
                let count = self.counts.entry(Name::from(prefix)).or_insert(0);
                let name: Name = format!("{prefix}{count}").into();
                *count += 1;
                if !self.reserved.contains(&name) {
                    return name;
                }
            }
        };
        if !self.reserved.contains(old) && taken.insert(*old) {
            return *old;
        }
        loop {
            let count = self.counts.entry(*old).or_insert(0);
            *count += 1;
            let name: Name = format!("{old}_{count}").into();
            if !self.reserved.contains(&name) && taken.insert(name) {
                return name;
            }
        }
    }

    /// The name of an axis a statement binds: sequential, or, where binders keep their names, its own unless a
    /// statement around it or a value in scope holds the spelling. Sibling loops over one axis keep the one name.
    fn fresh_axis(&mut self, old: &Name, shadows: bool) -> Name {
        match &mut self.kept {
            Some(taken) if !shadows && !self.reserved.contains(old) => {
                taken.insert(*old);
                *old
            }
            _ => self.fresh(old, "a"),
        }
    }
}

/// Mutable state for one lexical scope of sequential renaming.
struct SequentialScope {
    ssa: HashMap<Name, Name>,
    sources: HashMap<Name, Name>,
    inherited_axes: HashMap<Name, Name>,
    owned: HashSet<Name>,
    fixed: HashSet<Name>,
}

impl SequentialScope {
    fn allocate(&mut self, counters: &mut Counters, old: &Name, prefix: &'static str) {
        if self.owned.contains(old) || self.fixed.contains(old) {
            return;
        }
        self.ssa.insert(*old, counters.fresh(old, prefix));
        self.owned.insert(*old);
    }

    /// Every name in scope to its sequential name: the values, the window parents and the axes.
    fn names(&self, axes: &HashMap<Name, Name>) -> HashMap<Name, Name> {
        let mut names = self.ssa.clone();
        names.extend(self.sources.iter().map(|(k, v)| (*k, *v)));
        names.extend(axes.iter().map(|(k, v)| (*k, *v)));
        names
    }

    /// Rename one next statement and advance this scope's allocation state.
    fn step(&mut self, counters: &mut Counters, stmt: &Arc<Statement>) -> Arc<Statement> {
        let children = stmt.nested();
        // A scalar accumulator is declared beside its own reduce loop, not beside every ancestor loop.
        let mut exported: Vec<Name> = Vec::new();
        for child in &children {
            let scalar = child.escaping_states();
            for here in child.of_types(&[StatementType::Accum]) {
                if let Statement::Accum(a) = &**here.stmt()
                    && scalar.contains(&a.name)
                {
                    exported.push(a.name);
                }
            }
        }
        let exported = unique(exported);
        if children.is_empty() {
            // The reads take the names in scope before the statement, the definitions the names after it: a second
            // binding of a name this scope owns (motion can put two lexical bindings in one scope) is a value of its
            // own, and a first binding that reads an outer name of its spelling reads the outer value. One rename reads
            // the role of each name, so a definition spelled like another's sequential name is no clash.
            let defines = stmt.defines();
            let ahead: Vec<Option<Name>> = (defines.iter())
                .map(|name| self.ssa.get(name).copied())
                .collect();
            let mut defined: HashMap<Name, Name> = HashMap::new();
            let updates = stmt.updates();
            for name in defines.iter().copied() {
                // Storage updated in place keeps the name it has in scope: its field reads and defines it. Where
                // binders keep their names, so does storage no statement in scope declares (one element of a
                // fragment family a loop indexes): an update binds nothing.
                if updates.contains(&name)
                    && (self.ssa.contains_key(&name) || counters.kept.is_some())
                {
                    continue;
                }
                if stmt.is_pure() && self.owned.contains(&name) {
                    self.ssa
                        .insert(name, counters.fresh(&name, ssa_prefix(stmt)));
                } else {
                    self.allocate(counters, &name, ssa_prefix(stmt));
                }
                if let Some(new) = self.ssa.get(&name) {
                    defined.insert(name, *new);
                }
            }
            let renamed = Statement::rename_roles(stmt, &|roles, name| {
                let definition = if roles.contains_any(DEFINES) {
                    defined.get(&name).copied()
                } else {
                    None
                };
                definition
                    .or_else(|| self.inherited_axes.get(&name).copied())
                    .or_else(|| self.sources.get(&name).copied())
                    .or_else(|| match defines.iter().position(|own| *own == name) {
                        Some(at) => ahead[at],
                        None => self.ssa.get(&name).copied(),
                    })
            });
            return renamed;
        }
        for name in &exported {
            self.allocate(counters, name, "acc");
        }
        let mut axes = self.inherited_axes.clone();
        for old in stmt.binds_axes() {
            let shadows = axes.contains_key(&old) || self.ssa.values().any(|name| *name == old);
            axes.insert(old, counters.fresh_axis(&old, shadows));
        }
        for axis in stmt.bound_axes() {
            for source in axis.sources() {
                self.sources
                    .entry(source.name)
                    .or_insert_with(|| counters.fresh(&source.name, "p"));
            }
        }
        let names = self.names(&axes);
        let shell = with_bodies(stmt, children.iter().map(|_| Body::empty()).collect());
        let renamed = Statement::rename(&shell, &names);
        let mut renamed_children = Vec::new();
        for child in &children {
            let mut scope = SequentialScope {
                ssa: self.ssa.clone(),
                sources: self.sources.clone(),
                inherited_axes: axes.clone(),
                owned: HashSet::new(),
                fixed: exported.iter().cloned().collect(),
            };
            let members: Vec<Arc<Statement>> = child
                .stmts()
                .iter()
                .map(|member| scope.step(counters, member))
                .collect();
            self.sources.extend(scope.sources);
            renamed_children.push(child.rebuilt(members));
        }
        refilled(stmt, &renamed, renamed_children)
    }
}

/// Canonicalize names in a fused body: axes to `a0, a1, …`, window parents to `p0, …`, loads to `in0, …`,
/// accumulators to `acc0, …`, every other definition to `v0, …`, in definition order. Each nested body is a lexical
/// scope, while its assigned names remain globally unique.
pub fn rename_ssa_sequential(body: &Body) -> Body {
    renamed(body, None)
}

/// `body` with every binding under a name of its own, the names as they stand wherever they already are: the first
/// binder of a spelling keeps it and a later one takes it with a number. Motion needs it (two lexical bindings of one
/// name can land in one scope) and it is all the naming a body no identity reads takes.
pub fn distinct_names(body: &Body) -> Body {
    renamed(body, Some(HashSet::new()))
}

fn renamed(body: &Body, kept: Option<HashSet<Name>>) -> Body {
    let mut reserved: HashSet<Name> = HashSet::new();
    for stmt in body.stmts() {
        reserved.extend(free_names(stmt));
    }
    for name in body.definitions().keys() {
        reserved.remove(name);
    }
    let mut counters = Counters {
        counts: HashMap::new(),
        reserved,
        kept,
    };
    let mut scope = SequentialScope {
        ssa: HashMap::new(),
        sources: HashMap::new(),
        inherited_axes: HashMap::new(),
        owned: HashSet::new(),
        fixed: HashSet::new(),
    };
    body.rebuilt(
        body.stmts()
            .iter()
            .map(|stmt| scope.step(&mut counters, stmt))
            .collect(),
    )
}

// --- the canonical order --------------------------------------------------------------------------------

/// `body` with every scope's members in the canonical order: dependency-valid, then by the sibling's category and by
/// what it gives under each of `numberings` in turn. `outer` are the names the scope around the body
/// binds, and `types` the kernel's value types, under which updates of one accumulator may commute
/// (`ordering_constraints_within`).
fn ordered(
    body: &Body,
    numberings: &[Numbering],
    outer: &HashSet<Name>,
    types: Option<&HashMap<Name, DType>>,
) -> Result<Body> {
    let rebuilt = body.try_map_each(&mut |stmt| {
        let nested = stmt.nested();
        if nested.is_empty() {
            return Ok(stmt.clone());
        }
        let bodies: Result<Vec<Body>> = nested
            .iter()
            .map(|child| ordered(child, numberings, &HashSet::new(), types))
            .collect();
        Ok(with_bodies(stmt, bodies?))
    })?;
    // Each numbering decides in full, its integers too, before the next one is read. One key ranks every shape ahead
    // of every integer, so there the numbering by the buffers' names would order `x[i]` and `y[i + 1]` ahead of
    // their indices.
    let priorities: Vec<Vec<Key>> = (0..body.len())
        .map(|index| {
            let here = body.at(index);
            let category = Key::Bool(here.stmt().has_side_effects());
            let trees = numberings
                .iter()
                .map(|numbering| Key::Num(numbering.statement(&here)));
            [category].into_iter().chain(trees).collect()
        })
        .collect();
    let incoming = ordering_constraints_within(&rebuilt, true, outer, types);
    let order =
        rebuilt.topological_permutation(&incoming, Some(&|index| priorities[index].clone()))?;
    Ok(rebuilt.rebuilt(
        order
            .into_iter()
            .map(|index| rebuilt.stmts()[index].clone())
            .collect(),
    ))
}

/// A fragment's statements in the canonical order, its names as they stand: dependency-valid, then as the canonical
/// order ranks siblings. Nothing is renamed or dropped, so a pure fragment with named results (a lambda's body) keeps
/// them; what its buffers are called decides only between statements that are alike but for them. `outer` are the names
/// the fragment's reader binds (a lambda's parameters): a read of one ahead of its first binding in the fragment reads
/// the outer one. A body whose statements wait on each other has no order, and is an error.
pub fn fragment_order(body: &Body, outer: &HashSet<Name>) -> Result<Body> {
    if body.len() < 2 {
        return Ok(body.clone());
    }
    let unnamed = value_numbers(body, &|_| Key::None, Chains::Flat);
    let named = value_numbers(body, &spelled_key, Chains::Flat);
    ordered(body, &[unnamed, named], outer, None)
}

pub(super) fn canonical_order(body: &Body) -> Result<Body> {
    let role = roles(body, None);
    let by_role = role_key(&role);
    let mut numberings = vec![value_numbers(body, &by_role, Chains::Flat)];
    // What tells two statements apart by the buffers alone, where those fill one role, is how the buffers are called.
    if role.values().collect::<HashSet<_>>().len() < role.len() {
        numberings.push(value_numbers(body, &spelled_key, Chains::Flat));
    }
    let types = value_types(body);
    let placed = ordered(body, &numberings, &HashSet::new(), Some(&types))?;
    let result = rename_ssa_sequential(&placed);
    let defined = result.definitions();
    let operand = |name: &Name| match defined.contains_key(name) {
        true => Key::tuple([Key::Int(0)]),
        false => unranked(),
    };
    let canonical = canonical_under(&result, &[], &|name, _| operand(name), true);
    canonical.mark_sorted();
    Ok(canonical)
}

/// Every expression of `stmt` in canonical form, each in the coefficient domain its field's class declares
/// (`Index`: integer coefficients, exact over coordinates; `Value`: float), its operands ranked by `rank`, and its
/// conditions over the coordinates `coordinate` knows, where it is given.
fn canonical_fields(
    stmt: &Arc<Statement>,
    rank: &dyn Fn(&Name) -> Key,
    coordinate: Option<Coordinate>,
    types: &HashMap<Name, DType>,
) -> Arc<Statement> {
    struct Canonical<'a> {
        rank: &'a dyn Fn(&Name) -> Key,
        coordinate: Option<Coordinate<'a>>,
        types: &'a HashMap<Name, DType>,
        said: Option<DType>,
    }
    impl Rewriter for Canonical<'_> {
        fn expression(&mut self, roles: Roles, expression: &Expression) -> Expression {
            let class = class_of(roles).unwrap_or(ExprClass::Value);
            let said = self.said.filter(|_| class == ExprClass::Value);
            value_canonical(
                expression,
                self.rank,
                class,
                self.coordinate,
                Some(self.types),
                said,
            )
        }
    }
    // An assignment that says its type may compute its outermost operation at it ([`computes`]).
    let said = match &**stmt {
        Statement::Assign(assign) => computes(assign, types),
        _ => None,
    };
    let mut new = stmt.rewrite_fields(&mut Canonical {
        rank,
        coordinate,
        types,
        said,
    });
    if let Statement::Select(select) = &new
        && let [one, other] = &select.branches[..]
        && other.select.is_truthy()
        && let Some(end) = turned(&one.select, ExprClass::Value, coordinate)
    {
        new = Statement::Select(sides_turned(select.name, [one, other], end));
    }
    if new.same(stmt) {
        stmt.clone()
    } else {
        Arc::new(new)
    }
}

/// Where an axis is bound, counted from the outermost, for a name that is one: the integer coordinates a condition
/// is read over.
type Coordinate<'a> = &'a dyn Fn(Name) -> Option<usize>;

/// The test that holds where `test` fails, where `test` is the start of a range of an integer: a choice of two reads
/// the end of a range, never the start of the rest, so `3 <= i ? b : a` is `i < 3 ? a : b`. A test of two floats has no
/// such complement.
fn turned(
    test: &Expression,
    class: ExprClass,
    coordinate: Option<Coordinate>,
) -> Option<Expression> {
    let (Operation::LessEqual, [start, i]) = test.operation()? else {
        return None;
    };
    let integer = |side: &Expression| match coordinate {
        Some(coordinate) => integer_depth(side, coordinate).is_some(),
        None => class == ExprClass::Index,
    };
    (integer(start) && integer(i))
        .then(|| Expression::apply(Operation::Less, vec![i.clone(), start.clone()]))
}

/// Whether `e` compares two integers of coordinates, or is a quotient of two that reads one: it is an index's wherever
/// it stands, and stays one where its coordinates leave it. `(j + 3 - j) / 2` is 1.
fn integers(e: &Expression, coordinate: Option<Coordinate>) -> bool {
    let (Some((op, args)), Some(coordinate)) = (e.operation(), coordinate) else {
        return false;
    };
    (op.is_comparison() || (op == Operation::Divide && !e.free_vars().is_empty()))
        && (args.iter()).all(|arg| integer_depth(arg, coordinate).is_some())
}

/// A value's canonical form: comparisons as `<` and `<=`, a commutative node's operands by rank, every sum in
/// affine form — its terms `coefficient * operand` collected through additions, subtractions, negations and literal
/// factors or divisors, like terms merged, zero terms dropped, the terms by the rank of their operands and the
/// literal offset last — and, where the coordinates are given, every condition as its integer polyhedron spells it
/// ([`condition_canonical`]). The reassociation of a sum is the exactness every reduce schedule already takes; a
/// literal divisor becomes its reciprocal only where that is exact, since a division's rounding is the division
/// knob's.
pub(crate) fn value_canonical(
    e: &Expression,
    rank: &dyn Fn(&Name) -> Key,
    class: ExprClass,
    coordinate: Option<Coordinate>,
    types: Option<&HashMap<Name, DType>>,
    said: Option<DType>,
) -> Expression {
    let class = if integers(e, coordinate) {
        ExprClass::Index
    } else {
        class
    };
    let e =
        e.map_children(&mut |child| value_canonical(child, rank, class, coordinate, types, None));
    if let Expr::Ternary(test, if_true, if_false) = &*e
        && let Some(end) = turned(test, class, coordinate)
    {
        return Expression::new(Expr::Ternary(end, if_false.clone(), if_true.clone()));
    }
    let Some((op, args)) = e.operation() else {
        return e;
    };
    if let Some(coordinate) = coordinate
        && (op == Operation::LogicalAnd || op.is_comparison())
        && let Some(condition) = condition_canonical(&e, rank, coordinate)
    {
        return condition;
    }
    // A quotient of two integer literals that does not divide exactly is the class's to fold, ahead of the affine
    // form that would carry it as a term: an index floors it, a value computes it as the float the promotion makes
    // it (`(x - x + 3) / 2` over f32 is `1.5`).
    if op == Operation::Divide
        && let [left, right] = args
        && let (Some(l), Some(r)) = (left.int_literal(), right.int_literal())
        && r != 0
    {
        return match class {
            ExprClass::Index => Expression::int((l as f64 / r as f64).floor() as i64),
            ExprClass::Value => Expression::float(true_quotient(l, r)),
        };
    }
    if affine_node(op, args, class) {
        let form = affine_terms(&e, class);
        // A sum of a type the body does not say is spelled as one whose types are not known.
        let typed = types.filter(|_| class == ExprClass::Value);
        return match typed.and_then(|types| Some((types, said.or_else(|| type_under(&e, types))?)))
        {
            Some((types, sum)) => {
                let narrow = |term: &Expression| {
                    type_under(term, types).is_some_and(|own| own.is_whole() && own != sum)
                };
                spelled_sum(
                    form,
                    rank,
                    Some(SumType {
                        dtype: sum,
                        narrow: &narrow,
                    }),
                )
            }
            None => affine_sum(form, rank),
        };
    }
    if let [left, right] = args {
        // A remainder by one is zero and a floor division by one is its dividend for integers — an index is one; a
        // value's operand may be a float, whose `x % 1` is its fraction and `x // 1` its floor, so a value keeps both
        // (the simplifier folds them for a dividend under loop ranges; this is the index read through a bare name).
        if class == ExprClass::Index && right.int_literal() == Some(1) {
            match op {
                Operation::Remainder => return Expression::int(0),
                Operation::FloorDivide => return left.clone(),
                _ => {}
            }
        }
        let (mut op, mut left, mut right) = (op, left.clone(), right.clone());
        if matches!(op, Operation::Greater | Operation::GreaterEqual)
            && let Some(mirrored) = op.mirror()
        {
            op = mirrored;
            std::mem::swap(&mut left, &mut right);
        }
        if op.info().commutative && ranked(&right, rank) < ranked(&left, rank) {
            std::mem::swap(&mut left, &mut right);
        }
        return Expression::apply(op, vec![left, right]);
    }
    e
}

/// A condition's canonical form, which is to a conjunction what [`affine_sum`] is to a sum. The comparisons of
/// integer coordinates it joins with `&&` are collected into its integer polyhedron a constraint at a time, so two
/// bounds on one sum are the tighter, two that meet are the equality they are, and two that leave no point are
/// `0`. It is spelled back with each constraint once, in one spelling ([`constraint_spelled`]): the equalities
/// ahead of the bounds, each group by the coordinates it names from the outermost, a start ahead of an end. The
/// tests that are no constraint on coordinates follow, each once, by rank. `None` for one test alone that is no
/// constraint.
fn condition_canonical(
    e: &Expression,
    rank: &dyn Fn(&Name) -> Key,
    coordinate: Coordinate,
) -> Option<Expression> {
    // An integer a test compares that is no sum of coordinates (a clamp, a quotient of a coordinate) stands in its
    // constraint as a coordinate does, so a test has one spelling whether it compares a coordinate or what a
    // subroutine's parameter stands for: `clamp + 1 < 4` is `clamp < 3`, as `p + 1 < 4` is `p < 3`.
    let mut compared: Vec<(Expression, usize)> = Vec::new();
    compared_integers(e, coordinate, &mut compared);
    compared.sort_by_cached_key(|(integer, _)| ranked(integer, rank));
    let stands = stand_ins(compared, e.free_vars());
    // Where each name of a constraint is bound: a compared integer inside the innermost coordinate it reads.
    let bound = |name: Name| {
        coordinate(name).map(|depth| 2 * depth).or_else(|| {
            let held = stands.iter().find(|(stand, _, _)| *stand == name);
            held.map(|(_, _, depth)| 2 * depth + 1)
        })
    };
    let named = with_stand_ins(e, &stands);
    let (held, mut rest) = IntegerPolyhedron::of(&named, &|name| bound(name).is_some());
    if held.is_empty() {
        return Some(Expression::int(0));
    }
    let joined = matches!(e.operation(), Some((Operation::LogicalAnd, _)));
    if held.constraints().is_empty() && !joined {
        return None;
    }
    let mut constraints: Vec<_> = held
        .constraints()
        .iter()
        .map(|constraint| constraint_spelled(constraint, rank, &bound))
        .collect();
    constraints.sort_by(|(a, _), (b, _)| a.cmp(b));
    rest.sort_by_cached_key(|test| ranked(test, rank));
    let back = stood_for(&stands);
    constraints
        .into_iter()
        .map(|(_, spelled)| spelled)
        .chain(rest)
        .reduce(|held, next| Expression::apply(Operation::LogicalAnd, vec![held, next]))
        .map(|spelled| spelled.substitute(&back))
}

/// The integers of coordinates the comparisons of the condition `e` compare that are no sum of coordinates, each
/// once, with how deep the innermost coordinate it reads is bound: they join `out`.
fn compared_integers(e: &Expression, coordinate: Coordinate, out: &mut Vec<(Expression, usize)>) {
    for conjunct in e.chain(Operation::LogicalAnd) {
        if let Some((op, [left, right])) = conjunct.operation()
            && op.is_comparison()
        {
            integers_compared(left, coordinate, out);
            integers_compared(right, coordinate, out);
        }
    }
}

/// The parts of the sum `side` that are integers of coordinates and no sum of them, each once, with how deep the
/// innermost coordinate it reads is bound: what a comparison of `side` compares beside coordinates.
fn integers_compared(
    side: &Expression,
    coordinate: Coordinate,
    out: &mut Vec<(Expression, usize)>,
) {
    if matches!(**side, Expr::Var(_) | Expr::Literal(_)) {
        return;
    }
    match side.operation() {
        Some((Operation::Add | Operation::Subtract, [left, right])) => {
            integers_compared(left, coordinate, out);
            integers_compared(right, coordinate, out);
        }
        Some((Operation::Negative, [inner])) => integers_compared(inner, coordinate, out),
        Some((Operation::Multiply, [left, right]))
            if left.int_literal().is_some() || right.int_literal().is_some() =>
        {
            integers_compared(left, coordinate, out);
            integers_compared(right, coordinate, out);
        }
        _ => {
            if let Some(depth) = integer_depth(side, coordinate)
                && !out.iter().any(|(held, _)| held == side)
            {
                out.push((side.clone(), depth));
            }
        }
    }
}

/// How deep the innermost coordinate `e` reads is bound, where `e` is an integer of coordinates alone: built of
/// them and integers by the operations that keep integers whole and by selects. A quotient of two such integers is
/// one, in a value as in an index: the integer rules hold wherever the operands are integers.
fn integer_depth(e: &Expression, coordinate: Coordinate) -> Option<usize> {
    match &**e {
        Expr::Var(name) => coordinate(*name),
        Expr::Literal(lit) => (lit.dtype == LitType::Int).then_some(0),
        Expr::Ternary(test, if_true, if_false) => {
            let read = test.free_vars().into_iter().map(coordinate);
            let test = read.collect::<Option<Vec<usize>>>()?.into_iter().max();
            let branches =
                integer_depth(if_true, coordinate)?.max(integer_depth(if_false, coordinate)?);
            Some(test.map_or(branches, |test| test.max(branches)))
        }
        _ => {
            let (op, args) = e.operation()?;
            let whole = op.info().integer || op == Operation::Divide;
            let depths = args.iter().map(|arg| integer_depth(arg, coordinate));
            let deepest = depths.collect::<Option<Vec<usize>>>()?.into_iter().max();
            deepest.filter(|_| whole)
        }
    }
}

/// An integer a test compares under the name that stands for it, with how deep it is bound.
type StandIn = (Name, Expression, usize);

/// Each of the integers `compared` under a name that is none of `taken`, the names in their order.
fn stand_ins(compared: Vec<(Expression, usize)>, taken: Vec<Name>) -> Vec<StandIn> {
    let mut taken: HashSet<Name> = taken.into_iter().collect();
    let named = compared
        .into_iter()
        .enumerate()
        .map(|(place, (integer, depth))| {
            let stand = fresh(&Name::new(&format!("t{place:03}")), &mut taken);
            (stand, integer, depth)
        });
    named.collect()
}

/// What each name of `stands` stands for.
fn stood_for(stands: &[StandIn]) -> HashMap<Name, Expression> {
    let stood = stands.iter().map(|(stand, held, _)| (*stand, held.clone()));
    stood.collect()
}

/// `e` with each compared integer of `stands` the name that stands for it.
fn with_stand_ins(e: &Expression, stands: &[StandIn]) -> Expression {
    if stands.is_empty() {
        return e.clone();
    }
    match stands.iter().find(|(_, integer, _)| integer == e) {
        Some((stand, _, _)) => Expression::var(stand),
        None => e.map_children(&mut |child| with_stand_ins(child, stands)),
    }
}

/// Where a constraint stands in its condition: an equality ahead of a bound, then by the coordinates it names from
/// the outermost, a start ahead of an end, then by its coefficients. It reads no name, no spelling and no constant.
type ConstraintPlace = (bool, Vec<usize>, std::cmp::Reverse<i64>, Vec<i64>);

/// The one spelling of a constraint, and where it stands. A constraint is read as one on its innermost coordinate,
/// with each side holding the coordinates that are positive there. A bound that holds it from below is an inclusive
/// start (`s + 2 <= i`, `0 <= i`) and one that holds it from above an exclusive end (`i < s + 3`, `i < 4`), so a
/// range reads `start <= i && i < end`, as a loop's does. An equality has it on the right (`s + 2 == i`, `3 == i`).
/// The constant stands on the other side, whatever its sign. Nothing of the shape reads the constant, so one test at
/// another offset is the same test with another integer.
fn constraint_spelled(
    constraint: &Constraint,
    rank: &dyn Fn(&Name) -> Key,
    coordinate: Coordinate,
) -> (ConstraintPlace, Expression) {
    let mut terms: Vec<(usize, Name, i64)> = constraint
        .sum
        .terms
        .iter()
        .map(|(name, coefficient)| {
            // A constraint names coordinates alone.
            (coordinate(*name).unwrap_or(usize::MAX), *name, *coefficient)
        })
        .collect();
    terms.sort_by_key(|(bound, _, _)| *bound);
    let mut constant = constraint.sum.constant;
    let innermost = |terms: &[(usize, Name, i64)]| terms.last().map_or(0, |term| term.2);
    // An equality is its sum or the sum negated: the one that holds the innermost coordinate positive.
    if constraint.equality && innermost(&terms) < 0 {
        terms
            .iter_mut()
            .for_each(|(_, _, coefficient)| *coefficient = -*coefficient);
        constant = -constant;
    }
    let start = innermost(&terms) > 0;
    let side = |sign: i64, offset: i64| {
        let terms = terms
            .iter()
            .filter(|(_, _, coefficient)| coefficient.signum() == sign)
            .map(|(_, name, coefficient)| (coefficient.abs() as f64, Expression::var(name)))
            .collect();
        affine_sum(
            AffineTerms {
                terms,
                offset: offset as f64,
                float: false,
            },
            rank,
        )
    };
    // `upper - lower + constant` is zero, or at least zero.
    let (op, lower, upper) = match (constraint.equality, start) {
        (true, _) => (Operation::Equal, -constant, 0),
        (false, true) => (Operation::LessEqual, -constant, 0),
        (false, false) => (Operation::Less, 0, constant + 1),
    };
    let place = (
        !constraint.equality,
        terms.iter().map(|(bound, _, _)| *bound).collect(),
        std::cmp::Reverse(innermost(&terms)),
        terms
            .iter()
            .map(|(_, _, coefficient)| *coefficient)
            .collect(),
    );
    (
        place,
        Expression::apply(op, vec![side(-1, lower), side(1, upper)]),
    )
}

/// The key of a name no statement of the body defines: after every defined one.
pub fn unranked() -> Key {
    Key::tuple([Key::Int(3), Key::str("")])
}

/// The rank a value sub-expression sorts by: a name's operand rank, then literals, built-ins and nodes by their text.
fn ranked(e: &Expression, rank: &dyn Fn(&Name) -> Key) -> Key {
    match &**e {
        // Two operands of one rank (two loads of buffers the numbering keys alike) order by the names the order gave
        // them; a name the order did not rank (an axis) keeps its place, which the binding order decided.
        Expr::Var(name) => {
            let key = rank(name);
            if key == unranked() {
                Key::tuple([key, Key::None])
            } else {
                Key::tuple([key, Key::Str(*name)])
            }
        }
        Expr::Literal(lit) => Key::tuple([Key::Int(4), Key::Literal(lit.value)]),
        Expr::Builtin(builtin) => Key::tuple([Key::Int(5), Key::str(builtin.text())]),
        _ => {
            let head = e.operation().map_or_else(
                || e.ty().text().to_string(),
                |(op, _)| op.text().to_string(),
            );
            Key::tuple([
                Key::Int(6),
                Key::str(&head),
                Key::Tuple(
                    e.children()
                        .iter()
                        .map(|child| ranked(child, rank))
                        .collect(),
                ),
            ])
        }
    }
}

/// The terms of an affine tree, `coefficient * operand` each, and its literal offset. A quotient folds into a
/// reciprocal scale only by a float literal whose reciprocal is exact (`affine_node`); any other stays a term.
#[derive(Clone)]
pub struct AffineTerms {
    pub terms: Vec<(f64, Expression)>,
    pub offset: f64,
    /// Whether a float literal fed a coefficient or the offset: then every whole-number coefficient and offset the
    /// sum spells stays a float literal, and the operation keeps the float dtype the literal gave it.
    pub float: bool,
}

/// Whether an operation node is a node of the affine form in `class`'s coefficient domain: a sum, a difference, a
/// negation, a product with a literal factor, and for a value a quotient by a float literal whose reciprocal is exact
/// (a power of two). An `Index` folds integer literals alone and no quotient, since integer division floors; any
/// other quotient by a literal keeps its own rounding, which the division knob decides, and a product of two values
/// or a quotient by a value is an operation like any other.
pub fn affine_node(op: Operation, args: &[Expression], class: ExprClass) -> bool {
    let literal = |index: usize| {
        matches!(args.get(index).map(|a| &**a), Some(Expr::Literal(lit))
            if lit.dtype != LitType::Bool && (class == ExprClass::Value || lit.dtype == LitType::Int))
    };
    match op.info().affine {
        Some(AffineRole::Sum | AffineRole::Difference | AffineRole::Negation) => true,
        Some(AffineRole::Scale) => literal(0) || literal(1),
        Some(AffineRole::Quotient) => {
            class == ExprClass::Value && args.get(1).is_some_and(exact_reciprocal)
        }
        None => false,
    }
}

/// Whether `divisor` is a float literal whose reciprocal is exact and normal in `f32`: `±2^k` for `|k| <= 126`.
fn exact_reciprocal(divisor: &Expression) -> bool {
    let Expr::Literal(lit) = &**divisor else {
        return false;
    };
    let value = lit.value.as_f64();
    lit.dtype == LitType::Float
        && value != 0.0
        && value.is_finite()
        && value.abs().log2().fract() == 0.0
        && value.abs().log2().abs() <= 126.0
}

/// Whether `form` adds anything up: it has more than one term, or one beside an offset.
fn adds(form: &AffineTerms) -> bool {
    form.terms.len() + usize::from(form.offset != 0.0) > 1
}

/// Every whole number below it, of either sign, a coefficient and an offset hold exactly.
const PAST_F64: f64 = 9007199254740992.0;

/// The affine form's terms: collected through additions, subtractions, negations and literal factors or divisors. A sum
/// of whole numbers whose coefficients and constants may pass what a coefficient holds is one term, itself.
pub fn affine_terms(e: &Expression, class: ExprClass) -> AffineTerms {
    fn collect(
        e: &Expression,
        scale: f64,
        class: ExprClass,
        out: &mut AffineTerms,
        reach: &mut f64,
    ) {
        if let Expr::Literal(lit) = &**e
            && lit.dtype != LitType::Bool
            && (class == ExprClass::Value || lit.dtype == LitType::Int)
        {
            let value = scale * lit.value.as_f64();
            out.offset += value;
            *reach += value.abs();
            out.float |= lit.dtype == LitType::Float;
            return;
        }
        if let Some((op, args)) = e.operation()
            && affine_node(op, args, class)
        {
            match (op.info().affine, args) {
                (Some(AffineRole::Sum), [a, b]) => {
                    collect(a, scale, class, out, reach);
                    collect(b, scale, class, out, reach);
                    return;
                }
                (Some(AffineRole::Difference), [a, b]) => {
                    collect(a, scale, class, out, reach);
                    collect(b, -scale, class, out, reach);
                    return;
                }
                (Some(AffineRole::Negation), [a]) => {
                    collect(a, -scale, class, out, reach);
                    return;
                }
                (Some(AffineRole::Scale), [a, b]) => {
                    let factor =
                        [(a, b), (b, a)].into_iter().find_map(
                            |(operand, literal)| match &**literal {
                                Expr::Literal(lit) if lit.dtype != LitType::Bool => {
                                    Some((operand, lit))
                                }
                                _ => None,
                            },
                        );
                    if let Some((operand, lit)) = factor {
                        let factor = lit.value.as_f64();
                        out.float |= lit.dtype == LitType::Float;
                        // An infinity times a sum is not the sum of its products: two of those can be infinities of
                        // opposite signs.
                        if factor.is_infinite() && adds(&affine_terms(operand, class)) {
                            let whole = vec![Expression::float(f64::INFINITY), operand.clone()];
                            let whole = Expression::apply(Operation::Multiply, whole);
                            out.terms.push((scale * factor.signum(), whole));
                            return;
                        }
                        collect(operand, scale * factor, class, out, reach);
                        return;
                    }
                }
                (Some(AffineRole::Quotient), [a, b]) => {
                    if let Expr::Literal(lit) = &**b {
                        out.float = true;
                        collect(a, scale / lit.value.as_f64(), class, out, reach);
                        return;
                    }
                }
                _ => {}
            }
        }
        out.terms.push((scale, e.clone()));
        *reach += scale.abs();
    }
    let mut out = AffineTerms {
        terms: Vec::new(),
        offset: 0.0,
        float: false,
    };
    // What the magnitudes of the coefficients and the constants add up to: no partial sum of them is larger.
    let mut reach = 0.0;
    collect(e, 1.0, class, &mut out, &mut reach);
    if !out.float && reach >= PAST_F64 {
        out.terms = vec![(1.0, e.clone())];
        out.offset = 0.0;
        return out;
    }
    out.terms = like_terms(out.terms);
    out
}

/// `terms`, each once: like terms merge, and a coefficient that cancels drops its term.
fn like_terms(terms: Vec<(f64, Expression)>) -> Vec<(f64, Expression)> {
    let mut merged: Vec<(f64, Expression)> = Vec::with_capacity(terms.len());
    for (coefficient, term) in terms {
        match merged.iter_mut().find(|(_, t)| *t == term) {
            Some(entry) => entry.0 += coefficient,
            None => merged.push((coefficient, term)),
        }
    }
    merged.retain(|(c, _)| *c != 0.0);
    merged
}

/// The sum an affine form spells, its terms the added ahead of the subtracted and by `rank` among each: the one
/// spelling of a sum in the normal form, and the one every reader that takes a sum apart and puts it back uses.
pub fn affine_sum(form: AffineTerms, rank: &dyn Fn(&Name) -> Key) -> Expression {
    spelled_sum(form, rank, None)
}

/// The type a sum computes at, as the body says it, and which of its terms compute at a type of their own: whole
/// numbers of another type than the sum.
#[derive(Clone, Copy)]
struct SumType<'a> {
    dtype: DType,
    narrow: &'a dyn Fn(&Expression) -> bool,
}

/// [`affine_sum`] of a sum computed at the type `typed` says. With no such word, every term of a sum a float literal
/// feeds may compute at a type of its own.
fn spelled_sum(
    form: AffineTerms,
    rank: &dyn Fn(&Name) -> Key,
    typed: Option<SumType>,
) -> Expression {
    let narrow = typed.map(|sum| sum.narrow);
    let AffineTerms {
        terms,
        offset,
        float,
    } = form;
    // A whole-number coefficient or offset is spelled as the integer when no float literal fed the sum: `x + x` is
    // `2 * x`, and integer arithmetic over coordinates stays integer. Once a float literal fed it, every literal the
    // sum spells is a float (`2.0 * x`, `x - 8.0`, `2.0 * x + 2.0 * y` for `x + x + 2.0 * y`): the literal is what
    // makes an operation over integer operands a float one, and an integer in its place would compute `code - 8` at
    // the code's width. A sum that would spell no literal at all (`1.0 * x`, `x + 0.0`, `x - 8.0 + 8.0`) keeps one on
    // its first term, `1.0 * x`, for the same reason.
    let literal = |value: f64| {
        if !float && value.fract() == 0.0 && value.abs() < PAST_F64 {
            Expression::int(value as i64)
        } else {
            Expression::float(value)
        }
    };
    let mut merged = like_terms(terms);
    // What the sum adds ahead of what it subtracts, so it opens with a negation only when it adds nothing. The terms
    // of each by rank: two of them are two operands, so no coefficient is left to order by.
    merged.sort_by_cached_key(|(c, term)| (*c < 0.0, ranked(term, rank)));
    let spells_none = offset == 0.0 && merged.iter().all(|(c, _)| c.abs() == 1.0);
    // An operation reads its operands at their own types: a byte negated alone, or two added, wrap at the byte's
    // width before they meet the type of the sum. So a sum whose first term is such a term negated alone, or whose
    // first two are, opens with what gives it its type: a float offset (`0.5 - x`, `0.5 + x - y`), or else its first
    // term that computes at the sum's type, a float-scaled one among them (`2.0 * z + x + y`, `z + x + y`). Every
    // operation of the sum as spelled then computes at the sum's type. An integer offset gives a sum no type, and an
    // index stays `-a0 + 7`.
    // In an integer sum, a whole number of another type, added more than once beside other terms, is added that many
    // times: an integer literal gives a product no type, so `2 * x` of a byte inside a sum of a wider type would wrap
    // at the byte's width. A product that is the whole sum is its outermost operation, which computes at the sum's.
    if let Some(SumType { dtype, narrow }) = typed
        && dtype.is_whole()
        && (merged.len() > 1 || offset != 0.0)
        && merged.iter().any(|(c, term)| c.abs() > 1.0 && narrow(term))
    {
        merged = merged
            .into_iter()
            .flat_map(|(c, term)| match c.abs() > 1.0 && narrow(&term) {
                true => vec![(c.signum(), term); c.abs() as usize],
                false => vec![(c, term)],
            })
            .collect();
    }
    let bare = |(c, term): &(f64, Expression)| {
        c.abs() == 1.0 && narrow.map_or(float, |narrow| narrow(term))
    };
    let leads_bare = !(float && spells_none)
        && merged
            .first()
            .is_some_and(|first| bare(first) && (first.0 < 0.0 || merged.get(1).is_some_and(bare)));
    let typed = merged.iter().position(|term| !bare(term));
    let mut out: Option<Expression> = None;
    let mut offset = offset;
    if leads_bare && float && offset != 0.0 {
        out = Some(literal(offset));
        offset = 0.0;
    } else if leads_bare && let Some(at) = typed {
        let scaled = merged.remove(at);
        merged.insert(0, scaled);
    }
    for (index, (coefficient, term)) in merged.into_iter().enumerate() {
        let magnitude = if coefficient.abs() == 1.0 && !(float && spells_none && index == 0) {
            term
        } else {
            Expression::apply(Operation::Multiply, vec![literal(coefficient.abs()), term])
        };
        out = Some(match out {
            None if coefficient < 0.0 => Expression::apply(Operation::Negative, vec![magnitude]),
            None => magnitude,
            Some(sum) if coefficient < 0.0 => {
                Expression::apply(Operation::Subtract, vec![sum, magnitude])
            }
            Some(sum) => Expression::apply(Operation::Add, vec![sum, magnitude]),
        });
    }
    match out {
        None => literal(offset),
        Some(sum) if offset == 0.0 => sum,
        Some(sum) if offset < 0.0 => {
            Expression::apply(Operation::Subtract, vec![sum, literal(-offset)])
        }
        Some(sum) => Expression::apply(Operation::Add, vec![sum, literal(offset)]),
    }
}

/// Every value expression of `body`'s statements in its canonical spelling under the names as they stand (see
/// [`value_canonical`]): what a hand-written program and a derived one compare by once their names agree.
pub fn canonical_values(body: &Body) -> Body {
    let types = known_types(body, &[]);
    Body::new(
        body.stmts()
            .iter()
            // A fragment binds no axis: its names are values, and it holds no condition over coordinates.
            .map(|stmt| canonical_fields(stmt, &|name: &Name| Key::Str(*name), None, &types))
            .collect(),
    )
}

/// Every expression of `body` in canonical form, under the `axes` its reader binds: a bound axis ranks by its
/// binding, as the index rules order it, and a value by its name until the order ranks it. `conditions` says
/// whether a condition takes the spelling of its integer polyhedron. A Loop IR body's does: the spelling is part of
/// its identity. A kernel body keeps the tests its passes wrote, as it keeps its loops: no identity reads it, and a
/// test spelled another way is other code under a measured schedule.
///
/// The names a store outside every loop is indexed by are coordinates nothing in the body binds, the parameters of a
/// subroutine: a test over one is spelled as under the loop that binds it.
pub fn canonicalize_expressions(body: &Body, axes: &[Name], conditions: bool) -> Result<Body> {
    Ok(canonical_under(body, axes, &by_binding, conditions))
}

/// `body` with every whole number that stands beside a float value written as a float: `2 * x` of a float `x` is
/// `2.0 * x`. A literal gives an operation no type where another operand has one, so the two are one computation, and
/// the form spells it one way. Beside whole operands alone the two differ (`0.5 * code` is a float and `2 * code` is
/// not), and a number stays as it was written. So does one the operand's type may round.
pub(crate) fn whole_numbers_with_a_point(body: &Body) -> Body {
    let types = value_types(body);
    body.map_stmts(&mut |stmt| {
        let pointed = match &**stmt {
            Statement::Assign(a) => {
                let value = with_a_point(&a.value, &types);
                (value != a.value).then(|| {
                    Arc::new(Statement::Assign(Assign {
                        value,
                        ..a.clone()
                    }))
                })
            }
            Statement::Accum(a) => {
                let value = with_a_point(&a.value, &types);
                (value != a.value).then(|| {
                    Arc::new(Statement::Accum(Accum {
                        value,
                        ..a.clone()
                    }))
                })
            }
            _ => None,
        };
        Some(pointed.unwrap_or_else(|| stmt.clone()))
    })
}

/// [`whole_numbers_with_a_point`] of one value.
fn with_a_point(value: &Expression, types: &HashMap<Name, DType>) -> Expression {
    let value = value.map_children(&mut |child| with_a_point(child, types));
    let Some((op, args)) = value.operation() else {
        return value;
    };
    let sums = matches!(
        op,
        Operation::Add
            | Operation::Subtract
            | Operation::Multiply
            | Operation::Maximum
            | Operation::Minimum
    );
    let float = (args.iter())
        .filter(|operand| operand.as_literal().is_none())
        .find_map(|operand| type_under(operand, types).filter(|dtype| dtype.is_float()));
    let (true, Some(float)) = (sums, float) else {
        return value;
    };
    let whole = |operand: &Expression| {
        operand
            .as_literal()
            .filter(|lit| lit.dtype == LitType::Int && float.holds(lit.value.as_f64()))
            .map(|lit| Expression::float(lit.value.as_f64()))
    };
    if !args.iter().any(|operand| whole(operand).is_some()) {
        return value;
    }
    let args = (args.iter())
        .map(|operand| whole(operand).unwrap_or_else(|| operand.clone()))
        .collect();
    Expression::apply(op, args)
}

/// The rank of a name as [`canonicalize_expressions`] orders it.
fn by_binding(name: &Name, bound: Option<usize>) -> Key {
    match bound {
        Some(index) => Key::tuple([Key::Int(0), Key::Int(index as i64)]),
        None => Key::tuple([Key::Int(1), Key::Str(*name)]),
    }
}

/// [`canonicalize_expressions`] of some statements of a body, with its conditions, where `types` are the types of the
/// body's values ([`known_types`]).
pub(crate) fn canonicalize_typed(
    stmts: &Body,
    axes: &[Name],
    types: &HashMap<Name, DType>,
) -> Body {
    typed_under(stmts, axes, &by_binding, true, types)
}

/// The names the stores of `body` outside every loop are indexed by.
fn stored_at(body: &Body) -> Vec<Name> {
    let mut names = Vec::new();
    for stmt in body.stmts() {
        if let Statement::Write(write) = &**stmt {
            names.extend(
                write
                    .index
                    .iter()
                    .filter_map(|entry| entry.as_var().copied()),
            );
        }
    }
    names
}

/// Every expression of `body` in canonical form with its names ranked by `rank`, which is told where a name that is
/// an axis is bound; `axes` are the ones bound around the body, from the outermost.
fn canonical_under(
    body: &Body,
    axes: &[Name],
    rank: &dyn Fn(&Name, Option<usize>) -> Key,
    conditions: bool,
) -> Body {
    let parameters = match axes {
        [] => stored_at(body),
        _ => Vec::new(),
    };
    let axes = [axes, &parameters].concat();
    let types = known_types(body, &axes);
    typed_under(body, &axes, rank, conditions, &types)
}

/// The types of `body`'s values as far as the body says them: a coordinate of `axes` or of a loop is an integer, and
/// a value the body reads from outside has a type the body does not know.
pub(crate) fn known_types(body: &Body, axes: &[Name]) -> HashMap<Name, DType> {
    let mut types = value_types(body);
    for name in body.free() {
        if !axes.contains(name) {
            types.remove(name);
        }
    }
    types
}

/// [`canonical_under`] with the `types` of the body's values.
fn typed_under(
    body: &Body,
    axes: &[Name],
    rank: &dyn Fn(&Name, Option<usize>) -> Key,
    conditions: bool,
    types: &HashMap<Name, DType>,
) -> Body {
    let coordinate = |name: Name| axes.iter().rposition(|axis| *axis == name);
    let out: Vec<Arc<Statement>> = body
        .stmts()
        .iter()
        .map(|stmt| {
            let rewritten = canonical_fields(
                stmt,
                &|name: &Name| rank(name, coordinate(*name)),
                conditions.then_some(&coordinate),
                types,
            );
            let nested = rewritten.nested();
            if nested.is_empty() {
                return rewritten;
            }
            let mut bound: Vec<Name> = axes.to_vec();
            bound.extend(stmt.bound_axes().iter().map(|axis| axis.name));
            let bodies = nested
                .iter()
                .map(|child| typed_under(child, &bound, rank, conditions, types))
                .collect();
            with_bodies(&rewritten, bodies)
        })
        .collect();
    body.rebuilt(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::testing::*;
    use crate::normalize::{normalize_body, normalize_uncached};

    /// The names of `given`'s statements in the fragment order, `outer` bound by its reader.
    fn fragment_names(given: &str, outer: &[&str]) -> Result<Vec<String>> {
        let outer: HashSet<Name> = outer.iter().map(|name| Name::from(*name)).collect();
        Ok(fragment_order(&body(given), &outer)?
            .stmts()
            .iter()
            .map(|stmt| stmt.defines()[0].to_string())
            .collect())
    }

    /// Two loads whose indices differ only in an integer stand in the order of their indices, not of their buffers'
    /// names: a kernel and the same kernel over renamed buffers are one identity, and compile to one source.
    #[test]
    fn loads_that_differ_in_an_integer_stand_in_the_order_of_their_indices() {
        let alone = "for i in 0..8:
  f32 a = load X[i]
  f32 b = load Y[i + 1]
  c = a * b
  O[i] = c";
        let read_twice = "for i in 0..4:
  for k in 0..8:
    f32 a = load X[i, k]
    f32 b = load Y[i, k + 1]
    c = a * b
    d = a - b
    s <- add(s, c) over k
    O[i, k] = d
  P[i] = s";
        for kernel in [alone, read_twice] {
            let renamed = kernel
                .replace("X[", "T[")
                .replace("Y[", "X[")
                .replace("T[", "Y[");
            let one = text(&normalize_body(&body(kernel)).unwrap());
            let other = text(&normalize_body(&body(&renamed)).unwrap());
            let other = other
                .replace("X[", "T[")
                .replace("Y[", "X[")
                .replace("T[", "Y[");
            assert_eq!(one, other);
        }
    }

    #[test]
    fn a_fragment_orders_alike_whatever_order_it_was_written_in() {
        let loads = "a = load x[k]\nb = load w[k]\nc = load y[k]";
        let one = fragment_names(
            &format!("{loads}\nab = multiply(a, b)\nbc = multiply(b, c)"),
            &[],
        )
        .unwrap();
        let two = fragment_names(
            &format!("{loads}\nbc = multiply(b, c)\nab = multiply(a, b)"),
            &[],
        )
        .unwrap();
        assert_eq!(one, two);
    }

    #[test]
    fn a_fragment_reads_an_outer_name_it_rebinds_ahead_of_the_rebinding() {
        let given = "e = subtract(d, m)\nm = add(m, e)";
        assert_eq!(fragment_names(given, &["m", "d"]).unwrap(), ["e", "m"]);
        assert!(
            fragment_names(given, &[]).is_err(),
            "inside an order-free scope the read is the rebinding's"
        );
    }

    /// A state's cell loop under a condition stores the step's own update: the body has a reading.
    #[test]
    fn a_states_cell_loop_under_a_condition_orders_nothing_within_its_step() {
        let normal = normalize_body(&body(
            "for c in 0..3:
  if c < 2:
    for i in 0..4:
      u = load U[c, i]
      own = load S[c - 1, i]
      next = add(own, u)
      S[c, i] = next
for r in 0..4:
  last = load S[2, r]
  out[r] = last",
        ));
        assert!(normal.is_ok(), "{normal:?}");
    }

    #[test]
    fn nested_loop_updates_keep_their_enclosing_seed() {
        for strided in [false, true] {
            for seed in [false, true] {
                for conditional in [false, true] {
                    let inner_loop = format!(
                        "for k in 0..4{}{}:",
                        if strided { " step 1" } else { "" },
                        if seed { "" } else { " seed=false" }
                    );
                    let wrapper = if conditional {
                        "if enabled:"
                    } else {
                        "for i in 0..2:"
                    };
                    let renamed = rename_ssa_sequential(&body(&format!(
                        "
            init f32 total = 0
            {wrapper}
              {inner_loop}
                value = load x[k]
                total <- add(total, value) over k
            out[] = total
                        "
                    )));
                    let [ref initial] = renamed.of_types(&[StatementType::Init])[..] else {
                        panic!("one init")
                    };
                    let [ref update] = renamed.of_types(&[StatementType::Accum])[..] else {
                        panic!("one update")
                    };
                    let [ref output] = renamed.of_types(&[StatementType::Write])[..] else {
                        panic!("one write")
                    };
                    let (
                        Statement::Init(initial),
                        Statement::Accum(update),
                        Statement::Write(output),
                    ) = (&**initial.stmt(), &**update.stmt(), &**output.stmt())
                    else {
                        unreachable!()
                    };
                    assert_eq!(strs(&output.values), [&*initial.name]);
                    assert_eq!(
                        update.name == initial.name,
                        !seed,
                        "strided={strided} seed={seed} conditional={conditional}"
                    );
                    assert_eq!(rename_ssa_sequential(&renamed), renamed);
                }
            }
        }
    }

    /// A tree combine reads the coordinates that index its slab: they follow the axes they name.
    #[test]
    fn a_tree_combine_follows_the_axes_that_index_its_slab() {
        let normal = text(
            &normalize_uncached(&body(
                "
        Tile(axes=(b in 0..2, k_co in 0..4, n_ln in 0..32), block_threads=128):
          for k in k_co..256 step 4:
            f32 x = load X[32 * b + n_ln, k]
            f32 s <- add(s, x) over k
          Smem(name=s_smem, extents=(128))
          f32 s_smem[k_co * 32 + n_ln] = s
          Sync
          TreeHalve(bufs=(s_smem), state=(s), state_b=(s__o), length=4, tid_var=k_co, inner=(n_ln, 32)):
            combine_states:
              s = s + s__o
          if k_co == 0:
            f32 O[32 * b + n_ln] = s
                ",
            ))
            .unwrap(),
        );
        assert!(normal.contains("tid_var=a1, inner=(a2, 32)"), "{normal}");
    }
}
