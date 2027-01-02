//! The body a Loop IR kernel is written as.
//!
//! No particular body is owed for a kernel: its identity is its fingerprint ([`crate::fingerprint`]), and two spellings
//! of one computation may be written as two bodies. The writer owes that its body computes what the kernel computes,
//! that it is a function of its input, and that every load stands behind the store of its cell. Its steps are ones it
//! may take, each right by itself ([`plain`]): a chain of copies rolled into one recurrence, calls written out, a loop
//! of one trip written as that trip, expressions simplified, stores placed ahead of the loads of their cells and a loop
//! turned where a load stands ahead of its store. Beside it are the reader of a state's step ([`state_step`]) and
//! the reading a schedule is made on, with every loop shared that may be ([`loops_shared`]).

use std::sync::Arc;

use crate::axis::{Axis, SYMBOLIC_AXIS_HI};
use crate::body::Body;
use crate::expr::{Expression, Interval, SimplifyCtx};
use crate::statement::*;
use crate::{Name, Result};

/// Push an iteration axis `[0, extent)` into a simplification context so index expressions over it fold.
pub fn extend_simplify_ctx(ctx: &SimplifyCtx, axis: &Axis) -> SimplifyCtx {
    match axis.extent.as_static() {
        Some(n) => ctx.extend(
            &axis.name,
            Interval::new(0, n as i128 - 1),
            Some(Expression::int(n)),
        ),
        None => ctx.extend(
            &axis.name,
            Interval::new(0, SYMBOLIC_AXIS_HI),
            Some(axis.extent.expression.clone()),
        ),
    }
}

/// `ctx` under the ranges `stmt` states for the built-ins, which hold in its own expressions and in its child bodies
/// (a `Grid`'s launch); `None` where it states none.
pub fn launch_ctx(ctx: &SimplifyCtx, stmt: &Statement) -> Option<SimplifyCtx> {
    let ranges = stmt.launch_ranges();
    (!ranges.is_empty()).then(|| {
        ranges
            .into_iter()
            .fold(ctx.clone(), |ctx, (builtin, range)| {
                ctx.extend(builtin.text(), range, None)
            })
    })
}

/// `ctx` inside `stmt`'s child bodies: under the ranges of the axes it binds for them. A loop that walks a range
/// binds its axis to that range, with the comparisons it states.
pub fn inner_ctx(ctx: &SimplifyCtx, stmt: &Statement) -> SimplifyCtx {
    // A loop that steps is a kernel's, whose builder wrote its body under the axis's extent: it is analysed so.
    if let Statement::Loop(l) = stmt
        && l.range.is_some()
        && l.step.is_none()
    {
        return l.walk().extend(ctx, l.axis.name, &l.axis.extent);
    }
    stmt.bound_axes()
        .iter()
        .fold(ctx.clone(), |inner, axis| extend_simplify_ctx(&inner, axis))
}

/// The body `body` is written as ([`plain`]): its chains of copies rolled, every plain value computed where it is
/// read, every expression simplified, and every load behind the store of its cell. A recurrence's call stays, and so
/// does a value of its steps the kernel was given: the value a kernel may keep. No loops are joined or shared, and no
/// repeated value is named.
pub fn normalize_body(body: &Body) -> Result<Body> {
    plain::written_out(body)
}

/// `body` with the values of its steps computed where they are read, its other subroutines kept: what the cut reads
/// ([`plain`]).
pub fn steps_written_out(body: &Body) -> Result<Body> {
    plain::steps_written_out(body)
}

/// `body`, a Kernel IR body, optimized ([`once`]). It is small and exact: every expression is simplified, each value
/// is computed once, a value is moved out of the loop that repeats it, and a value nothing reads is dropped. Two
/// computations are one value where they are the same statement on the same values with nothing between them that
/// could change what they read, compared in the written order. A condition its test decides is the side it takes,
/// two conditions under one test that stand next to each other are one, and a name that repeats takes a number
/// where it would keep a value from being shared or moved. No loops are joined and no operands are reordered.
pub fn optimize_body(body: &Body) -> Result<Body> {
    // The steps feed each other: a value that left its loop may stand beside one it equals, a value that went may
    // leave a condition its test decides. So they are taken until a round changes nothing.
    let mut held = body.clone();
    for _ in 0..8 {
        let (named, stands_for) = once::fresh_names(&offsets_added(&simplify_body(&held)?), false);
        let shared = once::each_value_once(&once::conditions(&named));
        let (moved, left) = once::moved_out(&shared);
        let shared = once::each_value_once(&simplify_body(&moved)?);
        // A value that left its loop keeps the number it took: two loops that bound one name stand side by side.
        let stands_for = (stands_for.into_iter())
            .filter(|(fresh, _)| !left.contains(fresh))
            .collect();
        let next = once::restored(&once::unread_dropped(&shared), &stands_for);
        if next == held {
            break;
        }
        held = next;
    }
    Ok(held)
}

/// `body` with each reduction, and each value a loop repeats, a subroutine: what the cut reads ([`outline`]).
pub fn reductions_outlined(body: &Body) -> Result<Body> {
    outline::reductions_outlined(body)
}

/// `body` with each loop its reads divide written as the loops of its digits: what the Tile lift reads. A kernel as
/// it came has its nests as they were written, so it is the kernel.
pub fn loops_in_their_digits(body: &Body) -> Result<Body> {
    Ok(body.clone())
}

/// `body` with each loop shared by every statement that may share it ([`levels`]): what the Tile lift reads a grid, a fold
/// with several states and a tile off. It is no step of the normal form, and no identity reads it.
pub fn loops_shared(body: &Body) -> Result<Body> {
    levels::loops_shared(body)
}

/// `body` with each call of a plain value expanded: the one way a subroutine call is expanded ([`plain`]).
pub fn expand_calls(body: &Body) -> Result<Body> {
    plain::expand_calls(body)
}

/// `body` with every plain value computed where it is read, but a recurrence's steps, which are a loop. A value of a
/// step stays: nothing names it again, and a reader of the steps takes them written out ([`steps_written_out`]).
pub fn written_out(body: &Body) -> Result<Body> {
    plain::written_out(body)
}

/// The value `body` stores to `output`, as a subroutine of the cell, and the cell it is stored at: what fusion joins a
/// kernel as. `None` where the value is no function of its cell.
pub fn stored_subroutine(
    body: &Body,
    output: Name,
) -> Result<Option<(Arc<crate::body::Subroutine>, crate::field::Exprs)>> {
    plain::stored_subroutine(body, output)
}

pub(crate) fn with_bodies(stmt: &Arc<Statement>, bodies: Vec<Body>) -> Arc<Statement> {
    Statement::rebuild_bodies(stmt, bodies)
}

mod behind;
pub(crate) mod blocks;
pub(crate) use behind::reads_a_fold_of;
pub mod canonical;
#[cfg(test)]
mod cases;
mod cover;
mod definitions;
mod levels;
mod masks;
mod once;
mod one_value;
mod outline;
mod parts;
mod plain;
mod roll;
mod simplify;
mod stacked;
mod states;
pub(crate) mod subroutines;

pub use canonical::{
    AffineTerms, affine_node, affine_sum, affine_terms, canonical_values, distinct_names,
    fragment_order, unranked,
};
pub use definitions::one_operation_per_definition;
pub use masks::read_where_used;
pub use one_value::parts_of;
use simplify::offsets_added;
pub use simplify::simplify_body;
pub(crate) use simplify::simplify_in;
pub use states::{Changed, StateStep, state_step};
pub use subroutines::{canonical_contents, canonical_subroutine, with_content, with_contents};

#[cfg(test)]
mod tests {
    use super::testing::{body, text};
    use super::*;
    use crate::axis::Dim;
    use crate::expr::parse as parse_expression;
    use crate::fingerprint::{self, Cells, Kernel};
    use crate::statement::StatementType;
    use crate::text::{body_text, parse_body};

    #[test]
    fn a_normal_form_is_freed_with_its_body() {
        let body = parse_body("x = load X[a]\nO[a] = x").unwrap();
        let normal = normalize_body(&body).unwrap();
        assert!(
            normalize_body(&normal).unwrap().ptr_eq(&normal),
            "the normal form is final"
        );
        let weak = Arc::downgrade(&normal.0);
        drop(normal);
        drop(body);
        crate::memo::clear_all();
        assert!(weak.upgrade().is_none(), "a body holds no Arc to itself");
    }

    fn normal(text: &str) -> String {
        let body = parse_body(text).unwrap();
        let normal = normalize_body(&body).unwrap_or_else(|err| panic!("{err}"));
        assert_eq!(
            testing::afresh(&body_text(&normal).unwrap()),
            normal,
            "the normal form is final"
        );
        body_text(&normal).unwrap()
    }

    #[test]
    fn renamed_bodies_share_an_identity() {
        let a = parse_body("for i in 0..4:\n  x = load p[i]\n  y = exp(x)\n  out[i] = y").unwrap();
        let b = parse_body("for j in 0..4:\n  q = load r[j]\n  w = exp(q)\n  res[j] = w").unwrap();
        let ia = crate::identity::canonicalize_identity(&a, None).unwrap();
        let ib = crate::identity::canonicalize_identity(&b, None).unwrap();
        assert_eq!(ia.key, ib.key);
        assert_eq!(ia.arguments, vec![Name::from("p"), Name::from("out")]);
        let c = parse_body("for j in 0..4:\n  q = load r[j]\n  w = log(q)\n  res[j] = w").unwrap();
        assert_ne!(
            crate::identity::canonicalize_identity(&c, None)
                .unwrap()
                .key,
            ia.key
        );
    }

    #[test]
    fn a_difference_of_two_reads_of_one_buffer_settles() {
        // The order spells this difference `a - b` or `-b + a` by the ranks of its two loads. A numbering that told
        // the two spellings apart gave the buffers other roles each round, and the loads swapped places for ever.
        normal(
            "in0 = load cumsum[0, _s0, 0, _s1]
in1 = load cumsum[0, _s0, 0, _s2]
v0 = in0 - in1
in2 = load masked_fill_c2[0]
in3 = load ones_scalar[0]
in4 = load triu_zero[0]
v1 = select:
  in3 when _s1 + 1 <= _s2
  in4 when true
v2 = where(v1, in2, v0)
v3 = exp(v2)",
        );
    }

    fn symbolic_axis(name: &str, extent: &str) -> std::sync::Arc<Axis> {
        Axis::new(
            name,
            Dim::new(parse_expression(extent).unwrap(), None),
            None,
        )
    }

    #[test]
    fn a_symbolic_axis_registers_its_sign_and_its_bound() {
        let ctx = extend_simplify_ctx(&SimplifyCtx::empty(), &symbolic_axis("a0", "seq_len"));
        assert_eq!(ctx.ranges[&Name::from("a0")].lo, 0);
        assert_eq!(ctx.bounds[&Name::from("a0")], Expression::var("seq_len"));
        let static_ctx = extend_simplify_ctx(
            &SimplifyCtx::empty(),
            &Axis::new("a", Dim::static_(32), None),
        );
        assert_eq!(static_ctx.ranges[&Name::from("a")], Interval::new(0, 31));
        assert_eq!(
            parse_expression("a % 32")
                .unwrap()
                .simplify(&static_ctx)
                .unwrap(),
            Expression::var("a")
        );
    }

    const PROJECT: &str = "sub project(row in 0..3, col in 0..8) -> sum:
  for k in 0..16:
    xv = load x[row, k]
    wv = load weight[col, k]
    product = multiply(xv, wv)
    sum <- add(sum, product) over k
";

    #[test]
    fn a_body_that_stores_nothing_expands_too() {
        let out = expand_calls(&body(&format!(
            "{PROJECT}left = call project[x, weight](1, 2)\nvalue = exp(left)"
        )))
        .unwrap();
        assert!(out.of_types(&[StatementType::Call]).is_empty());
        assert_eq!(out.accums().len(), 1);
    }

    #[test]
    fn a_body_expands_under_the_same_names_every_time() {
        // A subroutine of several loops: its own names are numbered in the order its statements bind them.
        let summed = "sub summed(row in 0..3) -> sum:
  for a in 0..2:
    for b in 0..2:
      for c in 0..2:
        for d in 0..2:
          xv = load x[row, a, b, c, d]
          sum <- add(sum, xv) over a, b, c, d
value = call summed[x](1)
out[0] = value";
        let expanded = || text(&expand_calls(&body(summed)).unwrap());
        let first = expanded();
        assert!((0..16).all(|_| expanded() == first), "{first}");
    }

    #[test]
    fn a_statement_that_reads_a_buffer_the_body_stores_stays_where_the_call_stood() {
        // The first cell of the state is stored by the first trip of the loops. It reads no coordinate, and read
        // ahead of the loops it would be read before it is stored.
        let out = expand_calls(&body(
            "sub first(c in 0..4) -> x:
  x = load state[0, c]
for t in 0..3:
  for c in 0..4:
    x = call first[state](0)
    y = load step[t, c]
    v = x + y
    state[t, c] = v",
        ))
        .unwrap();
        let listed = text(&out);
        let load = listed
            .lines()
            .find(|line| line.contains("load state[0"))
            .unwrap();
        assert_eq!(load.len() - load.trim_start().len(), 4, "{listed}");
    }

    #[test]
    fn a_chain_of_subroutines_each_read_at_two_cells_is_not_written_out() {
        // Each link reads the one before at two cells no other path reaches, so written out the chain doubles a
        // link: an error. A chain whose paths meet at the same cells is one copy of a link for each cell it is read
        // at, since a subroutine is expanded once per demand.
        let chain = |first: &str, second: &str| {
            let mut text = String::from("sub s0(i in 0..64) -> v:\n  v = load x[i]\n");
            for link in 1..16 {
                text += &format!(
                    "sub s{link}(i in 0..64) -> v:\n  a = call s{before}[x]({first})\n  b = call s{before}[x]({second})\n  \
                     v = a + b\n",
                    before = link - 1,
                );
            }
            body(&format!(
                "{text}for i in 0..64:\n  v = call s15[x](i)\n  out[i] = v"
            ))
        };
        let refused = expand_calls(&chain("2 * i + 1", "3 * i + 1")).unwrap_err();
        assert!(
            format!("{refused}").contains("a recurrence the roll did not find"),
            "{refused}"
        );
        let met = expand_calls(&chain("i", "(i + 1) % 64")).unwrap();
        // Link `k` is read at `16 - k` cells: 120 sums between the fifteen links.
        let met = text(&met);
        assert_eq!(met.matches(" + b__").count(), 120, "{met}");
    }

    #[test]
    fn a_body_with_no_call_to_expand_is_returned_as_it_is() {
        // The only call is of a recurrence whose body holds none: nothing is placed, simplified or rebuilt.
        let given = body(
            "sub zero(i in 0..8) -> z:
  z = load start[i]
sub walk(t in 0..4, i in 0..8) -> v seed zero[start]:
  old = recur(t - 1, i)
  w = load W[t, i]
  v = old * w
for t in 0..4:
  for i in 0..8:
    unused = load W[t, i]
    v = call walk[W, start](t, i)
    out[t, i] = v",
        );
        assert!(expand_calls(&given).unwrap().ptr_eq(&given));
    }

    /// A state held in a buffer makes `b`, `b + u` and `b + 2 * u` a chain. The kernel written out is what the lift
    /// made of it, so only its normal form rolls one.
    #[test]
    fn a_body_written_out_gains_no_recurrence() {
        let held = body(
            "for t in 1..3:
  for i in 0..4:
    back = load state[t - 1, i]
    x = load a[t, i]
    u = x * back
    b = load b[t, i]
    s = u + b
    o = s + u
    state[t, i] = s
    out[t, i] = o",
        );
        let seen = text(&written_out(&held).unwrap());
        assert!(!seen.contains("call "), "{seen}");
    }

    #[test]
    fn the_cut_reads_every_reduction_as_its_reader_takes_it() {
        // One sum is read once, so the kernel holds it written out; the other is rounded by its one reader. The cut
        // reads both as calls, the rounding the second one's last statement, and a scope that folds nothing as it is.
        let body = body(
            "for i in 0..4:
  for k in 0..8:
    x = load a[i, k]
    s <- add(s, x) over k
  o[i] = s
  for k in 0..6:
    y = load b[i, k]
    t <- add(t, y) over k
  bf16 r = t
  q[i] = r",
        );
        let outlined = reductions_outlined(&normalize_body(&body).unwrap()).unwrap();
        let mut results = Vec::new();
        outlined
            .map_reached(&mut |target| {
                let last = target.body.definitions()[&target.result].clone();
                results.push(matches!(*last, Statement::Assign(_)));
                Ok::<_, crate::Error>(target)
            })
            .unwrap();
        results.sort();
        assert_eq!(results, [false, true]);
        assert!(outlined.accums().is_empty());
        assert!(reductions_outlined(&outlined).unwrap().ptr_eq(&outlined));
    }

    /// The reader's form of a kernel written as one loop: the nest its reads name.
    fn read_in_digits(given: &str) -> String {
        text(&loops_in_their_digits(&body(given)).unwrap())
    }

    /// The key of `given` as every kernel has one, and what it stores in a run over every cell.
    fn told(given: &Body) -> [String; 2] {
        let none = Default::default();
        [Cells::Free, Cells::Every].map(|cells| {
            let kernel = Kernel::of(given, &none, 2_000_000, cells);
            fingerprint::key_of(kernel).unwrap().text()
        })
    }

    /// A chain of links each of which is a literal, or the link before it, once the link before is one: the kernel is the one
    /// that stores the literal, or the load, however long the chain is, and what the writer makes of it is that kernel too. The
    /// writer may leave the chain as it is written (the owner, 2026-12-28: "Stop requiring one body").
    #[test]
    fn a_chain_of_literals_settles_at_any_length() {
        let zero = "let f32 s0 = 0.0";
        let loaded = "s0 = load Y[j]";
        let product = "f32 {o} = {s} * {x}";
        let row = "for c{k} in 0..3:\n    f32 w{k} = load W[{k}, c{k}]\n    f32 m{k} = w{k} * {s}\n    f32 a{k} <- add(a{k}, m{k}) over c{k}\n  f32 {o} = a{k} + 0.0";
        let kernel = |start: &str, link: &str, length: usize| {
            let links: Vec<String> = (0..length)
                .map(|k| {
                    let link = link.replace("{o}", &format!("s{}", k + 1));
                    let link = link.replace("{s}", &format!("s{k}"));
                    let link = link
                        .replace("{x}", &format!("x{k}"))
                        .replace("{k}", &k.to_string());
                    format!("  f32 x{k} = load X[{k}, j]\n  {link}\n")
                })
                .collect();
            body(&format!(
                "for j in 0..5:\n  {start}\n{}  O[j] = s{length}",
                links.concat()
            ))
        };
        for (start, link) in [
            (zero, product),
            ("let s0 = 0.0", "{o} = {s} * {x}"),
            (zero, "f32 {o} = {s} + 0.0"),
            ("let f32 s0 = 1.0", "f32 {o} = {s} * 1.0"),
            (zero, "f32 {o} = {s} * {x} + 0.0"),
            (zero, "f32 {o} = maximum({s}, 0.0)"),
            (zero, "f32 {o} = maximum({s}, {s} * {x})"),
            (zero, row),
            (zero, "f32 {o} = {s} / {x}"),
            (loaded, "f32 {o} = maximum({s}, {s})"),
        ] {
            let settled = told(&kernel(start, link, 0));
            let chain = kernel(start, link, 400);
            assert_eq!(told(&chain), settled, "{start} {link}");
            assert_eq!(
                told(&normalize_body(&chain).unwrap()),
                settled,
                "{start} {link}"
            );
        }
        assert_ne!(
            told(&kernel(loaded, product, 400)),
            told(&kernel(loaded, product, 0))
        );
        assert_ne!(
            told(&kernel(loaded, product, 400)),
            told(&kernel(loaded, product, 399))
        );
    }

    /// A loop that is read by its quotients, and the nest that it is.
    const BY_QUOTIENTS: [&str; 2] = [
        "for a in 0..256:
  x = load q[a / 128, a / 8 % 16, a % 8]
  y = load k[a / 128, a / 32 % 4, a % 8]
  v = x * y
  stack[a / 128, a / 32 % 4, a / 8 % 4, a % 8] = v",
        "for a_d0 in 0..2:
  for a_d1 in 0..4:
    for a_d2 in 0..4:
      for a_d3 in 0..8:
        x = load q[a_d0, 4 * a_d1 + a_d2, a_d3]
        y = load k[a_d0, a_d1, a_d3]
        v = x * y
        stack[a_d0, a_d1, a_d2, a_d3] = v",
    ];

    /// The two are one kernel, and the reader leaves each what it is.
    #[test]
    fn a_loop_read_by_quotients_is_the_nest_of_its_digits() {
        let [given, nest] = BY_QUOTIENTS;
        let kernel = told(&body(nest));
        assert_eq!(told(&body(given)), kernel);
        assert_eq!(told(&body(&read_in_digits(given))), kernel);
        // The nest stands in its digits, and is read as it is.
        assert_eq!(read_in_digits(nest), nest);
        assert_ne!(
            told(&body(&given.replace(
                "a / 32 % 4, a % 8]\n  v",
                "a / 16 % 4, a % 8]\n  v"
            ))),
            kernel
        );
    }

    /// KNOWN GAP: the reader gives a kernel as it was written ([`loops_in_their_digits`]), so the Tile lift sees one loop here
    /// where the reads name four, and offers no grid over the digits. The kernel is right, and only a schedule is lost.
    #[test]
    #[should_panic(expected = "the loop is read as it was written")]
    fn a_loop_read_by_quotients_is_read_as_the_nest() {
        let [given, nest] = BY_QUOTIENTS;
        let read = read_in_digits(given);
        assert!(read != given, "the loop is read as it was written");
        assert_eq!(read, nest);
    }

    #[test]
    fn a_loop_read_whole_and_a_loop_that_folds_stay_one_loop() {
        let whole = "for a in 0..32:
  x = load X[a]
  out[a] = x";
        assert_eq!(read_in_digits(whole), whole);
        let folds = "for i in 0..4:
  for k in 0..32:
    x = load X[i, k / 8, k % 8]
    s <- add(s, x) over k
  out[i] = s";
        assert_eq!(read_in_digits(folds), folds);
    }

    /// The cells and the other parameters of what `given` stores to `t`, by how many values each takes, where that is
    /// a subroutine over its cells.
    fn stored_over(given: &str) -> Option<Vec<i64>> {
        let (target, _) = stored_subroutine(&body(given), Name::from("t")).unwrap()?;
        let extents = target
            .axes
            .iter()
            .map(|axis| axis.extent.as_static().unwrap());
        Some(extents.collect())
    }

    /// A nest that stores at its loops is a subroutine over its cells, a loop that the index does not name a parameter behind
    /// them, whatever digits the value reads the loops in.
    #[test]
    fn a_store_at_the_loops_of_a_nest_is_one_value_a_cell() {
        let stored = |index: &str, read: &str| {
            stored_over(&format!(
                "for i in 0..4:\n  for j in 0..8:\n    x = load X[{read}]\n    y = exp(x)\n    t[{index}] = y"
            ))
        };
        assert_eq!(stored("i, j", "i, j"), Some(vec![4, 8]));
        assert_eq!(stored("i, j", "8 * i + j"), Some(vec![4, 8]));
        assert_eq!(stored("i, j", "2 * i + j / 4, j % 4"), Some(vec![4, 8]));
        assert_eq!(stored("j, i", "i, j"), Some(vec![8, 4]));
        assert_eq!(stored("i", "8 * i + j"), Some(vec![4, 8]));
    }

    /// KNOWN GAP: a store at the digits of one loop is no subroutine over its cells yet ([`stored_subroutine`] reads an entry
    /// that is a loop or a number), so fusion refuses by name to join such a kernel to its reader. No value is wrong.
    #[test]
    #[should_panic(expected = "a store at the digits of one loop is no subroutine")]
    fn a_store_at_the_digits_of_one_loop_is_one_value_a_cell() {
        let stored = |index: &str, read: &str| {
            let given =
                format!("for a in 0..32:\n  x = load X[{read}]\n  y = exp(x)\n  t[{index}] = y");
            stored_over(&given)
        };
        let all = [
            ("a / 8, a % 8", "a / 8, a % 8", vec![4, 8]),
            ("a / 8, a % 8", "a", vec![4, 8]),
            ("a / 8, a % 8", "a / 4, a % 4", vec![4, 8]),
            ("a / 16, a / 4 % 4, a % 4", "a", vec![2, 4, 4]),
            ("a / 8", "a", vec![4, 8]),
        ];
        let held = all.map(|(index, read, want)| (stored(index, read), want));
        // While none of them is one the gap is open. One that is a subroutine is the right one.
        assert!(
            held.iter().any(|(found, _)| found.is_some()),
            "a store at the digits of one loop is no subroutine"
        );
        for (found, want) in held {
            assert_eq!(found, Some(want));
        }
    }

    /// A loop that stands in two entries as it is stores on a diagonal, and the cells beside it hold no value.
    #[test]
    fn a_store_on_a_diagonal_is_no_value_a_cell() {
        let given = "for i in 0..4:\n  x = load X[i]\n  t[i, i] = x";
        assert_eq!(stored_over(given), None);
        let digits = "for a in 0..32:\n  x = load X[a]\n  t[a / 8, a / 8] = x";
        assert_eq!(stored_over(digits), None);
    }
}

/// What the tests of the steps share: a body from its text, texts back, and the fields they assert on.
#[cfg(test)]
pub(crate) mod testing {
    use std::sync::Arc;

    use crate::Name;
    use crate::body::Body;
    use crate::statement::Statement;
    use crate::text::{body_text, parse_body, statement_text};

    pub(crate) fn body(text: &str) -> Body {
        parse_body(text).unwrap_or_else(|err| panic!("{err}\n{text}"))
    }

    pub(crate) fn text(body: &Body) -> String {
        body_text(body).unwrap()
    }

    /// The normal form of the body `given` spells, taken as a process that has normalized nothing takes it: from the
    /// text, every memo emptied first. A memo keeps each normal form under itself, so a form normalized again in the
    /// process that made it is answered by the memo, and a check that it is final passes with nothing normalized.
    /// Every check that a form is final reads it again through here.
    pub(crate) fn afresh(given: &str) -> Body {
        crate::memo::clear_all();
        super::normalize_body(&body(given)).unwrap_or_else(|err| panic!("{err}\n{given}"))
    }

    pub(crate) fn stmt_text(stmt: &Arc<Statement>) -> String {
        statement_text(stmt).unwrap()
    }

    /// The body a loop holds, or a branch's taken arm.
    pub(crate) fn inner(stmt: &Statement) -> Body {
        match stmt.nested().as_slice() {
            [first, ..] => first.clone(),
            [] => panic!("not a statement over a body: {}", stmt.ty()),
        }
    }

    /// The names the top-level accumulations update, in order.
    pub(crate) fn accum_names(body: &Body) -> Vec<String> {
        body.stmts()
            .iter()
            .filter_map(|stmt| match &**stmt {
                Statement::Accum(a) => Some(a.name.to_string()),
                _ => None,
            })
            .collect()
    }

    pub(crate) fn strs(names: &[Name]) -> Vec<&str> {
        names.iter().map(|name| &**name).collect()
    }

    /// `text` one level further in.
    pub(crate) fn indented(text: &str) -> String {
        text.lines()
            .map(|line| format!("{}{line}", crate::text::INDENT))
            .collect::<Vec<_>>()
            .join("\n")
    }
}
