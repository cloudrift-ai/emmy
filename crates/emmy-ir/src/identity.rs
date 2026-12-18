//! A body's identity: the digest of its value-numbered scope tree, with every external buffer keyed by its type and
//! its use instead of its spelling, and the roles its buffers fill.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use crate::body::{Body, MemoKey, Subroutine};
use crate::elementwise::Operation;
use crate::expr::{ExprClass, Expression};
use crate::memo::{BODY_MEMO_WEIGHT, Memo};
use crate::normalize::canonical::affine_terms;
use crate::normalize::nests::operations_over_shared_loops;
use crate::normalize::operations;
use crate::numbering::{Chains, digest};
use crate::statement::{Accum, Assign, Statement};
use crate::{Name, Result};

/// What an identity was computed under: the clustered reading or the exact one, and each buffer's color.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct IdentityKey {
    pub cluster: bool,
    pub colors: Option<Vec<(Name, String)>>,
}

/// A body's identity material: its key and the external buffers in canonical rank order (`arguments[i]` fills role
/// `i`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Identity {
    pub key: String,
    pub arguments: Vec<Name>,
}

/// Replace each statement's operation with its compute-unit cluster representative. The result is digest material
/// and must not be executed.
fn canonicalize_op_clusters(body: &Body) -> Body {
    body.map_stmts(&mut |stmt| {
        let mut represent = |op: Operation| op.info().cluster.unwrap_or(op);
        Some(match &**stmt {
            // A value's operations are the clusters they run on; which operation of a cluster is not its business.
            Statement::Assign(a) => {
                let value = clustered(&a.value, &mut represent);
                if Arc::ptr_eq(&value.0, &a.value.0) {
                    stmt.clone()
                } else {
                    Arc::new(Statement::Assign(Assign { value, ..a.clone() }))
                }
            }
            Statement::Accum(a) => {
                let value = clustered(&a.value, &mut represent);
                let op = a.op.cluster_representative();
                if Arc::ptr_eq(&value.0, &a.value.0) && op == a.op {
                    stmt.clone()
                } else {
                    Arc::new(Statement::Accum(Accum {
                        value,
                        op,
                        ..a.clone()
                    }))
                }
            }
            // A call's operations are its subroutine's: the clustered subroutine is another content, which the
            // normal form names.
            Statement::Call(call) => call.map_subroutines(stmt, &mut |target| {
                let body = canonicalize_op_clusters(&target.body);
                if body.ptr_eq(&target.body) {
                    return target.clone();
                }
                Subroutine::new(
                    target.name,
                    target.axes.clone(),
                    body,
                    target.result,
                    target.seed.clone(),
                )
                .expect("a clustered subroutine reads and defines what it did")
            }),
            other => match other.op() {
                Some(op) => {
                    let representative = op.cluster_representative();
                    if representative != *op {
                        Arc::new(other.with_op(representative))
                    } else {
                        stmt.clone()
                    }
                }
                None => stmt.clone(),
            },
        })
    })
}

/// `value` with every operation its cluster representative, and every sum a chain of the representative over its
/// operands alone: a sum is FMA-class work, and which coefficients, signs or offset it carries is not the cluster's
/// business.
fn clustered(value: &Expression, represent: &mut dyn FnMut(Operation) -> Operation) -> Expression {
    let value = value.map_children(&mut |child| clustered(child, represent));
    let Some((op, args)) = value.operation() else {
        return value;
    };
    // The children are clustered already: a sum's terms are what the walk through its affine nodes finds.
    if op.info().affine.is_some() {
        let terms = affine_terms(&value, ExprClass::Value).terms;
        if terms.len() != 1 || terms[0].1 != value {
            let mut operands = terms.into_iter().map(|(_, term)| term);
            let Some(first) = operands.next() else {
                return value;
            };
            let add = represent(Operation::Add);
            return operands.fold(first, |sum, term| Expression::apply(add, vec![sum, term]));
        }
    }
    let new = represent(op);
    if new == op {
        value
    } else {
        Expression::apply(new, args.to_vec())
    }
}

/// The identities of the normal forms met in this process, per coloring: a cut's arms lower the same pieces again and
/// again. An entry weighs the statements of the body it keys.
pub fn identities() -> &'static Memo<(MemoKey, IdentityKey), Identity> {
    static MEMO: OnceLock<Memo<(MemoKey, IdentityKey), Identity>> = OnceLock::new();
    MEMO.get_or_init(|| Memo::weighted(BODY_MEMO_WEIGHT, |key, _| key.0.0.statement_count() as u64))
}

/// Key the normal form of `body`, optionally with operations collapsed to compute-unit clusters. `colors` types
/// each external buffer, so differently typed roles never share a rank.
pub fn canonicalize_identity(
    body: &Body,
    cluster: bool,
    colors: Option<&HashMap<Name, String>>,
) -> Result<Identity> {
    let mut stmts = operations_over_shared_loops(body)?;
    if cluster {
        stmts = operations(&canonicalize_op_clusters(&stmts))?;
    }
    let colors_key = colors.map(|c| {
        let mut sorted: Vec<(Name, String)> = c.iter().map(|(k, v)| (*k, v.clone())).collect();
        sorted.sort();
        sorted
    });
    let key = IdentityKey {
        cluster,
        colors: colors_key,
    };
    identities().get_or_try_insert(&(MemoKey(stmts.clone()), key), || {
        // The exact identity is one up to the association of a sum; the clustered one spells every FMA-class tree
        // as a chain of one representative, whose shape says which operand each term was.
        let (tree, arguments) = digest(
            &stmts,
            colors,
            if cluster { Chains::Kept } else { Chains::Flat },
        );
        Ok(Identity {
            key: tree.hex(),
            arguments,
        })
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    fn identity_key(given: &Body, cluster: bool) -> String {
        canonicalize_identity(given, cluster, None).unwrap().key
    }

    /// The exact identity of the body `source` spells.
    fn key(source: &str) -> String {
        identity_key(&body(source), false)
    }

    /// The identity with operations collapsed to their compute-unit clusters.
    fn clustered_key(source: &str) -> String {
        identity_key(&body(source), true)
    }

    /// The text of the normal form of the body `source` spells.
    fn normal(source: &str) -> String {
        text(&normalize_body(&body(source)).unwrap())
    }

    /// The text of one loop over `blocks`, each of which may span several lines.
    fn looped<S: AsRef<str>>(axis: &str, extent: usize, blocks: &[S]) -> String {
        let lines: Vec<&str> = blocks.iter().map(AsRef::as_ref).collect();
        format!(
            "for {axis} in 0..{extent}:\n{}",
            indented(&lines.join("\n"))
        )
    }

    /// Every order of `items`.
    /// A tiny multiply-and-write body over the buffers named.
    fn matmul(input_x: &str, input_y: &str, output: &str) -> String {
        format!(
            "
      for a in 0..4:
        x = load {input_x}[a]
        y = load {input_y}[a]
        z = multiply(x, y)
        {output}[a] = z
            "
        )
    }

    /// One pointwise kernel with an authored load order over row and column arguments.
    fn pointwise(inputs: &[(&str, &str, &str)], op: &str, args: &[&str]) -> String {
        let mut lines: Vec<String> = inputs
            .iter()
            .map(|(value, buffer, index)| format!("{value} = load {buffer}[{index}]"))
            .collect();
        lines.push(format!("result = {op}({})", args.join(", ")));
        lines.push("output[row, column] = result".into());
        looped("row", 4, &[looped("column", 4, &lines)])
    }

    /// One operation over two loaded operands.
    fn binary(op: &str, (left, right): (&str, &str)) -> String {
        format!(
            "
      for a in 0..4:
        x = load X[a]
        y = load Y[a]
        z = {op}({left}, {right})
        O[a] = z
            "
        )
    }

    #[test]
    fn equivalent_affine_indices_and_repeated_loads_have_one_exact_identity() {
        let mut keys = HashSet::new();
        let mut normals = HashSet::new();
        for (i, j) in [("i", "j"), ("z", "q")] {
            let forms = [
                format!("{i} + 2 * {j} + 3"),
                format!("3 + {j} + ({i} + {j})"),
                format!("3 * ({i} + {j} + 1) - (2 * {i} + {j})"),
            ];
            for first in &forms {
                for second in &forms {
                    let source = format!(
                        "
            for {i} in 0..4:
              for {j} in 0..4:
                a = load x[{first}]
                b = load x[{second}]
                left = exp(a)
                right = exp(b)
                sum = add(right, left)
                out[{i}, {j}] = sum
                        "
                    );
                    keys.insert(key(&source));
                    normals.insert(normal(&source));
                }
            }
        }
        assert_eq!(keys.len(), 1);
        assert_eq!(normals.len(), 1);
        let only = normals.into_iter().next().unwrap();
        let lines: Vec<&str> = only.lines().map(str::trim).collect();
        let loads = lines
            .iter()
            .filter(|line| line.contains(" = load "))
            .count();
        let computed = lines
            .iter()
            .filter(|line| {
                !line.starts_with("for ") && !line.contains(" = load ") && !line.starts_with("out[")
            })
            .count();
        assert_eq!(loads, 1, "{only}");
        assert_eq!(computed, 2, "{only}"); // the exponential, and twice it
        assert_eq!(normal(&only), only);
    }

    #[test]
    fn renamed_buffers_share_a_clustered_identity_when_two_loads_tie() {
        // Two loads of one buffer at two coordinates feed two accumulations the clustered reading cannot tell apart,
        // so the sides of their products tie on rank and the normal form orders them by the names the buffers'
        // spellings gave the loads. The digest numbers a commutative node's sides in content order, so the identity
        // is the same whatever the buffers are called.
        let template = "
      for k in 0..3:
        for c in 0..8:
          for k_s1 in 0..16:
            wv_s2 = load {m}[(c + 4) % 8, k_s1]
            xv_s1 = load {i}[k, k_s1]
            wv_s1 = load {m}[c, k_s1]
            sum_s2 <- add(sum_s2, xv_s1 * wv_s2) over k_s1
            sum_s1 <- add(sum_s1, xv_s1 * wv_s1) over k_s1
          v = sum_s1 + sum_s2
          {o}[k, c] = v
        ";
        let spelled = |m: &str, i: &str, o: &str| {
            template
                .replace("{m}", m)
                .replace("{i}", i)
                .replace("{o}", o)
        };
        let (a, b) = (
            spelled("weight", "x", "out"),
            spelled("matrix", "input", "output"),
        );
        assert_eq!(key(&a), key(&b));
        assert_eq!(clustered_key(&a), clustered_key(&b));
    }

    #[test]
    fn renamed_buffers_share_an_identity_but_not_a_normal_form() {
        let a = matmul("X", "Y", "O");
        let b = matmul("foo", "bar", "baz");
        assert_ne!(normal(&a), normal(&b));
        assert_eq!(clustered_key(&a), clustered_key(&b));
    }

    #[test]
    fn swapped_commutative_arguments_share_a_normal_form_and_an_identity() {
        let xy = "
      for a in 0..4:
        lx = load X[a]
        ly = load Y[a]
        z = add(lx, ly)
        O[a] = z
            ";
        let yx = "
      for a in 0..4:
        ly = load Y[a]
        lx = load X[a]
        z = add(ly, lx)
        O[a] = z
            ";
        assert_eq!(normal(xy), normal(yx));
        assert_eq!(clustered_key(xy), clustered_key(yx));
    }

    /// A Q·K-style product has one identity whether the trace encounters Q or K first.
    #[test]
    fn a_product_keys_alike_whichever_operand_and_load_comes_first() {
        let query_first = pointwise(
            &[
                ("query", "query_buffer", "row"),
                ("key", "key_buffer", "column"),
            ],
            "multiply",
            &["query", "key"],
        );
        let key_first = pointwise(
            &[
                ("renamed_key", "renamed_key_buffer", "column"),
                ("renamed_query", "renamed_query_buffer", "row"),
            ],
            "multiply",
            &["renamed_key", "renamed_query"],
        );
        assert_eq!(key(&query_first), key(&key_first));
    }

    #[test]
    fn every_valid_order_of_independent_operations_has_one_identity() {
        let load = "input = load input_buffer[element]";
        let absolute = "absolute = abs(input)";
        let negated = "negated = negative(input)";
        let combine = "result = add(absolute, negated)";
        let write = "output[element] = result";
        let at = |order: &[&str], line: &str| order.iter().position(|here| *here == line).unwrap();
        let valid: Vec<Vec<&str>> = permutations(&[load, absolute, negated, combine])
            .into_iter()
            .filter(|order| {
                at(order, load) < at(order, absolute)
                    && at(order, absolute) < at(order, combine)
                    && at(order, load) < at(order, negated)
                    && at(order, negated) < at(order, combine)
            })
            .collect();
        let bodies: Vec<String> = valid
            .iter()
            .map(|order| looped("element", 4, &[&order[..], &[write]].concat()))
            .collect();
        assert_eq!(valid.len(), 2);
        assert_eq!(
            bodies
                .iter()
                .map(|given| normal(given))
                .collect::<HashSet<_>>()
                .len(),
            1
        );
        assert_eq!(
            bodies
                .iter()
                .map(|given| key(given))
                .collect::<HashSet<_>>()
                .len(),
            1
        );
    }

    /// Argument roles, not same-shaped loads or their names, fix the canonical buffer order.
    #[test]
    fn permuted_same_shape_arguments_share_an_identity() {
        let entries = [("x", "X", "row"), ("y", "Y", "row"), ("z", "Z", "row")];
        let keys: HashSet<String> = permutations(&entries)
            .iter()
            .map(|order| key(&pointwise(order, "where", &["x", "y", "z"])))
            .collect();
        assert_eq!(keys.len(), 1);
    }

    /// Five buffers that look alike one by one, two of them a pair and three a ring: which is which is read off the
    /// body, whatever the buffers are called.
    #[test]
    fn tied_buffers_that_are_not_interchangeable_have_one_identity_under_every_naming() {
        let names = ["A", "B", "C", "D", "E"];
        let keys: HashSet<String> = permutations(&names)
            .iter()
            .map(|n| {
                let loads: String = n.iter().map(|b| format!("  {} = load {b}[i]\n", b.to_lowercase())).collect();
                let [a, b, c, d, e] = [0, 1, 2, 3, 4].map(|at| n[at].to_lowercase());
                key(&format!(
                    "for i in 0..8:\n{loads}  t0 = {a} / {b}\n  t1 = {b} / {a}\n  t2 = {c} / {d}\n  t3 = {d} / {e}\n  \
                     t4 = {e} / {c}\n  r = t0 + t1 + t2 + t3 + t4\n  O[i] = r"
                ))
            })
            .collect();
        assert_eq!(keys.len(), 1);
    }

    /// How many identities a kernel has as its buffers are named in `rounds` other ways. The kernel stores the sum of
    /// one term for each pair of `pairs`, the two buffers of the pair under `op`.
    fn identities_under_renaming(pairs: &[(usize, usize)], op: char, rounds: usize) -> usize {
        let buffers = pairs.iter().map(|(a, b)| a.max(b) + 1).max().unwrap_or(0);
        let mut names: Vec<String> = (0..buffers).map(|at| format!("B{at:02}")).collect();
        let (mut keys, mut state) = (HashSet::new(), 7usize);
        for _ in 0..rounds {
            let loads: String = (0..buffers)
                .map(|at| format!("  v{at} = load {}[i]\n", names[at]))
                .collect();
            let terms: String = (pairs.iter().enumerate())
                .map(|(at, (a, b))| format!("  t{at} = v{a} {op} v{b}\n"))
                .collect();
            let sum: Vec<String> = (0..pairs.len()).map(|at| format!("t{at}")).collect();
            keys.insert(key(&format!(
                "for i in 0..8:\n{loads}{terms}  r = {}\n  O[i] = r",
                sum.join(" + ")
            )));
            for at in (1..names.len()).rev() {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                names.swap(at, (state >> 33) % (at + 1));
            }
        }
        keys.len()
    }

    /// Seven buffers tied one by one, three a triangle of products and four a square.
    #[test]
    fn a_triangle_and_a_square_of_tied_buffers_have_one_identity_under_every_naming() {
        let pairs = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 6), (6, 3)];
        assert_eq!(identities_under_renaming(&pairs, '*', 60), 1);
    }

    /// Pairs that are swapped only two buffers at a time: no swap of two buffers leaves the body as it is.
    #[test]
    fn a_sum_of_quotients_of_pairs_has_one_identity_under_every_naming() {
        let pairs = [(0, 1), (2, 3), (4, 5), (6, 7)];
        assert_eq!(identities_under_renaming(&pairs, '/', 40), 1);
    }

    /// Thirty-two buffers, each multiplied with six others: sixteen as the squares of a four by four board, where two
    /// of one row or column are multiplied, and sixteen as a board whose rows and columns wrap around, where two a
    /// step apart along a row, a column or the diagonal are. Fixing one buffer tells the others apart alike on both
    /// boards, so only trying each tied buffer next tells the boards apart.
    #[test]
    #[ignore = "about a minute: the tie step tries each of thirty-two buffers"]
    fn two_boards_of_tied_buffers_have_one_identity_under_every_naming() {
        let cells: Vec<(usize, usize)> = (0..16).map(|at| (at / 4, at % 4)).collect();
        let board = |near: &dyn Fn((usize, usize), (usize, usize)) -> bool,
                     from: usize|
         -> Vec<(usize, usize)> {
            let pairs = (0..16).flat_map(|a| (a + 1..16).map(move |b| (a, b)));
            pairs
                .filter(|(a, b)| near(cells[*a], cells[*b]))
                .map(|(a, b)| (from + a, from + b))
                .collect()
        };
        let lines = board(&|a, b| a.0 == b.0 || a.1 == b.1, 0);
        let steps = [(1, 0), (3, 0), (0, 1), (0, 3), (1, 1), (3, 3)];
        let wrapped = board(
            &|a, b| steps.contains(&((a.0 + 4 - b.0) % 4, (a.1 + 4 - b.1) % 4)),
            16,
        );
        assert_eq!((lines.len(), wrapped.len()), (48, 48));
        assert_eq!(
            identities_under_renaming(&[lines, wrapped].concat(), '*', 4),
            1
        );
    }

    /// The two boards of [`two_boards_of_tied_buffers_have_one_identity_under_every_naming`], each alone and both.
    fn boards() -> [Vec<(usize, usize)>; 2] {
        let cells: Vec<(usize, usize)> = (0..16).map(|at| (at / 4, at % 4)).collect();
        let board = |near: &dyn Fn((usize, usize), (usize, usize)) -> bool| -> Vec<(usize, usize)> {
            let pairs = (0..16).flat_map(|a| (a + 1..16).map(move |b| (a, b)));
            pairs.filter(|(a, b)| near(cells[*a], cells[*b])).collect()
        };
        let steps = [(1, 0), (3, 0), (0, 1), (0, 3), (1, 1), (3, 3)];
        [
            board(&|a, b| a.0 == b.0 || a.1 == b.1),
            board(&|a, b| steps.contains(&((a.0 + 4 - b.0) % 4, (a.1 + 4 - b.1) % 4))),
        ]
    }

    fn products(pairs: &[(usize, usize)]) -> Body {
        let buffers = pairs.iter().map(|(a, b)| a.max(b) + 1).max().unwrap_or(0);
        let loads: String = (0..buffers)
            .map(|at| format!("  v{at} = load B{at:02}[i]\n"))
            .collect();
        let terms: String = (pairs.iter().enumerate())
            .map(|(at, (a, b))| format!("  t{at} = v{a} * v{b}\n"))
            .collect();
        let sum: Vec<String> = (0..pairs.len()).map(|at| format!("t{at}")).collect();
        body(&format!(
            "for i in 0..8:\n{loads}{terms}  r = {}\n  O[i] = r",
            sum.join(" + ")
        ))
    }

    /// What each step of a comparison from coarse to fine tells of two kernels no step but the last tells apart.
    #[test]
    #[ignore = "a measurement: prints"]
    fn coarse_to_fine_on_two_boards() {
        use crate::numbering::digest::coarse::levels;
        let [lines, wrapped] = boards();
        let both: Vec<(usize, usize)> = lines
            .iter()
            .copied()
            .chain(wrapped.iter().map(|(a, b)| (a + 16, b + 16)))
            .collect();
        for (name, pairs) in [
            ("rows and columns", &lines),
            ("wrapped", &wrapped),
            ("both", &both),
        ] {
            let found = levels(&operations_over_shared_loops(&products(pairs)).unwrap());
            println!(
                "{name}: alike {} by use {} ordered {} | tied {:?} orders {} | seconds {:.4} {:.4} {:.4}",
                &found.alike.hex()[..8],
                &found.by_use.hex()[..8],
                &found.ordered.hex()[..8],
                found.tied,
                found.orders,
                found.seconds[0],
                found.seconds[1],
                found.seconds[2]
            );
        }
    }

    /// The same over every kernel text of the folder `EMMY_KERNEL_TEXTS`.
    #[test]
    #[ignore = "a measurement: prints"]
    fn coarse_to_fine_on_stored_kernels() {
        use crate::numbering::digest::coarse::levels;
        use std::collections::HashMap;
        let folder = std::env::var("EMMY_KERNEL_TEXTS").unwrap();
        let mut files: Vec<_> = std::fs::read_dir(folder)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        files.sort();
        let mut found = Vec::new();
        for file in &files {
            let kernel = body(&std::fs::read_to_string(file).unwrap());
            found.push(levels(&operations_over_shared_loops(&kernel).unwrap()));
        }
        let distinct = |of: &dyn Fn(&crate::numbering::digest::coarse::Levels) -> String| {
            found.iter().map(of).collect::<HashSet<String>>().len()
        };
        println!("kernels {}", found.len());
        println!(
            "distinct: alike {} | by use {} | ordered {}",
            distinct(&|l| l.alike.hex()),
            distinct(&|l| l.by_use.hex()),
            distinct(&|l| l.ordered.hex())
        );
        for (name, of) in [("alike", 0), ("by use", 1)] {
            let mut classes: HashMap<String, HashSet<String>> = HashMap::new();
            for l in &found {
                let coarse = if of == 0 {
                    l.alike.hex()
                } else {
                    l.by_use.hex()
                };
                classes.entry(coarse).or_default().insert(l.ordered.hex());
            }
            let mixed = classes.values().filter(|held| held.len() > 1).count();
            let most = classes.values().map(HashSet::len).max().unwrap_or(0);
            println!(
                "{name}: classes that hold more than one ordered kernel {mixed}, the most in one {most}"
            );
        }
        let seconds = |at: usize| found.iter().map(|l| l.seconds[at]).sum::<f64>();
        println!(
            "seconds: alike {:.1} | by use {:.1} | ordered {:.1}",
            seconds(0),
            seconds(1),
            seconds(2)
        );
        let tied: Vec<_> = found.iter().filter(|l| !l.tied.is_empty()).collect();
        let free: Vec<_> = found.iter().filter(|l| l.tied.is_empty()).collect();
        println!(
            "no buffer tied after use: {} kernels, ordered seconds {:.1}; some tied: {} kernels, ordered seconds {:.1}",
            free.len(),
            free.iter().map(|l| l.seconds[2]).sum::<f64>(),
            tied.len(),
            tied.iter().map(|l| l.seconds[2]).sum::<f64>()
        );
        let mut sizes: HashMap<usize, usize> = HashMap::new();
        tied.iter()
            .flat_map(|l| &l.tied)
            .for_each(|size| *sizes.entry(*size).or_default() += 1);
        let mut sizes: Vec<_> = sizes.into_iter().collect();
        sizes.sort();
        println!("tied groups by size (size, groups): {sizes:?}");
        let mut orders: Vec<usize> = found.iter().map(|l| l.orders).collect();
        orders.sort();
        let count =
            |from: usize, to: usize| orders.iter().filter(|n| **n >= from && **n <= to).count();
        println!(
            "full orders numbered per kernel: one {} | 2 to 4 {} | 5 to 16 {} | 17 to 100 {} | more {} | most {}",
            count(1, 1),
            count(2, 4),
            count(5, 16),
            count(17, 100),
            count(101, usize::MAX),
            orders.last().unwrap()
        );
        let mut slow: Vec<_> = found
            .iter()
            .zip(&files)
            .map(|(l, file)| {
                (
                    l.seconds[2],
                    l.orders,
                    l.tied.clone(),
                    file.file_name().unwrap().to_owned(),
                )
            })
            .collect();
        slow.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (seconds, orders, tied, file) in slow.iter().take(5) {
            println!("  slowest: {seconds:.1} s, {orders} orders, tied {tied:?}, {file:?}");
        }
    }

    /// Use roles tell equal producers apart without relying on which duplicate came first.
    #[test]
    fn reordered_duplicate_producers_share_an_identity() {
        let load = "input = load input_buffer[element]";
        let first = "first = abs(input)";
        let second = "second = abs(input)";
        let tail = [
            "exponential = exp(first)",
            "logarithm = log(second)",
            "result = subtract(exponential, logarithm)",
            "output[element] = result",
        ];
        assert_eq!(
            key(&looped(
                "element",
                4,
                &[&[load, first, second][..], &tail[..]].concat()
            )),
            key(&looped(
                "element",
                4,
                &[&[load, second, first][..], &tail[..]].concat()
            )),
        );
    }

    /// An unrelated write does not pin a pure definition to one side of it.
    #[test]
    fn pure_work_moved_across_an_unrelated_write_keeps_its_identity() {
        let load = "x = load X[element]";
        let absolute = "absolute = abs(x)";
        let exponential = "exponential = exp(x)";
        let write_a = "A[element] = absolute";
        let write_b = "B[element] = exponential";
        let one = looped(
            "element",
            4,
            &[load, absolute, write_a, exponential, write_b],
        );
        let two = looped(
            "element",
            4,
            &[load, absolute, exponential, write_a, write_b],
        );
        assert_eq!(key(&one), key(&two));
    }

    /// Buffer role discovery cannot invent aliases among unrelated chains.
    #[test]
    fn reordered_independent_read_write_chains_share_an_identity() {
        let chain_one = ["scalar = load Scalar[]", "Vector[element] = scalar"];
        let chain_two = [
            "element_value = load Input[element]",
            "ScalarOutput[] = element_value",
        ];
        assert_eq!(
            key(&looped("element", 4, &[chain_one, chain_two].concat())),
            key(&looped("element", 4, &[chain_two, chain_one].concat())),
        );
    }

    /// Writes to distinct buffers are dependency-independent effects.
    #[test]
    fn reordered_writes_to_distinct_buffers_share_an_identity() {
        let prefix = [
            "x = load X[element]",
            "absolute = abs(x)",
            "exponential = exp(x)",
        ];
        let write_a = "A[element] = absolute";
        let write_b = "B[element] = exponential";
        assert_eq!(
            key(&looped(
                "element",
                4,
                &[&prefix[..], &[write_a, write_b]].concat()
            )),
            key(&looped(
                "element",
                4,
                &[&prefix[..], &[write_b, write_a]].concat()
            )),
        );
    }

    /// Updates of distinct reduction states have no ordering edge.
    #[test]
    fn reordered_updates_of_distinct_accumulators_share_an_identity() {
        let loads = ["x = load X[reduce]", "y = load Y[reduce]"];
        let accum_x = "sum_x <- add(sum_x, x) over reduce";
        let accum_y = "sum_y <- add(sum_y, y) over reduce";
        let writes = "A[] = sum_x\nB[] = sum_y";
        let one = looped("reduce", 4, &[&loads[..], &[accum_x, accum_y]].concat()) + "\n" + writes;
        let two = looped("reduce", 4, &[&loads[..], &[accum_y, accum_x]].concat()) + "\n" + writes;
        assert_eq!(key(&one), key(&two));
    }

    /// Reduction-axis metadata is set-like, not an authored-order constraint.
    #[test]
    fn reduction_axes_are_a_set_but_which_axes_reduce_is_identity() {
        let make = |axes: &str| {
            format!(
                "
        for row in 0..4:
          for column in 0..4:
            x = load X[row, column]
            total <- add(total, x) over {axes}
        O[] = total
                "
            )
        };
        let per_row = "
      for row in 0..4:
        for column in 0..4:
          x = load X[row, column]
          total <- add(total, x) over column
        O[row] = total
            ";
        assert_eq!(key(&make("row, column")), key(&make("column, row")));
        assert_ne!(key(&make("row, column")), key(per_row));
    }

    /// Axis spelling cannot decide a loop order when scalar output geometry does not.
    #[test]
    fn ambiguous_free_axes_key_alike_whatever_their_spelling() {
        let make = |outer: &str, inner: &str| {
            format!(
                "
        for {outer} in 0..2:
          for {inner} in 0..3:
            x = load X[{outer}, {inner}]
            O[] = x
                "
            )
        };
        assert_eq!(normal(&make("z", "a")), normal(&make("a", "z")));
        assert_eq!(key(&make("z", "a")), key(&make("a", "z")));
    }

    /// A composed batch coordinate stays outside matrix rows and columns after alpha-renaming.
    #[test]
    fn a_batch_axis_stays_outside_the_output_rows_and_columns() {
        let make = |[batch, row, column]: [&str; 3], order: [usize; 3]| {
            let index = format!("{batch} // 3, {batch} % 3, {row}, {column}");
            let axes = [(batch, 6), (row, 128), (column, 128)];
            order.iter().rev().fold(
                format!("x = load X[{index}]\nO[{index}] = x"),
                |inner, &position| {
                    let (axis, extent) = axes[position];
                    looped(axis, extent, &[inner])
                },
            )
        };
        let first = normal(&make(["batch", "row", "column"], [0, 1, 2]));
        let second = normal(&make(["b", "m", "n"], [2, 0, 1]));
        assert_eq!(first, second);
        // The three loops nest in that order: each header one level deeper, the batch outermost.
        let headers: Vec<&str> = first.lines().take(3).collect();
        let depths: Vec<usize> = headers
            .iter()
            .map(|header| header.find("for ").unwrap())
            .collect();
        let extents: Vec<&str> = headers
            .iter()
            .map(|header| header.split(" in ").nth(1).unwrap())
            .collect();
        assert_eq!(depths, [0, 2, 4], "{first}");
        assert_eq!(extents, ["0..6:", "0..128:", "0..128:"], "{first}");
    }

    /// Axis and parent provenance names cannot choose the order of otherwise ambiguous loops.
    #[test]
    fn axis_and_parent_names_do_not_order_ambiguous_windowed_loops() {
        let make = |[first, second]: [&str; 2], [a, b]: [&str; 2], reverse: bool| {
            let loops = [
                format!("for {first} in 0..4 window(parent={a} in 0..8):"),
                format!("for {second} in 0..4 window(parent={b} in 0..8, partition=true):"),
            ];
            let (outer, inner) = if reverse {
                (&loops[1], &loops[0])
            } else {
                (&loops[0], &loops[1])
            };
            format!("{outer}\n  {inner}\n    x = load X[]\n    O[] = x")
        };
        assert_eq!(
            key(&make(["outer", "inner"], ["source_a", "source_b"], false)),
            key(&make(
                ["renamed_outer", "renamed_inner"],
                ["renamed_a", "renamed_b"],
                true
            )),
        );
    }

    /// The key includes codegen-relevant fields excluded from equality.
    #[test]
    fn axis_windows_key_apart_though_the_bodies_compare_equal() {
        let make = |window: &str| {
            body(&format!(
                "
        for element in 0..4 window({window}):
          x = load X[element]
          O[element] = x
                "
            ))
        };
        let first = make("parent=source in 0..8");
        let second = make("parent=other_source in 0..8, partition=true");
        assert_eq!(first, second);
        assert_ne!(identity_key(&first, false), identity_key(&second, false));
    }

    /// A body that stores nothing gives every value it computes: one that reads a fold is not the fold alone, and
    /// which buffer it reads beside the fold tells two of them apart.
    #[test]
    fn a_body_that_stores_nothing_is_keyed_by_every_value_it_computes() {
        let fold = "
        for m in 0..8:
          for k in 0..16:
            x = load X[m, k]
            s <- add(s, x) over k
        ";
        let scaled = |buffer: &str| {
            format!(
                "
        for m in 0..8:
          for k in 0..16:
            x = load X[m, k]
            s <- add(s, x) over k
          w = load {buffer}[m]
          v = w * s
                "
            )
        };
        assert_ne!(key(fold), key(&scaled("W")));
        assert_ne!(key(&scaled("W")), key(&scaled("X")));
        assert_eq!(key(&scaled("W")), key(&scaled("Z")));
    }

    /// An expected size guides tuning but does not change the kernel's structural identity.
    #[test]
    fn a_symbolic_size_hint_does_not_change_the_identity() {
        let make = |hint: usize| {
            format!(
                "
        for element in 0..size~{hint}:
          x = load X[element]
          O[element] = x
                "
            )
        };
        assert_eq!(key(&make(32)), key(&make(64)));
    }

    /// A load's type is its buffer's fact, which the buffer's role holds: a kernel whose loads say their types is
    /// the kernel whose loads do not, in its own body and in a subroutine it calls, and the subroutine keeps its
    /// name.
    #[test]
    fn the_type_a_load_says_changes_neither_the_identity_nor_a_subroutines_name() {
        let make = |dtype: &str| {
            format!(
                "
        sub row(r in 0..4) -> s:
          for k in 0..8:
            {dtype}x = load X[r, k]
            s <- add(s, x) over k
        for column in 0..2:
          for element in 0..4:
            {dtype}w = load W[column, element]
            total = call row[X](element)
            y = w * total
            O[column, element] = y
                "
            )
        };
        let (typed, untyped) = (normal(&make("f16 ")), normal(&make("")));
        assert_eq!(key(&typed), key(&untyped));
        assert_eq!(typed.replace("f16 ", ""), untyped);
        assert!(typed.contains("f16 in0 = load") && untyped.starts_with("sub s_"));
    }

    /// Every axis reference follows its binder through conditions and reduction metadata.
    #[test]
    fn renamed_condition_and_reduction_axes_share_an_identity() {
        let make = |element: &str, reduce: &str, predicate: &str, value: &str, total: &str| {
            format!(
                "
        for {element} in 0..4:
          {predicate} = load Mask[{element}]
          for {reduce} in 0..4:
            {value} = load X[{element}, {reduce}]
            {total} <- add({total}, {value}) over {reduce}
          if {predicate}:
            O[{element}] = {total}
                "
            )
        };
        assert_eq!(
            key(&make("row", "k", "predicate", "value", "total")),
            key(&make(
                "renamed_row",
                "renamed_k",
                "renamed_predicate",
                "renamed_value",
                "renamed_total"
            )),
        );
    }

    /// Several exported states are allocated in body order, never by the order of their source names.
    #[test]
    fn renamed_exported_accumulators_share_an_identity() {
        let make = |total: &str, maximum: &str| {
            format!(
                "
        for reduce in 0..4:
          x = load X[reduce]
          y = load Y[reduce]
          absolute = abs(x)
          exponential = exp(y)
          {total} <- add({total}, absolute) over reduce
          {maximum} <- maximum({maximum}, exponential) over reduce
        Sum[] = {total}
        Max[] = {maximum}
                "
            )
        };
        assert_eq!(
            key(&make("total", "maximum")),
            key(&make("alpha_ssa_0", "alpha_ssa_1"))
        );
    }

    /// Identity canonicalizes commutative expressions and comparison duals.
    #[test]
    fn a_commuted_index_and_a_dual_comparison_share_a_normal_form_and_an_identity() {
        let make = |index: &str, condition: &str| {
            format!(
                "
        for element in 0..8:
          x = load X[{index}]
          if {condition}:
            O[element] = x
                "
            )
        };
        let left = make("element + 1", "element < 4");
        let right = make("1 + element", "4 > element");
        assert_eq!(normal(&left), normal(&right));
        assert_eq!(key(&left), key(&right));
    }

    /// A loop that reads `X` at `index` and stores the value in a scalar.
    fn indexed(index: &str) -> String {
        format!(
            "
      for element in 0..8:
        x = load X[{index}]
        O[] = x
            "
        )
    }

    /// Constant folding and association do not split equivalent affine addresses.
    #[test]
    fn equivalent_affine_index_spellings_share_an_identity() {
        assert_eq!(
            key(&indexed("element + 1 + 2")),
            key(&indexed("element + 3"))
        );
        assert_eq!(
            key(&indexed("element * 2 * 3")),
            key(&indexed("element * 6"))
        );
        assert_eq!(key(&indexed("element - 1")), key(&indexed("element + -1")));
    }

    #[test]
    fn the_operands_of_a_subtraction_in_an_index_are_not_reordered() {
        assert_ne!(key(&indexed("element - 1")), key(&indexed("1 - element")));
    }

    /// A value sum is in affine form whatever its spelling: the reassociation of a sum is an exactness every reduce
    /// schedule already takes (the normalization invariant), so the two spellings are one body.
    #[test]
    fn a_value_sum_is_in_affine_form_whatever_its_spelling() {
        let make = |value: &str| {
            format!(
                "
        x = load X[]
        if {value} < 0.0:
          O[] = x
                "
            )
        };
        assert_eq!(key(&make("x + 1.0 + 2.0")), key(&make("x + 3.0")));
    }

    /// Every statement that defines a name takes part in alpha-renaming.
    #[test]
    fn renamed_constants_and_inits_share_an_identity() {
        let make = |constant: &str, initial: &str| {
            format!(
                "
        let {constant} = 2.0
        init f32 {initial} = 0
        result = add({constant}, {initial})
        O[] = result
                "
            )
        };
        assert_eq!(
            key(&make("constant", "initial")),
            key(&make("renamed_constant", "renamed_initial"))
        );
    }

    /// The lanes a vector load binds are alpha-renamed together.
    #[test]
    fn renamed_vector_load_lanes_share_an_identity() {
        let make = |first: &str, second: &str| {
            format!(
                "
        {first}, {second} = load X[]
        result = add({first}, {second})
        O[] = result
                "
            )
        };
        assert_eq!(key(&make("x0", "x1")), key(&make("renamed0", "renamed1")));
    }

    /// A spelling reused in sibling scopes still denotes two lexical binders.
    #[test]
    fn sibling_scopes_that_reuse_local_names_key_as_distinct_binders() {
        let make = |axes: [&str; 2], values: [&str; 2], buffers: [&str; 2], outputs: [&str; 2]| {
            (0..2)
                .map(|side| {
                    let (axis, value, buffer, output) =
                        (axes[side], values[side], buffers[side], outputs[side]);
                    let op = ["abs", "exp"][side];
                    looped(
                        axis,
                        4,
                        &[
                            format!("{value} = load {buffer}[{axis}]"),
                            format!("{value}_result = {op}({value})"),
                            format!("{output}[{axis}] = {value}_result"),
                        ],
                    )
                })
                .collect::<Vec<_>>()
        };
        let reused = make(["i", "i"], ["x", "x"], ["A", "B"], ["OA", "OB"]);
        let distinct = make(
            ["left_axis", "right_axis"],
            ["left_value", "right_value"],
            ["left_input", "right_input"],
            ["left_output", "right_output"],
        );
        let mut renamed_and_reordered = make(
            ["renamed_left_axis", "renamed_right_axis"],
            ["renamed_left_value", "renamed_right_value"],
            ["renamed_left_input", "renamed_right_input"],
            ["renamed_left_output", "renamed_right_output"],
        );
        renamed_and_reordered.reverse();
        let keys: HashSet<String> = [reused, distinct, renamed_and_reordered]
            .iter()
            .map(|loops| key(&loops.join("\n")))
            .collect();
        assert_eq!(keys.len(), 1);
    }

    /// Two ambiguous child scopes do not multiply their order choices or leak alpha names.
    #[test]
    fn nested_scope_orders_are_canonicalized_independently() {
        let child = |axis: &str,
                     stem: &str,
                     source: &str,
                     outputs: [&str; 2],
                     operations: [&str; 2],
                     reverse: bool| {
            let value = format!("{stem}_input");
            let mut chains: Vec<[String; 2]> = (0..2)
                .map(|index| {
                    [
                        format!("{stem}_value_{index} = {}({value})", operations[index]),
                        format!("{}[{axis}] = {stem}_value_{index}", outputs[index]),
                    ]
                })
                .collect();
            if reverse {
                chains.reverse();
            }
            let lines: Vec<String> = std::iter::once(format!("{value} = load {source}[{axis}]"))
                .chain(chains.into_iter().flatten())
                .collect();
            format!("if {axis} < 4:\n{}", indented(&lines.join("\n")))
        };
        let make = |axis: &str, reverse_scopes: bool, reverse_left: bool, reverse_right: bool| {
            let mut scopes = [
                child(
                    axis,
                    "left",
                    "X",
                    ["A0", "A1"],
                    ["abs", "negative"],
                    reverse_left,
                ),
                child(
                    axis,
                    "right",
                    "Y",
                    ["B0", "B1"],
                    ["exp", "reciprocal"],
                    reverse_right,
                ),
            ];
            if reverse_scopes {
                scopes.reverse();
            }
            looped(axis, 4, &scopes)
        };
        let normalized: HashSet<String> = (0..16)
            .map(|bits| [8, 4, 2, 1].map(|bit| bits & bit != 0))
            .map(|[renamed, reverse_scopes, reverse_left, reverse_right]| {
                let axis = if renamed { "renamed_axis" } else { "element" };
                normal(&make(axis, reverse_scopes, reverse_left, reverse_right))
            })
            .collect();
        assert_eq!(normalized.len(), 1);
    }

    /// A nested order cannot depend on the source spelling of an outer SSA value.
    #[test]
    fn outer_captures_are_canonicalized_before_a_nested_order() {
        let make = |left: &str| {
            body(&format!(
                "
        {left} = load X[]
        right = load Y[]
        if 1:
          left_abs = abs({left})
          right_abs = abs(right)
          result = add(left_abs, right_abs)
          O[] = result
                "
            ))
        };
        let canonical = normalize_body(&make("x")).unwrap();
        assert_eq!(normalize_body(&make("renamed_x")).unwrap(), canonical);
        assert_eq!(normalize_body(&canonical).unwrap(), canonical);
        assert!(normalize_body(&canonical).unwrap().ptr_eq(&canonical));
    }

    #[test]
    fn a_copy_alias_ahead_of_a_sibling_scope_keys_alike_whatever_the_names() {
        let make = |reuse_names: bool| {
            let right_axis = if reuse_names { "i" } else { "j" };
            let right_input = if reuse_names { "x" } else { "right_input" };
            let right_result = if reuse_names { "y" } else { "right_result" };
            format!(
                "
        for i in 0..4:
          x = load A[i]
          y = copy(x)
          OA[i] = y
        for {right_axis} in 0..4:
          {right_input} = load B[{right_axis}]
          {right_result} = exp({right_input})
          OB[{right_axis}] = {right_result}
                "
            )
        };
        assert_eq!(key(&make(true)), key(&make(false)));
    }

    /// Exact symmetry does not trigger factorial buffer, producer, or axis searches.
    #[test]
    fn large_symmetric_partitions_key_without_a_factorial_search() {
        let names = |stem: &str| {
            (0..9)
                .map(|i| format!("{stem}{i}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let loads = (0..9).map(|i| format!("x{i} = load X{i}[element]"));
        let buffers = looped(
            "element",
            4,
            &loads
                .chain([
                    format!("result = add({})", names("x")),
                    "O[element] = result".into(),
                ])
                .collect::<Vec<_>>(),
        );
        let producers = (0..9).map(|i| format!("p{i} = abs(x)"));
        let duplicate_producers = looped(
            "element",
            4,
            &std::iter::once("x = load X[element]".to_string())
                .chain(producers)
                .chain([
                    format!("result = add({})", names("p")),
                    "O[element] = result".into(),
                ])
                .collect::<Vec<_>>(),
        );
        let nested = (0..9)
            .rev()
            .fold("x = load X[]\nO[] = x".to_string(), |inner, i| {
                looped(&format!("axis{i}"), 2, &[inner])
            });
        let keys: HashSet<String> = [buffers, duplicate_producers, nested]
            .iter()
            .map(|source| key(source))
            .collect();
        assert_eq!(keys.len(), 3);
    }

    /// Graph context splits a tie between local forms before the exact ordering fallback.
    #[test]
    fn a_large_asymmetric_sibling_partition_is_split_by_graph_context() {
        let make = |prefix: &str, reverse: bool| {
            let constants = (0..9).map(|index| format!("let {prefix}_source_{index} = {index}.0"));
            let mut consumers: Vec<String> = (0..9)
                .map(|index| {
                    format!("if 1:\n  {prefix}_value_{index} = abs({prefix}_source_{index})")
                })
                .collect();
            if reverse {
                consumers.reverse();
            }
            constants.chain(consumers).collect::<Vec<_>>().join("\n")
        };
        assert_eq!(
            normal(&make("first", false)),
            normal(&make("renamed", true))
        );
    }

    /// Ready blocks stay ahead of leaf epilogues so normalization does not widen scheduling.
    #[test]
    fn independent_sibling_loops_stay_ahead_of_their_epilogues() {
        let normal_text = normal(
            "
      for first_axis in 0..4:
        first_input = load X[first_axis]
        first_sum <- add(first_sum, first_input) over first_axis
      first_result = abs(first_sum)
      for second_axis in 0..8:
        second_input = load Y[second_axis]
        second_sum <- add(second_sum, second_input) over second_axis
      second_result = exp(second_sum)
      O0[] = first_result
      O1[] = second_result
            ",
        );
        let top: Vec<&str> = normal_text
            .lines()
            .filter(|line| !line.starts_with(' '))
            .collect();
        assert!(
            top[0].starts_with("for ") && top[1].starts_with("for "),
            "{normal_text}"
        );
    }

    /// Statement order is free; the operand order of an exact subtract remains identity.
    #[test]
    fn reordered_subtraction_operands_key_apart() {
        let inputs = [
            ("left", "left_buffer", "row"),
            ("right", "right_buffer", "column"),
        ];
        let left_minus_right = pointwise(&inputs, "subtract", &["left", "right"]);
        let right_minus_left = pointwise(&inputs, "subtract", &["right", "left"]);
        assert_ne!(key(&left_minus_right), key(&right_minus_left));
    }

    /// A pure statement spelled twice over the same names is one value: normalization keeps the first and aliases the
    /// second, so the two spellings are one kernel and one key.
    #[test]
    fn a_computation_spelled_twice_keys_as_one_value() {
        let repeated = "
      for element in 0..4:
        input = load input_buffer[element]
        first = abs(input)
        second = abs(input)
        result = add(first, second)
        output[element] = result
            ";
        let shared = "
      for element in 0..4:
        input = load input_buffer[element]
        first = abs(input)
        result = add(first, first)
        output[element] = result
            ";
        assert_eq!(key(repeated), key(shared));
    }

    /// A read of a buffer the kernel stores reads what the kernel stores there, on whichever side of the write it is.
    #[test]
    fn a_read_of_a_stored_buffer_has_one_key_on_either_side_of_the_write() {
        let write = "let replacement = 7.0\nB[] = replacement";
        let read = "new = load B[]\nO[] = new";
        assert_eq!(
            key(&[write, read].join("\n")),
            key(&[read, write].join("\n"))
        );
    }

    /// Updates to one reduction state retain their execution order.
    #[test]
    fn updates_of_one_accumulator_keep_their_order() {
        let prefix = [
            "x = load X[reduce]",
            "y = load Y[reduce]",
            "absolute = abs(x)",
            "exponential = exp(y)",
        ];
        let absolute = "total <- add(total, absolute) over reduce";
        let exponential = "total <- add(total, exponential) over reduce";
        let one = looped(
            "reduce",
            4,
            &[&prefix[..], &[absolute, exponential]].concat(),
        ) + "\nO[] = total";
        let two = looped(
            "reduce",
            4,
            &[&prefix[..], &[exponential, absolute]].concat(),
        ) + "\nO[] = total";
        assert_ne!(key(&one), key(&two));
    }

    /// A state read remains after the update whose value it observes.
    #[test]
    fn a_read_of_an_accumulator_stays_after_the_update_it_observes() {
        let prefix =
            "init f32 total = 0\nlet first = 1.0\nlet second = 2.0\ntotal <- add(total, first)";
        let final_update = "total <- add(total, second)";
        let observe = "O[] = total";
        let after_both = [prefix, final_update, observe].join("\n");
        let between = [prefix, observe, final_update].join("\n");
        assert_ne!(key(&after_both), key(&between));
    }

    /// A reduction seed changes execution and must remain in exact identity.
    #[test]
    fn the_seed_policy_of_a_reduction_is_identity() {
        let make = |flags: &str| {
            format!(
                "
        for reduce in 0..4{flags}:
          x = load X[reduce]
          total <- add(total, x) over reduce
        O[] = total
                "
            )
        };
        assert_ne!(key(&make("")), key(&make(" seed=false")));
    }

    /// Two argument names and one argument used twice are different signatures.
    #[test]
    fn one_buffer_read_twice_keys_apart_from_two_buffers() {
        let separate = pointwise(
            &[("left", "X", "row"), ("right", "Y", "column")],
            "multiply",
            &["left", "right"],
        );
        let aliased = pointwise(
            &[("left", "X", "row"), ("right", "X", "column")],
            "multiply",
            &["left", "right"],
        );
        assert_ne!(key(&separate), key(&aliased));
    }

    /// The FMA cluster's representative is `add`: bodies that differ only in which FMA-issued operation sits at one
    /// position are equivalent for the autotune search.
    /// The clustered identity collapses every FMA-class operation to one representative, yet keeps the tree the
    /// representative chain spells (`Chains::Kept`): typed, `a * b - c` and `a * c - b` assign the f32 role to
    /// different operands and key apart, while untyped they are one structure.
    #[test]
    fn the_clustered_identity_keeps_which_operand_a_sum_subtracts() {
        let colors = HashMap::from([
            (Name::from("A"), "f16".to_string()),
            (Name::from("B"), "f16".to_string()),
            (Name::from("C"), "f32".to_string()),
        ]);
        let product = |left: &str, right: &str, subtrahend: &str| {
            looped(
                "i",
                8,
                &[
                    "p = load A[i]".to_string(),
                    "q = load B[i]".to_string(),
                    "r = load C[i]".to_string(),
                    format!("o = {left} * {right} - {subtrahend}"),
                    "O[i] = o".to_string(),
                ],
            )
        };
        let halves = body(&product("p", "q", "r"));
        let mixed = body(&product("p", "r", "q"));
        assert_eq!(identity_key(&halves, true), identity_key(&mixed, true));
        let typed = |given: &Body| {
            canonicalize_identity(given, true, Some(&colors))
                .unwrap()
                .key
        };
        assert_ne!(typed(&halves), typed(&mixed));
    }

    #[test]
    fn the_fma_operations_share_a_clustered_identity() {
        let keys: HashSet<String> = ["add", "subtract", "multiply", "negative"]
            .iter()
            .map(|op| clustered_key(&binary(op, ("x", "y"))))
            .collect();
        assert_eq!(keys.len(), 1);
    }

    #[test]
    fn the_division_operations_share_a_clustered_identity() {
        let keys: HashSet<String> = ["divide", "true_divide", "floor_divide", "remainder", "mod"]
            .iter()
            .map(|op| clustered_key(&binary(op, ("x", "y"))))
            .collect();
        assert_eq!(keys.len(), 1);
    }

    #[test]
    fn normalization_keeps_the_operation_that_clustering_collapses() {
        let add = binary("add", ("x", "y"));
        let subtract = binary("subtract", ("x", "y"));
        assert_ne!(normal(&add), normal(&subtract));
        assert_eq!(clustered_key(&add), clustered_key(&subtract));
    }

    /// Clustering does not collapse the FMA cluster into a special-function one.
    #[test]
    fn operations_of_different_clusters_key_apart() {
        let keys: HashSet<String> = ["add", "divide", "exp", "maximum"]
            .iter()
            .map(|op| clustered_key(&binary(op, ("x", "y"))))
            .collect();
        assert_eq!(keys.len(), 4);
    }

    /// Clustering folds the non-commutative `subtract` into the commutative `add`, so swapped operands sort to one
    /// form: the autotune search treats `x - y` and `y - x` as one kernel shape.
    #[test]
    fn a_clustered_subtraction_keys_alike_with_its_operands_swapped() {
        assert_eq!(
            clustered_key(&binary("subtract", ("x", "y"))),
            clustered_key(&binary("subtract", ("y", "x"))),
        );
    }

    /// Identity is a fixed point of normalization: the normal form keys as the body it came from.
    #[test]
    fn a_normal_form_has_the_identity_of_its_body() {
        let given = body(&matmul("X", "Y", "O"));
        let canonical = canonicalize_identity(&given, false, None).unwrap();
        let normal_form = normalize_body(&given).unwrap();
        assert_eq!(
            canonicalize_identity(&normal_form, false, None).unwrap(),
            canonical
        );
        let arguments: HashSet<&str> = canonical.arguments.iter().map(|name| &**name).collect();
        assert_eq!(arguments, HashSet::from(["X", "Y", "O"]));
    }

    /// Renaming axes across lexical order must not re-key a saved kernel's measured evidence.
    #[test]
    fn renamed_axes_keep_the_coordinate_order_of_the_identity() {
        let mut keys = HashSet::new();
        for (outer, inner) in [("a9", "a10"), ("outer", "inner"), ("i", "j")] {
            let given = body(&format!(
                "
        for {outer} in 0..40:
          for {inner} in 0..128:
            v = load X[128 * {outer} + {inner}]
            Y[{outer}, {inner}] = v
                "
            ));
            let canonical = identity_key(&given, false);
            let normal_form = normalize_body(&given).unwrap();
            assert_eq!(identity_key(&normal_form, false), canonical);
            let normal_text = text(&normal_form);
            assert_eq!(normal(&normal_text), normal_text);
            keys.insert(canonical);
        }
        assert_eq!(keys.len(), 1);
    }
}
