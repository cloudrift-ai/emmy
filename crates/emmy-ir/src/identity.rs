//! A body's identity: the digest of its value-numbered scope tree, with every external buffer keyed by its type and
//! its use instead of its spelling, and the roles its buffers fill.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use crate::body::{Body, MemoKey, Subroutine};
use crate::elementwise::Operation;
use crate::expr::{ExprClass, Expression};
use crate::memo::{BODY_MEMO_WEIGHT, Memo};
use crate::normalize::canonical::affine_terms;
use crate::normalize::{normalize_body, operations, written_out};
use crate::numbering::{Chains, Identity, digest};
use crate::statement::{Accum, Assign, Layer, Statement};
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
pub struct Identified {
    pub key: Identity,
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
pub fn identities() -> &'static Memo<(MemoKey, IdentityKey), Identified> {
    static MEMO: OnceLock<Memo<(MemoKey, IdentityKey), Identified>> = OnceLock::new();
    MEMO.get_or_init(|| Memo::weighted(BODY_MEMO_WEIGHT, |key, _| key.0.0.statement_count() as u64))
}

/// Key the normal form of `body`, optionally with operations collapsed to compute-unit clusters. `colors` types
/// each external buffer, so differently typed roles never share a rank.
///
/// The identity is of the computation, and of nothing a body happens to name: a body and its normal form have one,
/// and so have two bodies given with other subroutines that compute the same. So it is the key of the normal form
/// written out, where no call stands: which values the form made subroutines, and in which order a call lists
/// buffers its subroutine reads alike, say nothing of what the kernel computes. A Kernel IR body has no normal form,
/// and is keyed as it stands.
pub fn canonicalize_identity(
    body: &Body,
    cluster: bool,
    colors: Option<&HashMap<Name, String>>,
) -> Result<Identified> {
    let of_a_kernel = (body.iter_stmts().iter()).any(|stmt| stmt.layer() == Layer::Kernel);
    match of_a_kernel {
        true => identity_as_it_stands(body, cluster, colors),
        false => identity_as_it_stands(&written_out(&normalize_body(body)?)?, cluster, colors),
    }
}

/// The key of `body` as it stands, with the subroutines it holds: what the normal form asks of a part of the body it
/// is forming, which has no normal form of its own to ask yet.
pub(crate) fn identity_as_it_stands(
    body: &Body,
    cluster: bool,
    colors: Option<&HashMap<Name, String>>,
) -> Result<Identified> {
    let mut stmts = operations(body)?;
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
        Ok(Identified {
            key: Identity::of(tree),
            arguments,
        })
    })
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use super::*;
    use crate::normalize::testing::*;

    fn identity_key(given: &Body, cluster: bool) -> String {
        canonicalize_identity(given, cluster, None)
            .unwrap()
            .key
            .hex()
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

    /// The operations of one compute unit share the clustered identity, those of two units do not, and the operation
    /// stays in the normal form. A subtraction is of the unit of an addition, so its operands sort: the search treats
    /// `x - y` and `y - x` as one kernel shape.
    #[test]
    fn a_clustered_identity_is_of_the_compute_unit() {
        let clusters: [&[&str]; 4] = [
            &["add", "subtract", "multiply", "negative"],
            &[
                "divide",
                "true_divide",
                "floor_divide",
                "trunc_divide",
                "remainder",
                "fmod",
                "mod",
            ],
            &["exp"],
            &["maximum"],
        ];
        let mut apart = HashSet::new();
        for operations in clusters {
            let keys: HashSet<String> = (operations.iter())
                .map(|op| clustered_key(&binary(op, ("x", "y"))))
                .collect();
            assert_eq!(keys.len(), 1, "{operations:?}");
            apart.extend(keys);
        }
        assert_eq!(apart.len(), clusters.len());
        assert_eq!(
            clustered_key(&binary("subtract", ("x", "y"))),
            clustered_key(&binary("subtract", ("y", "x"))),
        );
        assert_ne!(
            normal(&binary("add", ("x", "y"))),
            normal(&binary("subtract", ("x", "y")))
        );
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

    /// Five buffers that look alike one by one, two of them a pair and three a ring: which is which is read off the
    /// body, whatever the buffers are called.
    #[test]
    fn a_pair_and_a_ring_of_tied_buffers_have_one_identity_under_every_naming() {
        let pairs = [(0, 1), (1, 0), (2, 3), (3, 4), (4, 2)];
        let keys: HashSet<String> = permutations(&["A", "B", "C", "D", "E"].map(String::from))
            .iter()
            .map(|names| key(&sum_over_pairs(&pairs, '/', names)))
            .collect();
        assert_eq!(keys.len(), 1);
    }

    /// A kernel that stores the sum of one term for each pair of `pairs`: the two buffers of the pair, which `names`
    /// names, under `op`.
    fn sum_over_pairs(pairs: &[(usize, usize)], op: char, names: &[String]) -> String {
        let loads: String = (names.iter().enumerate())
            .map(|(at, name)| format!("  v{at} = load {name}[i]\n"))
            .collect();
        let terms: String = (pairs.iter().enumerate())
            .map(|(at, (a, b))| format!("  t{at} = v{a} {op} v{b}\n"))
            .collect();
        let sum: Vec<String> = (0..pairs.len()).map(|at| format!("t{at}")).collect();
        format!(
            "for i in 0..8:\n{loads}{terms}  r = {}\n  O[i] = r",
            sum.join(" + ")
        )
    }

    /// The next of a run of numbers that `state` holds, below `bound`.
    fn drawn(state: &mut usize, bound: usize) -> usize {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 33) % bound
    }

    /// How many identities the kernel of [`sum_over_pairs`] has as its buffers are named in `rounds` other ways.
    fn identities_under_renaming(pairs: &[(usize, usize)], op: char, rounds: usize) -> usize {
        let buffers = pairs.iter().map(|(a, b)| a.max(b) + 1).max().unwrap_or(0);
        let mut names: Vec<String> = (0..buffers).map(|at| format!("B{at:02}")).collect();
        let (mut keys, mut state) = (HashSet::new(), 7usize);
        for _ in 0..rounds {
            keys.insert(key(&sum_over_pairs(pairs, op, &names)));
            for at in (1..names.len()).rev() {
                names.swap(at, drawn(&mut state, at + 1));
            }
        }
        keys.len()
    }

    /// Seven buffers tied one by one, three a triangle of products and four a square; and pairs that are swapped only
    /// two buffers at a time, where no swap of two buffers leaves the body as it is.
    #[test]
    fn many_tied_buffers_have_one_identity_as_they_are_renamed() {
        let shapes = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 6), (6, 3)];
        assert_eq!(identities_under_renaming(&shapes, '*', 60), 1);
        let pairs = [(0, 1), (2, 3), (4, 5), (6, 7)];
        assert_eq!(identities_under_renaming(&pairs, '/', 40), 1);
    }

    /// Sums of quotients of five buffers, every buffer read alike at a glance: two have one identity exactly when
    /// one is the other with its buffers named another way, which trying every naming tells.
    #[test]
    fn kernels_of_five_buffers_have_one_identity_exactly_when_one_is_the_other_renamed() {
        let names: Vec<String> = (0..5).map(|at| format!("B{at}")).collect();
        let quotients: Vec<(usize, usize)> = (0..5)
            .flat_map(|a| (0..5).filter(move |b| *b != a).map(move |b| (a, b)))
            .collect();
        fn namings(placed: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
            if placed.len() == 5 {
                return out.push(placed.clone());
            }
            for next in (0..5)
                .filter(|next| !placed.contains(next))
                .collect::<Vec<_>>()
            {
                placed.push(next);
                namings(placed, out);
                placed.pop();
            }
        }
        let mut every = Vec::new();
        namings(&mut Vec::new(), &mut every);
        let (mut state, mut by_key) = (11usize, HashMap::new());
        let mut kernels = HashSet::new();
        for _ in 0..120 {
            let mut left = quotients.clone();
            let pairs: Vec<(usize, usize)> = (0..5 + drawn(&mut state, 3))
                .map(|_| left.swap_remove(drawn(&mut state, left.len())))
                .collect();
            let renamed = every.iter().map(|naming| {
                let mut pairs: Vec<_> = pairs
                    .iter()
                    .map(|(a, b)| (naming[*a], naming[*b]))
                    .collect();
                pairs.sort();
                pairs
            });
            let least = renamed.min().expect("a naming");
            kernels.insert(least.clone());
            let found = by_key
                .entry(key(&sum_over_pairs(&pairs, '/', &names)))
                .or_insert(least.clone());
            assert_eq!(*found, least, "two kernels have one identity");
        }
        assert_eq!(by_key.len(), kernels.len(), "one kernel has two identities");
        assert!(kernels.len() > 60, "{} kernels", kernels.len());
    }

    /// The two boards of sixteen buffers, each buffer multiplied with six others: the squares of a four by four
    /// board, where two of one row or column are multiplied, and a board whose rows and columns wrap around, where
    /// two a step apart along a row, a column or the diagonal are. Fixing one buffer tells the others apart alike on
    /// both boards, so only trying each tied buffer next tells the boards apart.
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

    #[test]
    fn two_boards_no_buffer_tells_apart_at_a_glance_are_two_kernels() {
        let names: Vec<String> = (0..16).map(|at| format!("B{at:02}")).collect();
        let [lines, wrapped] = boards();
        assert_eq!((lines.len(), wrapped.len()), (48, 48));
        assert_ne!(
            key(&sum_over_pairs(&lines, '*', &names)),
            key(&sum_over_pairs(&wrapped, '*', &names))
        );
    }

    /// Both boards in one kernel, thirty-two buffers tied.
    #[test]
    #[ignore = "about a minute: the search follows each of thirty-two buffers"]
    fn two_boards_in_one_kernel_have_one_identity_under_every_naming() {
        let [lines, wrapped] = boards();
        let wrapped: Vec<_> = wrapped.iter().map(|(a, b)| (a + 16, b + 16)).collect();
        assert_eq!(
            identities_under_renaming(&[lines, wrapped].concat(), '*', 4),
            1
        );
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
}
