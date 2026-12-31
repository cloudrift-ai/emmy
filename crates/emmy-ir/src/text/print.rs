//! The printer: a statement to its line, a block's statements indented under its header, a body to its lines.

use std::collections::HashMap;
use std::sync::Arc;

use super::INDENT;
use crate::axis::spell_stmt_name;
use crate::axis::{Axis, spell_axis, spell_ranged_axis, spell_window};
use crate::body::{Body, Seed, Subroutine};
use crate::dtype::DType;
use crate::expr::Expression;
use crate::field::spell_number;
use crate::statement::*;
use crate::{Error, Name, Result};

fn names(items: &[Name]) -> Result<String> {
    Ok(items
        .iter()
        .map(|name| spell_stmt_name(name))
        .collect::<Result<Vec<_>>>()?
        .join(", "))
}

fn typed(dtype: &Option<DType>) -> String {
    dtype
        .as_ref()
        .map_or_else(String::new, |d| format!("{} ", d.text()))
}

fn index(items: &[Expression]) -> Result<String> {
    Ok(format!(
        "[{}]",
        items
            .iter()
            .map(|e| e.try_text())
            .collect::<Result<Vec<_>>>()?
            .join(", ")
    ))
}

fn flags(unroll: bool, seed: bool, unrolled: bool) -> String {
    format!(
        "{}{}{}",
        if unroll { " unroll=true" } else { "" },
        if seed { "" } else { " seed=false" },
        if unrolled { " unrolled=true" } else { "" }
    )
}

/// `stmt`'s text as lines, each starting with `indent`.
pub fn lines(stmt: &Statement, indent: &str, out: &mut Vec<String>) -> Result<()> {
    let inner = format!("{indent}{INDENT}");
    let text = match stmt {
        Statement::Load(s) => {
            let carried = if s.carried.is_empty() {
                String::new()
            } else {
                format!(" carried={}", s.carried)
            };
            format!(
                "{}{} = load {}{}{}",
                typed(&s.dtype),
                names(&s.names)?,
                spell_stmt_name(&s.input)?,
                index(&s.index)?,
                carried
            )
        }
        Statement::Assign(s) => format!(
            "{}{} = {}",
            typed(&s.dtype),
            spell_stmt_name(&s.name)?,
            s.value.try_text()?
        ),
        Statement::Let(s) => format!(
            "let {}{} = {}",
            typed(&s.dtype),
            spell_stmt_name(&s.name)?,
            s.value.try_text()?
        ),
        Statement::Init(s) => format!(
            "init {} {} = {}",
            s.dtype.text(),
            spell_stmt_name(&s.name)?,
            spell_number(s.identity.0)
        ),
        Statement::Accum(s) => {
            let over = if s.axes.is_empty() {
                String::new()
            } else {
                format!(" over {}", names(&s.axes)?)
            };
            let base = s.base.as_ref().unwrap_or(&s.name);
            format!(
                "{}{} <- {}({}, {}){}",
                typed(&s.dtype),
                spell_stmt_name(&s.name)?,
                s.op,
                spell_stmt_name(base)?,
                s.value.try_text()?,
                over
            )
        }
        Statement::Write(s) => {
            let value = if s.values.len() > 1 {
                format!("({})", names(&s.values)?)
            } else {
                spell_stmt_name(&s.values[0])?
            };
            let swizzle = if &*s.swizzle != "NONE" {
                format!(" swizzle={}", spell_stmt_name(&s.swizzle)?)
            } else {
                String::new()
            };
            let store = if s.atomic { "+=" } else { "=" };
            format!(
                "{}{}{} {} {}{}",
                typed(&s.value_dtype),
                spell_stmt_name(&s.output)?,
                index(&s.index)?,
                store,
                value,
                swizzle
            )
        }
        Statement::Select(s) => {
            out.push(format!("{indent}{} = select:", spell_stmt_name(&s.name)?));
            for branch in s.branches.iter() {
                out.push(format!(
                    "{inner}{} when {}",
                    spell_stmt_name(&branch.value)?,
                    branch.select.try_text()?
                ));
            }
            return Ok(());
        }
        Statement::ZeroPrologue(s) => {
            format!("zero {} words={}", spell_stmt_name(&s.dst)?, s.words)
        }
        Statement::Loop(s) => {
            // The window follows the step, so spell the axis without it and add it after.
            let bare = Axis {
                name: s.axis.name,
                extent: s.axis.extent.clone(),
                window: None,
            };
            let axis = match &s.range {
                None => spell_axis(&bare, None)?,
                Some(_) => spell_ranged_axis(&bare, &s.walk())?,
            };
            let step = match &s.step {
                Some(step) => format!(" step {}", step.try_text()?),
                None => String::new(),
            };
            out.push(format!(
                "{indent}for {axis}{step}{}{}{}:",
                spell_window(s.axis.window.as_ref())?,
                flags(s.unroll, s.seed, s.unrolled),
                match s.loops {
                    1 => String::new(),
                    loops => format!(" loops={loops}"),
                }
            ));
            return body_lines(&s.body, &inner, out);
        }
        Statement::Cond(s) => {
            out.push(format!("{indent}if {}:", s.cond.try_text()?));
            body_lines(&s.body, &inner, out)?;
            if !s.else_body.is_empty() {
                out.push(format!("{indent}else:"));
                body_lines(&s.else_body, &inner, out)?;
            }
            return Ok(());
        }
        Statement::Recur(s) => {
            let args = s
                .args
                .iter()
                .map(|a| a.try_text())
                .collect::<Result<Vec<_>>>()?
                .join(", ");
            format!("{} = recur({})", spell_stmt_name(&s.name)?, args)
        }
        Statement::Call(s) => {
            let args = s
                .args
                .iter()
                .map(|a| a.try_text())
                .collect::<Result<Vec<_>>>()?
                .join(", ");
            let recur = match &s.recur {
                Some(held) => format!(
                    " recur {}[{}]",
                    spell_stmt_name(&held.name)?,
                    names(&held.buffers)?
                ),
                None => String::new(),
            };
            format!(
                "{} = call {}[{}]({}){recur}",
                spell_stmt_name(&s.name)?,
                spell_stmt_name(&s.target.name)?,
                names(&s.target.buffers)?,
                args
            )
        }
        _ => return declared_lines(stmt, indent, out),
    };
    out.push(format!("{indent}{text}"));
    Ok(())
}

/// `StatementType(field=value, …)` over the fields that are not at their default and hold no statements.
fn header(stmt: &Statement) -> Result<String> {
    let fields = stmt.header_fields()?;
    let mut out = stmt.ty().to_string();
    if !fields.is_empty() {
        out.push('(');
        out.push_str(
            &fields
                .iter()
                .map(|(name, text)| format!("{name}={text}"))
                .collect::<Vec<_>>()
                .join(", "),
        );
        out.push(')');
    }
    Ok(out)
}

fn declared_lines(stmt: &Statement, indent: &str, out: &mut Vec<String>) -> Result<()> {
    let inner = format!("{indent}{INDENT}");
    let blocks = stmt.block_fields();
    out.push(format!(
        "{indent}{}{}",
        header(stmt)?,
        if blocks.is_empty() { "" } else { ":" }
    ));
    for (name, stmts) in blocks {
        if name == "body" {
            stmts_lines(&stmts, &inner, out)?;
        } else {
            out.push(format!("{inner}{name}:"));
            stmts_lines(&stmts, &format!("{inner}{INDENT}"), out)?;
        }
    }
    Ok(())
}

fn stmts_lines(stmts: &[Arc<Statement>], indent: &str, out: &mut Vec<String>) -> Result<()> {
    for stmt in stmts {
        lines(stmt, indent, out)?;
    }
    Ok(())
}

/// The lines of a body's text, each starting with `indent`.
pub fn body_lines(body: &Body, indent: &str, out: &mut Vec<String>) -> Result<()> {
    stmts_lines(body.stmts(), indent, out)
}

/// A body's whole text: the subroutines its calls name, each once and ahead of its callers, then its statements.
pub fn body_text(body: &Body) -> Result<String> {
    let mut out = Vec::new();
    for sub in &subroutines(body)? {
        definition(sub, &mut out)?;
    }
    body_lines(body, "", &mut out)?;
    Ok(out.join("\n"))
}

/// One statement's text, with the subroutines its calls name ahead of it.
pub fn statement_text(stmt: &Arc<Statement>) -> Result<String> {
    body_text(&Body::new(vec![stmt.clone()]))
}

/// A statement's text as digest material: its text, or its debug form for one that has no text (a name with a
/// backtick), which is as structural.
pub fn structural_text(stmt: &Arc<Statement>) -> String {
    statement_text(stmt).unwrap_or_else(|_| format!("{stmt:?}"))
}

fn definition(sub: &Subroutine, out: &mut Vec<String>) -> Result<()> {
    let axes = sub
        .axes
        .iter()
        .map(|axis| spell_axis(axis, None))
        .collect::<Result<Vec<_>>>()?
        .join(", ");
    let seed = match &sub.seed {
        Some(Seed::Value(seed)) => format!(
            " seed {}[{}]",
            spell_stmt_name(&seed.name)?,
            names(&seed.buffers)?
        ),
        Some(Seed::Number(number)) => format!(
            " seed {}",
            Expression::literal(number.value, number.dtype).try_text()?
        ),
        None => String::new(),
    };
    out.push(format!(
        "sub {}({}) -> {}{}:",
        spell_stmt_name(&sub.name)?,
        axes,
        spell_stmt_name(&sub.result)?,
        seed
    ));
    body_lines(&sub.body, INDENT, out)
}

pub(crate) fn definition_text(sub: &Subroutine) -> Result<Vec<String>> {
    let mut out = Vec::new();
    definition(sub, &mut out)?;
    Ok(out)
}

/// The subroutines `body` reaches, a callee ahead of its caller, each name once; two subroutines of one name are
/// refused unless they are one definition, bound to other buffers or with other names inside it.
pub(crate) fn subroutines(body: &Body) -> Result<Vec<Arc<Subroutine>>> {
    let mut found: Vec<Arc<Subroutine>> = Vec::new();
    let mut at: HashMap<Name, usize> = HashMap::new();
    body.map_reached(&mut |sub| {
        let Some(first) = at.get(&sub.name) else {
            at.insert(sub.name, found.len());
            found.push(sub.clone());
            return Ok(sub);
        };
        let first = found[*first].with_buffers(sub.buffers.clone());
        let content = crate::normalize::subroutines::content_of;
        match definition_text(&first)? == definition_text(&sub)?
            || content(&first)? == content(&sub)?
        {
            true => Ok(sub),
            false => Err(Error::Value(format!(
                "two subroutines are named {}: a body's text defines a name once",
                crate::expr::python_repr(&sub.name)
            ))),
        }
    })?;
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fingerprint::{Buffers, Cells, Kernel, labelled};
    use crate::text::parse_body;

    /// One subroutine over two buffers, spelled with other names inside: the two have one name, since a name is of the
    /// content, and each binding keeps the names it was given. A pass that builds the two again prints them, and the key
    /// of the kernel is told.
    #[test]
    fn two_spellings_of_one_subroutine_are_one_definition() {
        let walk = |at: usize, buffer: &str, inside: &str| {
            format!(
                "sub start{at}(i in 0..64) -> {inside}:\n  x{inside} = load {buffer}[i / 8, i % 8]\n  {inside} = exp(x{inside})\n\
                 sub walk{at}(t in 0..40, i in 0..64) -> v seed start{at}[{buffer}]:\n  a = recur(t - 1, i)\n  \
                 b = recur(t - 1, 63 - i)\n  v = a * b\n"
            )
        };
        let text = format!(
            "{}{}for i in 0..64:\n  p = call walk1[A](39, i)\n  q = call walk2[B](39, i)\n  r = p - q\n  O[i] = r",
            walk(1, "A", "u"),
            walk(2, "B", "w"),
        );
        let kernel = crate::normalize::written_out(&parse_body(&text).unwrap()).unwrap();
        assert_eq!(subroutines(&kernel).unwrap().len(), 2);
        let again = kernel
            .map_reached(&mut |sub: Arc<Subroutine>| {
                let body = Body::new(sub.body.stmts().to_vec());
                sub.with_parts(sub.axes.clone(), body, sub.seed.clone())
            })
            .unwrap();
        assert_eq!(subroutines(&again).unwrap().len(), 2);
        let key = labelled(Kernel::of(
            &kernel,
            &Buffers::default(),
            100_000_000,
            Cells::Free,
        ));
        assert!(key.is_ok(), "{:?}", key.err());
    }
}
