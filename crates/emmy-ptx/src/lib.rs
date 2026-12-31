//! The compiler from Kernel IR to NVIDIA PTX, and to LLVM IR for an AMD card. A translation: it reads a kernel body
//! that is already typed and flat, writes one instruction list through a builder, checks it, and prints it with the
//! target's printer. It makes no decision of its own; the kernel's two precision decisions reach it as input. ptxas
//! assembles the PTX it returns, AMD's `llc` the LLVM IR.

mod builder;
mod inst;
mod lower;
mod print;
mod print_amdgcn;
#[cfg(test)]
mod tests;
mod verify;

use emmy_ir::body::Body;
use emmy_ir::dtype::DType;
use emmy_ir::expr::Expression;
use emmy_ir::{Name, Result};

use crate::inst::{Module, Opcode};

/// What a kernel parameter is to the launch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ParamKind {
    /// A buffer the kernel reads.
    Input,
    /// A buffer the kernel writes.
    Output,
    /// A host-built tensor-map descriptor.
    Descriptor,
    /// A symbolic size, passed as a 32-bit integer.
    Int,
}

/// One kernel parameter, in the launch's argument order.
#[derive(Clone, PartialEq, Debug)]
pub struct Param {
    /// The name the body reads it by: a buffer's own name, also where the launch binds its page table.
    pub name: Name,
    pub kind: ParamKind,
    /// The element type of a buffer.
    pub dtype: Option<DType>,
    /// Where the parameter is a table of the buffer's pages and not the buffer: the dimension the pages cut and the
    /// extent of a page along it.
    pub page: Option<Page>,
    /// The bytes the launch gives a buffer's first element as alignment: what stands behind every access of
    /// several elements.
    pub align: u32,
    /// The extents of a buffer, one a dimension, a symbolic one as an expression over the sizes the launch passes:
    /// what flattens the index of a statement that names an element by one coordinate a dimension. Empty where no
    /// statement of the kernel does.
    pub shape: Vec<Expression>,
    /// Whether the buffer is the e2m1 pair table: a load of it computes its value from the index and reads nothing.
    pub pair_table: bool,
}

/// How a paged buffer is cut: its pages are equal, each the buffer's shape with dimension `axis` cut to `size`, and
/// the table holds the address of each, in order along that dimension. `whole` says one page holds the buffer along
/// that dimension, which the compiler knows where the extent is symbolic and the launch never passes the page: then
/// the buffer is that page, its address read from the table once.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Page {
    pub axis: usize,
    pub size: i64,
    pub whole: bool,
}

/// What the launch and the code must agree on: the parameters in call order and the shared-memory pool. The thread
/// bound is the grid's, and the instruction set the module targets is what its instructions need.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Interface {
    pub params: Vec<Param>,
    /// The byte offset of each shared buffer in the launch-sized pool; empty when the buffers are static arrays.
    pub shared_offsets: Vec<(Name, u64)>,
    /// The pool's size in bytes, 0 when the buffers are static arrays.
    pub shared_pool_bytes: u64,
    /// Whether the launch places at most one block on each multiprocessor: a static grid of no more blocks than
    /// the card has multiprocessors.
    pub single_wave: bool,
}

/// One kernel: its entry name, its body and its interface.
#[derive(Clone, Debug)]
pub struct Kernel<'a> {
    pub name: &'a str,
    pub body: &'a Body,
    pub interface: &'a Interface,
}

/// The card the kernel is written for: an NVIDIA one by compute capability (`Sm(120)` is `sm_120`), written as PTX,
/// or an AMD one by processor (`Gfx(942)` is `gfx942`, the MI300X), written as LLVM IR.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Target {
    Sm(u32),
    Gfx(u32),
}

/// The first compute capability whose target needs the later PTX version.
const SM_BLACKWELL: u32 = 100;

impl Target {
    /// The compute capability the rules ask their instructions of. An AMD card has none, so it is below every
    /// one: a rule that needs an NVIDIA instruction refuses it by name.
    pub fn sm(self) -> u32 {
        match self {
            Target::Sm(sm) => sm,
            Target::Gfx(_) => 0,
        }
    }

    /// The target as its assembler spells it, with the suffix of the arch-specific instruction set when an NVIDIA
    /// kernel needs it.
    pub fn text(self, arch_specific: bool) -> String {
        format!("{self}{}", if arch_specific { "a" } else { "" })
    }

    /// The lowest PTX version that names the target and every instruction the compiler writes: an older toolkit's
    /// ptxas refuses a version past its own.
    pub fn version(self) -> (u32, u32) {
        if self.sm() >= SM_BLACKWELL {
            (8, 7)
        } else {
            (7, 8)
        }
    }
}

impl std::fmt::Display for Target {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Target::Sm(sm) => write!(f, "sm_{sm}"),
            Target::Gfx(gfx) => write!(f, "gfx{gfx}"),
        }
    }
}

/// A kernel's two whole-kernel precision decisions.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Precision {
    /// A multiply read once by an add, a subtract or an accumulate in its own scope becomes one fused multiply-add.
    pub fuse: bool,
    /// Subnormal f32 operands and results are flushed to zero.
    pub ftz: bool,
}

/// The instruction list of `kernel` for `target`, verified. An error names the statement the input check refuses,
/// or the statement or operation that has no rule.
pub(crate) fn lower(kernel: &Kernel, target: Target, precision: Precision) -> Result<Module> {
    let module = lower::lower(kernel, target, precision)?;
    verify::verify(&module)?;
    Ok(module)
}

/// A kernel's code: the text its target's assembler takes (PTX for ptxas, LLVM IR for AMD's `llc`), and whether the
/// kernel waits on the grid launched ahead of it, so it may be launched as a programmatic dependent launch.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Code {
    pub text: String,
    pub waits_on_grid: bool,
}

thread_local! {
    /// EXPERIMENT: the order of an address's terms: 0 as today, bit 0 bound first, bit 1 bound last, bit 2 digits apart.
    pub(crate) static ORDER: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// EXPERIMENT: every order's text of `kernel`, in one file named by today's text.
fn experiment(dir: &str, kernel: &Kernel, target: Target, precision: Precision) -> Result<()> {
    use std::hash::{Hash, Hasher};
    let mut texts = Vec::new();
    for order in [0, 3] {
        ORDER.set(order);
        let module = lower(kernel, target, precision);
        ORDER.set(0);
        texts.push(print::print(&module?));
    }
    let mut hasher = std::hash::DefaultHasher::new();
    texts[0].hash(&mut hasher);
    let path = format!("{dir}/{:016x}", hasher.finish());
    let part = format!("{path}.{}", std::process::id());
    std::fs::write(&part, texts.join("\n=====\n"))
        .and_then(|()| std::fs::rename(&part, &path))
        .expect("written");
    Ok(())
}

/// The code of `kernel` for `target`.
pub fn compile(kernel: &Kernel, target: Target, precision: Precision) -> Result<Code> {
    if let (Ok(dir), Target::Sm(_)) = (std::env::var("EMMY_ADDR_DIR"), target) {
        experiment(&dir, kernel, target, precision)?;
    }
    let module = lower(kernel, target, precision)?;
    let waits_on_grid = module
        .instructions()
        .any(|inst| inst.opcode == Opcode::GridWait);
    let text = match target {
        Target::Sm(_) => print::print(&module),
        Target::Gfx(_) => print_amdgcn::print(&module)?,
    };
    Ok(Code {
        text,
        waits_on_grid,
    })
}
