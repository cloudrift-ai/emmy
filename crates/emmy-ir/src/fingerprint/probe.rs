//! PROTOTYPE for an experiment, not for a merge: what the runs of a key cost, and the settings an experiment turns.
//!
//! Every setting starts as the key is taken today. Both are held for the thread, so nothing is passed on.

use std::cell::{Cell, RefCell};

/// What a run is taken for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purpose {
    /// The runs that make the number.
    Number,
    /// A named size marked.
    Size,
    /// All buffers under their first label.
    Plain,
    /// One buffer marked under the first labels.
    Mark,
    /// A buffer that did not move, asked again over every run.
    Still,
    /// A round of labels: a buffer marked.
    Round,
}

/// One run.
#[derive(Clone, Copy, Debug)]
pub struct Ran {
    pub purpose: Purpose,
    pub number: u64,
    pub every: bool,
    pub second: bool,
    pub seconds: f64,
    pub statements: u64,
    pub cells: usize,
    pub passes: usize,
    pub told: bool,
}

/// How the runs of a key are chosen.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The rows of the table of sizes a kernel with a named size takes.
    pub rows: Vec<u64>,
    /// How many runs a kernel with no named size takes.
    pub plain: u64,
    /// Whether a run over every cell that is sure to pass its limit is left out. Moves no key.
    pub skip: bool,
    /// Whether a run that was taken already is used again, and a round of labels that can split nothing is left out.
    /// Moves no key.
    pub reuse: bool,
    /// Whether a loop is run with each operation over many cells at once. Moves no key.
    pub lanes: bool,
    /// How buffers are told apart.
    pub labels: Labels,
    /// The declared shape of each buffer, a size that is no number under one mark: part of its first label, where it
    /// is given.
    pub shapes: std::collections::HashMap<crate::Name, String>,
    /// In a run that keeps every trip free: the most trips a loop of a fold takes whole.
    pub free_whole: i64,
    /// In such a run: whether a named size is a free number too, in place of the rows of the table.
    pub free_sizes: bool,
    /// In such a run: whether a test of a trip cuts its loop into stretches. Else the test is a symbol.
    pub free_cuts: bool,
    /// In such a run: how a fold reads its trip. From both ends, and at a third number where the two are one value; from
    /// its first trip and that third number; or from its first trip alone, a term no trip moves told by the names.
    pub free_turns: Turns,
}

/// How a loop of a fold is read in a run that keeps every trip free.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turns {
    Both,
    Ahead,
    Once,
}

/// How the buffers of a kernel are told apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Labels {
    /// A run for each buffer in each round, as today.
    Rounds,
    /// A run only for a buffer that ties, its first label what is declared of it (`round_follows` of the proofs).
    Tied,
    /// By the place where the body first reads or stores it: no run. A key that follows how the body is written.
    Place,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            rows: (0..super::sizes::RUNS.len() as u64).collect(),
            plain: super::RUNS,
            skip: false,
            reuse: false,
            lanes: false,
            labels: Labels::Rounds,
            shapes: Default::default(),
            free_whole: 8,
            free_sizes: false,
            free_cuts: true,
            free_turns: Turns::Both,
        }
    }
}

thread_local! {
    static PURPOSE: Cell<Purpose> = const { Cell::new(Purpose::Number) };
    static BY_STEPS: Cell<bool> = const { Cell::new(false) };
    static RAN: RefCell<Vec<Ran>> = const { RefCell::new(Vec::new()) };
    static SETTINGS: RefCell<Settings> = RefCell::new(Settings::default());
}

/// `work` with its runs counted for `purpose`, unless they are counted for one around it already.
pub(super) fn counted<T>(purpose: Purpose, work: impl FnOnce() -> T) -> T {
    let around = PURPOSE.get();
    if around == Purpose::Number {
        PURPOSE.set(purpose);
    }
    let out = work();
    PURPOSE.set(around);
    out
}

pub(super) fn purpose() -> Purpose {
    PURPOSE.get()
}

pub(super) fn ran(run: Ran) {
    RAN.with_borrow_mut(|held| held.push(run));
}

/// A sampled loop holds loads of one buffer by different steps: what the statement for loops in loops leaves out.
pub(super) fn by_steps() {
    BY_STEPS.set(true);
}

/// Whether that was met since this was last asked.
pub fn met_steps() -> bool {
    BY_STEPS.replace(false)
}

/// The runs taken since this was last asked.
pub fn taken() -> Vec<Ran> {
    RAN.take()
}

pub fn set(settings: Settings) {
    SETTINGS.set(settings);
}

pub fn settings() -> Settings {
    SETTINGS.with_borrow(Clone::clone)
}
