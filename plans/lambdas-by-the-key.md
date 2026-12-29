# Lambdas told by their key, and the value numbering pruned

The plan for how two values inside a kernel (a lambda, a fold, an operand) are told the same in `emmy-pure`, and
for the code that goes once they are. It began on 2026-12-28 as "lambdas told by the walk", at the owner's word
("Run an opus agent to do the audit and come up with a plan for fingerprint for lambdas and then pruning"). The
owner has since dropped the walk. **The first section is what holds. Everything under "How the plan got here" is
the record, kept for its findings and its counts, and is overruled wherever it speaks of a walk or of `same`.**
Nothing here was run by the session that writes it; each count names who took it.

## What holds: the key alone (the owner, 2026-12-29)

His words, in the proofs session's window, relayed: **"Let's drop the walk altogether then: from proofs and from
the code. It is not particularly useful. Let's focus on the key."** Before it: "But this is pointless. We should
find as many matches as possible and walk rejects a lot of them", and "Yes, replace it" of the sampled key, which
was shown to give one key to two pairs of different kernels.

**The rule.**

- A value inside a kernel is compared by its key alone: its free coordinates by name in one order, the value with
  all its operands put in, each buffer and size seeded by its own name, every trip free, one run.
- A term the key refuses stays alone. That is a lost match and never a wrong one.
- `same`, the comparison with names fixed that step 1 built, is not kept. No walk stands in its place.
- The reader of a term hands the key three things, or the key gives a wrong yes with nothing behind it: a buffer
  the kernel also stores, a recipe or an observer on a fold, and the seed of a fold.

**What stands behind the key,** now that no second reader does: `key_decides`, `free_key` and `free_kernel` in
Lean on `main`; `proofs/walk_terms.json` and `proofs/walk.json` as files of pairs a crate test replays, where the
group `one_key` is simply what the key must find; and the crate's own pairs for the three things above.

**Two things the walk was going to carry.**

1. *The holes of a recipe's pattern,* the extra parameters with no operand. My reading, for the proofs and the
   owner to confirm: they are found by the proved matcher (`Core/TwistRecipes` on `main`) and not by a
   comparison. The summand is read as a product; the factor whose key is the key of the recipe's weight, with
   the score and the pivot put in, is taken out; what is left is the value, and it may read no pivot. Only the
   softmax channel that carries a value has such a hole. Whether anything found today is lost is held by the 52
   spellings of the report on `emmy-pure`: that report expects more to be found, not less.
2. *The list of arguments* a comparison returned. This plan needs none: a parameter is a link to its operand and
   no name, and the results of two terms correspond by their place. A matching of names is needed where a whole
   kernel is found in a store, since the stored body is compiled under the live kernel's buffers. That is the
   lookup's and not this plan's; my reading is that the numbering of the buffers under which the key is least
   gives it.

**The two placements are confirmed by the Lean, on `main`** (relayed by the proofs session; not read here).

*A weight found by its key* (`find_key`, #1873). The factor and the filled weight have one key, so one value at
every trip; so the summand is the weight times the rest by the laws; so the matcher finds the rest as the value,
and the statements for the softmax and for attention apply as they stand. What it asks of the reader:

- take out one copy of the weight and not every copy: in `W * W` the value is `W`, which reads the pivot, so it
  is refused;
- check both later results: the value may read neither the pivot nor, for attention, the sum of the weights,
  and the check looks inside the value's own loops and choices, which a key hides in one leaf;
- keep the pivot and the sum of the weights as loads of their cells in both keys;
- flatten the product first, with signs and constants in front, or `(W * v) * u` and `(-W) * v` are missed;
- run the check for the pivot on the normal form, or `v + m - m` is refused.

Still missed, as today: `W * v / d` until `1 / d` is moved out of the sum, `W * v + W * u`, and a score whose
own loop is cut or turned another way. The variance has no hole, so its whole summand is compared by one key.

*The matching of buffers for the lookup* (`free_match`, #1872). The same label is the same buffer, and any
numbering that gives the least key will do: the stored kernel with each buffer replaced by the live buffer of its
label stores what the live one stores, in every cell. One fault of the built key was found on the way, two live
buffers taken for dead after a squared difference, and sent to the building session with its mend.

**The steps.**

| # | Step | Held by | Needs |
| --- | --- | --- | --- |
| 1 | **The first number: how many questions a compile asks, and what a key costs for each.** The count of step 2 below found the sampled key at 8 ms a question against 0.5 ms for today's comparison | the timing session's measure of the one-run key on a term | the key with free trips inside `Fold::key` |
| 2 | The count again, two columns: today's answer and the key's, at the four places that compare terms; the share refused, by the reason; the fusions that change | itself; it goes to the owner | 1 |
| 3 | The switch: the key decides at the comparisons in `fuse` and at the two maps; a recipe's pattern by the proved matcher | the count's fusions; the 52 spellings; the tests of twisted rewrites | 2, the owner sees the count |
| 4 | Cut the comparison: `same`, the canonical forms (`Lambda::canonical`, `alpha_eq`, `Fold::canonical`), `canonicalize_value` where only `alike` reads it | the same tests | 3 |
| 5 | Cut the workarounds of spelling, one at a time, each where the key finds what it found: the search for a part spelled like the score, the care for a reciprocal, the order of two operands by loop name. Moving a constant factor out of a sum stays a step of its own | the 52 spellings after each cut | 3 |
| 6 | A lambda's construction takes the stable order of the dependencies | the hash-seed test; one restamp at the end | 4 |
| 7 | Prune `numbering/`, `normalize/definitions.rs`, the ordering half of `normalize/canonical.rs`, the runs in `order.rs` | it compiles; the crate tests | 6 |

**What the first count already says about this choice** (the building session's, with the sampled key): today's
comparison says yes to 74 questions of the golden, and the key was refused on 34 of them, by one rule of the
sample that a key with free trips does not have. `same` found every one of the 74 and about a hundred more. So
the second count has one number to watch: of the questions today's comparison answers yes, how many the new key
tells. Each one it refuses is a fusion lost, with no `same` to catch it.

## How the plan got here

The sections below are in the order they were added, the newest of each group first. Where one says "read this
section first", read "What holds" above in its place.

## Set against the report on `emmy-pure` (2026-12-28, later the same day)

A session of the proofs side read `emmy-pure` against the theory, as `emmy-ir` was read. Its report is
`pure/against-theory.md` in the proofs session's notes, with scripts and an experimental repair beside it. It
changes this plan in three places.

**It found that the comparison this plan replaces is wrong today, on `main` too.** The crate calls two different
values equal and the compiler then writes a wrong kernel. Its example, run through the torch front end:
`torch.exp(x[None,:,:] - x.amax(-1)[:,None,None]).sum(-1)` takes the maximum of row `i` and the scores of row `j`,
and comes out as one softmax of row `i`, with answers up to 18.4 wrong by up to 6.4. Three faults, the first two
with one cause, a coordinate compared as "some coordinate" and not as itself:

1. `fuse.rs`, `same`: two coordinates are always equal. Read here and confirmed: the arm is
   `(Value::Coordinate, Value::Coordinate) => true` (`fuse.rs:144`). `alike` compares a text in which the free
   coordinates were renumbered.
2. `Fold::canonical` renumbers each operand's coordinates on their own, and the key at `_fromloop.py:357` adds
   only the set of free coordinates. So `f(x[i,k], y[j,k])` equals `f(x[j,k], y[i,k])`.
3. `fuse.rs`, `cone`: an operand bound under another name than the one it exposes becomes an empty lambda, and
   any two such operands match.

It needs two rows of one tensor in one kernel, as pairwise distances do. No stored kernel that report lifted has
it, and none of 2,304 changes under its repair. I did not run any of this.

**What changes here.**

- *A step 0 ahead of everything:* that report's repair, about 25 lines, with its kernels as failing tests first.
  Compare coordinates by name, the fold's own axis read as the other fold's; keep free coordinates in
  `Fold::canonical`; look an operand up by the name it exposes. It mends wrong answers and it changes fusions, so
  it needs the owner's word against "no fusion changes until the walk is in". The proofs session is asking him.
- *The count of step 3 is taken against the repaired comparison.* Taken against today's, it would report every
  wrong join of the three faults as a match the walk loses.
- *The rule for step 2 is that report's:* coordinates and operands are shared leaves of both sides. The plan's
  walk with every name matched to itself, and a comparison of folds that carries the pair of bound axes down and
  compares free coordinates by name, is that rule. Its kernels A, E, F, G, W, P, Q and the hand-built term of
  fault 3 are the tests of step 2.

**Where the two differ.** That report says a lambda is compared as the owner decided, the fingerprint proposing
and the walk deciding. This plan uses the walk alone, since each place holds the two terms. Both ask for one
entry point that takes two terms and what they share. The question to the owner below stands.

**What it adds beyond this plan.**

- Matching a recipe's pattern by the proved pass, with the step that moves a constant factor out of a sum kept.
  Of 52 spellings it finds 11 that the prototype misses and 8 that `main` misses. That is a reader of the pass
  and comes with it, after the table of operations (`plans/op-table-design.md`).
- A second fault, on the prototype only: no traced layer norm fuses into one pass there, since the traced length
  is a statement (`let f32 n = 100.0`) that the pattern no longer reads as a number. Slower, not wrong.
- A recipe is always applied, with no bound and no knob for the variance. A decision hidden in the crate.

## The walk as built is not safe yet (reported by the proofs session, 2026-12-28)

A proof session checked the walk that landed on the branch and found that it calls 8 pairs of different kernels
the same, from four causes in how it reads a kernel: a trip told by its depth where a sum is taken out of a loop
(the shape of a softmax); where a load stands is not in the graph; a name used twice; sizes in a window dropped.
The building session has the pairs and is to mend them. The note will be `walk/built.md` in the proofs session's
notes. I have not seen the pairs.

So this plan leans on a walk that gives a wrong yes today, and a wrong yes here is a wrong fusion. Two changes:

- **Nothing of step 5, the switch, happens before that mend,** and the 8 pairs are tests of step 2 as well as of
  the walk itself.
- **It bears on the question of a fingerprint in front.** With the walk alone, one wrong yes of the walk is a wrong
  answer. With a fingerprint first, a pair reaches the walk only where the fingerprints agree, so both have to
  fail. That is a second guard, at the price of the fingerprint's own refusals. Before the report I recommended
  the walk alone; I would now leave that open until the walk is mended and it is known whether those 8 pairs
  share a key.

## Answers from the session that owns the walk's proofs (2026-12-28)

Relayed by the proofs session. They are at the end of `walk/built.md` in its notes; the Lean behind them is not on
`main` yet. Its marks: LEAN for proved, ARGUED, SHOWN for run on a scratch copy of the built walk.

1. **A lambda with every name matched to itself is covered** by a short corollary of `walk_sound` (LEAN): start
   the walk with every name already matched to itself. One condition: the proof has no free coordinates, so they
   have to be loops around both bodies, in one order shared by both. Numbering each side on its own is the fault
   of the recipe matcher again. Comparing them by name works too, with bound axes handled the usual way (ARGUED).
2. **A parameter that is `-inf`.** The walk uses nothing about a leaf being finite (LEAN). The danger is a step
   ahead of the walk that cancels: `p - p` is not nought at `-inf`. Checked here by reading: the spelling of a
   lambda's values does cancel. `like_terms` in `normalize/canonical.rs` merges like terms and drops one whose
   multiple comes to nought, whatever the term is. That is today's behaviour and not this plan's, and it stands
   on "a loaded value is finite". It is a thing to settle when that spelling is replaced by the proved pass.
3. **A sum through several definitions is one sum only where all its terms have one type.** "States no type" is
   the wrong test: with `x` and `y` at `f16` and `z` at `f32` the two orders are two kernels (ARGUED). The proved
   walk does not join nested sums either; the reader does that first. So step 4 of the plan reads a sum of three
   or more as a set only among terms of one type. It needs no arithmetic and is safe at infinities.
4. **Today's entry point of the walk must not be used for a lambda** (SHOWN, 20 pairs). It says "the same" for a
   lambda with two parameters exchanged and for `x[i, k]` against `x[j, k]`. With names matched to themselves
   both get a no, and nothing got a wrong yes. Lost with names fixed: sums and products of three in another
   order, and `p + 2p` against `3p`.
5. **A key in front would have stopped the wrong answers of the built walk.** Of the eleven pairs of different
   kernels it calls the same, eight have two keys and three have no key at all. Four mends of 13 lines remove
   every wrong yes that session ran; the building session has them.

**What this settles in the plan.** The fingerprint goes in front, as the owner said at the start: "lambdas are
told by a fingerprint too". The agent's proposal to use the walk alone is not taken. Every one of the eleven
wrong answers would have been stopped by a key: eight by two different keys, and three because a kernel with no
key is compared with nothing. The built walk is not the proved one, so a second guard that does not share its
faults is worth the fingerprint's refusals. A lambda the fingerprint refuses is found only where two lowered
bodies are equal as they stand. So the count of step 3 has three columns: joined by the canonical form, by the
key with the walk, and by equal text.

## The key decides for lambdas: the owner's ruling, and the cuts it allows (2026-12-29)

Read this section first. It replaces what the sections below say of a key, and puts the measuring ahead of
everything else.

**The ruling,** in the proofs session's window. He asked: "Why not use fingerprint for lambdas then?", and "I
think it allows removing a bunch of code, no?". Asked whether the key should decide for lambdas where it is proved
to tell, he said: **"Yes, plan on it, let's do the cuts"**. This overrules the pick recorded below ("No key in
front"), which the proofs session had made by his leave an hour before.

**What it says.**

- For a value inside a kernel (a lambda, a fold, an operand), with names fixed, **the key decides where it is
  proved to tell.** The key is the one of `walk/parameters.md`, section 4: the names of the free coordinates in
  one order, and the fingerprint of the value with all its operands put in, one loop around it for each of those
  coordinates, each buffer and size seeded by its own name. So there is no labelling and no search.
- Where the key refuses, `same` decides, the comparison with names fixed that this plan already has. A term
  neither tells stays alone: a lost match, never a wrong one.
- It holds for lambdas only. For whole stored kernels the fingerprint still proposes and the walk decides.
- The plan may not depend on which key it is. A key with every trip free is being prototyped beside the key of
  sampled cells, and would refuse fewer terms.

**Why it removes more than the comparison alone.** Any comparison by the theory's tools removes the private
canonical forms. A key that follows the laws also removes the code that works around spelling, which a
comparison of structure needs because it knows no law: operands put in an order by the name of a loop, the care
for a reciprocal in a pattern, the search for a part spelled like the score. Each of these goes only where the
key is shown to find what it found.

**Not known yet, and measured before any code goes.**

1. Of the terms `emmy-pure` compares, how many get a key and how many are refused, by the reason. Of the stored
   kernels 758 of 1,642 are refused; nobody has counted terms.
2. The time of a key on a term. A kernel's key is about 0.3 ms at the median with names fixed, after the cuts to
   its time.
3. That every pair of `proofs/walk_terms.json` gets the right answer by the key alone, and what the key says
   where `same` says "not told" (a sum of three in another order, `p + 2p` against `3p`).

If most terms are refused, `same` carries the load, the saving shrinks to the canonical forms, and that goes to
the owner with the count before anything is cut.

**The order.**

| # | Step | Held by | Needs |
| --- | --- | --- | --- |
| 1 | The key of a term, and `same`. No compile calls them | `proofs/walk_terms.json` by each of the two alone; the fix's kernels | nothing |
| 2 | **The count, three columns:** at every place that compares two terms, today's answer, the key's, and `same`'s; with the three measurements above | itself; it goes to the owner as pairs, as fusions that change, and as the share refused | 1 |
| 3 | The switch: the key decides, `same` where it refuses. The comparisons in `fuse`, the two maps, a recipe's pattern | the count's fusions; the 52 spellings of the report on `emmy-pure`, none found today lost; the tests of twisted rewrites | 2, the owner sees the count |
| 4 | Cut the canonical forms: `Lambda::canonical`, `alpha_eq`, `Fold::canonical`, their memos and bindings | the same tests | 3 |
| 5 | Cut the workarounds of spelling, one at a time: the search for a part spelled like the score (`_factored`), the care for a reciprocal in `Fold::spelled`, the order of two operands by loop name. Moving a constant factor out of a sum stays unless the key is shown to find those rows without it | the 52 spellings after each cut | 3 |
| 6 | Construction of a lambda takes the stable order of the dependencies | the hash-seed test; statements of lowered tiles change order, for the one restamp | 4 |
| 7 | Prune: `numbering/`, `normalize/definitions.rs`, the ordering half of `canonical.rs`, the runs in `order.rs` | it compiles; the crate tests | 6 |
| 8 | If the key tells nearly every term: `same` shrinks to what the refusals need, or goes | the count of step 2, taken again | 3 |

From the proofs' side, coming: the exact class of terms in which the key decides, as a use of the general
theorem on test sets with names fixed, with its refusal in one sentence; and pairs in `walk_terms.json` where the
key says one value and `same` says "not told", so a crate test holds the key to them.


## The count is in, and it says stop before the switch (2026-12-29)

Steps 1 and 2 are done on the prototype (`f24494fda`), by the building session. Its tables are in its
`plans/rebuild.md`, "Step 2, the count". What follows is its report; nothing was run here. The count was taken
with a patch at the four places that compare terms, on a fresh lowering of the RTX 5090 golden's programs (419
of 439) and one run of the suite. Both of the owner's conditions are unmet, so it stops for his word.

**Whether a value is the score of a pivot, distinct questions:**

| Today | `same` | The key | Golden | Suite |
| --- | --- | --- | ---: | ---: |
| no | no | no | 38,294 | 34,659 |
| no | no | refused | 29,211 | 18,788 |
| yes | yes | yes | 40 | 460 |
| yes | yes | refused | 34 | 225 |
| no | yes | yes | 14 | 18 |
| no | yes | refused | 54 | 20 |
| no | no | yes | 0 | 287 |
| yes | no | refused | 0 | 3 |
| no | yes | no | 0 | 1 |

- **The key is refused on 43% of the golden's questions and 35% of the suite's, and on 34 of the golden's 74
  yeses.** Nearly all refusals are one rule of the sample: a loop that loads one buffer at its trip more than
  three times by different steps, which is what a softmax does.
- **One fusion would be lost:** 3 questions in one kernel, attention over a cache under a mask. The value is one
  by a law: `1.0 * m - s`, then `0.0625 * t` plus that, in two statements against one sum. Today's canonical
  form finds it, `same` does not, and the key is refused there.
- **`same` finds 68 and 38 questions that today's comparison misses,** and the key agrees wherever it tells. The
  287 where the key alone says yes are one test kernel whose two values are nought everywhere.
- **Time on the golden:** today 336 s, `same` 109 s, the key 3,393 s.

**The two maps.** Every pair today's key calls one is one by `same`. The key of a term finds part of them and is
refused on the rest; 71% and 66% of a tree's terms get one. The keys of a tree cost 339 s where its canonical
forms cost half a second. `same` calls 4,808 more pairs one on the golden's trees, 4,244 of them apart today by
the names of their results alone. A term and a pass-through around it are one value to `same` (586 pairs), so a
map by value must not join those.

**What it shows.** `same` carries nearly everything and is cheaper than today's comparison. The key adds the
laws, refuses the recipes' own shapes until trips can be free, and costs about ten times today's comparison.

**My reading, for the owner's decision.** The ruling was that the key decides for lambdas where it is proved to
tell. Measured, it tells about half of what matters and at a high price, so the choice is between:

- *Switch to `same` now, leave the key until trips can be free.* The canonical forms and the numbering go
  (steps 4, 6 and 7). The workarounds of spelling stay, since only a key that follows the laws lets them go
  (step 5 waits). One kernel loses a fusion until the laws on a sum with multiples are applied ahead of `same`
  or a key tells it; what that costs that kernel is to be measured and put to him.
- *Wait for the key with free trips* (#1869), then count again. Nothing is cut until then.

I would take the first. `same` is the proved comparison, it is cheaper and finds more than today, and the cuts
it allows are the large ones.

## The sampled key is to be replaced, and the order is with the owner (2026-12-29)

Reported by the building session. The owner said "Yes, replace it" of the sampled key, relayed by the proofs
session: the inside of the one function that gives a key becomes the key with free trips. So `Fold::key` is not
mended in place; no compile reads it, and nothing switches before its inside has changed. The two pairs the
kept-cells key joins are a red crate test of the fingerprint until then.

The split the count has for the two maps: of the golden's 18,194 terms of a tree, 2,789 got a key over every
trip, 10,212 over kept cells and 5,193 none; in the suite 75,813, 54,121 and 68,033. The kept-cells column
decides nothing.

The building session asks him for the order: the new key first, or the lambdas' switch.

**My reading changes with this.** Above I would have switched to `same` at once. That was before the replacement
of the key was decided. With it decided, the new key comes first, then the count is taken again, then one
switch:

- most of the key's refusals were one rule of the sample, which a key with free trips does not have, so the
  count will look different;
- a switch changes fusions, and switching to `same` now and to the key later is two rounds of that;
- the one kernel that loses a fusion under `same` alone may keep it under the new key.

If the second count still shows the key refusing or slow, the switch is to `same` alone, as the first choice
above says, and nothing was lost by asking.

## Where the key decides, it is the key over every trip (2026-12-29)

A constraint from the proofs session, from a finding of that night (shown, its note `fingerprint-time/free-trips.md`;
not run here). It replaces every line below that lets a long term be read by its kept cells.

**The kept-cells key gives one key to two different kernels once they are too long for the run over every cell.**
Two pairs: `s <- add(s, x)` against `s <- multiply(s, x)` over many trips, which shows from about 5,000 trips;
and `X[a / 1000, b / 1000]` against `X[b / 1000, b / 1000]`. For a whole kernel that costs a walk. For a term,
where the key decides with nothing behind it, it is a wrong fusion.

**So:**

- Where the key decides, it is the key over every trip, which is exact (`every_point` in `Core/KeyDecides`).
- A term too long for that is "not told" and falls to `same`. The kept-cells key never decides for a term.
- Step 1 as built reads a long term by its kept cells. That part has to go before step 3, the switch. The
  building session is asked by the proofs session to say what its key of a term runs.
- "The key of a term" is one function whose inside may change. What may replace the run of every trip is a key
  with every trip free: one random number for each trip and one run of the body. Measured by the proofs side on
  the stored kernels it gives 1,632 of 1,642 a key with no wrong join found, at a cost linear in the body. Its
  Lean statement, `free_key`, is in #1869, being built. Whether it is taken is the owner's.

The count of step 2 therefore says, for the terms `emmy-pure` compares: how many run every trip, and how many
are too long and fall to `same`. The earlier third class, "sampled", is gone.

## Built so far

**Step 1, the key of a term and `same`** (on `prototype/subroutine-three-steps`, by the building session; its
report, seen on the remote and not run here). No compile calls either.

- `emmy_pure::same::same`, a port of the Lean session's `same.py` onto `Fold` and `Lambda`. A statement it does
  not read is "not told".
- `Fold::key`: the free coordinates and sizes by name, and the fingerprint of the term lowered with a loop for
  each free coordinate and a store of each result, buffers seeded by name. Every trip where the body is short,
  the kept cells else. The four words stay in the run and 128 bits are compared. It refuses by name a fold with
  a recipe or an observer, a fold that starts at another value than its operation's own, and a load of a buffer
  the kernel stores; a crate test holds the three.

On `proofs/walk_terms.json`, 42 pairs, each of the two alone:

| Group | `same`, both ways round | The key |
| --- | --- | --- |
| `one_value`, 11 | 22 of 22 yes | 11 of 11 one key |
| `one_key`, 7 | 12 of 14 yes; not found: an operand a maximum has twice | 7 of 7 |
| `one_by_a_law`, 2 | 0 of 4 | 2 of 2 |
| `two_values`, 22 | 0 of 44 | 0 of 22, none refused |

Its three notes: the file names the values of every lift alike, so the replay gives each lift names of its own
(a compile's names are unique already); a fold's own start is its neutral value or the bounded number a kernel
starts it at, any other is refused; a long term is read by its kept cells, by the rule of a kernel's key.

Next there: both through the Python extension and held to the kernels of #1853, then the count in three columns
with the times, put to the owner before anything is switched.

## The class in which the key decides, and what the reader of a term owes (2026-12-29)

From the Lean session's note `walk/key-decides.md` in the proofs session's notes, with `key_decides` and `put_in`
in `Core/KeyDecides` on `main` since #1867. This is the "exact class" that step 3 above waited for.

**The class, in its one sentence:** two values have one key exactly where they have the same free coordinates and
are one value by the laws, if the kept places are a test set for them. What the key cannot read, or what the kept
places are not proved to tell, is "not told", and that value stays alone. `put_in` adds that one may then stand
for the other inside any larger value. It does not depend on how trips are sampled.

**What it asks of the build.**

- *Run every trip where the term is small.* That is exact and asks nothing (`every_point`). With sampled trips a
  softmax with the maximum of another row is refused at 80 trips ("loads one buffer more than three times, by
  different steps"), so today's sample can refuse the recipes themselves. A key with every trip free is being
  prototyped and should remove that refusal.
- *How wide the key is.* The chance is below `2^-60` for a million operations only if each value keeps four words
  of 61 bits through the run, two in each half, as `fingerprint/model.rs` does. A key cut to 64 bits does not
  have it. My reading for the plan, to be confirmed: the run keeps the four words, and what two terms are
  compared by is no narrower than the 128 bits the crate makes of them today.
- *Three things the reader of a term must hand the key, or it gives a wrong yes with no second reader behind
  it:* a buffer the kernel also stores and the value loads; a recipe or an observer on a fold; the seed of a
  fold where it is no literal start. The fingerprint is not given these today, so a reader that forgets one
  joins two folds that differ only there. `walk_terms.json` cannot say such pairs yet, so the reader is held to
  pairs of the crate's own for the three.
- *What fails loudly, and leaves the term alone:* a loop over a window, a read of a recurrence, a spelled
  infinity, a quotient by a size that may be nought, a size read as a value only, and with sampled trips a trip
  as a value or a test on two loops.

**Two limits.**

- At an infinite loaded value `p - 2p` and `-p` get one key and differ on the card. It rests on the standing
  assumption that a loaded value is finite, and today's spelling of a lambda's values does the same.
- A parameter with no operand, as in a recipe's pattern, is a free name and the key does not decide it. There
  the walk stays, or the roles are tried one by one with the key.

**What the key may not be used for.** Four new pairs of two values: `a * (b + c)` multiplied out, a loaded factor
moved out of a sum, `x / 3` against `x * (1 / 3)`, a minus moved through a maximum. So moving a factor out of a
sum, which a recipe and the scale of a stored weight do today, stays a step of its own and is not found by the
key. That settles the open half of step 5 above: it stays.

**The file.** `proofs/walk_terms.json` has 42 pairs with a new group `one_key` of 7 (a sum and a product of three
in another order, a sum in an operand, `p + 2p` and `3p`, `p / 4` and `0.25 * p`, an operand twice in a maximum,
scores in another order): the key must call them one, and a no of `same` is no fault. Shown by that session on
the prototype's fingerprint with buffers seeded by name: every trip of 4, all 42 right; 80 trips with a few
kept, no wrong join, 2 matches lost and 1 pair refused.

## Where this stands, and what is built to (2026-12-29)

Read this section first. It replaces the later sections wherever they differ: the lowering of a lambda to a body,
the entry point with fixed names, the parameters matched by a search, and the fingerprint in front.

**The three things the plan waited for have come.**

- The fix of the wrong comparison is on `main` (#1853, merged). It is not merged into the prototype yet, and one
  kernel stays wrong there after the merge (see "A key that numbers coordinates away").
- The walk is mended on the prototype (`486431e0c`, four ways it called two kernels one).
- The Lean session worked out the algorithm the owner asked for: `walk/parameters.md` in the proofs session's
  notes, with a comparison of about 100 lines of Python beside it (`parameters/same.py`). Its Lean and its file
  of pairs, `proofs/walk_terms.json`, are in pull requests #1854 and #1862, open when this was written.

**The algorithm: nothing is searched. A parameter is a link to its operand, and no name.** Parameter `p` of one
lambda meets parameter `q` of the other exactly where their operands are the same value. So where the comparison
comes to a parameter it goes on into the operand, and every name that is left (a coordinate, a buffer, a size) is
matched to itself. It is one function on the terms themselves, `same(u, v, B)`, with `B` the pairs of bound axes
from the inside out. No lambda is lowered to a body, and the walk of kernels (`fingerprint/walk.rs`) is not what
runs.

- A coordinate: the innermost pair of `B` that holds either name decides; with none, the two names are equal.
- A load: the same buffer, type and component, the indices compared in order. A literal: equal.
- An operation: the same operation and stated type; operands in order, or for `+`, `*`, a maximum and `==` each
  operand of the left given the first free partner on the right that is the same, with no going back.
- A fold: the same extent, window, operation, start, recipe and channels; then the results of the two lifts at
  their places, with the pair of the two axes put in front of `B`.
- It ends, since terms have no cycles, and costs at most `k * k` comparisons at a node of `k` operands.

**Against the search I wrote into this plan:** that rule is sound too, and the Lean session would not build it.
It costs up to `k!` matchings where `k` parameters tie, and it loses `a * exp(b)` over `(X, X)` against
`a * exp(a)` over `(X)`, since a one-for-one matching forbids one name meeting two. The search stays in one
place: the pattern of a recipe, whose extra parameters have no operand and are holes.

**What is proved and what is shown** (its marks). Proved: the comparison with fixed names is right and complete
(`walk_fixed`, `fixed_right`), and putting in graphs that are alike keeps two graphs alike (`parts_right`). Shown,
on the 265 cases of the realization corpus with one change made to each term: 3,969 pairs, no wrong yes. The
examples of this plan and the kernels of the fix come out right. Argued and not proved: that no going back is
needed, and the cost.

**What stays lost.** A sum or a product of three in another order: the reader joins an inner sum into the outer
one only where it has the outer one's type, and with that all 16 such pairs of the corpus are found. `p + 2p`
against `3p` belongs to the normal form of expressions and not here.

**Overruled by the owner the same day, see the first section.** *No key in front: decided for the owner by the proofs
session, 2026-12-29.* It showed him this point with two others and he answered "Decide all three". Its decision, which
he can overrule: compare by `same`, and take a key only where the two map lookups (`share_common_cones`, `survivors`)
measure slow. Its reasons: the comparison with names fixed is linear on what was measured and searches nothing, and a
key for a value inside a kernel is where a name numbered away gave the wrong kernel twice. A key, if a map needs one,
keeps every name the value reads from around it, as `canonicalize_value` does on the prototype. What follows is how
the point stood before.

**The key in front was the one point left for the owner.** He said "lambdas are told by a fingerprint too". The
Lean session says a key is needed only if the two maps are measured to be slow without it, and gives its shape:
the free coordinates by name in one order, and the fingerprint of the value with its operands put in, never
seeded by them. As a key it only proposes and the comparison decides. I had kept a key in front as a guard
against the faults of the built walk. That reason is gone: this comparison is not the built walk, and its
faults were in how a kernel's stores and sizes are read, which a term has not.

**The order to build in.**

| # | Step | Held by | Needs |
| --- | --- | --- | --- |
| 1 | Merge `main` into the prototype, with the fix | the fix's ten tests; its test of matrix-product scores over two rows goes red there | nothing |
| 2 | `same(u, v, B)` in `emmy-pure`, as the note states it, with the reader's joining of sums and products of one type. First use: `alike` in `fuse`, which mends the kernel of step 1 | `proofs/walk_terms.json` replayed (34 pairs); the fix's tests | #1862 on `main` for the file |
| 3 | The count: every comparison asked both ways, the canonical form and `same`, over the corpus and one run of the suite | itself; the result goes to the owner as pairs and as fusions that change | 2 |
| 4 | The switch: the comparisons in `fuse`, the two maps (`tree.rs`, `_fromloop.py`), a recipe's pattern by the search with holes | the count's fusions; the tests of twisted rewrites and the total lift | 3, the owner |
| 5 | Remove `Lambda::canonical`, `alpha_eq`, `Fold::canonical`; construction takes the stable order of the dependencies | the hash-seed test; statements of lowered tiles change order, for the one restamp | 4, the owner |
| 6 | Prune: `numbering/`, `normalize/definitions.rs`, the ordering half of `canonical.rs`, the runs in `order.rs` | it compiles; the crate tests | 5 |

Steps 1 to 3 change no fusion and need no ruling. The table of steps further down has the files and the line
counts; its steps 1 and 7 (the bits of a literal in a body's hash, the small order for operands) are unchanged.

## Step 0 is a draft pull request (2026-12-28)

The owner: "Sure, start an opus subsession for the fix". The session's pull request is #1853 against `main`,
"Fix wrong values from a softmax or variance fused across two different rows", a draft while the full suite and
the other cards' golden tests run on kenshin. Read here in its diff, not run:

- Two coordinates are equal only under one name (`fuse.rs`); a fold's canonical form keeps every coordinate's
  name, the axis it binds too (`fold.rs`); an operand is looked up by the name it exposes. The core is 15 lines
  shorter.
- **A fourth wrong answer, found by that session:** two sums over loops of different lengths were merged as one
  factor of a product. This is the possible fault this plan's agent named under "Risks", and it was real. The
  same repair mends it.
- It reports ten tests red on `main` and green on the branch, and no stored kernel moved: all 10,039, goldens
  and corpus, with the same identity and lowered text.
- **What the repair gives up:** a fold's canonical form no longer ignores the name of the loop it binds. So two
  equal reductions over loops of two names are two terms at the two map lookups. That is a lost match and never
  a wrong one, the count on the stored kernels says it does not occur there, and the walk of this plan gets it
  back by matching the bound axes.

## A key that numbers coordinates away compares no two values of one kernel

The session that wrote the report on `emmy-pure` ran the fix's source changes on a copy of each branch (its
report, relayed by the proofs session; not run here):

- On `main` with the fix every one of its kernels is right, the fourth included.
- **On the prototype with the fix, a softmax over matrix-product scores of two different rows is still wrong.**
  `alike` compares the exact keys of two lowered folds. On the prototype the exact key is the text under names by
  first use (`identity::canonicalize_identity`), which renumbers the free coordinates, so two different rows look
  the same. The fix's own test `softmax-matmul-scores-two-rows` has that shape and should go red when `main` is
  merged into the prototype. The building session is told.

The rule for this plan, which the report and the walk's proof session both state: **a key that numbers
coordinates away is right for naming a whole kernel and wrong for comparing two values inside one kernel.** So:

- `alike` may not compare exact keys of the prototype's kind. Until the walk decides it, it needs a key that
  keeps the free coordinates by name.
- The key of a lambda or a fold in front of the walk seeds each coordinate by itself and each parameter by what
  it is bound to, and never numbers a coordinate by where it is first met. The proof session is asked to confirm
  that in its note on parameters.

## Parameters are matched by the walk's own search (the owner, 2026-12-28)

His words, on the matches lost with every name fixed: "The parameter matching can probably be fixed by
optimization". Earlier he called the walk's matching of names "optimization that tries to match names". Taken
into the plan as the rule of the entry point of step 2, in place of "every name matched to itself":

- **What is forced is given to the walk as its starting matching:** a coordinate with itself, a free name with
  itself, a result with the result at its place.
- **Parameters are left to the search.** The walk may pair parameter `i` of one lambda with parameter `j` of the
  other only where the operands bound to them are the same value, asked the same way, going down.
- **The matching it returns is the list of arguments,** which is what `call_right` says of a walk that matches
  two values. The caller reads the permutation off it.

What it buys: two lambdas with their parameters in another order are found the same where their operands follow,
which the canonical form does not find today. `a - b` over the operands `(X, Y)` against `b - a` over `(Y, X)` is
one value; against `b - a` over `(X, Y)` it is two, since `a` may pair with `b` only if `X` is `Y`. And
`x[i, k]` against `x[j, k]` stays two, since a coordinate pairs with itself alone.

What it does not buy: a sum of three in another order, and `p + 2p` against `3p`. Those are laws and no names.

For the proofs: this is the walk as proved, started from a partial matching and with a condition on which names
may meet. A condition only removes matchings, so `walk_sound` covers it as it stands; that reading is mine and
goes to the proofs session with the next message.

## In short

- About 2,800 lines can go for 150 to 210 added.
- **No place that compares lambdas needs a hash.** Each one already holds the two lambdas, so the walk alone can
  answer. The plan uses a fingerprint only in its count. This is the one point where it departs from the owner's
  words, and it is put to him.
- The one likely gap is a sum of three or more terms, or a sum split over several definitions. The proved walk
  pairs the operands of a sum in any order; the walk as built pairs two.
- Two things the brief assumed do not hold. A lambda never holds a loop or a fold: it refuses every statement
  that is not pure, and only a load, an assignment, a constant, a choice and a read of a recurrence are. And
  `tests/compiler/numbering/` is no data of the numbering module: it states the walk's step that compares the
  values of one body, and it stays.

## The audit: who reads the numbering and a lambda's canonical form

Paths are under `crates/` unless they start with `emmy/`. The kinds: (a) are two lambdas the same, (b) a key in a
map, (c) an order a later reader depends on.

| Reader | What it asks | Kind | Can the walk serve it? |
| --- | --- | --- | --- |
| `emmy-pure/src/lambda.rs:61` `normal_body`, at every construction and rename | the order of statements by value numbers, then the spelling of each value | c | No walk needed: any order that follows the dependencies and is a function of the input does |
| `lambda.rs:328, 359` `canonical`, `alpha_eq` | one operation a definition, the order, names by place | a | Yes |
| `fuse.rs:140, 307` | two lambdas equal | a | Yes |
| `fuse.rs:120-137` `alike` | the exact key of two lowered folds | a | Yes, and it should find more: today it finds only folds written alike |
| `fold.rs:780` `Fold::canonical` | names by place, re-sorted through `normal_body` | a | Yes, with a comparison that goes down the operands |
| `tree.rs:250-283` | a map keyed by a canonical lambda and two lists of names | b | Yes: key on the two lists and compare inside |
| `emmy/compiler/pipeline/passes/tile/_fromloop.py:357` | a dict keyed by a canonical fold and its free axes | b | Yes: a scan does, the edges being the arguments of a few products |
| `emmy-ir-py/src/body.rs` `normalize_lambda_body` | the same body | none | One caller, a test on one statement. It goes |
| `emmy-ir/src/body.rs:296` `exact_hash` | what equality of two bodies leaves out | b, in one process | No walk. The bits of each literal in order are enough, so it needs no `Key` |
| `body.rs:1296` `Subroutine::number` | the number of a call | none | Only the numbering calls it. It goes with the module |
| `normalize/canonical.rs` `ranked`, `affine_sum` | `Key` as an order of operands | c | A small order of its own, about 25 lines |

**Nothing stored or read across processes depends on it directly.** One indirect effect: a tile's identity is the
text of the Loop IR its term lowers to, so the order of statements inside a lift reaches it.

**No later pass relies on a rewrite of it.** `one_operation_per_definition` has one caller, `Lambda::canonical`,
and its result is only compared. `canonical_values` does change what is written, and it stays.

| What keeps what alive | Lines |
| --- | ---: |
| The order of statements: `numbering/values.rs`, `block.rs`, most of `key.rs`, the runs in `order.rs`, `ordered` and `fragment_order` | about 2,350 |
| Equality of lambdas: `normalize/definitions.rs`, `Lambda::canonical` | about 350 |
| Equality of folds: `Fold::canonical` | about 80 |
| The key of a memo and the order of operands: a corner of `key.rs` | about 60 |

## What a lambda is to the walk

**The least machinery: lower the lambda to a body, and walk it with every name matched to itself.**

```text
p  = load _p0[0]     a parameter that is read as a value
...                  the statements, as they are
r0 = <result 0>
_r0[0] = r0
```

- A parameter read in an index stays a free name, renamed by its place. The walk reads it as a size. As a load it
  would be refused as a loaded value in an index.
- Every other parameter is a load. An expression over free names alone is one leaf of text to the walk, where
  `a * b` and `b * a` differ.
- A result goes through an assignment, since a store of a free name is refused.
- The walk returns the first renaming it finds, which is wrong here: `load X` must not match `load Y`. So one
  more entry point, where a name is matched with itself alone. With `_p<i>` and `_r<i>` on both sides that one
  rule covers parameters, results and buffers.

It is the least because the walk's graph, its budget and its refusals are used as they are, and `run.rs` is not
touched.

**Folds.** A comparison of two folds goes down their operands in place, compares the two lifts by the walk, and
then the start, the combine, the twist, the observer and the range. `alike` keeps lowering the two folds, since it
has to see through another split between lift and operands; it answers "equal exact key, or walked the same".

**Unchanged from today:** parameters in another order are two lambdas, and so are results in another order. A
stated type is part of the comparison.

| Spelling | The canonical form today | The walk as built |
| --- | --- | --- |
| Other names; another order of statements | one | one |
| Named steps, or one nested expression | one | one |
| Operands of a commuting operation the other way | one | one |
| `a > b` as `b < a`; a fold of literals; a sum inside one expression | one | one, since the spelling of each value still runs at construction |
| **A sum of three or more terms under other names:** `(x + y) + z` against `(z + y) + x` | one | **two** |
| **A sum split over definitions that state no type and are read once** | one | **two** |
| One value computed twice; a definition nothing reads | two | one |
| An index computed inside the lambda; a read of a recurrence; a load of several values | one | refused |

**To lose nothing on the two rows of sums,** the walk reads a sum as its set of terms with their multiples,
through nodes that state no type. That is no new law: the proved walk pairs the operands of a sum in any order and
knows that a multiple goes through it. Patterns in the recipes are mostly sums of two terms, so the count may be
nought (inferred).

**For what the walk refuses,** two lowered bodies that are equal as they stand are the same. That is one line and
keeps lambdas that are written alike.

## The plan

| # | Adds | Removes | Held by | Needs |
| --- | --- | --- | --- | --- |
| 1 | The bits of each literal in `Material`, about 10 lines | `Key` in `body.rs`, about 10 | the two tests of the exact key in `body.rs` | nothing |
| 0 | The repair of the comparison from the report on `emmy-pure`, about 25 lines, its kernels as failing tests first | nothing | those tests; both recipes still fuse on the corpus; `emmy golden check` changes nothing | the owner's word |
| 2 | The walk with names matched to themselves (about 15); a comparison of two lambdas with its lowering (about 40); a comparison of two folds (about 50); two bindings. No compile calls them | nothing | crate tests, one for each row of the table above | nothing |
| 3 | **The count** (below) | nothing | itself | 2 |
| 4 | Only if the count finds sums: the set of terms in the walk, about 60 | nothing | the proofs' pairs stay at no wrong join; the count reaches nought | 3 |
| 5 | The switch at `fuse.rs:140, 307, 120`, `tree.rs:278`, `_fromloop.py:357` | `Lambda::canonical`, `alpha_eq`, `Fold::canonical`, their memos and bindings, about 140 | the Tile tests of twisted rewrites, normalization and the total lift; the count's fusions | 3, 4, the owner |
| 6 | Construction takes the stable order of the dependencies | `ordered`, `fragment_order`, `normalize_lambda_body`, about 145 | the lambda tests; the test that a golden program lowers alike under every hash seed | 5 |
| 7 | A small order for operands in `canonical.rs`, about 25 | `numbering/` (2,130), `normalize/definitions.rs` (310), the runs in `order.rs` (about 80), `Subroutine::number`, three helpers of `subroutines.rs` | it compiles; the crate tests | 5, 6 |
| 8 | The documents: both crates' `ARCHITECTURE.md`, `emmy/compiler/ir/ARCHITECTURE.md`, `README.md` | the text on numbering | a search for the word | 7 |

Step 5 comes before step 6: `Fold::canonical` relies on construction to sort the statements, so the other order
loses matches without saying so.

**The count, in two parts.**

1. *A test that stays until step 5.* `case_target_tile` in `tests/compiler/helpers.py` lifts a case of the
   realization corpus with no card; there are 265 case files. Take every lift, observer and combine, and the cone
   of each definition. Compare all pairs of one case with as many parameters and results. Fail on a pair the
   canonical form joins and the walk does not. Print the other direction. Say how many cases do not lift today.
2. *One run of the suite on a branch that is not merged,* with each place that compares lambdas asking both ways
   and logging each disagreement. It is needed because one of the comparisons exists only inside fusion. The
   writer's cleanup was counted the same way. `alike` is logged apart: it should only gain.

Both go to the owner as pairs, and as fusions that change.

**Net:** about 2,800 lines out and 150 to 210 in.

**Not needed:** a fingerprint or a hash kept on a lambda or a fold; one operation a definition; a change to the
run; loops, folds or windows on this path; parameters matched in any order; deleting `tests/compiler/numbering/`.

## Risks

- Step 5 can change fusions both ways. More matches in `alike` mean more twisted folds.
- Step 6 changes the order of statements in lowered tiles, so tile identities and the emitted code. Operands and
  roles are found by name and not by place in the code read (inferred), so roles should hold. The change belongs
  in the one restamp at the end.
- Step 6 can expose an order that follows a hash set, which the canonical order hides today. The hash-seed test
  is the guard.
- **A possible fault today, not shown:** `Fold::canonical` renames the bound axis to `_a0`, and the agent reads a
  fold as not holding its axis's extent. If so, a sum over `k < 4` and the same sum over `m < 8` look equal at
  `_fromloop.py:357`. The glossary says a fold keeps the range of the axis it binds, so this may be wrong. Write
  the test in step 2.

## For the owner

| Question | The agent's recommendation |
| --- | --- |
| Every place that compares lambdas already holds the two. May the walk decide alone, with no fingerprint in front? | The agent said yes. **Not taken, see the answers above:** the fingerprint goes in front, as the owner first said, since it would have stopped all eleven wrong answers of the built walk |
| If the count finds sums the walk misses, is the walk taught to read a sum of three or more terms of one type as a set? | Yes, and only if the count is above nought |
| May lambdas the walk refuses stay apart, if the count shows no fusion changes? | Yes |
| May the statements of a lowered kernel keep the order they were written in, with the change taken by the final restamp? | Yes |

## For the proofs

1. Does `walk_sound` cover a lambda as a kernel whose parameters are loads of their own buffers and whose results
   are stores, with every name matched to itself?
2. A loaded value is taken to be finite. A lambda's parameter can be `-inf`, the start of a maximum. Do the
   walk's steps hold there, above all like terms that cancel in a sum?
3. Is a sum taken through definitions that state no type one sum, rounded once?

## Checked by the session that started the agent

Read in the copy of `ca1249a2b`: a lambda refuses a statement that is not pure (`emmy-pure/src/lambda.rs:94-97`);
`_fromloop.py:357` keys a dict by `edge.canonical()` and the free axes; the walk has one entry point, `walk`, and
its `meet` takes the first pairing of two names (`fingerprint/walk.rs:454-463, 691`); `Fold::canonical` renames
the bound axis to `_a0` (`fold.rs:780-793`). Not checked: the line counts, the claim on a fold's extent, and how
many corpus cases lift.

**Where the plan departs from the owner's words.** He said a lambda is told by a fingerprint too. The plan uses no
fingerprint: the walk decides each pair it is handed. It meets what the decision was for, that no canonical form
is owed, and it is his to accept. I agree with it: a fingerprint is for finding a kernel among many stored ones,
and here both lambdas are in hand.

**One thing to add to the plan.** `canonical_values`, the spelling of each value at construction, stays. It is a
required form at the level of expressions, which the theory keeps, and it is what makes four rows of the table
come out as one. It is to be replaced by the proved pass over the table of operations when that is built, and
that change needs the same count.
