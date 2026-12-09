---
name: refresh-prior
description: >-
  Work the prior reproduction gate's backlog: the misses a nightly refit could not fix and the pools whose walk raises.
  Use when the nightly prior gate workflow is red, when its backlog issue (label `prior-gate`) lists misses, when a
  nightly refit commit added misses, or when asked to fix the prior gate. Reads the latest nightly run and the issue,
  records the missing measurements on the golden's card through the candidate and golden flows, refits both priors,
  runs the gate and opens the PR. Never lowers the tolerance, and adds no known miss the user has not seen.
---

# Refresh the priors

The prior reproduction gate (`tests/compiler/pipeline/search/prior/test_reproduction.py`) holds the shipped priors to
the hardware goldens they are fit on: with no measurement in scope, the placement prior must take a recorded arm at
every cut or split fork, and the schedule prior must rank the golden row in the top half of its pool. A slice of a
golden that misses a pool is red unless it is a known miss in `known_misses.json` beside the test.

The nightly prior gate workflow (`.github/workflows/prior-gate.yml`) runs the whole gate. When it is red it refits
both priors on the hardware goldens and runs the gate again. A refit that misses fewer pools is committed to main with
`known_misses.json` re-derived for it, once the proxy passes on it: the misses it added become known misses with no
review, and its commit message lists them beside the ones it fixed. Every run on main rewrites one issue (label
`prior-gate`) with what the standing weights still miss and the pools whose walk raises. A refit alone does not fix
those. This skill does, with measurements on the card.

## 1. Read the state

Read the run and the issue themselves, never a copy of them:

```bash
gh run list --workflow prior-gate.yml --branch main --limit 1 --json databaseId,headSha,conclusion
gh run view RUN --log                              # which step it reached, the gate's warnings
gh run download RUN --name prior-gate --dir _data/prior-gate
gh issue list --label prior-gate --state open
git log origin/main --oneline --grep '^prior: refit' -n 3   # the nightly's refit commits
```

The artifact holds `prior_gate.py`'s records of each gate run: `shipped.json` (the shipped weights), `refit.json`
(the refit, when the gate was red) and `proxy.json` (the proxy on a better refit). Each record has `misses` and
`errors` (golden file, space, slice, pool), `red` (the nodes that failed) and `incomplete` (failed nodes that judged
nothing). The issue caps its lists; the JSON does not.

Compare the run's commit with main. A hardware golden, the weights or the compiler that moved since makes the
records stale: run the gate slices of the cards they touch again before acting on them.

## 2. Read what the last refit added

When the run committed a refit, its commit message lists the misses it fixed and the ones it added, and the issue now
describes the refit's weights. Show the user the added ones: each is a pool the shipped weights reproduced and the
refit does not. They are entries for step 3 like any other.

## 3. Work each entry

Name the golden, its card, the pool and the miss before touching anything. Ask which card or box to use; never rent
one unasked.

- **A schedule miss** (`space: schedule`): the prior ranks the golden row outside the top half of its pool, so the
  fit has too few measured schedules of that kernel to learn the pool. Fill the kernel's candidate groups on the
  golden's card: the `refresh-candidates` skill, "Fill short groups", with `emmy candidates build GOLDEN --json
  short.json` naming the groups. It takes many minutes on a large golden; run it only on the goldens with misses.
- **A placement miss** (`space: placement`): the prior takes another arm than the golden at a cut or split fork. The
  label is the golden's recorded decision; nothing in the pool is priced. First ask whether the decision still holds:
  bench the golden's arm and the prior's arm of the pool's kernel on the card (the `PLACE` pin spellings are in
  `refresh-golden`, "Record-run traps"). Where the prior's arm is as fast, the recorded decision is wrong: re-record
  the target through `refresh-golden` step 3, and say in the PR which decision changed and by how much. Where the
  golden's arm is clearly faster, the fit lacks the evidence to separate the two: report it with both times. That
  miss is the user's call: more recorded decisions on that card, a fork feature, or an accepted known miss.
- **A pool that raises in the walk** (`errors`): a compiler bug, not a prior's miss, and never a known miss. Group
  the pools by error message; each message is one compiler fix, in its own PR. Offer each as its own session.

A measurement taken here is kept whatever it says. Never re-record a row to make a node green.

## 4. Refit, run the gate, re-derive the known misses

Refit both priors exactly as README, "Fit the priors" says, after the last golden or candidate change (an export
made before it trains on rows the gate no longer holds). Before the gate, read the fit's in-sample ranks
(`_tune/fits/<timestamp>/metrics.json`, `full_train`): a golden the fit misses in-sample is missed by the gate too.

The gate takes hours of CPU; run it on a box with many cores and ask the user which:

```bash
./venv/bin/pytest tests/compiler/pipeline/search/prior/test_reproduction.py -m goldens -n auto --dist=loadgroup \
  --junitxml _data/gate.xml
python3 .github/workflows/scripts/prior_gate.py _data/gate.xml > _data/gate.json
./venv/bin/pytest tests/compiler/pipeline/search/prior/test_reproduction.py -k proxy -n auto --junitxml _data/proxy.xml
python3 .github/workflows/scripts/prior_gate.py _data/proxy.xml > _data/proxy.json
jq -n --slurpfile gate _data/gate.json --slurpfile proxy _data/proxy.json \
  -f .github/workflows/scripts/known_misses.jq > tests/compiler/pipeline/search/prior/known_misses.json
jq -r -n --slurpfile shipped _data/prior-gate/shipped.json --slurpfile refit _data/gate.json \
  -f .github/workflows/scripts/prior_refit.jq
```

The refit is worth a PR when it misses fewer pools than the shipped weights on the same goldens and no record is
`incomplete`. The last command lists what it fixed and added; the added ones go into the PR body for the user to
accept. Run the proxy once more on the new file: it must pass.

## 5. Open the PR

One branch of your own, from main: the goldens and candidate files the measurements changed, both weights and
`known_misses.json`, through AGENTS.md's finalization. The PR body says which misses the measurements fixed, which the
refit fixed and added, and which entries are still open and why. The nightly commits a bare refit to main itself; this
flow changes goldens and candidate files, which go through a PR.

## Never

- Never lower `TOLERANCE` or `SCHEDULE_TOP`, and never edit `known_misses.json` by hand: it is the jq re-derivation
  of a whole gate run. A known miss this skill adds is in its PR body for the user to see.
- Never close the backlog issue: the nightly rewrites it from each run.
- Never file a measurement under another card's golden.

## Report

Per card: misses before and after, what each fix was (measured candidates, a re-recorded decision, the refit), the
entries left for the user's decision with the times that say why, the raising pools grouped by message, and the PR.
Say what ran on a card, what was not verified, and the state of any box left running.
