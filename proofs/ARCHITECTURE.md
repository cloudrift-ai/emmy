# The proof that one computation has one normal form

A Lean 4 project, apart from the Python package and the Rust crates. It proves three theorems about the kernels of a
small opset, the one a dense transformer layer needs:

- **Uniqueness by the laws.** The output cells of two well-formed kernels over the same buffers hold terms that are
  equal by the laws, cell by cell, exactly when their normal forms are the same. This is the one to read first.
- **Uniqueness.** Two kernels compute the same thing exactly when their normal forms are the same.
- **Existence.** Every well-formed kernel has exactly one normal form.

The proof is about a model, not about the code. Its normal form is its own, chosen to be the easiest one to prove
unique, and is not the form `emmy-ir` writes. What it shares with the normalizer is the opset and the laws that make
two terms equal. So it says which kernels are one computation, and does not say that the normalizer gives them one
form.

## The proved opset

A kernel is a Loop IR body over buffers of fixed sizes, with one float type and nothing but these:

- **Statements.** A loop over a whole axis, a reduce loop with a range from zero to an index of the loops around it, a
  load, an assignment, a choice, a reduction by `add` or `maximum`, a store, and a `Let` of a literal.
- **In an index.** Loop coordinates and integer literals, `+`, `-`, `*` by a literal, `/` and `%` by a positive
  literal, and the minimum and the maximum of two indices, which clamp one: `X[max(i - 1, 0)]`.
- **In a value.** `add`, `subtract`, `negative`, `multiply` and `maximum`, whose laws the proof knows, `divide`, of
  which it knows two, and the opaque `exp`, `rsqrt`, `silu`, `sin` and `cos`, of which it knows only the operands. A
  literal is a rational number: no infinity.

A choice is `v = i <= j ? x : y`, where `i` and `j` are two indices. So its test reads loop coordinates and literals,
never a buffer. The one comparison is enough: `i < j` is `i + 1 <= j`, and `i = j` is a choice in the arm of another. A
choice is a statement of its own, and another value reads it by its name. Both arms are values the kernel has at hand,
so a load that only one arm uses runs at every trip, and its place needs a clamp where it would leave the buffer.

The laws (`Equal`) are these:

- A sum has no order, merges like terms and takes a literal scale inside. A subtraction and a sign are sums.
- `multiply` and `maximum` have no order and no nesting, and `1` is neutral to `multiply`.
- `maximum` holds an operand once: `maximum(x, x)` is `x`.
- A quotient by a number whose reciprocal is exact is the product by it: `x / 4` is `0.25 * x`. Such a number is a power
  of two, `2^k` or `-2^k` with `k` from -126 to 126. By any other number, `x / 3`, it stays a quotient.
- Zero over a value is zero.
- An operation on literals is its value, where that is rational.

A product of sums is not multiplied out. Running the kernel adds that an index is computed, and that a reduction is
its operation over its trips and over what it starts from. A sum starts from zero, which adds nothing, so a sum of one
trip is that trip. A maximum starts from `-1e30`, which is an operand like any other (`maximumStart`, the `f64`
nearest to that number). So a maximum over one trip of `x` is `maximum(-1e30, x)` and not `x`, and a maximum over a
loop is not the maximum of its trips alone. A maximum over no trip would be `-1e30`, but every loop here takes a trip.

`0 / y` is `0` because a value a kernel computes is taken to be finite. The law asks nothing of `y`. A condition that
`y` is not the literal zero would say no more: `x - x` is not that literal but equals it, so the laws would give `0 /
0` the value `0` all the same. A kernel that divides zero by zero computes no number.

**One law of the normalizer is outside the proved opset:** a sum that adds an infinity is that infinity. No literal here
is an infinity, so there is nothing for it to say. An infinity in the opset would be a second kind of number, with no
product by zero and no difference with itself, and a sum could no longer be its coefficients.

**A choice and a clamp need no law and no change to the form.** Both read loop coordinates alone, so running the kernel
decides them at each trip: a clamp is its integer, and a choice is the arm it takes. A term has no choice in it, and the
form is built from the terms. Where the terms of the two arms are different computations, the cells that take one arm and
those that take the other stand in different nests. A causal mask is two nests, the triangle it keeps and the one it
masks. A clamped range is one more way to say how many operands a trip has.

**A mask by `-1e30` under `exp` is not a shorter range.** The sum over `j` of `j <= i ? X[j] : 0`, masked by zero, is
the sum over the shorter range `0..i + 1`, since adding zero changes nothing. A maximum masked by `-1e30` is the
maximum over the shorter range, since it starts from `-1e30`. But a sum of `exp` of a score masked by `-1e30` is not
the sum over the shorter range. The masked operands are `exp(-1e30)`, and no law says what that is. To make the two one
computation takes a literal `-inf` and laws for it, which is not decided.

## The normal form

A kernel's meaning is its table: each output cell with its term, an expression of the input cells. The normal form is
that table rolled into loops. What stands in a loop reads the trips around it: the trip of the nest, and the trip of every
reduction it stands in.

- **A nest** stores the cells of an output buffer that are one computation: their terms differ only in their integers. It
  is one loop over these cells in the order of their places, and its trip `t` is the position of a cell in that list. The
  cells need not fill a box. A normal kernel is a list of nests, one for each computation, in the order of these.
- **A reduction** holds the like operands of an operation, in the order of their integers. It is a loop
  `for k in 0..count`, where `count` is an integer that reads the trips around the reduction. Its operand reads these
  trips and its own trip `k`. Row `i` of a causal sum has `i + 1` operands, so it is `sum over k in 0..t + 1 of X[k]`.
- **An integer** has one spelling, a short one or a long one:
  - *Short.* A constant plus whole multiples of `x / d`, where `x` is one of the trips around the integer and `d` is 1 or
    more. There is one part at most for each trip and `d`, no multiple is zero, and `d` is no more than the last trip.
    Every integer that is a sum of one function of each trip is exactly one such sum, whatever these functions are
    (`affine_exists`, `affine_unique`).
  - *Long.* Where the integer is no such sum, it reads one number: the position of the trips around it in the list of all
    of them, the first trip of every loop first. A function of one number always is such a sum.
- **A sum** holds an operand once, and how often it takes it is the coefficient: `X[0] + X[0]` is `2 * X[0]`. Like
  operands with two coefficients are two reductions. A product holds a factor as often as it takes it.
- **A maximum** has two operands or more, all different. A maximum of one operand is that operand.

A split of 8 values into 2 heads of 4 is `for t in 0..8: out[t / 4, t % 4] = X[t]`, where `t % 4` is spelled
`t - 4 * (t / 4)`. So a kernel's own loops over heads and positions are one loop in its form. The product of a matrix of
2 rows and 3 columns with a vector is

```
for t in 0..2:
  out[t] = sum over k in 0..3 of A[t, k] * B[k]
```

**When an integer is long.** Only where it has no short spelling (`Integer.Fits`), and only that integer: the others of
the same nest stay short. Whether a short spelling exists is a property of the operands and not of how the kernel was
written, so the form stays unique. These are long:

- An integer that reads two trips together: `(t + k) / 2` in `sum over k in 0..2 of A[k, (t + k) / 2]`.
- An integer whose steps along a reduction differ from row to row. `X[i] + X[3]` reads 0 and 3 in row 0, and 1 and 3 in
  row 1.
- A coordinate that divides by a number that changes from row to row. A reduction is one loop over its operands in order,
  so in row `i` the sum of `A[k, j]` over `k in 0..3` and `j in 0..i + 1` reads `A[r / (i + 1), r % (i + 1)]` at its own
  trip `r`. The sum of `A[j, k]` over the same loops is short, since it reads `A[r / 3, r % 3]`.

A long integer has up to one part for each operand of the reduction over all the trips around it, so it grows with the
buffers.

**A short integer can have many parts too.** A nest is one loop over its cells. Where these fill a triangle, as those a
causal mask keeps, their row and column are irregular functions of `t`, and each can take a part for many divisors.
Where they fill a box, the row and the column are one or two parts. Nothing in a causal attention is irregular: `Examples`
writes its form once with the length of the sequence as a parameter, and checks it at two lengths. The length stands in the
sizes of the buffers and in the number of trips of the nest, and in no integer.

Every integer of the form is an index of the opset. A short one is, given an index for each trip (`index_in_opset`). For a
long one the position has to be an index: the position in a reduction is a short integer of the position around it, plus
the reduction's own trip (`position_in_opset`), so it is one, loop by loop from the nest inward. The
form as a whole is a type of its own, since the opset has no loop that multiplies, and none that takes a maximum without
`-1e30`.

## Which kernels have one

Every well-formed one (`WellFormed`): the condition is that the kernel runs, and nothing about its form. Every name is
read where it holds a value, also in the arm a choice does not take, every load and store is inside its buffer, and
every loop takes a trip. It stores every output cell once, and no buffer is both an input and an output.

An irregular kernel has its form like any other:

- `X[i, j]` stored in the cells `[0, 0]`, `[1, 0]` and `[1, 1]`, which fill no box, is
  `for t in 0..3: out[t - t / 2, t / 2] = X[t - t / 2, t / 2]`.
- A maximum of `S[k / 2]` over `k in 0..i + j + 1` in the cells `[i, j]` of a 2 by 2 buffer has `(i + j) / 2 + 1`
  different operands, a count that reads `i` and `j` together. Over the four cells in order it is `t / 3 + 1`, and the
  operand at trip `k` is `S[k]`.

Two cells are one computation only where their terms have the same operations, coefficients and literals. A sum written
out as `X[0] + X[i]` is `2 * X[0]` in row 0 and a sum of two operands in row 1, so the rows are two nests. The first row
under a causal mask is the same computation as the rows below it, since a maximum over its one trip still has two
operands, the trip and `-1e30`. Written out with no start, `maximum(x, y)` is `x` at a cell where the two are equal, and
that cell is another computation than one where they differ.

## A box of points has one set of edges

One more theorem stands apart from the kernels (`box_unique`). A box is the points `d + a₁ * v₁ + … + aᵣ * vᵣ` with
every `aᵢ` in `0..nᵢ`, where the edges `vᵢ` are tuples of integers, linearly independent, and every extent `nᵢ` is 2 or
more. The theorem says that the points fix the edges and the extents, up to the order of the edges and the end each one
is walked from. With every edge above zero in the lexicographic order and the edges in rising order, they fix the corner
as well, and every box can be written so (`box_exists`). This is for a search for the loop variables of a nest: one that
returns an exact box has returned the only one, so nothing about the search needs a proof. A basis of the lattice the
cells span is not that, since a lattice has many bases. The theorem says nothing about points that fill no box. The
kernels and their normal form do not use it.

## A set of points has one cut into boxes

Points that fill no box can be cut into several (`IsCut`). Take the least point left. Of the boxes that have it as their
corner and lie in the points left, take the one with the most points; of those the one with the fewest edges, then the
one with the least list of edges, then the one with the greatest list of extents. Remove its points, and go on until none
is left. A point alone is a box with no edge, so there is always one to take. The rule reads a set, so it cannot depend
on how the points were listed or which loops wrote them. It is proved that every finite set has exactly one cut
(`cut_unique`), that its boxes share no point and together are the set (`cut_partition`), that each is in canonical
spelling, so its points have one set of edges (`cut_pieces`), that a box is left whole (`cut_box`), and that the corners
rise from one box to the next (`cut_corners`). Nothing says that the cut is a good one. It does not look for the fewest
boxes, and it cuts a triangle into pieces that are not its rows (`Examples`).

## Sharing every loop has one result

A last theorem stands apart as well (`merge_one_result`). Two stores can stand under one loop, `for i: { A; B }`, or
each under a loop of its own. The normal form above shares no loop. This theorem is for a form that shares every loop it
can. A step of sharing takes two loops that stand in the same body and are the same loop, and makes them one that holds
what both hold. Where every loop carries a key, and two loops are the same loop when their keys are equal, merging until
nothing is left to merge has one result, whatever is merged first, up to the order of the statements in each body. No
nest is lost, gained or changed on the way (`merge_nests`), so splitting a shared loop gives back nests that were there.
The nests alone fix the result (`shared_unique`), where no loop is empty: an empty loop is in no nest. Loops with one
key at different depths, or in different bodies, stay apart. This asks two things of the normalizer. The loops of a nest
stand in one order before any loop is shared. And "the same loop" is an equivalence, read off each loop by itself. A
relation between two nests, such as a buffer that both read, is not enough (`relation_two_results`): where the first
nest is alike the second and the second alike the third, but not the first alike the third, the second can share with
either, and there are two results. The limit is a nest that reads what another stores, which the proved opset does not
have. Such a read can forbid a sharing or force one, and then the largest sharing need not be the only one. The theorem
says nothing about it.

## Facts about joining and sharing

Four facts stand apart from the kernels and from each other. Each backs a rule of the normalizer, and none decides one.

**A box has one set of edges, whatever the corner** (`box_sides`). Two boxes with the same points have the same edges
and extents, up to the order and the end each edge is walked from. It takes `box_exists` and `box_unique` and drops the
canonical spelling from the condition. The edges still have to be independent and every extent 2 or more. A search that
returns an exact box in any spelling has therefore found the only edges. In the canonical spelling the corner is the
least of the points (`box_corner`).

**Stores that take as many trips as a box has points fill it** (`stores_fill`). This is for joining several stores of a
buffer into one nest over a box. Every trip passes a point of the box and stores the cell `f` of it, no cell is stored
twice, and the stores take as many trips in all as the box has points. Then every point is passed by exactly one trip,
and the cells with their values are those of the box, each once. The theorem assumes, and does not prove, that `f` and
`g`, which give the cell and the value, are the same functions for every store. Nor does it say that the join is allowed:
that nothing loads one of these cells between the stores is for the rule to check. For calls the count alone is not
enough, since two calls may pass the same point. Two places that both pass the rows `0..4` make 8 calls, as many as
there are rows in `0..8`, and leave half of them out (`Examples`).

**A rule that ignores the order of the columns cannot choose between two groups that a swap exchanges**
(`ignores_image`). This is a limit on rules that join points. Where reordering the columns maps a set of points to
itself, the rule joins a group of them exactly when it joins the image of that group. Take the points `(0, 0)`, `(1, 0)`
and `(0, 1)`. The rule joins the first two exactly when it joins the first and the last (`bend_sides`). Where the groups
are of these points, share no point and are boxes, it joins neither. It can still join `(1, 0)` and `(0, 1)`, a box with
the edge `(1, -1)`, since the swap maps that pair to itself (`bend_diagonal`). So the rule leaves all three apart only
where something else forbids that pair.

**The depths at which two nests may share their loops are `0..=D` for one `D`** (`legal_depths`). A dependence is a trip
of the first nest that stores a cell and a trip of the second that loads it. Sharing the `d` outermost loops is legal
when every such store stays ahead of its load. Where `d + 1` loops may be shared, so may `d` (`legal_outward`), so trying
one loop after another and stopping at the first that is not legal finds `D`. The model assumes that both nests have the
loops in question, that the shared loops correspond trip to trip, and that the first nest is ahead in the shared body. It
does not extend to three nests. Where the first stores `S[i]`, the second loads `S[3 - i]` and the third does not touch
`S`, the third may share with either, but the first two may not share. Then `relation_two_results` gives two results
(`Examples`).

## An integer expression of one loop variable has one normal form

This stands apart from the kernels too (`Formula`). An integer of the normal form above is spelled on a fixed range: the
spelling of a clamp has a part for each step past its threshold, and it changes with the size of the loop. Here no size
is given. It is for a normalizer that has to decide whether two indices are one, or whether a test always holds: it can
compare a bounded number of values, with no prover and no size put in for the real one. It is also a target for a
simplifier: two expressions it should bring together are those with one form here.

**The expressions.** A number, the loop variable, a sum, a difference, a multiple by a number, a quotient and a remainder
by a positive number, the least and the greatest of two, and a choice `test ? a : b`. A test is `a <= b` or is made of
tests by `not`, `and` and `or`. An index of the opset that reads one loop is such an expression (`index_is_formula`). The
converse fails, since an index has no choice in it.

**The shape** (`formula_straight`). From some threshold on, an expression is a straight line on each residue class of some
period. `x / 2` has period 2 and threshold 0, and `max(x - 3, 0)` has period 1 and threshold 3. `x % 2 == 0 ? x : 0` has
period 2 and two slopes, 1 on the even numbers and 0 on the odd. A test is the same all along each class from some
threshold on (`test_repeats`). Both numbers are computed from the expression. Only a comparison moves the threshold: the
difference of its two sides is a line on each class, and a line changes its sign once at most.

**Equality by values** (`formula_by_values`). Two lines that agree at two points agree. So two expressions are equal at
every `x` when they are equal below the greater threshold plus two common periods. A test holds at every `x` when it holds
below its threshold plus one period (`test_by_values`). On a range `0..n` the same number of values is enough, however
large `n` is. `Examples` decides equalities this way in every build.

**The normal form** (`FormOf`) is the least period, the least threshold, and the values below that threshold plus two
periods. Every expression has exactly one (`form_exists`), and two expressions are equal at every `x` exactly when their
forms are the same (`form_unique`). The form gives back every value (`form_says`). It stores values and not a slope for
each class, since these are the values that decide equality, and one list is simpler than two.

- *The two numbers are more than least.* The function is straight from a threshold with a period exactly when the
  threshold is at or past that of the form, and the period is a multiple of that of the form (`form_shapes`). So the least
  threshold is the same for every period.
- *The form is computed* (`form_computed`), by trying every smaller period and threshold. This shows that it can be, and is
  no advice on how.
- *It holds no size.* On a range `0..n` two expressions are equal exactly when their forms give the same values below `n`.
  Where `n` is at least the greater threshold of the forms plus two common periods, they are equal there exactly when the
  forms are the same (`form_on_range`). On a shorter range two different forms can agree, as `min(x, 5)` and `x` do on
  `0..6`. The next section says which form is the one there.
- *It is bounded by the expression* (`form_bounds`). The period divides the product of all the divisors. The threshold is
  at most the computed one, and it is zero where nothing is compared.

**The limits.** There is one variable. The section on several says what holds of a sum or a test over two loops. The
stored values grow with the threshold and the period: `max(x - 4096, 0)` stores 4,098 values. And the form is no
expression. How to write it back as one is not decided here.

## An integer function on a fixed range has one normal form

The form above holds no size, and a loop has one. On a short range two different forms can be one function: `min(x, 5)`
and `x` agree on `0..6`. This section says which form is the one there (`FormOn`). It is for what a normalizer should
write for an integer expression in a loop of a given extent. It is about any function on `0..n`, so about every
expression too.

**The definition.** A form *fits* a function on `0..n` when the values it stores are the function's, at places of the
range alone, and it gives the function's value at every place of the range. The normal form on the range is the form that
fits with the fewest stored values, and of those the one with the least period. A form stores two values or more, so none
fits a range of one place. There the normal form is the constant. The empty range has none.

- *Why inside the range:* a value stored past the range is not fixed by the function on it.
- *Why the fewest values, and not the least period first:* the last two values are always a line. So period 1 with
  threshold `n - 2` fits every function, and says nothing about it.
- *Why a second rule:* there are ties. The values `0, 7, 2, 3, 4` have a form with threshold 0 and period 2 and one with
  threshold 2 and period 1. Both store 4 values, and none stores fewer.

**What is proved.**

- *There is exactly one* on every range of one place or more (`range_exists`), and `formOn` computes it from the values
  there (`range_computed`).
- *It is a normal form.* Two functions are equal on the range exactly when their forms there are the same
  (`range_unique`), and the form gives every value there (`range_says`).
- *It settles.* From a range of twice as many places as the form with no size stores values, the two are one form
  (`range_settles`). This is near the least number that works: `Examples` has a form of 4 values that settles at 6 places.
- *It is never longer* than the form with no size, which fits as soon as its stored values lie in the range
  (`range_shorter`).
- *It grows with the range.* On a longer range it stores as many values or more (`range_grows`). With one more place it
  stays exactly when it gives the value there (`range_next`).

**A clamp that never bites is not part of the form.** `min(x, c)` has the form of `x` exactly on the ranges of 2 to
`c + 1` places (`range_clamp`). More generally, a choice whose test holds all over the range has the form of its first
arm there (`range_choice`). Both follow from `range_unique`: nothing but the values on the range counts.

**A test** is the function that is 1 where it holds and 0 where it does not (`asInteger`), so all of this holds of it. Two
tests are equal on a range exactly when their forms there are the same, and a test holds all over the range exactly when
its form there is the constant 1 (`range_test`). A form of its own for tests, with one period of values and not two, is
not defined.

**Beside the integer of a kernel's normal form.** That one (`Integer`) is on a fixed range as well, and both are fixed by
the values there. It writes a sum of quotients, which can grow with the range, and this one stores the first values and a
period.

**The digits of a box come first.** A loop of 8 over 2 heads of 4 reads the head as `x / 4` and the place in it as
`x % 4`. These two are the coordinates of a box read from one loop, and they are not for this rule to find. Where the
cells of a nest fill a box, the points fix its edges and extents (`box_unique`), and the quotient and the remainder are
the steps along those edges. The form on a range is for what is left: a function of one coordinate that is no digit of a
box, such as a clamp, a choice or an irregular index.

By itself the rule reads `x % 4` on `0..8` as `x` ahead of 4 and `x - 4` from 4 on. The loop wraps exactly twice. A form
with period 4 stores all 8 values, so "it repeats" predicts no value inside the range. "It jumps once" stores 6 and
predicts the other two. The form with period 4 is the shortest from 11 places on. This is a consequence of the fewest
stored values, and it was decided to let it stand.

*Not proved:* that the two never disagree. Nothing here ties the digits of a box to the form on a range. That the digits
come first is a decision about how the two fit together, and not a theorem.

**The limits.** There is one variable. `formOn` tries every number of stored values and every period: it is a
definition, and no advice on how.

## An integer expression of several loop variables: a sum of parts, and equality on a grid

An index of a real kernel reads several loops: `8 * i + k`, `i / 2 + j`, `(2 * g + r) / 3`. The expressions are those of
one variable with a numbered variable (`MultiFormula`), and a point gives each variable its value. They are a second
type, so the one-variable statements stay as they are, and the proofs still rest on those: with every variable but one a
number, an expression is one of one variable (`along_eval`).

This gives three things: a normal form and a cheap equality for index entries that are sums of loops, an exact equality
with no prover for quotients of sums, and a clear line past which a decision procedure is still needed.

**What splits.** A function of a point *splits* when it is a number plus, for each variable, a function of that variable
alone that is zero at zero. `8 * i + k` splits. So does `(i + 4 * j) / 4`, which is `i / 4 + j` and is not written as a
sum. `(i + j) / 2` does not: it is 1 at `(1, 1)`, and 0 at the origin and one step along each axis.

- *The parts are fixed* (`split_unique`). The number is the value at the origin. The part of a variable is what the
  function adds when that variable alone moves.
- *The normal form* (`SplitFormOf`) is the number and the form of each part, which is an expression of one variable
  (`part_eval`). An expression that splits has exactly one, and one that does not split has none (`split_form_exists`).
  Two functions that split are equal at every point exactly when their forms are the same (`split_form_unique`).
- *The axes decide* (`split_by_axes`, `same_by_axes`). Two expressions that split are equal exactly when they agree on
  the points with one variable at most that is not zero. On each axis the one-variable bound is enough, so the number of
  values is a sum of the bounds and not their product. A mixed comparison does no harm here. Both sides have to split:
  `(i + j) / 2` and `i / 2 + j / 2` agree on both axes and are not equal.

**Equality on a grid.** A comparison is *mixed* when its two sides together read two variables or more. A least and a
greatest are comparisons. Without a mixed one, an expression is straight in each variable from one threshold with one
period, whatever the values of the others (`multi_straight`). Both numbers are those of the expression with zero for the
other variables. A quotient of a sum is fine: the period is multiplied and nothing else moves. A comparison that reads
one variable settles in that one, and is constant in the others.

A function of this shape is fixed by its values on a grid, the points below the threshold plus two periods in every
variable (`grid_fixes`). So two such expressions are equal exactly when they agree on their common grid, and on a box of
ranges when they agree on the points of the grid inside it (`same_by_grid`). An expression splits exactly when it splits
on its grid (`splits_by_grid`), so that is decided as well.

**On a box of ranges** the same holds with the form of each part on its range (`SplitFormOn`). A function that splits on
a box has exactly one form there (`box_form_exists`), and two that split there agree on the box exactly when their forms
are the same (`box_form_unique`). Every range needs one place at least: on an empty box any number and parts fit. The
form is that with no size once each range has twice as many places as the form of its part stores values
(`box_form_settles`). Any function may be asked whether it splits on a box, with a mixed comparison or without, since the
values there decide it (`box_splits_iff`). `(2 * i + j) / 4` does not split everywhere, and for `j` in `0..2` it is
`i / 2`.

A function that does not split on the box has no form of this kind, and nothing here gives it one. In the normal form of
a kernel the integers that are a sum of one part for each trip are `short`, and one that is not has the `long` spelling,
which reads the position of the point in place of its coordinates. That spelling is there for every function on the
points, and says nothing about how the function depends on each loop.

**The limits.**

- *Mixed comparisons are outside the grid test.* `min(i, j)`, a choice by `j <= i`, and a clamp of a sum of two variables
  still need a decision procedure. As a function of `i`, `min(i, j)` turns flat at `j`. So no threshold and period serve
  every `j`, and it does not split (`min_mixes`). The grid is computed for such an expression too and proves nothing:
  `max(min(i, j) - 5, 0)` is 0 on all of its grid, and 1 at `(6, 6)`.
- *What is mixed is read off the expression as written.* `min(i + j, i + 5)` is mixed, and it is `i + min(j, 5)`, which
  is not.
- *The grid is a product.* Its size grows with the number of variables, and a large threshold or period in several of
  them makes it large. Its bounds are not the least.
- *No form for what does not split,* and no way to write a form back as an expression. Neither is decided here.
- *The digits of a box still come first.* The form on a range is for a coordinate that is no digit of a box, as above,
  and nothing here changes that.

## A function of one loop variable in its digits

This stands apart from the kernels as well (`Digits`). The digits of `x` for `L` are the leading one, `x / L`, and the
trailing one, `x % L`, so `x = L * q + r` with `r` below `L`. In them the quotient and the remainder by `L` are plain
variables. This section says which digits a function of one loop variable needs, and what it is in them. It is for a
normalizer that puts digits in place of a coordinate first, reasons on whole-number sums of digits, and writes
quotients only at the end.

**A line for each value of the trailing digit** (`digit_lines`). A function that is straight from 0 with period `L` is
`f r + q * (f (L + r) - f r)`. Each `r` has its own line in `q`, and the slopes may differ. The converse holds: a
function with such lines is straight from 0 with period `L`.

**One slope where nothing is compared** (`formula_slope`). An expression of sums, multiples, quotients and remainders
adds the same number `s` over each period, from wherever it starts. So it is `s * (x / L)` plus a table of `x % L`,
which is the expression itself below `L` (`digit_table`). `s` is computed from the expression. A quotient by `d` has a
period `d` times as long and the slope of what is divided, and a remainder has slope 0. So `x / 2 + x / 3` is
`5 * (x / 6)` plus the table `0, 0, 1, 2, 3, 3`.

**The least split is fixed by the function** (`digit_least`). The lines are there exactly for the multiples of the
period of its form, and only where the threshold of its form is 0. The form does not depend on how the function is
written, so neither does the split. A function with one slope for some `L` has one for its least split as well
(`digit_least_slope`). It needs no digits exactly when it is a line, and then its form has threshold 0 and period 1
(`digit_none`, `form_line`). `8 * (x / 8) + x % 8` is one.

**On a whole number of periods it splits** (`digit_box`, `digit_parts`). The numbers below `L * m` and the pairs of
digits of an `m` by `L` box correspond one to one. On that box a function with one slope is a number plus one part for
each digit, and the part of the leading digit is a line. This is `SplitsOn` of the section above, with the two digits
as the two variables. With two blocks or more, no other function that is a line for each value of the trailing digit
splits there (`digit_splits`).

**Digits inside digits** (`digit_chain`, `digit_last`). The table of the trailing digit may split again, by a smaller
number that divides `L`: the table of `x / 2 % 4` for 8 is `r / 2`. Splitting again and again ends in a sum of whole
multiples of digits plus one last table. The last table is fixed by the function: every `L` with one slope and every
order of splitting end at the same one. The way there is not fixed. The table of `x % 6` may split by 3 or by 2 first.

**The limits.**

- *A table need not be a line.* `(x + 3) / 8` is `x / 8` plus a table that is 0 below 5 and 1 from 5 on, and that
  table does not split again. So a shift is no limit (`digit_shift`), but in the digits of `x` it leaves a comparison
  of the trailing one. Digits do not turn every expression without a comparison into a whole-number sum.
- *A choice can give two slopes* (`digit_choice`). `x % 2 == 0 ? x : 0` is a line for each value of `x % 2`, with
  slopes 2 and 0. It is no sum of one part for each digit.
- *A threshold* (`digit_threshold`). `max(x - 3, 0)` has such lines for no `L`, since they would have to start at 0.
- *A short last block* (`digit_short`, `digit_no_box`). The numbers below `L * m + k` are `m` whole blocks and the
  first `k` places of one more. With `k` between 0 and `L` those pairs of digits are no box, unless there is only the
  one block. A function with one slope is still its line and its table there: only the box is lost.

*Not proved:* the decision that digits come first is about whole nests, and this is about one function of one
coordinate. Nothing here says which digits a nest should have, that several indices of one kernel agree on them, or
that writing one loop at the end gives the same normal form in whatever order the digits were put in. It does not tie
the split to the form on a range either: that form may still read `x % 4` on `0..8` without its digits, as said above.

## When two trips pass the same arguments

This stands apart from the kernels as well (`WorkRepeats`). A value in a nest of loops is repeated work when two different
trips pass the same arguments to it. An argument is any integer function of a trip: nothing here asks how it is written.
So the question is whether the map from a trip to its arguments is one-to-one. The normalizer asks it with every
coordinate taken twice, and on real programs that is most of the time its decision procedure takes. Here it is answered
one coordinate at a time, with no such procedure. The trips are those of a box, where each coordinate has a range of its
own.

**It splits by groups of coordinates** (`work_by_groups`). Divide the coordinates into groups, so that each argument reads
the coordinates of one group alone. Work repeats on the box exactly when it repeats in some group: on the box of that
group's coordinates, with the arguments that read that group. A group that no argument reads repeats exactly when it has
more than one trip (`work_unread`). The box needs a trip for this. On a box with none nothing repeats (`work_no_trip`),
though a group taken by itself still can.

**By coordinate** (`work_by_coordinates`). Where every argument reads one coordinate, each coordinate is asked alone: do two
different numbers below its range give the same value to every argument that reads it? A coordinate that no argument reads
repeats as soon as its range is two or more (`work_free_coordinate`).

**What settles one coordinate.** It does not repeat exactly when it can be computed back from its arguments
(`coordinate_back`). These cases need no list of values:

- One argument never takes a value twice, whatever the others are (`coordinate_settled`). The coordinate itself is one, and
  so is `a * x + b` with `a` not zero (`coordinate_line`).
- Two arguments are the quotient and the remainder by one divisor (`coordinate_quotient`).
- The arguments hold a chain of digits, such as `x / 96`, `x / 12 % 8` and `x % 12` (`coordinate_digits`). The top one can
  be left out where the range is no longer than the product of the divisors.

In every other case the values below the range decide: it repeats exactly when the list of them has an entry twice
(`coordinate_by_values`). `Examples` decides boxes this way in every build.

**Whole-number sums** (`work_of_sums`). An argument that adds multiples of several coordinates does not split. Where all
are such sums, work repeats exactly when there is a step from one trip to another that changes no argument: not zero, and
shorter than the range in each coordinate. So a flat index over the box, such as `8 * i + k` with `k` below 8, settles it
(`work_flat_index`). One argument `a * i + b * k` repeats exactly when the step of `b / gcd` along `i` and `a / gcd` back
along `k` fits in the box (`work_two_weights`). And work repeats on no box at all exactly when the columns of the multiples
are linearly independent (`work_independent`).

**A count says the same** (`work_by_count`). Work repeats on a box exactly when its trips pass fewer different tuples of
arguments than there are trips.

**A range that reads another loop** gives trips that fill no box. If nothing repeats on a box around them, nothing repeats
on them (`work_inside`). The converse fails. In `for i in 0..2: for k in 0..i + 1` the argument `i + k` takes three values
at three trips, and on the 2 by 2 box around them it repeats. So "it repeats on the box" decides nothing there.

**The limits.** A quotient or a remainder of a sum of several coordinates, such as `(4 * i + k) % 4`, reads two coordinates
and is no whole-number sum. The split then puts both in one group and says nothing about the question in it. The next
section takes such arguments apart where their parts fit. The values of a coordinate are listed up to its range, however
long that is. And nothing is said of a range whose size is a name.

## Arguments written over digits

About a third of the repeated-work questions of real programs (5,067 of 14,934) have an argument that reads several
coordinates. Some are plain sums of them. Others are a flat index put together from parts, as `128 * (i / 384) + k` with
`k` below 128, or one taken apart again, as `(4 * i + k) % 4`. This section turns such an argument into arguments that
read less, so that groups of coordinates answer the question (`Flat`).

**Work depends only on which trips pass equal arguments** (`together_work`). Two families of arguments are *equal
together* on a set of trips when any two trips pass equal arguments by the one exactly when they do by the other. Then work
repeats with the one exactly when it repeats with the other. The other arguments may stay as they are (`together_beside`).
Two families are equal together when they have the same values on the trips, whatever they are elsewhere
(`together_values`), and when each can be computed from the other there (`together_computed`).

**A flat sum of parts that fit is its parts** (`flat_parts`). Each part is multiplied by the product of the ranges after
it. The parts *fit* when each but the first is at least 0 and below its range. The first may be any integer. Then two such
sums are equal exactly when all their parts are, and a number added to them changes nothing. With two parts:
`D * a + b` with `b` in `0..D` says both `a` and `b` (`flat_two`). A range here is a bound. It may be larger than the part
needs, so `16 * a + b` with `b` below 4 is such a sum as well.

So an argument that is such a sum is replaced by its parts (`flat_together`), and so are all arguments at once
(`work_by_parts`). Where each part reads one coordinate, each coordinate is asked alone (`work_parts_by_coordinates`).
`128 * (i / 384) + k` becomes `i / 384` and `k`. With `i % 384` beside it nothing repeats. Without it work repeats as soon
as the range of `i` is 2 or more.

**A quotient and a remainder of a flat sum** by the weight of part `j`, where the parts fit, are flat sums of parts that
fit again:

- The quotient is that of the parts up to `j`, with `j` itself. Their weights are divided by that of `j`
  (`flat_quotient`, `flat_weights`).
- The remainder is that of the parts after `j` (`flat_remainder`).
- The quotient, and of that the remainder by the range of `j`, is part `j` (`flat_digit`). The first part has to be in its
  range for this. Without the remainder it needs no range.

So `(40 * i + 4 * j + k) / 4` is `10 * i + j`, its remainder by 10 is `j`, and `(40 * i + 4 * j + k) % 4` is `k`, for `j`
below 10 and `k` below 4.

**Where a part does not fit.** `(D * a + b) / D` is `a + b / D`, and `(D * a + b) % D` is `b % D`. This holds of all
integers (`quotient_of_sum`). A quotient is rounded down, so for a negative `b` the quotient `b / D` is negative and the
remainder is still in `0..D`. With `k` below 8, `(4 * i + k) / 4` is `i + k / 4`, which still mixes two coordinates.

If the remainder stands beside it, the two say the number `4 * i + k` and nothing more, and are replaced by it
(`quotient_together`). That number is a plain sum, and `work_of_sums` decides it. The same holds of any arguments that
are functions of one number and tell its values apart (`number_together`). A chain of digits is such a family
(`digits_together`), since every integer is the flat sum of its digits, and they fit (`digits_sum`).

**On expressions** (`written_together`). For an expression written as a number plus weights times parts, a check reads a
least and a greatest value of each part off how it is written (`bounds_hold`). Where it says that the parts fit, they
replace the expression. No trip is listed. The check may say no of parts that do fit, since its bounds are not the nearest.

**What it is for.** It was decided that digits come first: the quotients and remainders of a box are read as the box's own
coordinates. This is the proved bridge from that decision to repeated work. Reading an argument in its digits changes no
answer, where the parts fit.

**What is not proved.**

- That every argument can be read in digits, or how to find the parts. Nothing here rewrites an expression.
- Anything about an argument that mixes two coordinates in a quotient where the part does not fit, with no remainder
  beside it. `(i + k) / 2` alone is one. So is a choice that reads two coordinates. Both stay in one group.
- That the digits of a box and the form on a range never disagree, as said above.

## Comparisons of two loop coordinates and a number

This stands apart from the kernels too (`Difference`). It is for two questions about a nest whose ranges read the loops
around it, such as `for i in 0..8: for j in 0..i + 1`. Does a mask or a guard hold at every point of the nest, or at none?
And do two nests pass the same points? The points of such a nest fill no box, so neither can be asked of one coordinate
at a time.

**The constraints.** A difference constraint is `x a - x b <= c`, for two variables and an integer `c`. The values are
whole numbers, so `x a < x b + c` is `x a - x b <= c - 1`, the negation of a constraint is a constraint, and an equality is
two. Variable 0 is not a coordinate and stands for nought, so a bound on one coordinate is a constraint like any other:
`0 <= j` is `x 0 - x j <= 0`. With a second kind of constraint for such bounds, every proof would have more cases. A
system is a list of constraints, and a solution satisfies all of them.

**When a system has a solution** (`solvable_iff`). Two constraints add up where one ends at the variable the other starts
from: `x a - x k <= c` and `x k - x b <= d` give `x a - x b <= c + d`. A cycle of constraints adds up to `x a - x a <= c`,
which is false where `c` is negative. A system has a solution exactly when no cycle has a negative sum. Where it has one,
every bound it implies comes from adding constraints up (`derives_complete`).

**The closure** is the tightest bound on `x a - x b` for every ordered pair, or none (`⊤`). It is computed by tightening the
given bounds through each variable once, which is the shortest path algorithm of Floyd and Warshall. It also finds the
negative cycles (`solvable_computed`). For a system with a solution:

- the solutions are the assignments within the closure (`closure_bounds`);
- every bound of the closure is reached by a solution, and where there is none the difference grows past every number
  (`closure_reached`);
- the system implies `x a - x b <= c` exactly when the bound of the closure is at most `c` (`implies_iff`).

The proof gives two variables any difference the closure allows, then gives the others a value one at a time. Each has
one left, since its greatest lower bound is at most its least upper bound and both are whole.

**It is a normal form of the set of solutions** (`closure_unique`). Two systems with a solution have the same solutions
exactly when their closures are the same. The form of a system with no solution is `none`, so the same holds of all systems
(`solutions_unique`). The closure of such a system is no form: its numbers depend on the constraints.

**Deciding a test** (`test_decided`). A test is made of these comparisons by `not`, `and` and `or`. The places where it
fails are a disjunction of systems (`test_cases`). It holds all over a domain exactly when none of them has a solution
together with the domain, and it fails all over it in the same way. Where neither is so, it holds at some solution and
fails at another (`test_mixed`). On a domain with no point it does both. The disjunction can grow exponentially with the
test.

**A nest** (`nest_points`). The points a nest passes are the solutions of the constraints its ranges say, also where a
range reads an outer loop. So two nests over the same coordinates pass the same points exactly when their ranges have one
normal form (`nest_unique`). `for i in 0..8: for j in 0..i + 1` and `for j in 0..8: for i in j..8` have one. In both the
mask `j <= i` holds at every point and `i < j` at none, and `j <= 7` is implied, which the first does not say.

**The limits.** A comparison has two variables and a number. A sum of two variables (`i + j <= c`), a multiple
(`2 * i <= j`) and a quotient are outside. The form is a set of bounds and not a nest: how to write one back as ranges is
not decided. The fewest constraints that say it need not be unique (`Examples` has two sets of three for `i = j = k`).

## Places whose cell is a whole-number sum of the loops

This stands apart from the kernels too (`Place`). A place is a load or a store in a nest of loops: the range of each loop,
and the cell it reads or writes at each trip. Here the cell is a number plus a whole multiple of each coordinate, as in
`X[4 * i + 1, j]`. The normalizer asks three questions of places, and has used a solver for them: whether values at
several places are one computation, whether several stores of a buffer are one nest, and which loops a writer and a reader
can share. For places of this kind nothing has to be searched. Each answer is a comparison of columns, or the solution of
a linear system that has one solution at most.

**A place already is a way to write its cells** (`place_box`). The number is the corner of a box, the multiples of a
coordinate are an edge, and its range is the extent. A loop of one trip adds nothing. The cells of the place are the
points of that box, as long as every loop takes a trip. A place is *proper* when every loop takes a trip and the columns
of the loops with two trips or more are linearly independent (`place_proper`). It then reads each cell at one trip alone
(`place_injective`). That every loop takes a trip has to be said: a place with an empty loop has no cell, and its box
still has its corner.

### When two places read the same cells

This is for values at several places as one computation.

- *The same cells* (`same_cells`). Two proper places read the same cells exactly when their boxes have the same canonical
  spelling. `Box.spelling` computes it (`box_spelling`): turn each edge that is below zero, which moves the corner to its
  other end, and sort the sides. So the test compares two short lists, whatever the ranges are.
- *The link between the trips* (`same_cells_link`). Exactly one map from the trips of the one to those of the other keeps
  the cell. It is one-to-one, and it renames the loops and reverses some, so `x` becomes `range - 1 - x`. The columns say
  which: a loop goes to the one with its range and its column, or the opposite column.
- *As often* (`same_reads`). Any two places, proper or not, read the same cells equally often exactly when some
  one-to-one map between their trips keeps the cell. This gives no test by itself.
- *A loop the cell does not read* has a column of zero. Where the other columns are independent, every cell is read as
  often as those loops have trips together (`reads_times`). Two such places read the same cells equally often exactly when
  they read the same cells without those loops, and the counts are equal (`same_reads_times`).

Columns that depend on each other in another way are outside. `2 * i + 3 * k` over 2 by 2 reads the cells 0, 2, 3 and 5,
which are no proper box (`gaps_no_box`, in `Examples`).

### When two places are one place

This is for several stores of a buffer as one nest. The two boxes have the same sides and stand at different corners.
Spell both canonically first, so that one edge walked from two ends is one side.

- *End to end* (`box_end_to_end`). The step between the corners is an edge times its extent. The extents add, and they
  need not be equal. This is a loop written in two parts.
- *A new direction* (`box_new_side`). The step is independent of the edges, and it is one more edge, of extent 2. Which
  place it is becomes a loop.
- *Interleaved* (`box_interleaved`). The step is half an edge, as for `0, 2, 4` and `1, 3, 5`. The edge is halved and its
  extent doubled.
- *A row of places* does the same with `k` boxes, in a new direction (`box_row_new`) or end to end (`box_row_end`). This is
  a loop written out as `k` stores.

In each case the boxes share no point, and the result is a proper box. **There is no other way** for two boxes with the
same sides that share no point (`box_only`). Where they may share points there is one more, and no other
(`box_only_union`): the step is a whole multiple of an edge and no longer than its extent, as for `0..4` and `2..6`. Then
the two overlap, touch, or are one place.

The first two ways are what `stores_fill` sees from the count. There several stores take as many trips as a box has
points, and store no cell twice, so they fill it. Here the box is not given: the step between the corners says what it is.

*What this does not say:* that three boxes or more make one box only in these ways, or that joining two at a time finds the
box of a whole set. `Cut` says what holds of a whole set of points. Nor does it say that a join is allowed: that nothing
loads one of the cells between the stores is for the rule to check.

### How a reader is tied to its writer

This is for the loops a writer and a reader can share. The writer is a proper place, and the reader is any place whose
loops all take a trip.

- *The tie* (`tie_exists`, `tie_unique`). The reader loads only cells the writer stores exactly when there are a
  whole-number matrix `M` and vector `c` so that at every trip `y` of the reader the writer's trip `M y + c` stores the
  cell that is loaded. There is one `c`, and one column of `M` for each loop of the reader with two trips or more.
- *The check* (`tie_check`). `M` and `c` solve two linear equations (`Solves`): the writer's cell at `c` is the reader's
  corner, and each column of the reader is the sum of the writer's columns that `M` says. The equations have one solution
  at most (`tie_solved`). Then each coordinate of `M y + c` has to be in the writer's range at two trips, where it is
  least and where it is greatest. The signs of the row of `M` pick those (`sum_ends`). No trip is listed.
- *The same loop, trip to trip*, is a row of `M` that is one coordinate of the reader, with a zero in `c` (`same_loop`).
  With `a` in `c` the writer is `a` trips ahead, or behind where `a` is below zero.
- *The dependences* that `legal_outward` speaks of are the pairs `(M y + c, y)` (`tie_dependences`). Where each of the
  first `d` loops of the writer is that loop of the reader, or some trips back, sharing `d` loops is legal
  (`share_back`). Where the first is some trips ahead, sharing one is not (`share_ahead`).

The last part needs the equations alone, and not that every load is stored. A writer of `S[t + 1, i]` and a reader of
`S[t, i]` in the same loop are the reason: at `t = 0` the reader loads a row that this writer does not store. It is not
tied, and every dependence is still one trip back.

### The limits

- *Whole-number sums only.* A quotient, a clamp or a choice in an index is outside, and so is a range that reads another
  loop.
- *A flat index is no proper place.* `X[8 * i + k]` with `k` below 8 reads the cells of `X[t]` over 32, each once. Its
  columns 8 and 1 depend on each other, so nothing here compares the two. Its one coordinate has to be read as its two
  digits first.
- *A writer that is not proper* need not be tied to a reader of its cells, and a tie need not be the only one. A writer of
  `X[8 * i + k]` and a reader of `X[t]` have none: the writer's trip is `t / 8` and `t % 8`, which are no sums.
- *A partial overlap* with no whole solution, such as a writer of `S[2 * i]` and a reader of `S[j]`, has dependences that
  the equations do not give.
- *Sizes are numbers.* Nothing is said of a range whose size is a name.

## Places with a threshold in a coordinate

This stands apart from the kernels too (`Bent`). It is for an index such as `max(a - 3, 0)`, `min(a, 5)` or
`a < 64 ? a : 0`. Its cell is no whole-number sum of the loops, so it is no `Place`. In real programs this is almost the
only kind of index that is left once each coordinate is read in its digits. The answer is to cut the range where the index
turns. Each piece is then a `Place`, and what is proved of places holds piece by piece.

**The place.** The cell is a corner plus, for each coordinate, a function of that coordinate alone. Each entry of the cell
can be an expression of one loop variable for each coordinate (`partsOf`). A `Place` is the case where every function is a
line, and it has one piece (`place_one_piece`). Where one coordinate bends and the others add lines, the pieces are those
of that coordinate. Where two bend, they are the pairs, and nothing has to be said again for them.

**The pieces.** A cut of a range is the lengths of its pieces, in order, such that the function is a line on each
(`InLines`). A piece is a `Place`: its ranges are the lengths, its corner is the cell at its first trip, and its columns
are what a step adds there. Under any such cut, every trip lies in exactly one piece, and the piece has the same cell there
(`bent_trips`). So the cells are those of the pieces together (`bent_cells`), and each is read as often as the pieces read
it, added up (`bent_reads`).

**The coarsest cut is one cut.** From 0 on, take the longest piece on which the function is a line, again and again
(`coarsest`). No cut has fewer pieces (`coarsest_fewest`). That alone does not fix it, because two numbers are always a
line (`short_line`): `0, 5, 1` can be cut into `0, 5` and `1`, or into `0` and `5, 1`. Taking the longest piece from the
left is what makes it one (`coarsest_unique`). So `0, 5, 1` is cut into `0, 5` and `1`, and `0, 5, 1, 7` into `0, 5` and
`1, 7`. The cut reads the values in the range and nothing else (`coarsest_values`). It is fixed by the ranges and the cell
at every trip, however the functions are written, and so are the pieces (`coarsest_fixed`).

### What holds piece by piece

Each of these holds under any cut into lines, not only the coarsest.

- *Repeated work* (`bent_repeats`). Two trips pass the same arguments exactly when two trips of one piece do, or two
  pieces read a common cell. The first is the question about whole-number sums (`place_repeats`). For two pieces of one
  bend the second is an equation: a trip `u` of the bent loop in the one piece, a trip `v` in the other, and a step along
  each other loop (`pieces_meet`). The other loops drop out where each entry of the cell reads the bent loop alone or does
  not read it (`pieces_meet_alone`). Then `u` and `v` are the only unknowns, each below its range. Where an entry adds
  both, they do not drop out: `10 * k + (a < 4 ? a : a + 6)` is 10 at `k = 1, a = 0` and at `k = 0, a = 4`.
- *The tie* (`bent_tie`). A bent reader loads only cells a proper writer stores exactly when each piece is tied to the
  writer. The writer's trip is that of the tie of the piece the reader's trip lies in (`bent_tie_trip`). `ownStart` writes
  it in the reader's own coordinates, and not from the start of the piece.
- *The dependences* are those of the pieces, in the reader's own coordinates (`bent_dependences`). So sharing `d` loops is
  legal exactly when it is legal for every piece (`bent_share`). For one piece the equations say it (`piece_dependences`,
  `piece_share_back`). One trip that loads a cell stored further ahead is enough to make it illegal (`bent_share_ahead`).

### A clamp is not the sum inside it

A writer stores `S[i]` over `0..8`, and a reader loads `S[max(t - 3, 2)]` over `0..8`. Read as the sum inside the clamp,
the load is `S[t - 3]`. The writer is then three trips back, and sharing the loop comes out legal (`inner_sum_legal`, in
`Examples`). It is not. At `t = 0` the reader loads `S[2]`, which the writer stores two trips ahead. Cut where the clamp
turns, the piece `0..5` loads `S[2]` at every trip, and sharing the loop is not legal (`clamp_not_legal`). So the loops a
clamped load can share have to be read from its pieces.

### How many pieces

An expression with no quotient and no remainder has at most one piece more than it has comparisons, where no comparison
stands inside a side of another (`pieces_of_expressions`). A least and a greatest are one comparison each. So
`max(x - c, 0)`, `min(x, c)` and `x <= c ? a * x + b : d` have two at the most (`threshold_pieces`). One comparison inside
another can give more: `max(min(x, 20 - x), 5)` has two and four pieces. The comparisons of all entries that read the
coordinate count together.

### The limits

- *A bend that reads two coordinates* is outside: `min(i, j)`, or a choice by `j <= i`.
- *A quotient or a remainder* is a line only on short pieces. `x % 4` over `0..64` has 16 pieces. The statements hold for
  it and are of no use. Such a coordinate has to be read in its digits first ("A function of one loop variable in its
  digits"), and then cut. Nothing here rests on that section.
- *A range that reads another loop* is outside, as for places.
- *The pieces as one place again.* Nothing here says which pieces of two different places make up the same cells, or how
  the normalizer should write a bent place.

## Sibling loops of one index map

This stands apart from the kernels too (`Cover`). It is for loops beside each other that may be one loop written in parts:
`for i in 0..4: O[i] = X[i]` beside `for i in 4..8: O[i] = X[i]`, or two triangles that make a square. The parts store
through one index map and differ only in where they run. So each part is a finite set of trips of that map, of any shape.

**The rule** (`FillCover`). Take the box around the trips of all the parts: in each coordinate, from the least value any
trip has to the greatest. This is the cover. The parts are one loop when no two share a trip and together they have as
many trips as the cover. How two parts lie to each other is not looked at, and any number of parts is asked at once.

- *It never says yes wrongly* (`cover_count`). Parts inside a finite set that share no point and have as many points as
  the set are that set.
- *It never says no wrongly for a box along the loops* (`cover_only`, `cover_judges`). Where the parts together are a box
  of trips, that box is their cover. So there is no other box to try.
- *The order of the parts does not matter, nor how they are grouped* (`cover_order`, `cover_groups`). Joining two parts at
  a time is not the same: five boxes laid as a pinwheel are 3 by 3, and no two of them are a box (`Examples`).

**Two things must hold beside the count.**

- *No two parts share a point.* `{0, 1}`, `{1, 2}` and `{4}` have as many points as `0..5` and are not `0..5`. Parts that
  are the whole have too many points exactly when two share one (`cover_count_apart`). For stores this is given, since a
  kernel stores each cell once.
- *Points are counted, not trips.* The two are the same where the columns of the map are independent: then two parts share
  a trip exactly when they share a cell, and a part has as many cells as trips (`cover_cells`). A loop that the cell does
  not read makes more trips than cells, and has to be left out first.

**The one loop is written, not only shown to exist** (`Place.over`, `cover_place`). It has the columns of the map, the
ranges of the cover, and the corner moved to the least trip of the cover. Its trip `x` stands where the map has the trip
`x` past that one. Where the columns are independent and no two parts share a cell, the parts touch exactly the cells of
that loop where the count says so, and nowhere else (`cover_one_loop`).

**A part may be written with its own corner,** as `O[i + 4]` over `0..4`. Two places with the same columns are one map over
shifted trips exactly when their corners differ by a whole-number sum of the columns (`one_map`), and with independent
columns there is one such shift at most (`one_map_shift`). That part is the trips `4..8` of `O[i]` (`one_map_part`).

**The ranges say it with no trip listed.** Two boxes share a trip exactly when their ranges overlap in every coordinate
(`trip_boxes_meet`). A box has the product of its ranges as its count (`trip_box_count`), and the cover of boxes is read
off their ends (`trip_ends`). Where an inner range reads the loops around it, the count is the sum of its lengths
(`inner_count`), so the triangle `j in 0..i + 1` under `i in 0..n` has `n * (n + 1) / 2` trips (`triangle_count`).

**Where this stops.** The cover is a box along the loops, so a nest in another direction is not found. The trips
`(a, 0)` and `(a + 1, 1)`, for `a` in `0..4`, have a cover of 5 by 2, which is 10 trips for their 8, and the rule says no.
Yet their cells are one proper box with the sides `(1, 0)` by 4 and `(1, 1)` by 2, by `box_new_side`: a nest in which
each row starts one further on. The next section finds the directions of such a nest. Also outside: parts with different
columns, a step between corners that is no whole-number sum of them, parts of which only some are one loop, and whether
one nest keeps every load behind its store.

## The box that a set of cells must be

This stands apart from the kernels too (`Directions`). It asks the question of the last section with no index map given:
these cells, or these boxes, are they together one box, and which. The answer needs no search. The cells allow one
candidate, and the candidate is right or there is none.

**The rule** (`nestOf`). The least cell is the corner. The first direction leads from it to the least other cell. Each
next one leads to the least cell outside: a cell to which no multiple of the step but zero is a whole-number sum of the
directions so far. It ends when no cell is outside. Every cell then takes each direction some number of times, and the
extent along a direction is one more than the greatest of these. This gives a corner, directions and extents: one nest.

- *The directions of a box are its edges* (`next_edge`, `directions_of_box`). In the canonical spelling every edge is above
  zero and they rise. A cell outside the first edges takes some later edge at least once. So it is no less than the corner
  plus the next edge, and that is a cell.
- *It finds the box whenever there is one, and refuses otherwise* (`nest_finds`, `nest_decides`). The cells are the points
  of a proper box exactly when they are the cells of the nest. Then the nest is the canonical spelling of that box.
- *With the count* (`nest_count`). Where the nest reaches every cell, it is the box exactly when it has as many trips as
  there are cells. That it reaches them has to be asked too. The cells 0, 2 and 5 give the nest `0, 2, 4`, which has as many
  and is not them.
- *It is the rule of the last section in other coordinates* (`nest_fill_cover`). Find the directions, write each cell by how
  often it takes them, and ask whether the parts fill their cover. This holds for parts of any shape.

**Where the parts are boxes no cell is listed.** The rule looks at a few cells of each part (`Box.marks`): one step along
each edge from the corner, and the far ends of the edges with all their sums. For `r` edges these are `r + 2 ^ r` cells,
whatever the extents. They are enough (`marks_enough`). The least cell of a box outside is its corner, or its corner plus
its least edge that is outside (`box_least_outside`), and a sum over a box is greatest at a far end. So for proper boxes of
which no two share a cell: they are together a proper box exactly when the nest reaches their marks and has as many trips
as they have cells (`one_nest`), and then it is that box (`one_nest_is`). `AreOneNest` computes this, and `Examples` runs it
on parts of a thousand million cells.

It finds what the loops and the corners of the parts do not show: rows of unequal lengths where each starts one further
on, and two diagonals that make a square. It refuses three cells of a square, a checkerboard, and rows with a gap.

**Outside:** sizes that are names, parts of which only some are one box, and whether the one nest keeps every load behind
its store. The marks of a part that is no box are the subject of the next section, for a triangle or a band. For any
other shape the rule holds on its cells.

## Sibling loops whose ranges read the loop around them

This stands apart from the kernels too (`Stairs`). It asks the questions of the last two sections of parts such as
`for i in 0..4: for j in 0..i + 1`, and lists no trip and no row. A part with stairs is an outer loop `i` in a range, and an
inner loop `j` whose start and stop are each a whole multiple of `i` plus a number. A triangle and a band are such parts,
and a box is the case where both multiples are 0. The multiples are any whole numbers, and the start and the stop may
cross.

**Everything is read from two facts.** The rows where such a line is at least 1 are a range, and one division finds its
end. And a sum of multiples of `i` and `j` is greatest at a corner: an end of the first row that has a trip, or of the
last.

- *The ends* (`stairs_rows`, `stairs_ends`). The rows that have a trip are a range. The least start and the greatest stop
  are read in its first and its last row.
- *The count* (`stairs_count`) is the length of a row, a line in `i`, added up over those rows: a number times the sum of
  the rows, and a number times how many there are. Where the start and the stop cross, the rows past the crossing have to
  be left out. `j in i..4 - i` under `i in 0..5` has 6 trips, and its lengths as written add up to 0. They never cross
  exactly when they do not at the two ends of the outer range (`stairs_never_cross`).
- *Whether two parts share a trip* (`stairs_meet`). Some row has to have a trip in both, and the two ranges have to overlap
  in it. Those are four lines that are at least 1 in one row. Where the multiples are 0 or 1 the two parts are nests of
  comparisons, and the closure of their system gives the same answer (`stairs_comparisons`). That holds for nests of
  any depth, where each end reads one loop at most (`nests_meet`).

**There are two kinds of cover, and one rule.**

- *A box* (`stairs_box`). No two parts meet, and their formulas add up to the count of the box around their corners. So `j`
  in `0..i + 1` beside `j` in `i + 1..4`, under `i in 0..4`, is the 4 by 4 box, as 10 and 6 are 16.
- *One part with stairs* (`Stairs.Fill`, `stairs_fill`). `j in 0..i + 1` under `i in 0..2`, beside the same under
  `i in 2..4`, is no box and is the triangle under `i in 0..4`. The candidate goes from the first row of the parts to the
  last. Its start is the line through the least starts in the first row and the next one, and its stop is found the same
  way. The parts are one part with stairs, and share no trip, exactly when no two meet, the candidate has the corners of
  each, and the counts are equal. It is found whenever there is one (`stairs_around`).
- *The first is a case of the second* (`stairs_fill_box`): the parts are a box exactly when they are one part with stairs
  and both multiples of the candidate are 0.

**Row by row, for parts of any shape** (`rowCover`). For each trip of the outer loops, of any number, take the range from
the least start to the greatest stop that any part has there. This cover is inside the box (`row_cover_around`), a count
judges it (`row_cover_count`), and parts that together are one innermost loop are this cover, whatever its range reads
(`row_cover_only`). For one outer loop it is one part with stairs exactly when its rows are a range and its starts and its
stops are each one line (`row_cover_stairs`). A triangle beside a box below it is such a cover and no part with stairs.

**In any direction** (`stairs_marks`, `stairs_one_nest`). The rule of the last section takes parts with stairs too, each
under its own place of two loops, and boxes beside them. It looks at twelve cells of such a part at most (`Stairs.marks`):
the ends of the first two rows and of the last two, and the cells next to the ends in the first and the last row with two
trips or more. The corners alone are not enough. The step from row to row shows in the second row, and the step along a row
only where a row has two trips. This finds two triangles that are a box though each has its own map. That the parts are
together a triangle, in a direction that none of them shows, is not asked.

**Outside.** A step in the inner range, sizes that are names, and parts of which only some are one. A guard, and a range
that reads several loops, are the next section.

## Guards, and ranges that read several loops

This adds to the last section (`Deeper`), and nothing of it is about kernels.

**A guard is more parts** (`guard_parts`, `guards_parts`). A guard compares a whole-number sum of `i` and `j` with a
number. Where it does not read `j` it leaves some rows. Where its multiple of `j` is 1 it is a second stop, and where it
is -1 a second start. The part is then cut into two at the row where the two stops, or the two starts, cross. So a part
under any number of such guards is a list of parts with stairs, no two sharing a trip, and `Stairs.underAll` gives it.
The 4 by 4 box under the guard `j <= i` is two parts, and the rule finds `j in 0..i + 1` from them. A guard with another
multiple of `j`, as `2 * j <= i`, has a quotient for its stop, and no line.

**A nest of any depth** (`Loops`). The start and the stop of each loop are a number plus a whole multiple of every
coordinate around it: `j in 0..i + k + 1`, or `k in 0..i + 1` and `j in 0..k + 1`. A box is one such nest (`loops_box`),
and so is a part with stairs (`stairs_nest`). The statements about ends and covers ask that the nest is *full*: every
trip of the outer loops has a trip inside it. All is computed from the innermost loop outward:

- *The ends* (`loops_far`, `loops_ends`, `loops_long`). A sum is greatest where the innermost coordinate is at one end
  of its range, and the sign of its multiple says which. That end is itself a sum of the outer coordinates. It is put
  in, and the same question is left for one loop less. So one trip for each loop answers whether a start is ever past
  its stop, and whether a nest is full.
- *The count* (`loops_count`) is a formula at any depth, where no start is past its stop. A length summed over a range
  is a polynomial of one degree more, and a few of its values fix a polynomial. So the sizes cost nothing. Under a box
  it is written out (`box_inner_count`). Where some start is past its stop, the outer loops are gone through, and the
  two innermost are counted by the formula of the last section (`loops_count_slices`).
- *Whether two nests share a trip* (`loops_apart`, `loops_meet`). Each range is two sums that are at least 1. The
  innermost coordinate is taken out by adding each lower bound to each upper bound, then the next one, and `Line.rows`
  decides the outermost. No trip is listed. An answer of no is always right. An answer of yes is right where each
  coordinate but the outermost has the multiples 0, 1 and -1 at the time it is taken out. With other multiples the outer
  loops are gone through, and the two innermost are decided as in the last section (`loops_meet_slices`).

**The one rule** (`Loops.Fill`, `loops_fill`). Sibling loops that share no trip, each a full nest, are together one full
nest exactly when the candidate is full, holds each part, and has as many trips as they have together. The candidate
(`Loops.around`) is found level by level. The outer loops of the parts, which may share trips, give the outer loops of
the candidate in the same way. Its start is the sum that the least start of the parts is there, read at two trips for
each loop, and its stop is found the same way. It is found whenever there is one, also where the parts share trips
(`loops_around`). One level alone holds for any set of trips (`loops_level`): the outer trips are a full nest, the set
is its own cover row by row, and its starts and its stops are each one sum. The rule covers one loop, a box and parts
with stairs. A guard is taken out first, which leaves parts. The order of the loops is the one the parts are written in.

**Outside,** besides a nest that is not full and a guard on three loops or more, which are the next section:

- *An end that is a quotient,* as from `2 * j <= i`. The outer loop has to be cut by its remainder first.
- *Another order or direction of the loops,* as in the marks of the last section, for three loops or more.
- *A step in a range,* sizes that are names, and parts of which only some are one.

## A nest with empty ranges, cut into full nests

A kernel need not write full nests. `j in 0..i` under `i in 0..4` has an empty first row, and `j in i + k..4` under `i
in 0..4` and `k in 0..2` has no trip at `i = 3` and `k = 1`. The rule of the last section needs full nests for two
reasons. It reads the ends of the outer loops off the parts, and an outer trip with nothing inside is not seen in the
trips. And it reads each range at one trip, where a range that is empty elsewhere would not show. This section cuts a
nest into full ones (`Emptied`) and puts the cut ahead of the rule.

**A guard at any depth** (`loops_keep`). A guard is a whole-number sum that is at least 1. With the multiple 1 or -1 of
the innermost coordinate it is a second start or a second stop. Which of the two ends counts is again a guard, on the
loops around that one. So the nest is cut one loop further out, and the outermost loop is settled by its rows
(`Line.rows`). No trip is listed, no two of the nests share one, and `n` loops give at most `2 ^ (n - 1)` nests
(`loops_keep_length`).

**The cut** (`Loops.cut`, `loops_cut`). That a range has a trip is the guard `1 <= stop - start` on the loops around it.
The outer loops are kept where it holds, and are then cut the same way. This gives full nests, no two sharing a trip,
that are together the nest. There is none exactly when the nest has no trip (`loops_cut_none`). Two loops give one part
at most (`loops_cut_two`), three give two, and four give eight (`loops_cut_length`).

**The whole rule** (`Loops.Joined`, `loops_join`). Take parts as they are written, full or not. They share no trip and
are together one full nest exactly when no two of them meet and their full parts pass the rule of the last section.
`Loops.join` is then the nest (`loops_joined`). That no two parts meet is asked of the parts as written. The counts do
not show it: a part that shares a trip with one and leaves a gap elsewhere can have the right count.

**The full parts are not fixed by the trips, and the nest is.** Two ways to write one nest can be cut in different
places, or one of them not at all. But all that the candidate is computed from is read at trips. So parts that are
together the same full nest give one nest, with the same starts and stops (`loops_join_same`), and `Loops.around` is a
normal form of full nests (`loops_form`).

**Outside.**

- *A multiple other than 0, 1 and -1* of a coordinate that is not the outermost, in a guard that the cut takes
  (`Loops.CanCut`). For three loops this asks only that the length of the innermost range has such a multiple of the
  middle coordinate (`loops_cut_three`). For four, a multiple 2 can come up where none is written. The outer loops then
  have to be cut by a remainder.
- *A nest with empty ranges as the answer.* The rule finds full nests only. It says no to `j in i + k..4` above, though
  that one part is a nest.
- An end that is a quotient, another order of the loops, steps and sizes that are names, as in the last section.

## What a person reviews

Lean checks every proof, but not that the definitions say what we mean. A person reads four things, in this order, and
nothing else:

1. `Opset`: what a kernel is, how it runs on symbols, and what makes one well formed.
2. `Meaning`: the laws, the one spelling of a term, and the `table` of a kernel.
3. `Normal`: what a normal kernel is (`IsNormal`), and when it is the form of a kernel (`NormalOf`).
4. The three theorems, at the end of `Statements`. Read `uniqueness_by_laws` first: it joins the laws (`Equal`) and the
   normal form in one statement, on the terms the kernels store, before any spelling.

The theorems about boxes are read on their own: `Box` says what a box is and what the cut of a set is, and the two
sections about boxes in `Statements` say the rest. So is the one about sharing: `Share` says what a body with shared
loops is and what a step of sharing is, and the statements from `merge_nests` to `relation_two_results` say the rest.
For the facts about joining and sharing, `Rules` says what a rule that joins points is and when sharing is legal, and
the statements from `box_sides` to `legal_depths` say the rest. For the expressions of one loop variable, `Formula` says
what an expression, its shape and its form are, and the statements from `index_is_formula` to `form_clamp` say the rest.
For a function on a fixed range, `Range` says what fits and what the form is, and the statements from `range_exists` to
`range_test` say the rest. For several loop variables, `Several` says what an expression, a sum of parts, its form and a
grid are, and the statements from `along_eval` to `box_form_settles` say the rest. For repeated work, `Work` says what
it is, and the statements from `work_by_count` to `work_independent` say the rest. For arguments written over digits,
`Flat` says what a flat sum is and when its parts fit, and the statements from `together_work` to `written_together` say
the rest. For comparisons of two coordinates, `Difference` says what a system, its closure, a test and a nest are, and
the statements from `solvable_iff` to `nest_unique` say the rest. For the digits of one loop variable, `Digits` says
what a line for each value of the trailing digit, one slope and a table are, and the statements from `digit_lines` to
`digit_last` say the rest. For places whose cell is a whole-number sum, `Place` says what a place, its box and a tie
are, and the statements from `place_box` to `share_ahead` say the rest. For places with a threshold in a coordinate,
`Bent` says what such a place, a cut and a piece are, and the statements from `short_line` to `threshold_pieces` say the
rest. For sibling loops of one index map, `Cover` says what the cover, the rule and the one loop are, and the statements
from `cover_count` to `triangle_count` say the rest. For the box that a set of cells must be, `Directions` says what the
rule computes, and the statements from `leads_out` to `one_nest_is` say the rest. For ranges that read the loop around
them, `Stairs` says what a part, the rule and its marks are, and the statements from `stairs_rows` to `stairs_one_nest`
say the rest. For guards and for ranges that read several loops, `Deeper` says what the parts under a guard, a nest and
the rule are, and the statements from `guard_parts` to `stairs_nest` say the rest. For nests with empty ranges,
`Emptied` says what a guard leaves, what the cut is and what the whole rule is, and the statements from `loops_keep` to
`loops_form` say the rest.

`Examples` shows the definitions at work: the matrix product, splitting and merging heads, masked rows, irregular
kernels, choices and clamps, a whole attention, sets of points cut into boxes, expressions of one loop variable and of
several, with no size and on fixed ranges, arguments that repeat or do not, arguments written over digits, comparisons
of two coordinates, expressions in their digits, places that read the same cells, are one place, or are tied, places
with a threshold cut into pieces, sibling loops that are one loop or are not, boxes that are together a box or are not,
triangles and bands that are together a box, a triangle or neither, guards and nests of three loops, and nests with
empty ranges cut into full ones. Its checks run in every build. `Rebuild` computes the normal form of a kernel for them,
and decides whether a kernel is normal. That no short spelling exists is decided by solving for one, which finds it
wherever there is one (`short_iff`). No theorem rests on `Rebuild`.

## How the proofs are laid out

`Statements` states every lemma as a proposition and proves none. The theorem of the same name is in the file of its
step: `Terms` (a term has one spelling), `Index` (an integer has one spelling), `Roll` (reductions, ranges and nests),
`Main` (the theorems), `Edges` (a box has one set of edges), `Cut` (a set of points has one cut into boxes), `Merge`
(sharing has one result), `Facts` (the facts about joining and sharing), `Straight` (an expression of one loop variable
has one normal form), `OnRange` (a function on a fixed range has one), `Split` (expressions of several loop variables),
`OneToOne` (when two trips pass the same arguments), `Parts` (a flat sum of parts that fit is its parts), `Tightest`
(comparisons of two coordinates), `InDigits` (a function of one loop variable in its digits), `SameCells` (when two
places read the same cells), `OnePlace` (when two places are one), `Tied` (how a reader is tied to its writer),
`OneLoop` (when sibling loops are one loop), `OneBox` (the box that a set of cells must be), `Rows` (sibling loops whose
ranges read the loop around them), `Levels` (guards, and ranges that read several loops), and `FullParts` (a nest with
empty ranges, cut into full nests). `Pieces`, `ByPieces` and `Bends` prove what is said of a place with a threshold in a
coordinate. A proof changes no statement: a lemma that cannot be proved as it stands is a finding about the definitions.

## Building, and what fails the build

```bash
make proofs
```

It needs [elan](https://github.com/leanprover/elan), which installs the Lean version the project pins. The target
fetches Mathlib already compiled, several gigabytes the first time, and then builds the project in about a minute.
Never build Mathlib from source: where `lake build` starts to compile it, the fetch did not work.

A build that passes means every proof is complete. Two checks hold that:

- `Axioms` holds the three theorems, those about boxes, those about sharing, the facts about joining and sharing, those
  about expressions of loop variables and functions on a range, those about repeated work and arguments written over
  digits, those about comparisons of two coordinates, those about the digits of one loop variable, those about places,
  with a threshold or without, those about sibling loops, with and without guards, ranges that read loops and empty
  ranges, and those about the box of a set of cells, to their statements and to the three axioms of Lean's own logic
  (`propext`, `Classical.choice`, `Quot.sound`). A `sorry` anywhere under a theorem, or a new axiom, is an error.
- The target builds with `--wfail`, so a warning fails it. Lean only warns of a `sorry`, and this catches one in a
  lemma that no theorem rests on. A plain `lake build` does not: use it while a proof is open.

The **Proofs** workflow runs the same target on a pull request that changes the proofs.

## When normalization changes

- **A change to how normalization spells a form** changes nothing here.
- **A new law, one taken away, or a change to a statement or an operation of the opset** changes `Opset` or `Meaning`
  in the same PR, with the proofs that rest on them, and the opset above. Another operation with no law costs little:
  it joins the opaque ones.
- **Where a proof no longer goes through**, the change is wrong or the proved opset is too large. Fix the change, or
  take the statement or the operation out of the opset, here and in `Opset`. Never weaken a definition to make a proof
  pass.
