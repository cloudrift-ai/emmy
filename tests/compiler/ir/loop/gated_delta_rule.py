"""The chunked gated delta rule written by hand as one Loop kernel: the form fusion is held to.

Transformers' ``torch_chunk_gated_delta_rule`` with the query and the key normalized in the kernel, over ``chunks``
chunks of ``chunk`` tokens, ``heads`` heads and one width ``dim`` for the keys and the values. It is the model's
computation, operation for operation, so its normal form is the traced program's kernel
(``test_the_traced_chunk_rule_is_the_body_written_by_hand``). The text does not grow with the number of chunks. A
subroutine stands only where it names repeated work:

- three recurrences, each with its seed: the gate's running sum inside a chunk (``G``), the forward substitution over
  the rows of a chunk (``A``, from ``a0``), and the state over the chunks (``S``). ``A`` takes every row after the
  first as a step, and ``S`` a step for every chunk but the last, whose state nothing reads. Their cells stand in
  an order of this text's own, the chunk ahead of the head and the state's head last: the normal form orders a
  recurrence's cells by their content, so the text does not follow the order of the model's tensors;
- the values several places read or a loop repeats: the norms (``kn``, ``qn``), the keys times their rates (``kb``),
  the exponential of the running sum (``eg``), the decay between two places of a chunk (``pair``), the keys the
  state is read with (``kcd``), the attention inside a chunk (``attn``);
- ``vnew``, a value of ``S``'s step: it reads the state a step back (``recur``), ``S``'s step calls it, and the
  output calls it naming ``S`` (``recur S[...]``).

The decay between two places is masked as the model masks it: above the diagonal the difference of the sums is
``-inf`` ahead of the exponential, so the decay there is zero and the attention needs no mask of its own.
"""

from __future__ import annotations

import numpy as np

_EPS = "9.999999974752427e-07"

_RULE = """\
sub zero_g(c in 0..{N}, h in 0..{H}) -> z:
  let f32 z = 0.0
sub G(i in 0..{C}, c in 0..{N}, h in 0..{H}) -> s seed zero_g[]:
  f32 x = load g[0, {C} * c + i, h]
  back = recur(i - 1, c, h)
  s = x + back
sub eg(c in 0..{N}, h in 0..{H}, i in 0..{C}) -> e:
  s = call G[g](i, c, h)
  e = exp(s)
sub pair(c in 0..{N}, h in 0..{H}, i in 0..{C}, j in 0..{C}) -> e:
  let bool yes = true
  let bool no = false
  gi = call G[g](i, c, h)
  gj = call G[g](j, c, h)
  d = gi - gj
  above = select:
    yes when i + 1 <= j
    no when true
  w = where(above, -inf, d)
  e = exp(w)
sub kn(c in 0..{N}, h in 0..{H}, i in 0..{C}) -> n:
  for d in 0..{D}:
    f32 x = load k[0, {C} * c + i, h, d]
    xx = x * x
    acc <- add(acc, xx) over d
  e = acc + {eps}
  n = rsqrt(e)
sub qn(c in 0..{N}, h in 0..{H}, i in 0..{C}) -> n:
  for d in 0..{D}:
    f32 x = load q[0, {C} * c + i, h, d]
    xx = x * x
    acc <- add(acc, xx) over d
  e = acc + {eps}
  n = rsqrt(e)
sub kb(c in 0..{N}, h in 0..{H}, i in 0..{C}, d in 0..{D}) -> y:
  n = call kn[k](c, h, i)
  f32 x = load k[0, {C} * c + i, h, d]
  xn = x * n
  f32 b = load beta[0, {C} * c + i, h]
  y = b * xn
sub a0(c in 0..{N}, h in 0..{H}, i in 0..{C}, j in 0..{C}) -> v:
  nj = call kn[k](c, h, j)
  for d in 0..{D}:
    x = call kb[k, beta](c, h, i, d)
    f32 y = load k[0, {C} * c + j, h, d]
    yn = y * nj
    p = x * yn
    acc <- add(acc, p) over d
  e = call pair[g](c, h, i, j)
  m = acc * e
  let f32 zero = 0.0
  low = select:
    m when j + 1 <= i
    zero when true
  v = -low
sub A(s in 0..{rows}, c in 0..{N}, h in 0..{H}, i in 0..{C}, j in 0..{C}) -> v seed a0[k, beta, g]:
  for m in 0..s + 1 of {rows}:
    coef = recur(s - 1, c, h, s + 1, m)
    x = recur(s - 1, c, h, m, j)
    p = coef * x
    acc <- add(acc, p) over m
  own = recur(s - 1, c, h, s + 1, j)
  new = acc + own
  old = recur(s - 1, c, h, i, j)
  v = select:
    new when s + 1 == i && j < s + 1
    old when true
sub kcd(c in 0..{N}, h in 0..{H}, i in 0..{C}, dk in 0..{D}) -> acc:
  let f32 one = 1.0
  let f32 zero = 0.0
  for j in 0..{C}:
    a = call A[k, beta, g]({last}, c, h, i, j)
    eye = select:
      one when i == j
      zero when true
    t = a + eye
    x = call kb[k, beta](c, h, j, dk)
    e = call eg[g](c, h, j)
    ke = x * e
    p = t * ke
    acc <- add(acc, p) over j
sub zero_s(dv in 0..{D}, dk in 0..{D}, h in 0..{H}) -> z:
  let f32 z = 0.0
sub vnew(c in 0..{N}, h in 0..{H}, i in 0..{C}, dv in 0..{D}) -> u:
  let f32 one = 1.0
  let f32 zero = 0.0
  for j in 0..{C}:
    a = call A[k, beta, g]({last}, c, h, i, j)
    eye = select:
      one when i == j
      zero when true
    t = a + eye
    f32 x = load v[0, {C} * c + j, h, dv]
    f32 b = load beta[0, {C} * c + j, h]
    vb = b * x
    p = t * vb
    value <- add(value, p) over j
  for dk in 0..{D}:
    kc = call kcd[k, beta, g](c, h, i, dk)
    st = recur(c - 1, dv, dk, h)
    p2 = kc * st
    vp <- add(vp, p2) over dk
  u = value - vp
sub S(c in 0..{steps}, dv in 0..{D}, dk in 0..{D}, h in 0..{H}) -> s seed zero_s[]:
  for i in 0..{C}:
    f32 x = load k[0, {C} * c + i, h, dk]
    n = call kn[k](c, h, i)
    xn = x * n
    gl = call G[g]({end}, c, h)
    gi = call G[g](i, c, h)
    left = gl - gi
    e = exp(left)
    w = xn * e
    u = call vnew[k, beta, g, v](c, h, i, dv)
    p = w * u
    acc <- add(acc, p) over i
  old = recur(c - 1, dv, dk, h)
  e7 = call eg[g](c, h, {end})
  kept = old * e7
  s = kept + acc
sub attn(c in 0..{N}, h in 0..{H}, i in 0..{C}, j in 0..{C}) -> v:
  ni = call qn[q](c, h, i)
  nj = call kn[k](c, h, j)
  for d in 0..{D}:
    f32 x = load q[0, {C} * c + i, h, d]
    f32 y = load k[0, {C} * c + j, h, d]
    xn = x * ni
    xs = {scale} * xn
    yn = y * nj
    p = xs * yn
    acc <- add(acc, p) over d
  e = call pair[g](c, h, i, j)
  v = acc * e
for c in 0..{N}:
  for i in 0..{C}:
    for h in 0..{H}:
      for dv in 0..{D}:
        n = call qn[q](c, h, i)
        e = call eg[g](c, h, i)
        for dk in 0..{D}:
          f32 x = load q[0, {C} * c + i, h, dk]
          xn = x * n
          xs = {scale} * xn
          w = xs * e
          st = call S[k, g, beta, v](c - 1, dv, dk, h)
          p = w * st
          inter <- add(inter, p) over dk
        for j in 0..{C}:
          a = call attn[q, k, g](c, h, i, j)
          u = call vnew[k, beta, g, v](c, h, j, dv) recur S[k, g, beta, v]
          p2 = a * u
          intra <- add(intra, p2) over j
        o = inter + intra
        out[0, {C} * c + i, h, dv] = o
"""


def by_hand(chunk: int, chunks: int, heads: int = 2, dim: int = 8) -> str:
    """The rule's text for ``chunks`` chunks of ``chunk`` tokens."""
    scale = repr(float(np.float32(1.0 / np.sqrt(dim))))
    return _RULE.format(
        C=chunk, N=chunks, H=heads, D=dim, steps=chunks - 1, rows=chunk - 1, last=chunk - 2, end=chunk - 1, eps=_EPS, scale=scale
    )
