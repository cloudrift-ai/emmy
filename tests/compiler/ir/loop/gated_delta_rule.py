"""The chunked gated delta rule written by hand as one Loop kernel: the form fusion is held to.

Transformers' ``torch_chunk_gated_delta_rule`` with the query and the key normalized in the kernel, over ``chunks``
chunks of ``chunk`` tokens, ``heads`` heads and one width ``dim`` for the keys and the values. The text does not grow
with the number of chunks. A subroutine stands only where it names repeated work:

- three recurrences, each with its seed: the gate's running sum inside a chunk (``G``), the forward substitution over
  the rows of a chunk (``A``, from ``a0``), and the state over the chunks (``S``);
- the values several places read or a loop repeats: the norms (``kn``, ``qn``), the exponentials of the running sum
  (``eg``, ``decay``), the keys the state is read with (``kcd``), the attention inside a chunk (``attn``);
- ``vnew``, a value of ``S``'s step: it reads the state a step back (``recur``), ``S``'s step calls it, and the
  output calls it naming ``S`` (``recur S[...]``).
"""

from __future__ import annotations

import numpy as np

_EPS = "9.999999974752427e-07"

_RULE = """\
sub zero_g(h in 0..{H}, c in 0..{N}) -> z:
  let f32 z = 0.0
sub G(i in 0..{C}, h in 0..{H}, c in 0..{N}) -> s seed zero_g[]:
  x = load g[0, {C} * c + i, h]
  back = recur(i - 1, h, c)
  s = x + back
sub eg(c in 0..{N}, h in 0..{H}, i in 0..{C}) -> e:
  s = call G[g](i, h, c)
  e = exp(s)
sub decay(c in 0..{N}, h in 0..{H}, i in 0..{C}, j in 0..{C}) -> e:
  gi = call G[g](i, h, c)
  gj = call G[g](j, h, c)
  d = gi - gj
  e = exp(d)
sub kn(c in 0..{N}, h in 0..{H}, i in 0..{C}) -> n:
  for d in 0..{D}:
    x = load k[0, {C} * c + i, h, d]
    xx = x * x
    acc <- add(acc, xx) over d
  e = acc + {eps}
  n = rsqrt(e)
sub qn(c in 0..{N}, h in 0..{H}, i in 0..{C}) -> n:
  for d in 0..{D}:
    x = load q[0, {C} * c + i, h, d]
    xx = x * x
    acc <- add(acc, xx) over d
  e = acc + {eps}
  n = rsqrt(e)
sub a0(c in 0..{N}, h in 0..{H}, i in 0..{C}, j in 0..{C}) -> v:
  ni = call kn[k](c, h, i)
  nj = call kn[k](c, h, j)
  b = load beta[0, {C} * c + i, h]
  for d in 0..{D}:
    x = load k[0, {C} * c + i, h, d]
    y = load k[0, {C} * c + j, h, d]
    xn = x * ni
    yn = y * nj
    p = xn * yn
    acc <- add(acc, p) over d
  e = call decay[g](c, h, i, j)
  bk = b * acc
  m = bk * e
  neg = -m
  let f32 zero = 0.0
  v = select:
    neg when j < i
    zero when true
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
    x = load k[0, {C} * c + j, h, dk]
    n = call kn[k](c, h, j)
    b = load beta[0, {C} * c + j, h]
    e = call eg[g](c, h, j)
    xn = x * n
    kb = b * xn
    ke = kb * e
    p = t * ke
    acc <- add(acc, p) over j
sub zero_s(h in 0..{H}, dk in 0..{D}, dv in 0..{D}) -> z:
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
    x = load v[0, {C} * c + j, h, dv]
    b = load beta[0, {C} * c + j, h]
    vb = b * x
    p = t * vb
    value <- add(value, p) over j
  for dk in 0..{D}:
    kc = call kcd[k, beta, g](c, h, i, dk)
    st = recur(c - 1, h, dk, dv)
    p2 = kc * st
    vp <- add(vp, p2) over dk
  u = value - vp
sub S(c in 0..{N}, h in 0..{H}, dk in 0..{D}, dv in 0..{D}) -> s seed zero_s[]:
  for i in 0..{C}:
    x = load k[0, {C} * c + i, h, dk]
    n = call kn[k](c, h, i)
    xn = x * n
    e = call decay[g](c, h, {end}, i)
    w = xn * e
    u = call vnew[k, beta, g, v](c, h, i, dv)
    p = w * u
    acc <- add(acc, p) over i
  old = recur(c - 1, h, dk, dv)
  e7 = call eg[g](c, h, {end})
  kept = old * e7
  s = kept + acc
sub attn(c in 0..{N}, h in 0..{H}, i in 0..{C}, j in 0..{C}) -> v:
  ni = call qn[q](c, h, i)
  nj = call kn[k](c, h, j)
  for d in 0..{D}:
    x = load q[0, {C} * c + i, h, d]
    y = load k[0, {C} * c + j, h, d]
    xn = x * ni
    xs = {scale} * xn
    yn = y * nj
    p = xs * yn
    acc <- add(acc, p) over d
  e = call decay[g](c, h, i, j)
  m = acc * e
  let f32 zero = 0.0
  v = select:
    m when j <= i
    zero when true
for c in 0..{N}:
  for i in 0..{C}:
    for h in 0..{H}:
      for dv in 0..{D}:
        n = call qn[q](c, h, i)
        e = call eg[g](c, h, i)
        for dk in 0..{D}:
          x = load q[0, {C} * c + i, h, dk]
          xn = x * n
          xs = {scale} * xn
          w = xs * e
          st = call S[k, g, beta, v](c - 1, h, dk, dv)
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
    return _RULE.format(C=chunk, N=chunks, H=heads, D=dim, rows=chunk - 1, last=chunk - 2, end=chunk - 1, eps=_EPS, scale=scale)
