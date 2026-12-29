"""The near pairs of near.py and the fold beside a store, each fold given a loop of its own ahead of the key."""
import collections
from emmy.compiler.ir.stmt import Body, parse_body
from near import P
from nine import ask, fold, say
from share import split
one = lambda t: str(Body(tuple(split(parse_body(t), collections.Counter()))))
for n in (9, 40):
    for k, (l, r) in {**P(n), "fold beside a store, as sent": fold(n, n)}.items():
        try: K = ask([l, r, one(l), one(r)]); print(n, f"{k:40} as given {say(K[0]['key'], K[1]['key'])}  each fold alone {say(K[2]['key'], K[3]['key'])}  values kept {say(K[0]['every'], K[2]['every'])} {say(K[1]['every'], K[3]['every'])}")
        except Exception as e: print(n, k, "RAISES", type(e).__name__, str(e)[:200])
