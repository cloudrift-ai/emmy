from tests.compiler.helpers import afresh
from near import P
from nine import ask, fold, parts, say
for n in (9, 40):
    T = {**P(n), "fold beside a store, as sent": fold(n, n), **{"range in parts: " + k: (parts(n, 4)[0], t) for k, t in parts(n, 4)[1].items()}}
    for k, (l, r) in T.items():
        try: a, b = str(afresh(l)), str(afresh(r)); K = ask([a, b], False); print(n, f"{k:48} key {say(K[0]['key'], K[1]['key'])}  same text {a == b}")
        except BaseException as e: print(n, k, "RAISES", type(e).__name__, str(e)[:120])
