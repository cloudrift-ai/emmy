"""The normal form of every text of FILE in this tree: python norm.py FILE OUT WORKERS -> JSONL {text, out|error, s}"""
import json, multiprocessing as mp, signal, sys, time
def work(t):
    from tests.compiler.helpers import afresh
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError())); signal.alarm(40); s = time.time()
    try: return dict(text=t, out=str(afresh(t)), s=time.time() - s)
    except BaseException as e: return dict(text=t, error=f"{type(e).__name__}: {str(e)[:150]}", s=time.time() - s)
    finally: signal.alarm(0)
if __name__ == "__main__":
    ts = list(dict.fromkeys(t for l in open(sys.argv[1]) for t in (json.loads(l)["base"], json.loads(l)["resp"])))
    import os
    had = {}
    if os.path.exists(sys.argv[2]):
        for l in open(sys.argv[2]):
            try: r = json.loads(l); had[r["text"]] = r
            except ValueError: pass
    ts = [t for t in ts if t not in had]
    with mp.Pool(int(sys.argv[3])) as pool, open(sys.argv[2], "a") as f:
        for r in pool.imap_unordered(work, ts, chunksize=4): f.write(json.dumps(r) + "\n")
    print(len(ts), "texts")
