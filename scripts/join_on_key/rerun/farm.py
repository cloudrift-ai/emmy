"Many items over a few worker processes. An item over its time has its worker killed and is said to be late, so nothing is left running."
import multiprocessing as mp,time,json,os
from multiprocessing.connection import wait
def work(pipe,init,fn):
    if init: init()
    while True:
        x=pipe.recv()
        try: r=fn(x)
        except Exception as e: r=dict(error=type(e).__name__+' '+str(e)[:200])
        pipe.send(r)
def farm(fn,items,jobs,secs,until,init=None,start=60):
    "Yields (item, result). It takes no new item after `until` and leaves 8 seconds later; an item stopped by that has `cut`."
    ctx=mp.get_context('spawn'); items=list(items)[::-1]; hands=[]
    def hire():
        a,b=ctx.Pipe(); p=ctx.Process(target=work,args=(b,init,fn),daemon=True); p.start(); b.close(); return [p,a,None,0,True]
    try:
        while (items and time.time()<until) or any(h[2] is not None for h in hands):
            while len(hands)<jobs and items and time.time()<until: hands.append(hire())
            for h in hands:
                if h[2] is None and items and time.time()<until: h[2]=items.pop(); h[3]=time.time()+secs+(start if h[4] else 0); h[4]=False; h[1].send(h[2])
            for h in [h for h in hands if h[2] is None]: h[0].kill(); hands.remove(h)
            for c in wait([h[1] for h in hands],timeout=.2):
                [h]=[h for h in hands if h[1] is c]; x=h[2]; h[2]=None
                try: yield x,c.recv()
                except EOFError: hands.remove(h); yield x,dict(error='the worker died')
            for h in [h for h in hands if h[2] is not None and time.time()>min(h[3],until+8)]: h[0].kill(); hands.remove(h); yield h[2],dict(error='late',cut=time.time()<h[3])
    finally:
        for h in hands: h[0].kill()
