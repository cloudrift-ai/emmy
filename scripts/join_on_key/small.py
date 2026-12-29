"Brute force over the smallest loop trees: a text is folds and stores with a count and what each reads. Nests where no two loops can be joined, against the fewest loops."
import itertools,sys,time
def nests(n,count,reads,limit=10**9):
    """Flat loops: each item in a loop of its count, a loop holds items of one count, and no item reads one of its own loop.
    A group order must exist. Returns the partitions that are legal."""
    out=[]
    def legal(p):
        g={i:j for j,b in enumerate(p) for i in b}; e={(g[i],g[r]) for i in range(n) for r in reads[i]}
        if any(a==b for a,b in e): return False
        left=set(range(len(p)))
        while left:
            free=[a for a in left if not any((a,b) in e and b in left for b in left)]
            if not free: return False
            left-=set(free)
        return True
    def parts(i,p):
        if i==n:
            if legal(p): out.append([tuple(b) for b in p])
            return
        for b in p:
            if count[b[0]]==count[i]: b.append(i); parts(i+1,p); b.pop()
        p.append([i]); parts(i+1,p); p.pop()
    parts(0,[]); return out,legal
t0=time.time(); found={}
for n in range(2,7):
    for count in itertools.product((5,7),repeat=n):
        if count[0]!=5: continue
        edges=[(i,j) for i in range(n) for j in range(i)]
        for pick in itertools.product((0,1),repeat=len(edges)):
            if n==6 and sum(pick)>4: continue
            reads=[[] for _ in range(n)]
            for (i,j),b in zip(edges,pick):
                if b: reads[i].append(j)
            P,legal=nests(n,count,reads); best=min(map(len,P)); few=[p for p in P if len(p)==best]
            if len(few)>1: found.setdefault('two nests of the fewest loops',(n,best,count,reads,few[:2]))
            for p in P:
                if len(p)>best and not any(count[a[0]]==count[b[0]] and legal([x for x in p if x not in(a,b)]+[a+b]) for a,b in itertools.combinations(p,2)):
                    found.setdefault('no two loops can be joined, and not the fewest',(n,best,count,reads,p,few[0])); break
        if len(found)==2 or time.time()-t0>70: break
    if len(found)==2 or time.time()-t0>70: break
for k,v in found.items(): print(k,v)
print(round(time.time()-t0,1))
