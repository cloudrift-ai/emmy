import math
"""A body written from the text of a symbolic key, and from nothing else.

Steps: read the text; put back what the key took apart (folds of one sum over one loop are one fold, `S(b) - S(a)` is
one loop); the loops around each store; the loop tree; the lines. Every choice is made by the order of the text.
"""
import re, sys, hashlib, os
WHOLE=os.environ.get('DIGITS')!='1'   # one loop for a number that is read by its digits
APART=os.environ.get('APART')=='1'   # no two folds share a loop, for a look at what sharing changes in the key
INPLACE=os.environ.get('INPLACE','1')!='0'
WORDS,UPRIGHT=(c!='0' for c in os.environ.get('SAID','11'))
CHOSEN,PERSUM,TYPED=(c!='0' for c in os.environ.get('LIFTED','111'))
NOCAST,BARE,ORDER=(c!='0' for c in os.environ.get('SPELL','111'))
from fractions import Fraction as Q
from functools import lru_cache
sys.setrecursionlimit(100000)
class No(Exception): pass
LEAST='-1000000000000000019884624838656'
FLAGS={'less','equal','below nought','is nought','most'}
KINDS_BARE={'var','acc','whole','trip','coordinate','state','other trip','step or cell of a recurrence','size','free number'}
KINDS=['trip','coordinate','state','other trip','step or cell of a recurrence','size','free number','sum over trips','most over trips','a sum in a product','product of whole numbers','maximum']

# ---- terms, each held once: a sum is a literal and terms with coefficients, a term a tuple of (node, times)
class Sum:
    __slots__=('lit','terms','free','id','h','hn')
class Node:
    __slots__=('k','a','free','id','h')
SUMS={}; NODES={}
def H(x): return hashlib.md5(repr(x).encode()).digest()[:12]
def spell(s):
    "A hash of a sum and one of its negation; the sign of a sum that is a factor goes to the term."
    l=[]
    for t,q in s.terms:
        fs=[]
        for n,k in t:
            if n.k=='a sum in a product':
                a=n.a[0]
                if a.hn<a.h: q=q*(-1)**k; fs.append((a.hn,k)); continue
                fs.append((a.h,k)); continue
            fs.append((n.h,k))
        l.append((tuple(sorted(fs)),q))
    l.sort(key=lambda x:x[0]); f=lambda g:H((str(g*s.lit),[(t,str(g*q)) for t,q in l]))
    return f(1),f(-1)
def reset(): PLACELESS.clear(); SUMS.clear(); NODES.clear(); HEIGHT.clear()
def mks(L,terms):
    terms=tuple(sorted(((tuple(sorted(t,key=lambda x:x[0].id)),q) for t,q in terms),key=lambda x:[(n.id,k) for n,k in x[0]]))
    key=(L,terms); s=SUMS.get(key)
    if s is None:
        s=Sum(); s.lit=L; s.terms=terms; s.id=len(SUMS); s.free=frozenset().union(*[n.free for t,_ in terms for n,_ in t]); s.h,s.hn=spell(s); SUMS[key]=s
    return s
def mk(k,a):
    key=(k,a); n=NODES.get(key)
    if n is None:
        n=Node(); n.k=k; n.a=a; n.id=len(NODES); n.free=free_of(k,a); NODES[key]=n
        n.h=H((k,[x.h if isinstance(x,(Sum,Node)) else [([(m.h,c) for m,c in x[0]],x[1])] if k=='whole' else x for x in a]))
    return n
def S(L,terms):
    held={}
    for term,q in terms: held[term]=held.get(term,0)+q
    return mks(Q(L),tuple((k,q) for k,q in held.items() if q))
def lit(q): return mks(Q(q),())
def one(n): return mks(Q(0),((((n,1),),Q(1)),))
def scale(s,q): return mks(s.lit*q,tuple((k,c*q) for k,c in s.terms)) if q else lit(0)
def plus(*l): return S(sum(s.lit for s in l),[x for s in l for x in s.terms])
def single(s):
    if s.lit==0 and len(s.terms)==1 and s.terms[0][1]==1 and len(s.terms[0][0])==1 and s.terms[0][0][0][1]==1: return s.terms[0][0][0][0]
def product(l):
    "The product of sums, a sum of several terms kept as a factor."
    q=Q(1); fs={}
    for s in l:
        if not s.terms: q*=s.lit; continue
        if s.lit==0 and len(s.terms)==1:
            q*=s.terms[0][1]
            for n,k in s.terms[0][0]: fs[n]=fs.get(n,0)+k
        else: n=mk('a sum in a product',(s,)); fs[n]=fs.get(n,0)+1
    if not q: return lit(0)
    if not fs: return lit(q)
    if len(fs)==1:
        (n,k),=fs.items()
        if k==1 and n.k=='a sum in a product': return scale(n.a[0],q)
    return mks(Q(0),((tuple(sorted(fs.items(),key=lambda x:x[0].id)),q),))

def parse(text):
    V={};N={};bufs={};stores=[]
    def term(p):
        p=p.strip(); fs=[];q=Q(1)
        for f in p.split('*'):
            if f[0]=='n':
                a,_,k=f.partition('^'); fs.append((N[a],int(k or 1)))
            else: q*=Q(f)
        return tuple(fs),q
    runs=0
    for l in text.split('\n'):
        if not l: continue
        if l.startswith('run'): runs+=1; continue
        m=re.match(r'b(\d+) (\S+) ?(\S*)$',l)
        if m and ' = ' not in l: bufs['b'+m[1]]=(m[2],m[3]); continue
        if l[0]=='v':
            a,e=l.split(' = ',1); L=Q(0);ts=[]
            for p in e.split(' + '):
                fs,q=term(p)
                if fs: ts.append((fs,q))
                else: L+=q
            V[a]=mks(L,tuple(ts)); continue
        if l[0]=='n':
            a,e=l.split(' = ',1)
            m=re.match(r'load (b\d+)\[(.*)\]$',e)
            if m: n=mk('load',(m[1],)+tuple(V[x] for x in m[2].split(', ') if x))
            elif e.startswith('product of whole numbers '):
                fs=[]
                for g,k in re.findall(r'\((.*?)\)\^(\d+)',e):
                    fs.append((tuple((N[x.partition('^')[0]],int(x.partition('^')[2])) for x in g.split('*')),int(k)))
                n=mk('whole',tuple(fs))
            else:
                for k in ('trip','coordinate','state','other trip','step or cell of a recurrence','size','free number'):
                    m=re.match(re.escape(k)+r' \[([\d, ]*)\]$',e)
                    if m: n=mk(k,tuple(map(int,m[1].split(', ')))); break
                else:
                    m=re.match(r'(.*?) (v\d+(?:, v\d+)*)?(?: \| (\S+))?$',e+('' if ' v' in e or '|' in e else ' '))
                    if not m: raise No('a line I do not read: '+e[:60])
                    n=mk(m[1].strip(),tuple(V[x] for x in (m[2] or '').split(', ') if x)+((lit(Q(m[3])),'|') if m[3] else ()))
            N[a]=n; continue
        if l.startswith('store'):
            l=re.sub(r' ?\[a slice of [^\]]*\]','',l)   # `sliced` writes it
            m=re.match(r'store (b\d+) of (\d+)(.*?) (v\d+(?:, v\d+)*)$',l)
            head=m[3]; vs=[V[x] for x in m[4].split(', ')]; value=vs.pop(0); dims=[]
            parts=re.findall(r', along \d+:((?: by \d+)*)',head); through=head.count('through a loop')
            for p in parts:
                steps=[int(x) for x in re.findall(r'by (\d+)',p)]; place=vs.pop(0); start=vs.pop(0)
                dims.append((place,start,[(s,vs.pop(0)) for s in steps]))
            loops=[(vs.pop(0),vs.pop(0),vs.pop(0)) for _ in range(through)]
            assert not vs
            stores.append((m[1],value,dims,loops)); continue
        raise No('a line I do not read: '+l[:60])
    if runs!=1: raise No('more than one run')
    return bufs,stores

FOLD2={'sum':'sum over trips','sum of':'sum over trips','product':'over trips','maximum':'most over trips','maximum of':'most over trips'}
def parse2(text):
    "The text of the compiler branch's key (`emmy_ir.labelled_key`)."
    V={};bufs={};stores=[]
    def sum_(e):
        L=Q(0);ts=[]
        for p in e.split(' + '):
            q=Q(1);fs=[]
            for f in p.split('*'):
                if f[0]=='v':
                    a,_,k=f.partition('^'); n=single(V[a])
                    if n is None: raise No('a factor that is no node: '+p[:60])
                    fs.append((n,int(k or 1)))
                else: q*=Q(f)
            if fs: ts.append((tuple(fs),q))
            else: L+=q
        return mks(L,tuple(ts))
    vals=lambda t:tuple(V[x] for x in t.split(', ') if x)
    for l in text.split('\n'):
        if not l: continue
        if l[0]=='v':
            a,e=l.split(' = ',1)
            if e[0] in 'v-0123456789': V[a]=sum_(e); continue
            if e[0]=='(':  n=mk('a sum in a product',(V[e[1:-1]],))
            elif e.startswith('whole '):
                n=mk('whole',tuple((tuple((single(V[x.partition('^')[0]]),int(x.partition('^')[2] or 1)) for x in g.split('*')),int(k)) for g,k in re.findall(r'\((.*?)\)\^(\d+)',e)))
            elif e=='endless': n=mk('endless',())
            elif m:=re.match(r'(trip|cell|step) (\d+)$',e): n=mk({'trip':'trip','cell':'coordinate','step':'step or cell of a recurrence'}[m[1]],(int(m[2]),))
            elif m:=re.match(r'state (\d+) (\d+)$',e): n=mk('state',(int(m[1]),int(m[2])))
            elif m:=re.match(r'size n(\d+)$',e): n=mk('size',(int(m[1]),))
            elif m:=re.match(r'load (b\d+)\[(.*)\]$',e): n=mk('load',(m[1],)+vals(m[2]))
            elif m:=re.match(r'greatest\((.*?)(?:; (v\d+))?\)$',e): n=mk('maximum',vals(m[1])+((V[m[2]],'|') if m[2] else ()))
            elif m:=re.match(r'carried (\d+) (true|false) over (\d+)\((.*)\)$',e): x=vals(m[4]); n=mk('carried',x[:2]+(lit(int(m[3])),)+x[2:]+(lit(int(m[1])),))
            elif m:=re.match(r'(sum|sum of|product|maximum|maximum of) over (\d+)\((.*)\)$',e): n=mk(FOLD2[m[1]],vals(m[3])+(lit(int(m[2])),))
            elif m:=re.match(r'at a step\((v\d+), (.*)\)$',e): n=mk('at a step',(single(V[m[1]]),)+vals(m[2]))
            elif m:=re.match(r'(round to i\d+)\((v\d+)\)$',e): n=mk(m[1],(constant_back(V[m[2]]),))
            elif m:=re.match(r'([\w ]+)\((.*)\)$',e): n=mk(m[1],vals(m[2]))
            else: raise No('a line I do not read: '+e[:60])
            V[a]=one(n); continue
        if l.startswith('store'):
            l=re.sub(r' ?\[a slice of [^\]]*\]','',l)   # `sliced` writes it
            m=re.match(r'store (b\d+) (.*): (v\d+(?:, v\d+)*)$',l); vs=[V[x] for x in m[3].split(', ')]; value=vs.pop(0); dims=[]; loops=[]
            for g in re.findall(r'\[(.*?)\]',m[2]):
                if g=='loop': loops.append((vs.pop(0),vs.pop(0),vs.pop(0))); continue
                place=vs.pop(0); start=vs.pop(0); dims.append((place,start,[(int(x),vs.pop(0)) for x in re.findall(r'by (\d+)',g)]))
            assert not vs; stores.append((m[1],value,dims,loops)); continue
        m=re.match(r'(b\d+) (\S+)$',l)
        if not m: raise No('a line I do not read: '+l[:60])
        bufs[m[1]]=(m[2],'')
    return bufs,stores

# ---- what a value reads of the trips around it
OWN={'trip':'t','coordinate':'c','state':'z','step or cell of a recurrence':'p'}
def free_of(k,a):
    if k in OWN: return frozenset({(OWN[k],a[0])})
    if k in('var','acc','size','other trip','free number'): return frozenset()
    if k=='whole': return frozenset().union(*[n.free for t,_ in a for n,_ in t])
    if k=='a recurrence': return frozenset()
    if k=='at a step': return frozenset().union(*[x.free for x in a[1:]])
    inner=frozenset().union(*[x.free for x in a if isinstance(x,Sum)])
    if k in FOLDS: return bound_out(k,a)
    if k=='a recurrence': return frozenset(x for x in inner if x[0]!='p')
    return inner
FOLDS={'sum over trips','most over trips','over trips','carried'}
def fold_parts(k,a):
    "kind, body, first, count, level, sure"
    if k=='sum over trips' or k=='over trips':
        if len(a)==3: return k,a[0],lit(0),a[1],int(a[2].lit),True
        return k,a[0],a[1],a[2],int(a[3].lit),False
    if k=='most over trips': return k,a[0],a[1],a[2],int(a[3].lit),False
    if k=='carried': return k,None,a[1],a[0],int(a[2].lit),True
def bound_out(k,a):
    k,b,f,c,l,_=fold_parts(k,a)
    if k=='carried':
        out=c.free.union(f.free,*[x.free for x in a[3:-1:2]])
        return out|frozenset(x for s in a[4:-1:2] for x in s.free if x not in(('t',l),('z',l)))
    return f.free|c.free|frozenset(x for x in b.free if x!=('t',l))

def one_term(t): return mks(Q(0),((t,Q(1)),))
def whole_times(a,b):
    parts=[]
    for t,q in a.terms: parts.append((t,q*b.lit))
    for t,q in b.terms: parts.append((t,q*a.lit))
    def fs(t): return dict(t[0][0].a) if len(t)==1 and t[0][0].k=='whole' and t[0][1]==1 else {t:1}
    for t,q in a.terms:
        for u,r in b.terms:
            h=fs(t)
            for x,c in fs(u).items(): h[x]=h.get(x,0)+c
            n=mk('whole',tuple(sorted(h.items(),key=lambda x:[y.id for y,_ in x[0]]))); parts.append((((n,1),),q*r))
    return S(a.lit*b.lit,parts)
HELD=set()  # what is a whole number whatever its parts say, and what became of it
def rebuild(x,by,memo,only):
    "`x` with sums in the place of the nodes of `by`; what reads none of `only` stays."
    if x in memo: return memo[x]
    if only is not None and not (x.free&only): return x
    out=lit(x.lit)
    for t,q in x.terms:
        p=[lit(q)]
        for n,k in t: p+=[rebuild_node(n,by,memo,only)]*k
        out=plus(out,product(p))
    if x in HELD: HELD.add(out)
    memo[x]=out; return out
def rebuild_node(n,by,memo,only):
    if n in by: return by[n]
    if n in memo: return memo[n]
    if n.k in OWN or n.k in('var','acc','size','other trip','free number') or (only is not None and not (n.free&only)): return one(n)
    if n.k in FOLDS and n.k!='carried':
        # its own trip is not one that is put in
        k,b_,f_,c_,own,sure=fold_parts(n.k,n.a); mine=mk('trip',(own,)); comes=frozenset().union(*[x.free for y,x in by.items() if y is not mine and (OWN.get(y.k,''),y.a[0]) in b_.free])
        if ('t',own) in comes:
            new=own
            while ('t',new) in comes or ('t',new) in b_.free: new+=1
            b_=subst(b_,{mine:one(mk('trip',(new,)))}); n=mk(k,(b_,)+n.a[1:-1]+(lit(new),)); return rebuild_node(n,by,memo,only)
        if mine in by:
            # the trip put in for is the one around, which this sum does not read
            by={y:x for y,x in by.items() if y is not mine}; memo={}; only=only-{('t',own)} if only is not None else None
            if n not in memo and only is not None and not (b_.free|f_.free|c_.free)&only: return one(n)
    if n.k=='a sum in a product': out=rebuild(n.a[0],by,memo,only)
    elif n.k=='whole':
        out=lit(1)
        for t,c in n.a:
            s=rebuild(one_term(t),by,memo,only)
            for _ in range(c): out=whole_times(out,s)
    else: out=smaller(mk(n.k,tuple(rebuild(x,by,memo,only) if isinstance(x,Sum) else x for x in n.a)))
    if n in HELD: HELD.update({out,single(out) or out})
    memo[n]=out; return out
def subst(x,by): return rebuild(x,by,{},frozenset((OWN[n.k],n.a[0]) for n in by) if all(n.k in OWN for n in by) else None)

# ---- put back what the key took apart
class Back:
    def __init__(b,known): b.known=known; b.pairs=0; b.regrouped=0
    def value(b,x,memo):
        if x in memo: return memo[x]
        out=lit(x.lit)
        for t,q in x.terms:
            p=[lit(q)]
            for n,k in t: p+=[b.node(n,memo)]*k
            out=plus(out,product(p))
        out=b.sum(out,memo); out=b.ordered(out); memo[x]=out; return out
    def ordered(b,x):
        if not any(n.k in('sum over trips','most over trips') for t,_ in x.terms for n,_ in t): return x
        return S(x.lit,[(tuple((in_one_order(n) if n.k in('sum over trips','most over trips') else n,k) for n,k in t),q) for t,q in x.terms])
    def node(b,n,memo):
        if n in memo: return memo[n]
        k,a=n.k,n.a
        if k=='a sum in a product': out=b.value(a[0],memo)
        elif k in KINDS_BARE: out=one(n)
        else:
            m=mk(k,tuple(b.value(x,memo) if isinstance(x,Sum) else single(b.node(x,memo)) if isinstance(x,Node) else x for x in a)); a=m.a
            if k=='sum over trips' and len(a)==4: m=fold(*a[:3],int(a[3].lit))
            elif k=='most over trips' and a[1] is not lit(0): m=mk(k,(subst(a[0],{mk('trip',(int(a[3].lit),)):plus(one(mk('trip',(int(a[3].lit),))),a[1])}),lit(0),a[2],a[3]))
            out=one(m)
        memo[n]=out; return out
    def nests(b,x):
        rest=[]; l=[]
        for t,q in x.terms:
            n=Nest.of(t,q) if len(t)==1 and t[0][1]==1 and t[0][0].k=='sum over trips' else None
            if n and len(n.loops)<6: l.append(n)
            else: rest.append((t,q))
        if len(l)<2: return x
        found=True
        while found:
            found=False
            for i in range(len(l)):
                for j in range(i):
                    m=meet(l[j],l[i],b.known) if l[i].q and l[j].q else None
                    if m: b.pairs+=1; l=[n for n in l if n.q]+[m]; found=True; break
                if found: break
        return plus(mks(x.lit,tuple(rest)),*[n.value() for n in l])
    def sum(b,x,memo):
        "Folds of one sum over loops of one length are one fold; then `S(b) - S(a)` is the loop from `a` to `b`."
        x=b.nests(x)
        groups={}; ranges={}; rest=[]
        for t,q in x.terms:
            n=t[0][0] if len(t)==1 and t[0][1]==1 else None
            if n and n.k=='sum over trips' and len(n.a)==3:
                groups.setdefault(n.a[1],[]).append((n,q))
            elif n and n.k=='sum over trips': ranges.setdefault(n.a[1:3],[]).append((n,q))
            else: rest.append((t,q))
        for (first,count),l in ranges.items():
            "folds over one range are one fold"
            level=max(int(n.a[3].lit) for n,_ in l); parts=[]
            q=before(l)
            for n,c in l:
                own=int(n.a[3].lit); body=n.a[0]
                if own!=level:
                    if ('t',level) in body.free: parts=None; break
                    body=subst(body,{mk('trip',(own,)):one(mk('trip',(level,)))})
                parts.append(scale(body,c/q))
            if parts is None or len(l)==1: rest+=[(((n,1),),c) for n,c in l]; continue
            rest.append((((fold(b.sum(plus(*parts),memo),first,count,level),1),),q)); b.regrouped+=1
        x=S(x.lit,rest+[(((n,1),),q) for l in groups.values() for n,q in l])
        if sum(map(len,groups.values()))<2 and all(b.known(lit(0),n) for n in groups): return x
        folds=[]
        for count,l in groups.items():
            if len(l)==1: folds.append(l[0]); continue
            level=max(int(n.a[2].lit) for n,_ in l); parts=[]
            for n,q in l:
                own=int(n.a[2].lit); body=n.a[0]
                if own!=level:
                    if ('t',level) in body.free: break
                    body=subst(body,{mk('trip',(own,)):one(mk('trip',(level,)))})
                parts.append(scale(body,q))
            else:
                # one fold, its coefficient taken out where all have one
                qs={q for _,q in l}
                q=before(l)
                body=b.sum(plus(*[scale(p,1/q) for p in parts]),memo); b.regrouped+=1
                m=mk('sum over trips',(body,count,lit(level))); folds.append((m,q)); continue
            folds+=l
        # ends of one body: a flow from each end taken less than nought to one that lies past it
        ends={}
        for n,q in folds: ends.setdefault((n.a[0],n.a[2]),[]).append([n.a[1],q])
        out=[]
        for (body,level),l in ends.items():
            low=[e for e in l if e[1]<0]; high=[e for e in l if e[1]>0]
            for e in low:
                for h in high:
                    if not(e[1] and h[1]): continue
                    q=min(-e[1],h[1])
                    if b.known(e[0],h[0]): lo_,hi_,g=e[0],h[0],q
                    elif b.known(h[0],e[0]): lo_,hi_,g=h[0],e[0],-q
                    else: continue
                    e[1]+=q; h[1]-=q; b.pairs+=1
                    m=mk('sum over trips',(body,lo_,plus(hi_,scale(lo_,-1)),level)); out.append((((m,1),),g))
            for e in l:
                if not e[1]: continue
                if not b.known(lit(0),e[0]):
                    if not b.known(e[0],lit(0)): b.unsure=getattr(b,'unsure',0)+1
                    else: m=mk('sum over trips',(body,e[0],scale(e[0],-1),level)); out.append((((m,1),),-e[1])); continue
                m=mk('sum over trips',(body,e[0],level)); out.append((((m,1),),e[1]))
        return S(x.lit,rest+out)

def reads_together(x,i,t,base):
    "Whether some number in `x` holds `base * i + t`: the two trips are the digits of one."
    seen=set(); open_=[x]
    while open_:
        x=open_.pop()
        if x in seen or not x.free: continue
        seen.add(x)
        if isinstance(x,Sum):
            h=dict(x.terms); a,b=h.get(((i,1),)),h.get(((t,1),))
            if a is not None and b is not None and a==b*base: return True
            open_+=[n for u,_ in x.terms for n,_ in u]
        elif x.k=='whole': open_+=[n for u,_ in x.a for n,_ in u]
        else: open_+=[y for y in x.a if isinstance(y,Sum)]
    return False
def digit_tested(xs,new):
    "Whether a test in `xs` reads a digit of the trip or coordinate `new`, and not the number whole."
    seen=set(); open_=[(x,False) for x in xs]
    while open_:
        x,test=open_.pop()
        if (x,test) in seen or not x.free: continue
        seen.add((x,test))
        if isinstance(x,Sum): open_+=[(n,test) for u,_ in x.terms for n,_ in u]; continue
        if x.k=='low digit' and test and new in x.a[0].free: return True
        if x.k in FOLDS and PERSUM and reads_a_digit(x,new): return True
        if x.k=='whole': open_+=[(n,test) for u,_ in x.a for n,_ in u]
        else: open_+=[(y,(test or x.k in FLAG) and x.k!='load') for y in x.a if isinstance(y,Sum)]  # a test of what is loaded is no test of the digit
    return False
def reads_a_digit(x,new):
    "Whether the sum `x` reads the trip or coordinate `new` by one digit and nowhere whole: joined, it would run again for each of the other digit."
    seen=set(); open_=[x]; digit=False
    while open_:
        x=open_.pop()
        if x in seen or not x.free or new not in x.free: continue
        seen.add(x)
        if isinstance(x,Sum):
            h={}
            for u,q in x.terms:
                if len(u)==1 and u[0][1]==1:
                    n=u[0][0]
                    if n.k in OWN and (OWN[n.k],n.a[0])==new: h['whole']=q
                    elif n.k=='low digit' and new in n.a[0].free: h['low']=q; continue
                open_+=[n for n,_ in u if n.k!='low digit']
            if 'whole' in h and h.get('low')!=-h['whole']: return False
            if h: digit=True
        elif x.k=='whole': open_+=[n for u,_ in x.a for n,_ in u]
        else: open_+=[y for y in x.a if isinstance(y,Sum)]
    return digit
def digits_joined(m):
    "A sum over `i` of a sum over `t` where `base * i + t` is read is one sum, `i` and `t` the digits of its trip."
    k,b,f,c,l,_=fold_parts(m.k,m.a)
    if f is not lit(0) or b.lit or len(b.terms)!=1: return m
    (t,q),=b.terms; inner=[n for n,e in t if n.k==k and e==1]
    if len(inner)!=1 or k!='sum over trips' and (len(t)>1 or q<0): return m
    n=inner[0]; _,b2,f2,c2,l2,_=fold_parts(n.k,n.a); i=mk('trip',(l,)); j=mk('trip',(l2,))
    if f2 is not lit(0) or c2.terms or l2==l or ('t',l2) in frozenset().union(*[x.free for x,_ in t if x is not n]) or not reads_together(b2,i,j,c2.lit): return m
    base=c2.lit; new=max(l,l2); low=one(mk('low digit',(one(mk('trip',(new,))),lit(base)))); high=scale(plus(one(mk('trip',(new,))),scale(low,-1)),1/base)
    rest=mks(Q(0),((tuple(x for x in t if x[0] is not n),q),)) if len(t)>1 else lit(q); by={i:high,j:low}
    body=product([subst(rest,by),subst(b2,by)]) if rest.terms else scale(subst(b2,by),q)
    if digit_tested([body],('t',new)): return m
    return mk(k,(body,scale(c,base),lit(new)) if k=='sum over trips' else (body,lit(0),scale(c,base),lit(new)))
class Digits:
    "Every sum of `x` with its digits joined, from the innermost out."
    def __init__(d): d.memo={}
    def value(d,x):
        if x in d.memo: return d.memo[x]
        out=lit(x.lit)
        for t,q in x.terms:
            p=[lit(q)]
            for n,k in t: p+=[d.node(n)]*k
            out=plus(out,product(p))
        if x in HELD: HELD.add(out)
        d.memo[x]=out; return out
    def node(d,n):
        if n in d.memo: return d.memo[n]
        if n.k=='a sum in a product': out=d.value(n.a[0])
        elif n.k in KINDS_BARE or n.k=='whole': out=one(n)
        else:
            m=mk(n.k,tuple(d.value(x) if isinstance(x,Sum) else single(d.node(x)) if isinstance(x,Node) else x for x in n.a))
            if m.k=='sum over trips' and len(m.a)==4:
                m=fold(*m.a[:3],int(m.a[3].lit))
            if m.k in('sum over trips','most over trips'): m=digits_joined(m)
            out=one(m)
        if n in HELD: HELD.update({out,single(out) or out})
        d.memo[n]=out; return out
class Undivided(Digits):
    "The key divides a sum by the number before its first term. Where that is no power of two, the sum is written with its own numbers, and what reads it divides."
    def node(d,n):
        if n in d.memo: return d.memo[n]
        out=super().node(n) if n.k!='a sum in a product' else one(mk(n.k,(d.value(n.a[0]),))); m=single(out)
        if m and m.k in('a sum in a product','sum over trips'):
            x=m.a[0]; by=math.lcm(*(q.denominator for q in [x.lit]+[q for _,q in x.terms])); by//=by&-by
            if by>2048: out=scale(one(mk(m.k,(scale(x,by),)+m.a[1:])),Q(1,by))
        d.memo[n]=out; return out
def before(l):
    "What stands before the one fold that several become: of whole numbers what all have, so that whole numbers stay whole."
    q=min(l,key=lambda x:x[0].a[0].id)[1]; qs=[q for _,q in l]
    if any(q.denominator!=1 for q in qs): return q
    return Q(math.gcd(*(int(q) for q in qs)))

def fold(body,first,count,level):
    "A sum counted from nought: what it adds is told where it stands, so it reads no trip that its value does not turn on."
    if first is not lit(0): body=subst(body,{mk('trip',(level,)):plus(one(mk('trip',(level,))),first)})
    return mk('sum over trips',(body,count,lit(level)))
def chain(n):
    "The loops of folds of one kind right within each other, from the outermost, and what they fold."
    k=n.k; loops=[]
    while True:
        _,b,f,c,l,_=fold_parts(n.k,n.a); loops.append((l,f,c)); m=single(b)
        if m is None or m.k!=k or k not in('sum over trips','most over trips') or len(loops)>5: return loops,b
        n=m
def chained(k,loops,body):
    for l,f,c in reversed(loops): body=one(mk(k,(body,c,lit(l)) if k=='sum over trips' and f is lit(0) else (body,f,c,lit(l))))
    return single(body)
def may_lead(loops):
    if not SWAP: return [0]
    return may_lead_(loops)
def may_lead_(loops):
    "Those whose ends read no other trip of the nest."
    return [j for j,(l,f,c) in enumerate(loops) if not any(('t',o[0]) in f.free|c.free for o in loops if o is not loops[j])]
def leading(n,level):
    "The same folds with the loop `level` outermost."
    loops,b=chain(n); j=next(j for j,x in enumerate(loops) if x[0]==level)
    return n if j==0 else chained(n.k,[loops[j]]+loops[:j]+loops[j+1:],b)
SWAP=False   # whether the key holds two sums right within each other to be one either way round
def in_one_order(n):
    if not SWAP: return n
    return in_one_order_(n)
def in_one_order_(n):
    "The folds of a nest in an order that is read off what each loop does, so that two copies are one."
    loops,b=chain(n)
    if len(loops)<2 or len({x[0] for x in loops})<len(loops): return n
    def mark(j):
        by={mk('trip',(o[0],)):one(mk('trip',(10**6+(i!=j),))) for i,o in enumerate(loops)}
        return tuple(named_by_height(mk('sum over trips',(subst(x,by),lit(1),lit(999)))).h for x in (loops[j][2],loops[j][1],b))
    rank={x[0]:mark(j) for j,x in enumerate(loops)}; left=list(loops); out=[]
    while left:
        j=min(may_lead(left),key=lambda j:rank[left[j][0]]); out.append(left.pop(j))
    # the numbers go by place, so that copies hold the same
    names=sorted((x[0] for x in loops),reverse=True); by={mk('trip',(x[0],)):one(mk('trip',(m,))) for x,m in zip(out,names)}
    return chained(n.k,[(m,subst(f,by),subst(c,by)) for (l,f,c),m in zip(out,names)],subst(b,by))
class Nest:
    "Sums within each other with nothing between them: loops from the outermost, each (trip, first, count), and what they add."
    def __init__(n,loops,body,q): n.loops=loops; n.body=body; n.q=q
    @staticmethod
    def of(t,q):
        loops=[]; body=mks(Q(0),((t,Q(1)),))
        while True:
            m=single(body)
            if m is None or m.k!='sum over trips': break
            _,inner,first,count,level,_=fold_parts(m.k,m.a); loops.append((level,first,count)); body=inner
            if len(body.terms)==1 and not body.lit and body.terms[0][1]!=1: q*=body.terms[0][1]; body=mks(Q(0),((body.terms[0][0],Q(1)),))
        return Nest(loops,body,q)
    def named(n,order):
        "The same with the trips named by their place in `order`."
        by={mk('trip',(n.loops[i][0],)):one(mk('trip',(10**6+at,))) for at,i in enumerate(order)}
        return [(subst(n.loops[i][1],by),subst(n.loops[i][2],by)) for i in order],subst(n.body,by)
    def value(n):
        body=n.body
        for level,first,count in reversed(n.loops): body=one(fold(body,first,count,level))
        return scale(body,n.q)
def meet(a,b,known):
    "The nests of one body whose loops differ in the end of one: that loop from the nearer end to the further."
    if len(a.loops)!=len(b.loops) or a.q*b.q>0: return
    k=len(a.loops); A=a.named(range(k))
    def tries(order,left):
        if not left: yield order; return
        for i in left:
            if a.loops[len(order)][1:]==b.loops[i][1:] or a.loops[len(order)][1] is b.loops[i][1] or a.loops[len(order)][2].free or b.loops[i][2].free:
                yield from tries(order+[i],[j for j in left if j!=i])
    for tried,order in enumerate(tries([],list(range(k)))):
        if tried>200: return
        B=b.named(order)
        if A[1].h!=B[1].h: continue
        off=[i for i in range(k) if A[0][i]!=B[0][i]]
        if len(off)!=1 or A[0][off[0]][0] is not lit(0) or B[0][off[0]][0] is not lit(0): continue
        i=off[0]; x,y=A[0][i][1],B[0][i][1]
        if known(x,y): lo,hi,sign=x,y,-1
        elif known(y,x): lo,hi,sign=y,x,1
        else: continue
        back={mk('trip',(10**6+at,)):one(mk('trip',(a.loops[at][0],))) for at in range(k)}
        loops=list(a.loops); loops[i]=(a.loops[i][0],subst(lo,back),subst(plus(hi,scale(lo,-1)),back))
        # a loop whose ends read another's trip is within it
        placed=[]; left=list(loops)
        while left:
            at=next(j for j,l in enumerate(left) if not any(('t',m[0]) in l[1].free|l[2].free for m in left if m is not l)); placed.append(left.pop(at))
        q=min(abs(a.q),abs(b.q)); out=Nest(placed,a.body,q*(1 if a.q>0 else -1)*sign)
        a.q-=q*(1 if a.q>0 else -1); b.q-=q*(1 if b.q>0 else -1); return out

def at_most(a,b):
    "Whether `a <= b` is plain: the difference holds no part taken less than nought."
    d=plus(b,scale(a,-1))
    if not all(n.k in('var','acc','size','trip','coordinate','step or cell of a recurrence','low digit','below nought','is nought') for t,_ in d.terms for n,_ in t):
        return False
    low=d.lit
    for t,q in d.terms:
        if q<0: return False
        if t[0][0].k=='size': low+=q
    return low>=0

# ---- whole numbers
COUNT={}   # how many trips the loop of a variable takes
def bounds(s):
    lo=hi=s.lit
    for t,q in s.terms:
        if len(t)!=1 or t[0][1]!=1: return None
        n=t[0][0]
        if n.k=='var' and n in COUNT: a,b=0,COUNT[n]-1
        elif n.k=='coordinate' and len(n.a)>1: a,b=0,n.a[1]-1
        elif n.k=='low digit' and not n.a[1].terms: a,b=0,n.a[1].lit-1
        else: return None
        lo+=min(a*q,b*q); hi+=max(a*q,b*q)
    return lo,hi
def smaller(n):
    "A digit that is what is left of its number."
    if n.k=='low digit' and not n.a[0].terms and not n.a[1].terms and n.a[0].lit.denominator==1: return lit(n.a[0].lit%n.a[1].lit)
    if n.k=='low digit' and not n.a[1].terms:
        m=n.a[1].lit; w=n.a[0]
        kept=mks(w.lit%m,tuple((t,q) for t,q in w.terms if (q/m).denominator!=1))
        if not kept.terms: return lit(kept.lit)
        b=bounds(kept)
        if b and 0<=b[0] and b[1]<m: return kept
        return one(mk('low digit',(kept,n.a[1])))
    if n.k in('below nought','is nought'):
        w=n.a[0]
        if not w.terms: return lit(int(w.lit<0 if n.k=='below nought' else w.lit==0))
        b=bounds(w)
        if b and n.k=='below nought' and (b[1]<0 or b[0]>=0): return lit(int(b[1]<0))
    return one(n)

FLAG={'less','equal','below nought','is nought','most','not equal'}
def holds_flag(s):
    return any(n.k in FLAG or n.k=='a sum in a product' and holds_flag(n.a[0]) for t,_ in s.terms for n,_ in t)
def flag_in(s,whole):
    for t,q in s.terms:
        fs=[n for n,_ in t if n.k in FLAG]
        if fs and any(n.k=='a sum in a product' and holds_flag(n.a[0]) for n,_ in t): return fs[0]
    for t,q in s.terms:
        for n,k in t:
            if n.k in FLAG and (len(t)>1 or whole or len(s.terms)>1 or s.lit or q!=1): return n
            if n.k=='whole':
                for u,_ in n.a:
                    for m,_ in u:
                        if m.k in FLAG: return m
def sides(s,n):
    "The two values of a choice: the test decided where it is a factor, never inside of what an atom reads, for the other value is still computed there."
    return decided(s,n,1),decided(s,n,0)
def decided(s,f,is_):
    out=lit(s.lit)
    for t,q in s.terms:
        p=[lit(q)]
        for n,k in t:
            if n is f: x=lit(is_)
            elif n.k=='a sum in a product': x=decided(n.a[0],f,is_)
            elif n.k=='whole':
                x=lit(1)
                for u,c in n.a:
                    for _ in range(c): x=whole_times(x,decided_term(u,f,is_))
            else: x=one(n)
            p+=[x]*k
        out=plus(out,product(p))
    return out
def decided_term(u,f,is_):
    out=lit(1)
    for m,c in u:
        for _ in range(c): out=whole_times(out,lit(is_) if m is f else one(m))
    return out

INTS={'i32','i64','i16','i8','u8','u16','u32','u64','bool'}
class Put:
    """The loop tree and its lines. A scope holds what it stores and folds; what is folded outside of a loop stands at the
    outermost scope that has the trips it reads."""
    def __init__(p,bufs,stores,least=None):
        p.least=least; p.called={}
        p.bufs=bufs; p.blocks=[[]]; p.vars={}; p.name={}; p.ty={}; p.nv=p.na=p.ns=0; p.loops=0; p.joined=0; p.folds=0; p.states=0
        p.widened={}; p.where={}; p.acc={}; p.accdepth={}; p.subs=[]; p.recs={}
        roots=[Store.of(*s) for s in stores]
        p.within=None; p.top=p; p.called_at={}; HELD.clear(); p.held=HELD
        for s in roots:
            if p.bufs[s.label][0] in INTS: p.hold(s.value)
            for x in nodes_in(s.value):
                if x.k in('round to f32','round to i64','round to i32'): p.hold(x.a[0])
        if least:
            import least as M
            p.cost,_,p.ways=least.scope([M.St(s) for s in roots],-1)
        p.scope(roots)
    def text(p):
        out=[]
        for r in p.recs.values(): out+=r.lines()
        return '\n'.join(out+p.blocks[0])+'\n'

    # -- the tree
    def bound(p,free): return not free
    def scope(p,items):
        items=list(items); given=len(items); at={}; needs=[]; k=0
        # every fold that is read here and whose trips are all bound
        while k<len(items):
            it=items[k]; k+=1; need=[]; seen=set()
            def walk(x):
                if x in seen: return
                seen.add(x)
                if isinstance(x,Sum):
                    for t,_ in x.terms:
                        for n,_ in t: walk(n)
                    return
                if x.k in FOLDS and p.bound(x.free):
                    f=fold_key(x)
                    if f in p.acc: return
                    if f not in at: at[f]=len(items); items.append(Fold(x))
                    items[at[f]].asked(x); need.append(at[f]); return
                if x.k=='whole':
                    for t,_ in x.a:
                        for n,_ in t: walk(n)
                    return
                for y in x.a:
                    if isinstance(y,Sum): walk(y)
            for v in it.reads(): walk(v)
            needs.append(need)
        n=len(items)
        if p.least: return p.planned(items,needs,given)
        # the order of the text: what is read first
        order=[]; seen=set()
        def down(i):
            if i in seen: return
            seen.add(i)
            for j in needs[i]: down(j)
            order.append(i)
        for i in range(n): down(i)
        rank={i:r for r,i in enumerate(order)}
        group={i:i for i in range(n)}; member={i:[i] for i in range(n)}
        options={i:items[i].options(p) for i in range(n)}
        def reach(a):
            out=set(); open_=[a]
            while open_:
                for i in member[open_.pop()]:
                    for j in needs[i]:
                        g=group[j]
                        if g not in out: out.add(g); open_.append(g)
            return out
        for x in range(n):
            for y in range(x):
                a,b=group[order[y]],group[order[x]]
                if a==b: continue
                both={c:options[a][c]+options[b][c] for c in options[a] if c in options[b]}
                if not both or APART: continue
                if a in reach(b) or b in reach(a): continue
                for i in member[b]: group[i]=a
                member[a]+=member.pop(b); options[a]=both; p.joined+=1
        left=sorted(member,key=lambda g:min(rank[i] for i in member[g])); done=set()
        while left:
            g=next(g for g in left if all(group[j]==g or group[j] in done for i in member[g] for j in needs[i]))
            left.remove(g); done.add(g)
            p.group([items[i] for i in sorted(member[g],key=rank.get)],options[g])
    def planned(p,items,needs,given):
        "The scope as the search has it. Loops are named by depth in both, so what stands here is found by what it is."
        depth=len(p.blocks)-1; seen=[p.least.of(i) for i in items]; full,_,_=p.least.gather(seen[:given],depth-1)
        plan=[([full[i].id() for i in m],c) for m,c in p.least.scope(seen[:given],depth-1)[1]]
        at={s.id():i for i,s in enumerate(seen)}; groups=[]; of={}
        for m,c in plan:
            m=[(at[x],y) for x,y in zip(m,c) if x in at]
            if m: groups.append(m)
        held={i for g in groups for i,_ in g}
        # a sum that loses a trip only once a loop around it is fixed is met late: a loop of its own
        for i in range(len(items)):
            if i not in held: groups.append([(i,seen[i].loops()[0] if seen[i].loops() else None)])
        for g,m in enumerate(groups):
            for i,_ in m: of[i]=g
        done=set(); left=list(range(len(groups)))
        while left:
            g=next(g for g in left if all(of[j]==g or of[j] in done for i,_ in groups[g] for j in needs[i])); left.remove(g); done.add(g)
            m=groups[g]
            if m[0][1] is None: items[m[0][0]].put(p); continue
            p.loop([items[i] for i,_ in m],[c for _,c in m])
    def group(p,items,options):
        if not options:
            for it in items: it.put(p)
            return
        count=max(options,key=options.get); depth=len(p.blocks)-1
        var='a%d'%p.loops; p.loops+=1; v=mk('var',(var,)); p.vars[v]=depth+1
        if not count.terms: COUNT[v]=count.lit
        head='for %s in 0..%s:'%(var,p.index(count))
        for it in items: it.open(p,depth)
        p.blocks.append([])
        inner=[it.inside(p,count,one(v)) for it in items]
        p.scope(inner)
        body=p.blocks.pop()
        if not body: raise No('a loop with nothing in it')
        p.blocks[-1]+=[head]+['  '+l for l in body]
        for it in items: it.close(p,depth)

    def loop(p,items,chosen):
        depth=len(p.blocks)-1
        for it,c in zip(items,chosen):
            if isinstance(it,Fold): it.lead(c)
        count=items[0].count_of(chosen[0]); var='a%d'%p.loops; p.loops+=1; v=mk('var',('D',depth,count)); p.vars[v]=depth+1
        head='for %s in 0..%s:'%(var,p.index(count)); p.called[v]=var
        if not count.terms: COUNT[v]=count.lit
        for it in items: it.open(p,depth)
        p.blocks.append([])
        p.scope([it.at(n,one(v)) if isinstance(it,Store) else it.inside(p,count,one(v)) for it,n in zip(items,chosen)])
        body=p.blocks.pop()
        if not body: raise No('a loop with nothing in it')
        p.blocks[-1]+=[head]+['  '+l for l in body]
        # another loop of this depth has the same name: what was computed inside is gone
        for held in(p.name,p.acc): 
            for x in [x for x,y in held.items() if y[1]>depth]: del held[x]
        for x in [x for x in p.widened if p.where[x]>depth]: del p.widened[x]
        for it in items: it.close(p,depth)

    # -- the lines
    def depth(p,x,memo=None):
        "The scope that binds all it reads."
        if x in p.name: return p.name[x][1]
        memo={} if memo is None else memo
        if x in memo: return memo[x]
        d=0
        if isinstance(x,Sum):
            for t,_ in x.terms:
                for n,_ in t: d=max(d,p.depth(n,memo))
        elif x.k=='var': d=p.vars[x]
        elif x.k=='acc': d=p.accdepth[x]
        elif x.k in FOLDS: d=p.acc[fold_key(x)][1]
        elif x.k=='whole':
            for t,_ in x.a:
                for n,_ in t: d=max(d,p.depth(n,memo))
        else:
            for y in x.a:
                if isinstance(y,Sum): d=max(d,p.depth(y,memo))
        memo[x]=d; return d
    def wide(p,name,must=True):
        "The value as an f32: needed where a line has more than one operation, since what is computed on the way has no type of its own."
        "A narrow float is widened before arithmetic."
        if p.ty.get(name) not in('f16','bf16','u8','i8','u16','i16'): return name
        if NOCAST and p.ty[name] not in INTS and not must: return name
        if name in p.widened: return p.widened[name]
        d=p.where[name]; w='v%d'%p.nv; p.nv+=1; ty='f32' if 'f' in p.ty[name] else 'i32'; p.blocks[d].append('%s %s = %s'%(ty,w,name)); p.widened[name]=w; p.ty[w]=ty; p.where[w]=d; return w
    def line(p,x,ty,expr,let=False,said=None):
        d=p.depth(x); name='v%d'%p.nv; p.nv+=1; read=re.findall(r'\b(?:v|in|acc)\d+\b',expr)
        if BARE and said is None and ty=='f32' and not let and read and all(p.ty.get(m)=='f32' for m in read): said=''
        if WORDS and said in(None,'f32') and ty=='f32' and not let and read and all(p.ty.get(m) in('f32','f16','bf16',None) for m in read) and any(p.ty.get(m)=='f32' or m.startswith('acc') for m in read) and re.search(r' [-+*/] ',expr): said=''
        if BARE and said=='f32' and read and all(p.ty.get(m)=='f32' for m in read): said=''
        p.blocks[d].append(('let ' if let else '')+((ty if said is None else said)+' ' if (ty if said is None else said) else '')+name+' = '+expr)
        p.name[x]=(name,d); p.ty[name]=ty; p.where[name]=d; return name
    def number(p,q):
        f=float(q)
        if Q(f)!=q: raise No('a number that is no f64')
        return repr(f)
    def scaled(p,q,body):
        "A value times a number. One that is no f64 is a power of one, or of its reciprocal, as the kernel's own literals made it."
        if Q(float(q))==q: return p.number(q)+' * '+body
        def parts(n):
            two=(n&-n).bit_length()-1; n>>=two
            for k in range(1,40):
                r=round(n**(1/k)) if k>1 else n
                r=next((x for x in range(max(r-2,1),r+3) if x**k==n),None)
                if r and (r==1 or Q(float(r))==r and r<1<<53): return two,[r]*(k if r>1 else 0)
            raise No('a number that is no f64')
        a,up=parts(q.numerator); b,down=parts(q.denominator); at=lambda r:Q(r,2**r.bit_length()); up=[at(r) for r in up]; down=[at(r) for r in down]
        rest=q/math.prod(up,start=Q(1))*math.prod(down,start=Q(1))
        if up: up[0]*=rest
        elif rest!=1: up=[rest]
        return ''.join(p.number(x)+' * ' for x in up)+body+''.join(' / '+p.number(x) for x in down)
    def literal(p,q,ty):
        "A literal beside whole numbers has their type, so that nothing is widened to a float."
        if ty not in INTS or ty=='bool' or q.denominator!=1: return p.number(q)
        x=mk('constant '+ty,(lit(q),)); return p.name[x][0] if x in p.name else p.line(x,ty,str(q.numerator),True)
    def hold(p,x):
        "What is rounded to a type, or stored, as a whole number is one, and so is all that it is computed from."
        got=set()
        def whole(x):
            if x in got or x in p.held: return True
            if isinstance(x,Sum):
                if x.lit.denominator==1 and all(n.k in('trip','coordinate','size','low digit','whole') for t,_ in x.terms for n,_ in t): pass
                elif x.lit.denominator!=1 or any(q.denominator!=1 for _,q in x.terms) or not all(whole(n) for t,_ in x.terms for n,_ in t): return False
            elif x.k=='a sum in a product':
                if not whole(x.a[0]): return False
            elif x.k in FOLDS and x.k!='carried':
                if not whole(fold_parts(x.k,x.a)[1]): return False
            elif x.k=='maximum':
                if not all(whole(y) for y in x.a if isinstance(y,Sum)): return False
            else: return x.k in('trip','coordinate','below nought','is nought') or p.tyof(x) in INTS or p.tyof(x)=='any'
            got.add(x); return True
        if x.terms and whole(x) and any(n.k in FOLDS or n.k in('maximum','a sum in a product') for t,_ in x.terms for n,_ in t): p.held|=got
    def tyof(p,x):
        "The type of a value: whole where all of it is."
        if x in p.top.held: return 'i64'
        if isinstance(x,Sum):
            ts={p.tyof(n) for t,_ in x.terms for n,_ in t}-{'any'}
            if ts and ts<=INTS and (x.lit.denominator>1 or any(q.denominator>1 for _,q in x.terms)): return 'f32'
            if len(ts)==1: return ts.pop()
            if ts and ts<=INTS: return 'i64' if 'i64' in ts else 'i32'
            return 'f32' if ts else 'any'
        k=x.k
        if k=='load': return p.bufs[x.a[0]][0]
        if k.startswith('round to '): return k[9:]
        if k=='computed at f16': return 'f16'
        if k.startswith('convert '): return k.split(' to ')[1]
        if k in FLAG: return 'bool'
        if k=='to_f4e2m1': return 'i32'
        if k=='size': return 'i64'
        if k in('var','low digit','whole'): return 'any'
        if k=='a sum in a product' or k in('bitwise_and','bitwise_or','left_shift','right_shift','bitwise_xor','invert','abs','maximum'): 
            ts={p.tyof(y) for y in x.a if isinstance(y,Sum) and y.terms}-{'any'}
            if any(y.lit.denominator!=1 for y in x.a if isinstance(y,Sum) and not y.terms): return 'f32'
            return 'f32' if not ts or not ts<=INTS else ts.pop() if len(ts)==1 else 'i64' if 'i64' in ts else 'i32'
        if k in FOLDS:
            t=p.tyof(fold_parts(k,x.a)[1]) if k!='carried' else 'f32'; return t if t in INTS and t!='bool' else 'f32'
        return 'f32'
    def value(p,s,bools='f32'):
        "The name of the value of a sum, or a literal. `bools` is the type of a sum of tests."
        m=single(s) or single(scale(s,-1))
        if m and m.k=='endless': return p.line(mk('literal',(s,)),'f32','inf' if single(s) else '-inf')
        if not s.terms: return p.number(s.lit)
        s=opened(p,s); n=single(s)
        if n: return p.node(n)
        if s in p.name: return p.name[s][0]
        if s.lit.denominator==1 and all(p.is_whole(t) and (q.denominator==1 or s in p.held) for t,q in s.terms) and not flag_in(s,False): return p.line(s,'i64',p.index(s),True)
        f=flag_in(s,False)
        ty=p.tyof(s); ty=('i64' if f and p.counts(s) else bools) if ty=='bool' else 'f32' if ty not in INTS else ty; said=ty; ints=ty in INTS and not all(p.is_whole(t) for t,_ in s.terms)
        if ints: said=''
        if f:
            yes,no=sides(s,f); d=plus(yes,scale(no,-1))
            if CHOSEN and ty not in INTS and no.terms and d.lit and not d.terms:
                # two values that differ by a number: the one, and the number where it is taken
                v=p.value(plus(no,one(mk('number chosen',(one(f),d))))); p.name[s]=p.name.get(plus(no,one(mk('number chosen',(one(f),d)))),(v,p.where[v])); return v
            if INPLACE and f.k in('below nought','is nought') and ty=='f32' and yes.terms and no.terms:
                f,yes,no=forward(f,yes,no); y,n=p.value(yes),p.value(no); d=p.depth(s); name='v%d'%p.nv; p.nv+=1; both={p.ty.get(y),p.ty.get(n)}
                p.blocks[d]+=['%s = select:'%name,'  %s when %s'%(y,p.test(f)),'  %s when true'%n]; p.name[s]=(name,d); p.ty[name]=both.pop() if len(both)==1 else 'f32'; p.where[name]=d; return name
            c=p.node(f); y,n=p.value(yes,bools),p.value(no,bools)
            return p.line(s,ty,'where(%s, %s, %s)'%(c,y if yes.terms else p.literal(yes.lit,ty),n if no.terms else p.literal(no.lit,ty)))
        whole=[(t,q) for t,q in s.terms if p.is_whole(t)]
        if whole and all(q.denominator==1 for _,q in whole) and ty not in INTS:
            rest=[(t,q) for t,q in s.terms if not p.is_whole(t)]
            w=mks(s.lit if s.lit.denominator==1 else Q(0),tuple(whole)); L=Q(0) if s.lit.denominator==1 else s.lit
            if not rest and not L: return p.line(s,'i64',p.index(w),True)
            parts=[(p.value(w),Q(1))]; 
        else: rest=s.terms; L=s.lit; parts=[]
        num=lambda q:p.literal(q,ty) if ints else p.number(q)
        if INPLACE and ty=='f32' and not s.lit and len(s.terms)==1 and s.terms[0][1]==-1 and len(s.terms[0][0])==1 and s.terms[0][0][0][1]==1:
            # the opposite of a greatest value of opposites is a least value
            m=s.terms[0][0][0][0]; ops=[x for x in m.a if isinstance(x,Sum)] if m.k=='maximum' else []
            if len(ops)==2 and all(x.terms or x.lit!=Q(LEAST) for x in ops) and any(x.terms for x in ops) and all(not x.terms or all(q<0 for _,q in x.terms) for x in ops):
                back=[scale(x,-1) for x in sorted(ops,key=lambda x:bool(x.terms))]
                return p.line(s,'f32','minimum(%s)'%', '.join(p.wide(p.value(x)) if x.terms else p.number(x.lit) for x in back))
        def upright(x):
            "A factor that is a sum has the sign that adds its innermost term: `x - mean`, not `mean - x`."
            t,q=exact(x)
            if not UPRIGHT: return t,q
            out=[]
            for n,k in t:
                a=n.a[0] if n.k=='a sum in a product' else None
                if a is not None and not flag_in(a,False) and len(a.terms)>1:
                    d=[max(p.depth(m) for m,_ in u) for u,_ in a.terms]; deep=[c for (_,c),e in zip(a.terms,d) if e==max(d)]
                    if deep and all(c<0 for c in deep): n=mk('a sum in a product',(scale(a,-1),)); q*=(-1)**k
                out.append((n,k))
            return tuple(out),q
        one_op=sum(sum(k for _,k in t)-1+(abs(q)!=1) for t,q in map(exact,rest))+len(rest)+len(parts)+(L!=0)-1<=1
        for t,q in (sorted(((tuple(sorted(t,key=lambda x:placeless(x[0]))),q) for t,q in map(upright,rest)),key=lambda x:[placeless(n) for n,_ in x[0]]) if ORDER else map(upright,rest)):
            if len(t)==1 and t[0][1]==1: parts.append((p.wide(p.node(t[0][0]),not one_op),q)); continue
            u=one_term(t)
            if u not in p.name:
                names=[p.wide(p.node(n),sum(k for _,k in t)+(q!=1 and len(s.terms)==1 and not L)>2) for n,k in t for _ in range(k)]
                if q!=1 and len(s.terms)==1 and not L:
                    return p.line(s,ty,p.scaled(q,' * '.join(names)) if not ints and q!=-1 else (num(q)+' * ' if q!=-1 else '-')+' * '.join(names),said=said)
                p.line(u,ty,' * '.join(names),said=said)
            parts.append((p.name[u][0],q))
        if len(parts)==1 and parts[0][1]==1 and not L: return parts[0][0]
        parts.sort(key=lambda x:x[1]<0)
        out=''
        for name,q in parts:
            sign=' - ' if q<0 else ' + '; q=abs(q); body=name if q==1 else num(q)+' * '+name if ints else p.scaled(q,name)
            out=(out+sign+body) if out else ('-'+body if sign==' - ' else body)
        if L: out+=(' - ' if L<0 else ' + ')+num(abs(L))
        return p.line(s,ty,out,said=said)
    def counts(p,s):
        "Whether a sum of tests is a whole number that a loop counts: some term takes a trip or a size."
        return s.lit.denominator==1 and all(q.denominator==1 for _,q in s.terms) and any(n.k in('var','size','low digit','whole') or n.k=='a sum in a product' and p.counts(n.a[0]) for t,_ in s.terms for n,_ in t)
    def is_whole(p,t): return all(n.k in('var','size','low digit','below nought','is nought') or n.k=='whole' and all(p.is_whole(u) for u,_ in n.a) for n,_ in t)
    def node(p,n):
        if n in p.name: return p.name[n][0]
        k,a=n.k,n.a
        if k=='acc': return p.called.get(n,a[0])
        if k in FOLDS: return p.acc[fold_key(n)][0][int(n.a[-1].lit) if k=='carried' else 0]
        if k in('var','size','low digit','whole'): return p.line(n,'i64',p.index(one(n)),True)
        if k in('below nought','is nought'): return p.line(n,'bool',p.index(a[0])+(' < 0' if k=='below nought' else ' == 0'),True)
        if k=='a sum in a product': return p.value(a[0])
        if k=='number chosen': return p.line(n,'f32','where(%s, %s, 0.0)'%(p.node(single(a[0])),p.number(a[1].lit)))
        if k=='load':
            at=', '.join(p.index(x) for x in a[1:]); d=p.depth(n); name='in%d'%p.nv; p.nv+=1
            p.blocks[d].append('%s = load %s[%s]'%(name,a[0],at)); p.name[n]=(name,d); p.ty[name]=p.bufs[a[0]][0]; p.where[name]=d; return name
        if k.startswith('round to '): 
            x=a[0]
            if x.terms and not flag_in(x,False) and all(p.is_whole(t) for t,_ in x.terms) and all(q.denominator==1 for _,q in x.terms): return p.line(n,k[9:],p.index(x),True) if k!='round to i32' or x.terms==() else p.line(n,'i32',p.long(x),said='i32')
            v=p.value(x,'i32' if k=='round to f32' else 'f32'); m=single(x)
            return p.line(n,k[9:],'1.0 * '+p.wide(v) if m and m.k==k else v)
        if k=='computed at f16': return p.line(n,'f16',p.at_half(a[0]),said='f16')
        if k.startswith('convert '): return p.line(n,k.split(' to ')[1],p.value(a[0]))
        if k in('less','equal','most'): return p.line(n,'bool',p.value(a[0])+{'less':' < ','equal':' == ','most':' <= '}[k]+p.value(a[1]))
        if k=='quotient': return p.line(n,'f32',p.wide(p.value(a[0]))+' / '+p.wide(p.value(a[1])))
        if k in('maximum',):
            ops=[x for x in a if isinstance(x,Sum)]; L=None
            if a[-1]=='|': L=ops.pop()
            if L and L.lit==Q(LEAST) and any(single(x) and single(x).k=='most over trips' for x in ops): L=None
            ty=p.tyof(n); ty='i32' if ty in('u8','i8','u16','i16') else ty; ints=ty in INTS; names=[p.wide(p.value(x)) if x.terms else p.literal(x.lit,ty) for x in ops]+([p.literal(L.lit,ty)] if L else [])
            out=names[0]
            if len(names)==1: return out
            for i,x in enumerate(names[1:]):
                last=i==len(names)-2
                if last: return p.line(n,ty,'maximum(%s, %s)'%(out,x),said='' if ints else None)
                d=p.depth(n); name='v%d'%p.nv; p.nv+=1; p.blocks[d].append('%s%s = maximum(%s, %s)'%('' if ints else ty+' ',name,out,x)); out=name
        if k in('bitwise_and','bitwise_or','bitwise_xor','left_shift','right_shift'):
            ty=p.tyof(n); ty='i32' if ty in('u8','i8','u16','i16') else ty; return p.line(n,ty,p.wide(p.whole(a[0],ty))+{'bitwise_and':' & ','bitwise_or':' | ','bitwise_xor':' ^ ','left_shift':' << ','right_shift':' >> '}[k]+p.wide(p.whole(a[1],ty)),said='')
        if k=='at a step':
            r=p.top.recs.get(a[0]) or Recurrence(p.top,a[0]); r.reads(a[1:]); 
            return p.line(n,'f32','call %s[%s](%s)'%(r.name,', '.join(r.bufs),', '.join(p.index(x) for x in a[1:])),said='')
        if k=='a step before':
            if p.within is None: raise No('a step read outside of its recurrence')
            p.within.reads(a); return p.line(n,'f32','recur(%s)'%', '.join(p.index(x) for x in a),said='')
        if k in('a recurrence','over trips','state','other trip','free number','trip','coordinate'): raise No('kind: '+k)
        ty={'to_f8e4m3':'f8e4m3'}.get(k) or p.tyof(n)
        return p.line(n,ty,'%s(%s)'%(k,', '.join(p.value(x) for x in a)))
    def at_half(p,x):
        "One operation at f16, or a chain of sums or of products there, as one expression on f16 values. A line of type f16 on such values is computed there; one with an f32 operand is a conversion."
        m=single(x)
        if m and m.k=='quotient': return ' / '.join(p.half(y) for y in m.a)
        if m and (m.k in HALF or m.k=='a sum in a product'): return '1.0 * '+p.half(x)
        if m: return '%s(%s)'%(m.k,', '.join(p.half(y) for y in m.a))
        if flag_in(x,False): return '1.0 * '+p.half(x)
        out=''
        for t,q in sorted(x.terms,key=lambda t:t[1]<0):
            names=[p.half(one(n)) for n,k in t for _ in range(k)]; c=abs(q); again=1
            if len(x.terms)>1 or x.lit: again,c=(int(c),1) if c.denominator==1 and c<9 else (1,c)
            for _ in range(again): out+=(' - ' if q<0 else ' + ') if out else ('-' if q<0 else ''); out+=' * '.join(([p.number(c)] if c!=1 else [])+names)
        return out+((' - ' if x.lit<0 else ' + ')+p.number(abs(x.lit)) if x.lit else '')
    def half(p,x):
        "The name of a value that is an f16 with no rounding of its own: loaded, rounded or computed there, or chosen among such values."
        if not x.terms: return p.number(x.lit)
        n=single(x); me=mk('at f16',(x,))
        if me in p.name: return p.name[me][0]
        if n and n.k in HALF: 
            v=p.node(n)
            if p.ty.get(v)!='f16': raise No('an operand at f16 that is '+str(p.ty.get(v)))
            return v
        if n and n.k=='a sum in a product': return p.half(n.a[0])
        if n and n.k=='maximum':
            ops=[p.half(y) for y in n.a if isinstance(y,Sum) and y.lit!=Q(LEAST)]; out=ops[0]
            for y in ops[1:]: out='maximum(%s, %s)'%(out,y)
            return p.line(me,'f16',out,said='')
        f=flag_in(x,False)
        if f: yes,no=sides(x,f); c=p.node(f); return p.line(me,'f16','where(%s, %s, %s)'%(c,p.half(yes),p.half(no)),said='')
        if not x.lit and len(x.terms)==1 and x.terms[0][1]==-1 and len(x.terms[0][0])==1 and x.terms[0][0][0][1]==1: return p.line(me,'f16','-'+p.half(one(x.terms[0][0][0][0])),said='')
        raise No('an operand at f16 that is computed at f32')
    def whole(p,s,ty):
        if s.terms and not all(p.is_whole(t) and q.denominator==1 for t,q in s.terms): return p.value(s)
        x=mk('constant '+ty,(s,)); return p.name[x][0] if x in p.name else p.line(x,ty,p.index(s),True)
    def long(p,x):
        "A whole number that a loop counts, as an i64 value of its own."
        y=mk('constant i64',(x,)); return p.name[y][0] if y in p.name else p.line(y,'i64',p.index(x),True)
    def index(p,s):
        "A whole number as an index is written."
        f=flag_in(s,True)
        if f: 
            yes,no=sides(s,f)
            if f.k=='below nought' and plus(yes,scale(no,-1)) is f.a[0]: return 'minimum(%s, %s)'%(p.index(no),p.index(yes))   # as the key reads one
            if INPLACE: f,yes,no=forward(f,yes,no)
            return '(%s ? %s : %s)'%(p.test(f),p.index(yes),p.index(no))
        # a digit taken in part is a quotient
        for _ in range(20):
            for t,q in s.terms:
                L=next((n for n,k in t if n.k=='low digit' and k==1),None)
                if q.denominator==1 or L is None: 
                    if q.denominator!=1 and len(t)==1 and t[0][0].k=='whole':
                        L=next((u[0][0] for u,k in t[0][0].a if k==1 and len(u)==1 and u[0][1]==1 and u[0][0].k=='low digit'),None)
                    if q.denominator==1 or L is None: continue
                w,m=L.a; F=one(mk('floor',(w,m))); by=plus(w,scale(F,-m.lit))
                s=plus(mks(s.lit,tuple(x for x in s.terms if x[0]!=t)),scale(rebuild(one_term(t),{L:by},{},None),q)); break
            else: break
        if s.lit.denominator!=1: raise No('an index with a part of a whole number')
        part=tuple((t,q) for t,q in s.terms if q.denominator!=1); out=''
        if part:  # The parts are a whole number together, or the kernel would read no cell.
            m=math.lcm(*(q.denominator for _,q in part)); out='((%s) / %d)'%(p.index(mks(Q(0),tuple((t,q*m) for t,q in part))),m); s=mks(s.lit,tuple(x for x in s.terms if x not in part))
        for t,q in sorted(s.terms,key=lambda x:x[1]<0):
            body=' * '.join(([str(abs(q))] if abs(q)!=1 else [])+[p.index_node(n) for n,k in t for _ in range(k)])
            out=(out+(' - ' if q<0 else ' + ')+body) if out else ('-' if q<0 else '')+body
        if s.lit or not out: out=out+(' - ' if s.lit<0 else ' + ')+str(abs(s.lit)) if out else str(s.lit)
        return out
    def index_node(p,n):
        if n.k=='var': return p.called.get(n,n.a[0])
        if n.k=='size': return 'N%d'%n.a[0]
        if n.k=='low digit': return '(%s) %% %s'%(p.index(n.a[0]),p.index(n.a[1])) if False else '((%s) %% %s)'%(p.index(n.a[0]),p.index(n.a[1]))
        if n.k=='floor': return '((%s) / %s)'%(p.index(n.a[0]),p.index(n.a[1]))
        if n.k=='whole': return ' * '.join('(%s)'%p.index(one_term(t)) for t,k in n.a for _ in range(k))
        if n.k=='a sum in a product': return '(%s)'%p.index(n.a[0])
        if n.k=='round to f32': return '(%s)'%p.index(n.a[0])
        m=single(n.a[0]) if INPLACE and n.k=='round to i32' and isinstance(n.a[0],Sum) else None
        return '(int)'+p.node(m if m is not None and m.k=='load' and p.tyof(m)=='i64' else n)
    def test(p,f):
        if f.k=='below nought':
            a=f.a[0]
            if INPLACE and a.lit and a.lit.denominator==1 and a.terms and all(q>0 for _,q in a.terms): return p.index(plus(a,lit(-a.lit)))+' < '+str(-a.lit)
            return p.index(a)+' < 0'
        if f.k=='is nought': return p.index(f.a[0])+' == 0'
        return p.index(f.a[0])+{'less':' < ','equal':' == ','most':' <= '}[f.k]+p.index(f.a[1])

HALF={'load','round to f16','computed at f16'}
def opened(p,s):
    "A product of whole numbers that are read from a buffer is a product as any other."
    if not any(n.k=='whole' and not p.is_whole(((n,1),)) for t,_ in s.terms for n,_ in t): return s
    out=lit(s.lit)
    for t,q in s.terms:
        f={}
        for n,k in t:
            for m,c in ([(m,c*j) for u,j in n.a for m,c in u] if n.k=='whole' and not p.is_whole(((n,1),)) else [(n,1)]): f[m]=f.get(m,0)+c*k
        out=plus(out,mks(Q(0),((tuple(sorted(f.items(),key=lambda x:x[0].id)),q),)))
    return out
def constant_back(s):
    "A whole number that each trip of a sum adds, back in the sum: the key moves it out, and a sum of whole numbers is rounded where it ends."
    if not s.lit: return s
    for t,q in s.terms:
        n=single(mks(Q(0),((t,Q(1)),)))
        if n and n.k=='sum over trips' and len(n.a)==3 and not n.a[1].terms and n.a[1].lit and (each:=s.lit/q/n.a[1].lit).denominator==1:
            return plus(mks(Q(0),tuple(x for x in s.terms if x[0]!=t)),scale(one(mk(n.k,(plus(n.a[0],lit(each)),)+n.a[1:])),q))
    return s
def forward(f,yes,no):
    "The choice by the opposite test, where that one counts up: `a < 64`, not `-a + 63 < 0`."
    if f.k!='below nought' or not all(q<0 for _,q in f.a[0].terms): return f,yes,no
    return mk('below nought',(plus(scale(f.a[0],-1),lit(-1)),)),no,yes
def exact(x):
    "A term whose sum has a coefficient that no f64 holds has the number before it moved into that sum, where it does."
    t,q=x; held=lambda q:Q(float(q))==q
    for j,(n,k) in enumerate(t):
        if n.k!='a sum in a product' or k!=1: continue
        a=n.a[0]; b=scale(a,q)
        if not all(held(c) for _,c in a.terms+(((),a.lit),)) and all(held(c) for _,c in b.terms+(((),b.lit),)): return t[:j]+((mk('a sum in a product',(b,)),1),)+t[j+1:],Q(1)
    return x
PLACELESS={}
def placeless(n):
    "What a value is, whatever place it is read at: the order of factors and terms, so that one value read at two places is spelled once."
    if n in PLACELESS: return PLACELESS[n]
    if n.k in('trip','coordinate','var','low digit'): h=H('a place')
    elif n.k=='acc': h=H('a sum')
    elif n.k=='load': h=H(('load',n.a[0]))
    else: h=H((n.k,[sorted((str(q),[(placeless(m),k) for m,k in t]) for t,q in x.terms)+[str(x.lit)] if isinstance(x,Sum) else 0 if n.k in FOLDS else str(x) for x in n.a]))
    PLACELESS[n]=h; return h
def fold_key(n): return named_by_height(n) if n.k!='carried' else mk('carried loop',n.a[:-1])
HEIGHT={}
def named_by_height(n):
    "The fold with each trip inside numbered by how many folds stand within, so that a renamed copy is the same fold."
    if n in HEIGHT: return HEIGHT[n][0]
    top=0
    def go(x,memo):
        nonlocal top
        if x in memo: return memo[x]
        out=lit(x.lit)
        for t,q in x.terms:
            p=[lit(q)]
            for m,k in t: p+=[node(m,memo)]*k
            out=plus(out,product(p))
        memo[x]=out; return out
    def node(m,memo):
        nonlocal top
        if m.k in FOLDS and m.k!='carried': y=named_by_height(m); top=max(top,HEIGHT[m][1]); return one(y)
        if m.k in KINDS_BARE: return one(m)
        return one(mk(m.k,tuple(go(x,memo) if isinstance(x,Sum) else x for x in m.a))) if m.k!='a sum in a product' else go(m.a[0],memo)
    k,b,f,c,l,_=fold_parts(n.k,n.a); memo={}; b=go(b,memo); f=go(f,memo); c=go(c,memo); me=10**7+top
    b=subst(b,{mk('trip',(l,)):one(mk('trip',(me,)))})
    out=mk(n.k,(b,)+((c,) if len(n.a)==3 else (f,c))+(lit(me),)); HEIGHT[n]=(out,top+1); return out
class Fold:
    def __init__(f,n): f.n=n; f.m=n; f.at={0} if n.k!='carried' else set()
    def asked(f,n):
        if n.k=='carried': f.at.add(int(n.a[-1].lit))
    def parts(f): return fold_parts(f.m.k,f.m.a)
    def lead(f,level):
        if f.n.k!='carried': f.m=leading(f.n,level)
    def reads(f):
        k,b,first,c,l,_=f.parts()
        return [first,c]+([b] if b else [x for x in f.n.a[3:-1]])
    def options(f,p): return {f.parts()[3]:0}
    def count_of(f,_): return f.parts()[3]
    def open(f,p,depth):
        many=1 if f.n.k!='carried' else (len(f.n.a)-4)//2
        f.names=['acc%d'%(p.na+i) for i in range(many)]; p.na+=many; p.folds+=1; p.states+=many
        f.held=[mk('acc',(fold_key(f.n),depth,i)) for i in range(many)]
        for x,y in zip(f.held,f.names): p.accdepth[x]=depth+1; p.called[x]=y
        if f.n.k=='carried':
            for i,x in enumerate(f.n.a[3:-1:2]):
                if x.terms: raise No('a state that starts from a value')
    def inside(f,p,count,v):
        k,b,first,c,l,_=f.parts(); by={mk('trip',(l,)):plus(first,v)}; f.var=p.called.get(single(v),single(v).a[0])
        if b: return Leaf(f,[subst(b,by)])
        for i,x in enumerate(f.names): by[mk('state',(l,i))]=one(f.held[i])
        return Leaf(f,[subst(x,by) for x in f.n.a[4:-1:2]])
    def close(f,p,depth): p.acc[fold_key(f.n)]=(f.names,depth)
def most(s):
    "The largest that a whole number is, from the counts of the loops it reads."
    out=lit(s.lit)
    for t,q in s.terms:
        n=t[0][0]
        if len(t)!=1 or t[0][1]!=1: raise No('a place of a recurrence whose range is not plain')
        if n.k=='var': c=n.a[2]
        elif n.k=='low digit' and not n.a[1].terms: c=n.a[1]
        elif n.k in('below nought','is nought'): c=lit(2)
        elif n.k=='size': out=plus(out,scale(one(n),q)); continue
        else: raise No('a place of a recurrence whose range is not plain')
        if q>0: out=plus(out,scale(plus(c,lit(-1)),q))
    return out if out.terms else lit(out.lit.numerator//out.lit.denominator)
def larger(a,b):
    if a is None or at_most(a,b): return b
    if at_most(b,a): return a
    raise No('a place of a recurrence with two ranges')
class Recurrence:
    """A recurrence is written as it is defined: a subroutine of the step and the cell, and one for what it starts from."""
    def __init__(r,p,n):
        r.p=p; r.n=n; r.name='s_r%d'%len(p.recs); p.recs[n]=r; step,seed=n.a[0].a if False else n.a[:2]
        idx={x.a[0] for v in(step,seed) for x in nodes_in(v) if x.k=='step or cell of a recurrence'}
        r.rank=None; r.ranges={}; r.done=[]
        r.bodies=[]
        for value,first in((step,0),(seed,1)):
            r.bodies.append((value,first))
        r.bufs=sorted({x.a[0] for x in nodes_in(step)|nodes_in(seed) if x.k=='load'},key=lambda b:int(b[1:])); r.seedbufs=sorted({x.a[0] for x in nodes_in(seed) if x.k=='load'},key=lambda b:int(b[1:]))
        r.pending=True
    def reads(r,args):
        r.rank=len(args)
        for j,x in enumerate(args): r.ranges[j]=larger(r.ranges.get(j),most(x))
        if r.pending: r.pending=False; r.write()
    def write(r):
        p=r.p; counts=[plus(r.ranges[j],lit(1)) for j in range(r.rank)]; out=[]
        for value,first in r.bodies:
            by={mk('step or cell of a recurrence',(j,)):one(mk('var',('P',-1,counts[j],j))) for j in range(first,r.rank)}
            for j in range(first,r.rank):
                if not counts[j].terms: COUNT[single(by[mk('step or cell of a recurrence',(j,))])]=counts[j].lit
            q=Put.__new__(Put); q.sub(p,r,subst(value,by),{single(x):'p%d'%(j-first) for j,x in zip(range(first,r.rank),by.values())}); out.append((q,first))
        r.done=out
        # A call binds its buffers by place: those of the step in the order it reads them, then those of the seed.
        met=[[b for l in q.blocks[0] for b in re.findall(r'load (\w+)\[',l)+[x for c in re.findall(r'call \w+\[(.*?)\]',l) for x in c.split(', ')]] for q,_ in out]
        r.seedbufs=list(dict.fromkeys(met[1])); r.bufs=list(dict.fromkeys(met[0]+met[1]))
    def lines(r):
        out=[]
        for (q,first),name,bufs in reversed(list(zip(r.done,(r.name,r.name+'_seed'),(r.bufs,r.seedbufs)))):
            head=', '.join('p%d in 0..%s'%(j-first,q.index(plus(r.ranges[j],lit(1)))) for j in range(first,r.rank))
            out+=['sub %s(%s) -> %s%s:'%(name,head,q.gives,'' if first else ' seed %s_seed[%s]'%(r.name,', '.join(r.seedbufs)))]+['  '+l for l in q.blocks[0]]
        return out
def nodes_in(x):
    seen=set(); open_=[x]; out=set()
    while open_:
        y=open_.pop()
        if y in seen: continue
        seen.add(y)
        if isinstance(y,Sum): open_+=[n for t,_ in y.terms for n,_ in t]; continue
        out.add(y)
        if y.k=='whole': open_+=[n for t,_ in y.a for n,_ in t]
        open_+=[z for z in y.a if isinstance(z,(Sum,Node))]
    return out
def sub_(q,p,r,value,params):
    "What a subroutine computes, in the writer's own way: one value that is given back."
    import least as M
    q.least=type(p.least)(p.least.order,p.least.limit,p.least.most) if p.least else None
    q.called=dict(params); q.bufs=p.bufs; q.blocks=[[]]; q.vars={v:0 for v in params}; q.name={}; q.ty={}; q.nv=q.na=q.ns=0; q.loops=0; q.joined=0; q.folds=0; q.states=0
    q.widened={}; q.where={}; q.acc={}; q.accdepth={}; q.subs=[]; q.recs={}; q.back=None; q.within=r; q.top=p
    root=Store('given back',value,[],[]); q.scope([root])
Put.sub=sub_
class Leaf:
    "What a trip adds to a fold."
    def __init__(l,f,values): l.f=f; l.values=values
    def reads(l): return l.values
    def options(l,p): return {}
    def put(l,p):
        f=l.f; d=len(p.blocks)-1
        if f.n.k=='carried': return l.carry(p)
        op={'sum over trips':'add','most over trips':'maximum'}.get(f.n.k)
        if not op: raise No('kind: a fold by another operation')
        x=p.value(l.values[0])
        if not l.values[0].terms: x=p.line(mk('literal',(l.values[0],)),'f32',x)
        if p.ty.get(x)=='f32': p.ty[f.names[0]]='f32'
        p.blocks[d].append('%s <- %s(%s, %s) over %s'%(f.names[0],op,f.names[0],x,f.var))
    def carry(l,p):
        f=l.f; d=len(p.blocks)-1; out=[]
        for i,(start,step) in enumerate(zip(f.n.a[3:-1:2],l.values)):
            me=f.held[i]; op={Q(0):'add',Q(LEAST):'maximum',Q(1):'multiply'}.get(start.lit)
            if op is None: raise No('a state with a start that no operation has')
            n=single(step); base=other=None
            if op=='maximum' and n and n.k=='maximum':
                ops=[x for x in n.a if isinstance(x,Sum)]
                if len(ops)==2: base,other=ops if single(ops[0]) is me else ops[::-1]
            if op=='add' and len(step.terms)+bool(step.lit)>=2:
                # what holds the state, and the rest
                own=[(t,q) for t,q in step.terms if p.reads(t,me)] or [step.terms[0]]
                base=mks(Q(0),tuple(own)); other=plus(step,scale(base,-1))
            if base is None: raise No('a step that is not its operation')
            b,o=p.value(base),p.value(other); out.append('%s <- %s(%s, %s) over %s'%(f.names[i],op,b,o,f.var))
        # each step reads what the round before left
        p.blocks[d]+=out
def digit_of(w,me):
    "`w` is `me / base`: the base."
    if w is one(me): return 1
    if w.lit or len(w.terms)!=2: return
    h=dict(w.terms); q=h.pop(((me,1),),None)
    if q is None: return
    (t,c),=h.items()
    if c==-q and len(t)==1 and t[0][1]==1 and t[0][0].k=='low digit' and t[0][0].a[0] is one(me) and t[0][0].a[1] is lit(1/q): return 1/q
def folds_of(xs):
    "Every sum that is met in `xs`, those within others too."
    seen=set(); out=[]; open_=list(xs)
    while open_:
        x=open_.pop()
        if x in seen: continue
        seen.add(x)
        if isinstance(x,Sum): open_+=[n for t,_ in x.terms for n,_ in t]; continue
        if x.k in FOLDS: out.append(x)
        if x.k=='whole': open_+=[n for t,_ in x.a for n,_ in t]
        open_+=[y for y in x.a if isinstance(y,Sum)]
    return out
class Store:
    """A store and the loops still to open around it: `runs` of (the node that stands for the trip, its count, first or not)."""
    def __init__(s,label,value,places,runs): s.label=label; s.value=value; s.places=places; s.runs=runs
    @staticmethod
    def of(label,value,dims,loops):
        by={}; runs=[]
        for d,(place,start,rs) in enumerate(dims):
            all_=[value]+[x[0] for x in dims]+[x for l in loops for x in l]
            if len(rs)==1 and rs[0][0]==1 and start is lit(0) and not(WHOLE and not digit_tested(all_,('c',d))): rs=Store.digits(d,rs[0][1],all_)
            at=start; me=mk('coordinate',(d,))
            for j,(step,count) in enumerate(rs):
                n=mk('coordinate',((d,j),int(count.lit)) if not count.terms else ((d,j),)); at=plus(at,scale(one(n),step)); runs.append((n,count,False))
            if rs: by[me]=at
        for number,first,count in loops:
            n=next((n for t,_ in number.terms for n,_ in t if n.k=='trip'),None)
            if first is not lit(0): raise No('a loop a store goes through that starts at a place')
            # the key numbers a loop that a store goes through by the loops inside of it
            runs.append((n or mk('coordinate',(('w',len(runs)),)),count,bool(n) and n.a[0]>0))
        f=lambda x:subst(x,by) if by else x
        return Store(label,f(value),[f(x[0]) for x in dims],[(n,f(c),w) for n,c,w in runs])
    @staticmethod
    def digits(d,count,reads):
        "A coordinate that is read by its digits is a loop for each: (step, count) from the highest."
        me=mk('coordinate',(d,)); found=set(); seen=set(); open_=list(reads)
        while open_:
            x=open_.pop()
            if x in seen or not x.free: continue
            seen.add(x)
            if isinstance(x,Sum): open_+=[n for t,_ in x.terms for n,_ in t]; continue
            if x.k=='low digit' and not x.a[1].terms:
                base=digit_of(x.a[0],me)
                if base: found.add(int(base*x.a[1].lit))
            if x.k=='whole': open_+=[n for t,_ in x.a for n,_ in t]
            open_+=[y for y in x.a if isinstance(y,Sum)]
        ms=sorted(found); whole=[(1,count)]
        if not ms or any(b%a for a,b in zip(ms,ms[1:])): return whole
        if any((q/ms[-1]).denominator!=1 for q in [count.lit]+[q for _,q in count.terms]): return whole
        out=[]; last=1
        for m in ms+[None]:
            c=scale(count,Q(1,last)) if m is None else lit(m//last)
            if c is not lit(1): out.append((last,c))
            last=m
        return out[::-1]
    def reads(s): return [s.value]+s.places+[c for _,c,_ in s.runs]
    def options(s,p):
        "The loops that may be opened next, each with how many sums read it: what a sum does not read goes inside."
        ready=[(n,c) for n,c,w in s.runs if not c.free and w] or [(n,c) for n,c,w in s.runs if not c.free]
        if not ready and s.runs: raise No('a store whose loops wait for each other')
        l=folds_of(s.reads()); out={}
        for n,c in ready:
            key=(OWN[n.k],n.a[0]); v=sum(key in f.free for f in l); out[c]=max(out.get(c,0),v)
        return out
    def count_of(s,n): return next(c for m,c,_ in s.runs if m is n)
    def open(s,p,depth): pass
    def close(s,p,depth): pass
    def inside(s,p,count,v):
        l=folds_of(s.reads()); ready=[r for r in s.runs if r[1] is count and not r[1].free and (r[2] or not any(x[2] for x in s.runs))]
        n,_,_=max(ready,key=lambda r:sum((OWN[r[0].k],r[0].a[0]) in f.free for f in l)); by={n:v}
        return Store(s.label,subst(s.value,by),[subst(x,by) for x in s.places],[(m,subst(c,by),w) for m,c,w in s.runs if m is not n])
    def put(s,p):
        if s.label=='given back': p.gives=p.value(s.value) if s.value.terms else p.line(mk('literal',(s.value,)),'f32',p.number(s.value.lit)); return
        d=len(p.blocks)-1; at=s.places; own=mk('load',(s.label,)+tuple(at)); x=s.value; tests=[]
        # a store under a test is the choice between its value and what the cell held
        while True:
            hold=[f for f in p.flags(x) if sides(x,f)[1] is one(own)]
            if not hold: break
            tests.append(hold[0]); x=sides(x,hold[0])[0]
        cell='%s[%s]'%(s.label,', '.join(p.index(a) for a in at)); t=[p.test(f) for f in tests]
        name=p.value(x,p.bufs[s.label][0] if p.bufs[s.label][0] in INTS else 'f32')
        if not x.terms or name.startswith('-') or name[0].isdigit(): name=p.line(mk('literal',(x,)),'f32',name)
        ty=p.bufs[s.label][0]
        for i,c in enumerate(t): p.blocks[d].append('  '*i+'if %s:'%c)
        p.blocks[d].append('  '*len(t)+'%s = %s'%(cell,name)); p.ns+=1
def flags(p,s):
    return list(dict.fromkeys(n for t,_ in s.terms for n,_ in t if n.k in FLAG))
Put.flags=flags
def reads_acc(p,t,me):
    seen=set(); open_=[n for n,_ in t]
    while open_:
        x=open_.pop()
        if x is me: return True
        if x in seen: continue
        seen.add(x)
        if isinstance(x,Sum): open_+=[n for u,_ in x.terms for n,_ in u]
        elif x.k=='whole': open_+=[n for u,_ in x.a for n,_ in u]
        else: open_+=[y for y in x.a if isinstance(y,Sum)]
    return False
Put.reads=reads_acc

def write(text,least=None):
    reset(); COUNT.clear()
    bufs,stores=(parse if '\nrun ' in text else parse2)(text); back=Back(at_most); memo={}
    stores=[(l,back.value(v,memo),[(back.value(a,memo),back.value(b,memo),[(q,back.value(c,memo)) for q,c in r]) for a,b,r in d],[tuple(back.value(x,memo) for x in t) for t in lo]) for l,v,d,lo in stores]
    if WHOLE:
        d=Digits(); stores=[(l,d.value(v),[(d.value(a),d.value(b),[(q,d.value(c)) for q,c in r]) for a,b,r in dm],[tuple(d.value(x) for x in t) for t in lo]) for l,v,dm,lo in stores]
    if re.search(r'\d/\d{5}',text):
        d=Undivided(); stores=[(l,d.value(v),*r) for l,v,*r in stores]
    p=Put(bufs,stores,least); p.back=back
    return p

SQUARE=re.compile(r'(?:^|[(,+-] ?)(\w+) \* \1\b|\bpow\(')   # at f32 where the line states no type
ONE_OP=re.compile(r'(-?\w+(\.\d+)?(e-?\d+)?|\S+) [-+*/] \S+$|\w+\([^()]*\)$')
def kind_of(e):
    "What one operation is: a product, a sum, or neither."
    m=re.search(r' ([-+*/]) ',e); return None if not m else 'sum' if m[1] in '+-' else 'product'
def typed(text,bufs={}):
    """A value of one operation that is read once, by a rounding: one line that has the rounded type. Not for f16 where every operand is an f16:
    such a line is an operation at f16, and the value was computed at f32."""
    out=[]
    for part in re.split(r'(?m)^(?=sub )',text):
        l=part.split('\n'); reads=__import__('collections').Counter(re.findall(r'\bv\d+\b',part))
        ty={}   # the type of each name
        def told(line):
            n=re.match(r'\s*(?:(f16|bf16|f8e4m3|f32|bool|i32|i64|u8|i8|i16|f64) )?(\w+) = (.*)$',line)
            if not n: return
            d=re.match(r'load (\w+)\[',n[3]); ty[n[2]]=n[1] or (bufs[d[1]][0] if d and d[1] in bufs else 'f32')
            if not n[1] and not d and names_in(n[3]) and all_f16(n[3]) and not SQUARE.search(n[3]): ty[n[2]]='f16'
        names_in=lambda e:re.findall(r'[A-Za-z_]\w*\b(?!\()',e)
        def all_f16(e): return '[' not in e and all(ty.get(x)=='f16' for x in names_in(e))
        i=0
        while i<len(l):
            m=re.match(r'(\s*)(f16|bf16|f8e4m3) (v\d+) = (v\d+)$',l[i])
            if m and reads[m[4]]==2:
                for j in range(i-1,-1,-1):
                    d=re.match(r'(\s*)(?:f32 )?%s = (.*)$'%m[4],l[j])
                    if d:
                        chain=m[2]=='f16' and all_f16(d[2])   # on f16 values alone the line would be an operation at f16
                        if d[1]==m[1] and ONE_OP.match(d[2]) and not d[2].startswith(('load','call','recur','where')) and not chain:
                            l[i]='%s%s %s = %s'%(m[1],m[2],m[3],d[2]); del l[j]; i-=1
                        break
            told(l[i]); i+=1
        out.append('\n'.join(l))
    return ''.join(out)
if TYPED:
    plain=Put.text
    def text_(p): return typed(plain(p),p.bufs)
    Put.text=text_

def sliced(body,text):
    """The loops of a written body that walk a slice of an axis, as the key's marks say. The key does not say which loop: one that an index adds to a multiple of its own length, else one of the whole axis, else any."""
    lines=body.split('\n')
    for n,split in sorted(set(re.findall(r'\[a slice of (a size|\d+)(, split)?\]',text))):
        best=None
        for j,l in enumerate(lines):
            m=re.match(r'(\s*)for (a\d+) in 0\.\.(.+):$',l)
            if not m: continue
            v,e=m[2],m[3]; whole=e==n or n=='a size' and re.fullmatch(r'N\d+',e); step=re.search(re.escape(e)+r' \* a\d+ \+ '+v+r'\b|\b'+v+r' \+ '+re.escape(e)+r' \* a\d+',body)
            fits=e.isdigit() and n.isdigit() and int(n)%int(e)==0
            rank=0 if step and (fits or n=='a size') and not whole else 1 if whole else 2 if fits or n=='a size' else 3
            if best is None or rank<best[0]: best=(rank,j,m[1],v,e)
        if best is None or best[0]==3:   # the loop was written out: one of a single trip around the body has the mark
            z=n if n.isdigit() else next(iter(re.findall(r'\bN\d+\b',body)),'N1'); j=next(j for j,l in enumerate(lines) if l and l[0]!=' ' and not l.startswith('sub '))
            lines[j:]=['for a9999 in 0..1 of %s window(parent=a9999 in 0..%s%s):'%(z,z,', partition=true' if split else '')]+['  '+l if l else l for l in lines[j:]]; continue
        _,j,pad,v,e=best; z=n if n.isdigit() else next(iter(re.findall(r'\bN\d+\b',e+' '+body)),'N1')
        lines[j]='%sfor %s in 0..%s%s window(parent=%s in 0..%s%s):'%(pad,v,e,'' if e==z else ' of '+z,v,z,', partition=true' if split else '')
    return '\n'.join(lines)
