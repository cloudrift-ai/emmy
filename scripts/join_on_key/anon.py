"anon.py ALL KEYS ids: the lowest differing values of two texts, with buffers told by type alone and terms in one order"
import json,sys,re
from df import tree
A=json.load(open(sys.argv[2])); R={r['at']:r for r in json.load(open(sys.argv[1]))}
def an(t):
    ty=dict(l.split(' ')[:2] for l in t.split('\n') if re.match(r'b\d+ ',l)); return re.sub(r'\bb\d+\b',lambda m:'B'+ty.get(m[0],'?'),'\n'.join(l for l in t.split('\n') if not re.match(r'b\d+ ',l)))
def full(V):
    memo={}
    def f(a):
        if a not in memo:
            memo[a]='('+'...'+')'; e=V[a]; e=re.sub(r'v\d+',lambda m:f(m[0]) if m[0] in V else m[0],e)
            if re.fullmatch(r'[^ +]+(\*[^ +]+)+',V[a]): e='*'.join(sorted(re.sub(r'v\d+',lambda m:f(m[0]) if m[0] in V else m[0],p) for p in V[a].split('*')))
            if ' + ' in V[a]: e=' + '.join(sorted(split(V[a],f)))
            memo[a]='('+e+')'
        return memo[a]
    def split(e,f): return [re.sub(r'v\d+',lambda m:f(m[0]) if m[0] in V else m[0],p) if '*' not in p else '*'.join(sorted(re.sub(r'v\d+',lambda m:f(m[0]) if m[0] in V else m[0],q) for q in p.split('*'))) for p in e.split(' + ')]
    sys.setrecursionlimit(10000)
    for a in V: f(a)
    return memo
for i in map(int,sys.argv[3:]):
    (V,s),(U,r)=tree(an(A[i]['text'])),tree(an(R[i]['text'])); H,G=full(V),full(U); hv,gv=set(H.values()),set(G.values()); print('=====',i,len(V),len(U))
    for X,HX,o,t in ((V,H,gv,'-'),(U,G,hv,'+')):
        low=[a for a in X if HX[a] not in o and all(HX[x] in o for x in re.findall(r'v\d+',X[a]) if x in HX)]
        print('  lowest',len(low)); [print('  ',t,a,'=',X[a][:150],'|',HX[a][:420]) for a in low[:5]]
