"low.py FULL KEYS ids : the lowest values of two texts that the other does not have, spelled out"
import json,sys,re
from df import tree,hashes
if __name__!="__main__": sys.argv=["","full_eight.json","ach8.st.json"]
A=json.load(open(sys.argv[2])); R={r['at']:r for r in json.load(open(sys.argv[1])) if r}
def sp(V,a,d):
    e=V.get(a,a)
    if d==0: return a
    return '('+re.sub(r'v\d+',lambda m:sp(V,m[0],d-1),e)+')'
for i in map(int,sys.argv[3:]):
    (V,s),(U,r)=tree(A[i]['text']),tree(R[i]['text']); H,G=hashes(V),hashes(U); hv,gv=set(H.values()),set(G.values()); print('=====',i,len(V),len(U))
    for X,HX,o,t in ((V,H,gv,'-'),(U,G,hv,'+')):
        n=0
        for a in X:
            if HX[a] in o or any(HX.get(x) not in o for x in re.findall(r'v\d+',X[a]) if x in HX): continue
            n+=1
            if n<7: print(' ',t,a,'=',sp(X,a,4)[:420])
        print('   lowest',n)
