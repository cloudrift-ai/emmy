"The first atoms, from the leaves up, that one text holds and the other does not (buffers by type and shape alone)."
import json,collections,sys,re,hashlib
from try_ import run
def atoms(text):
    V={};N={};buf={};show={}
    h=lambda s:hashlib.md5(s.encode()).hexdigest()[:10]
    for l in text.split('\n'):
        m=re.match(r'b(\d+) (\S+) ?(\S*)$',l)
        if m: buf['b'+m[1]]=m[2]+' '+m[3]; continue
        if ' = ' not in l: continue
        a,e=l.split(' = ',1)
        if a[0]=='v':
            ps=[]
            for p in e.split(' + '):
                fs=sorted((re.sub(r'n\d+',lambda x:N[x[0]],f) for f in p.split('*'))); ps.append('*'.join(fs))
            V[a]='<'+h('+'.join(sorted(ps)))+'>'; show[V[a]]=(e,[N[x] for x in re.findall(r'n\d+',e)])
        else:
            f=re.sub(r'\bb\d+\b',lambda x:buf[x[0]],e); f=re.sub(r'\bn\d+\b',lambda x:N[x[0]],f); f=re.sub(r'\bv\d+\b',lambda x:V[x[0]],f)
            N[a]='{'+h(f)+'}'; show[N[a]]=(e,[V[x] for x in re.findall(r'\bv\d+\b',e)]+[N[x] for x in re.findall(r'\bn\d+\b',e)])
    return show
def causes(a,b):
    A,B=atoms(a),atoms(b)
    f=lambda A,B:[e for x,(e,k) in A.items() if x not in B and all(y in B for y in k)]
    return f(A,B),f(B,A)
if __name__=='__main__':
    T=json.load(open('stored-texts.json')); out,_=run(T,set(map(int,sys.argv[1:])) or None,tag='r'); g=collections.defaultdict(list)
    norm=lambda e:re.sub(r'\d+(/\d+)?','#',re.sub(r'\b[vnb]\d+',lambda x:x[0][0],e))[:70]
    for i,o in enumerate(out):
        if o and o[0]=='other key':
            x,y=causes(T[i]['text'],o[2]['text']); g[(tuple(sorted(set(map(norm,x))))[:3],tuple(sorted(set(map(norm,y))))[:3])].append(i)
            if len(sys.argv)>1: print(i,'\n  stored:',x[:6],'\n  written:',y[:6])
    for k,v in sorted(g.items(),key=lambda x:-len(x[1]))[:22]: print(len(v),sorted(v,key=lambda i:len(T[i]['text']))[:4],'\n   stored ',k[0],'\n   written',k[1])
