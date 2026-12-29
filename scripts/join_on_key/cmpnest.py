"Loops and rounds of the innermost loops: the stored body with its calls in place, the old joining form, the body written from the key."
import json,re,collections,sys
from try_ import run
from fractions import Fraction
T=json.load(open('stored-texts.json')); K=[json.loads(l) for l in open('kernels.jsonl')]; O={}
for l in open('oldforms.jsonl'): r=json.loads(l); O[r['at']]=r.get('body')
def nest(body):
    "How many loops, and how many rounds their bodies take in all, a named size taken as 64 and an outer trip at its middle."
    subs={};cur=main=[]
    for l in body.split('\n'):
        m=re.match(r'sub (\w+)\((.*?)\) ->',l)
        if m: cur=[]; subs[m[1]]=(re.findall(r'(\w+) in',m[2]),cur); continue
        if l and not l.startswith(' '): cur=main
        cur.append(l)
    def val(e,env):
        e=re.sub(r'\b[A-Za-z_][\w~]*(~\d+)?',lambda m:str(env.get(m[0],m[0] if m[0] in('minimum','maximum','if','else') else 64)),e).replace('minimum','min').replace('maximum','max')
        m=re.match(r'^\((.*) \? (.*) : (.*)\)$',e)
        if m: e=f'(({m[2]}) if ({m[1]}) else ({m[3]}))'
        e=re.sub(r'\(int\)','',e)
        try: return float(eval(e,{'min':min,'max':max}))
        except Exception: return 1.0
    def walk(ls,env,times,depth=0):
        n=0;w=0.0;st=[(-1,times)];env=dict(env);seen=set()
        for l in ls:
            if not l.strip(): continue
            ind=len(l)-len(l.lstrip())
            while st[-1][0]>=ind: st.pop()
            m=re.match(r'\s*for (\w+) in (.*?)\.\.(.*?)(?: of .*?)?(?: window\(.*)?:$',l) or re.match(r'\s*for (\w+) in (.*?)\.\.(.*?)(?: \w+=\w+)*:$',l)
            if m:
                a,b=val(m[2],env),val(m[3],env); c=max(b-a,0); n+=1; w+=st[-1][1]*c; env[m[1]]=a+c/2; st.append((ind,st[-1][1]*c)); continue
            m=re.search(r'call (\w+)\[.*?\]\((.*)\)$',l)
            if m and m[1] in subs and (m[0]) not in seen and depth<8:
                seen.add(m[0]); ps,sl=subs[m[1]]; a=m[2].split(', '); x,y=walk(sl,{**env,**{p:val(q,env) for p,q in zip(ps,a)}},st[-1][1],depth+1); n+=x;w+=y
        return n,w
    return walk(main,{},1.0)
out,t=run(T,None,tag='n'); A=collections.Counter(); W=collections.Counter(); rows=[]
for i,o in enumerate(out):
    if len(o)<4 or not O.get(i) or K[i]['body'].count('recur('): continue
    s,old,new=nest(K[i]['body']),nest(O[i]),nest(o[1]); rows.append((i,s,old,new,o[0]))
print('kernels',len(rows),'loops stored/old form/written',[sum(r[j][0] for r in rows) for j in(1,2,3)])
for name,j in (('stored',1),('old form',2)):
    c=collections.Counter((r[3][0]>r[j][0])-(r[3][0]<r[j][0]) for r in rows); w=collections.Counter('more' if r[3][1]>1.05*r[j][1] else 'less' if r[3][1]<.95*r[j][1] else 'same' for r in rows)
    print('written against',name,'loops: fewer',c[-1],'equal',c[0],'more',c[1],'| rounds:',dict(w))
bad=sorted(((r[3][1]/max(r[2][1],1),r) for r in rows if r[3][1]>1.05*r[2][1]),reverse=True)
print(len(bad)); [print(round(x,2),r) for x,r in bad[:12]]; print([(r[1][0]) for x,r in bad[12:40]])
json.dump(rows,open('nests.json','w'))
