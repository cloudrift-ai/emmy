"""Three numbers of a body as text, each call in its place once for each scope and set of arguments:
V trips of folds and stores (an update that adds a finished sum is none), W operations, L loops. A named size is 64, an outer trip its middle."""
import re
OPS=re.compile(r' [*+/&|^] | - | << | >> |\bwhere\(|\b(?:maximum|minimum|exp|sqrt|log|abs|tanh|sin|cos|sigmoid|erf|power|to_\w+|from_\w+|reciprocal|floor|invert|pow|exp2|log2|neg|sign|tan|round\w*)\(')
def val(e,env):
    e=e.replace('(int)','')
    e=re.sub(r'\b[A-Za-z_][\w~]*',lambda m:str(env.get(m[0],m[0] if m[0] in('minimum','maximum') else 64)),e).replace('minimum','min').replace('maximum','max')
    for _ in range(20):
        m=re.search(r'\(([^()?]*(?:\([^()]*\)[^()?]*)*) \? ([^()?:]*(?:\([^()]*\)[^()?:]*)*) : ([^()?]*(?:\([^()]*\)[^()?]*)*)\)',e)
        if not m: break
        e=e[:m.start()]+f'(({m[2]}) if ({m[1]}) else ({m[3]}))'+e[m.end():]
    try: return float(eval(e,{'min':min,'max':max}))
    except Exception: return 1.0
def ops_of(l):
    l=l.strip()
    if l.startswith(('let ','if ')) : return 0
    m=re.match(r'(\w+) <- (\w+)\(\1, (\w+)\) over',l)
    if m: return 1
    if ' <- ' in l: return 1+len(OPS.findall(re.sub(r'\[[^\[\]]*\]','',l.split(' <- ')[1])))-1
    if ' = ' not in l: return 0
    a,b=l.split(' = ',1)
    if '[' in a: return 1
    if b.startswith('load '): return 1
    if b.startswith('call '): return 0
    b=re.sub(r'\[[^\[\]]*\]','',b); return len(OPS.findall(b))
def cost(body):
    subs={};cur=main=[]
    for l in body.split('\n'):
        m=re.match(r'sub (\w+)\((.*?)\) ->',l)
        if m: cur=[]; subs[m[1]]=(re.findall(r'(\w+) in',m[2]),cur); continue
        if l and not l.startswith(' '): cur=main
        cur.append(l)
    def walk(ls,env,times,depth,out,called):
        st=[(-1,times,frozenset())]; env=dict(env); passed=set()
        for l in ls:
            if not l.strip(): continue
            ind=len(l)-len(l.lstrip())
            while st[-1][0]>=ind: st.pop()
            m=re.match(r'\s*for (\w+) in (.*?)\.\.(.*?)(?: of .*?)?(?: window\(.*)?(?: \w+=\S+)*:$',l)
            if m:
                a,b=val(m[2],env),val(m[3],env); c=max(b-a,0); out[2]+=1; env[m[1]]=a+max(c-1,0)/2; out[3]+=st[-1][1]*c; st.append((ind,st[-1][1]*c,st[-1][2])); continue
            t=st[-1][1]; out[1]+=t*ops_of(l)
            m=re.match(r'\s*(\S+) <- (\w+)\(\1, (.*)\) over',l)
            if m:
                if not re.fullmatch(r'acc\w*',m[3]) : out[0]+=t
            elif re.match(r'\s*[\w~]+\[.*?\] = ',l): out[0]+=t
            m=re.search(r'call (\w+)\[.*?\]\((.*)\)$',l)
            if m and m[1] in subs and depth<9:
                k=(m[0],tuple(env.get(v) for v in re.findall(r'\ba\d+\b',m[2])),t)
                if k in called: continue
                called.add(k); ps,sl=subs[m[1]]; walk(sl,{p:val(q,env) for p,q in zip(ps,m[2].split(', '))},t,depth+1,out,called)
        return out
    return walk(main,{},1.0,0,[0.0,0.0,0,0.0],set())
