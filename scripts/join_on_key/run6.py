"""Does the body written from the key compute the stored kernel's numbers? Both as one C++ program, every value a double with no rounding
between, on the same random inputs. Each buffer is told by a shape of its own, so a label of the key says which one it is."""
import json,re,sys,subprocess,os,collections,itertools,multiprocessing as mp
import write as W, least as M
SIZE=8
HEAD='''#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <string>
typedef long long L; typedef double D; static L out_of=0;
static inline D h(uint64_t b,uint64_t i){uint64_t x=(i+1)*0x9E3779B97F4A7C15ull^(b+7)*0xC2B2AE3D27D4EB4Full; x^=x>>29; x*=0xBF58476D1CE4E5B9ull; x^=x>>32; return (D)(x&0xFFFFF)/524288.0-1.0;}
static inline D hi(uint64_t b,uint64_t i,L m){return floor((h(b,i)+1)*0.5*m);}
static inline D where(D c,D a,D b){return c!=0?a:b;} static inline D maximum(D a,D b){return a>b?a:b;} static inline D minimum(D a,D b){return a<b?a:b;}
static inline D rsqrt(D a){return 1/sqrt(a);} static inline D sigmoid(D a){return 1/(1+exp(-a));} static inline D square(D a){return a*a;} static inline D relu(D a){return a>0?a:0;}
static inline D same(D a){return a;} static inline D div_(D a,D b){return a/b;} static inline D shr(D a,D b){return (D)((L)a>>(L)b);} static inline D shl(D a,D b){return (D)((L)a<<(L)b);} static inline D bor(D a,D b){return (D)((L)a|(L)b);} static inline D bxor(D a,D b){return (D)((L)a^(L)b);} static inline D band(D a,D b){return (D)((L)a&(L)b);}
'''
def code(body,buf,name,sizes):
    "The C++ of a body. `buf` gives each buffer its number, its shape and its type."
    lines=[l for l in body.rstrip().split('\n') if l.strip()]; out=[]; tag=name
    calls=collections.defaultdict(set); seeded=set(); at=None; stands={}
    for l in lines:
        m=re.match(r'sub (\w+)\(',l)
        if m: at=m[1]; seeded|={at} if ' seed ' in l else set()
        elif not l.startswith(' '): at=None
        m=re.search(r'= call (\w+)\[',l)
        if m and at: calls[at].add(m[1])
    def under(rec,n):
        stands[n]=rec
        for c in calls[n]:
            if c not in seeded: under(rec,c)
    for x in seeded: under(x,x)
    for q in re.findall(r'`[^`]+`',body): lines=[l.replace(q,q.strip('`')) for l in lines]
    def ex(e):
        e=re.sub(r'(?<![\w.])(\d{16,})(?![\w.])',r'\1.0',e).replace('(int)','(L)')
        for s in sorted(sizes,key=len,reverse=True): e=re.sub(r'(?<![\w])'+re.escape(s)+r'(?![\w])',str(SIZE),e)
        return e
    def flat(b,ix):
        parts=[]; d=0; cur=''
        for ch in ix:
            if ch in '([': d+=1
            if ch in ')]': d-=1
            if ch==',' and not d: parts.append(cur); cur=''
            else: cur+=ch
        if cur.strip(): parts.append(cur)
        sh=buf[b][1]; f='0'
        for p,n in zip(parts,sh): f=f'(({f})*{n}+(L)({ex(p)}))'
        return f
    def load(b,ix):
        n,sh,ty,arr=buf[b]; f=flat(b,ix)
        return f'at{n}({f})'
    funs=[]; cur=[]; names=set(); lets=set(); head=None; blocks=[]
    def close():
        nonlocal cur,names,lets,head
        if head is None and not cur: return
        decl=''.join(f' D {v}=0;' for v in sorted(names-lets))+''.join(f' L {v}=0;' for v in sorted(lets)); blocks.append((head,decl,cur)); cur=[]; names=set(); lets=set(); head=None
    i=0; stack=[]
    def pop(ind):
        while stack and stack[-1]>=ind: cur.append('}'); stack.pop()
    while i<len(lines):
        l=lines[i]; ind=len(l)-len(l.lstrip()); s=l.strip(); i+=1; pop(ind)
        m=re.match(r'sub (\w+)\((.*?)\) -> (\w+)(?: seed (\S+?)(?:\[.*\])?)?:$',s)
        if m:
            close(); ps=[p.split(' in ')[0].strip() for p in m[2].split(', ') if p.strip()]; head=(m[1],ps,m[3],m[4]); continue
        if ind==0 and head is not None: close()
        s=re.sub(r'( of \S+)? window\(.*\):$',':',s); m=re.match(r'for (\w+) in (.+?)\.\.(.+):$',s)
        if m:
            v,a,b=m.groups(); b=re.sub(r'~\d+$','',b)
            for j in range(i,len(lines)):
                if len(lines[j])-len(lines[j].lstrip())<=ind: break
                u=re.match(r'\s*(\w+) <- (\w+)\(.* over (.*)$',lines[j])
                if u and v in re.split(r', ?',u[3]) and re.split(r', ?',u[3])[0]==v: names.add(u[1]); cur.append(f'{u[1]}={dict(add="0",maximum="-1e30",minimum="1e30")[u[2]]};')
            cur.append(f'for(L {v}={ex(a)};{v}<{ex(b)};{v}++){{'); stack.append(ind); continue
        m=re.match(r'if (.*):$',s)
        if m: cur.append(f'if({ex(m[1])}){{'); stack.append(ind); continue
        m=re.match(r'(\w+) <- (\w+)\((\w+), (.*)\) over',s)
        if m: names.add(m[1]); cur.append(f'{m[1]}={dict(add=f"{m[3]}+({ex(m[4])})",maximum=f"maximum({m[3]},{ex(m[4])})",minimum=f"minimum({m[3]},{ex(m[4])})")[m[2]]};'); continue
        m=re.match(r'([\w~.]+)\[(.*)\] = (.*)$',s)
        if m and m[1] in buf and not s.startswith('let '): cur.append(f'put{buf[m[1]][0]}{tag}({flat(m[1],m[2])},{ex(m[3])});'); continue
        m=re.match(r'(let )?(?:(\w+) )?(\w+) = (.*)$',s)
        if not m: raise ValueError(s)
        let,ty,v,e=m.groups()
        if e=='select:':
            arms=[]
            while i<len(lines) and ' when ' in lines[i] and len(lines[i])-len(lines[i].lstrip())>ind: arms.append(lines[i].strip().split(' when ')); i+=1
            e='0'
            for a,c in reversed(arms): e=a if c=='true' else f'({ex(c)})?({ex(a)}):({e})'
        elif e.startswith('load '):
            u=re.match(r'load ([\w~.]+)\[(.*)\]$',e); e=load(u[1],u[2])
        elif e.startswith('recur('): e=f'{stands[head[0]]}{tag}({ex(e[6:-1])})'
        elif e.startswith('call '):
            u=re.match(r'call (\w+)\[.*?\]\((.*)\)$',e); e=f'{u[1]}{tag}({ex(u[2])})'
        else:
            u=re.match(r'(\w+) (>>|&|\||\^|<<) (\w+)$',e)
            if u: e=f'{ {">>":"shr","&":"band","|":"bor","^":"bxor","<<":"shl"}[u[2]]}({u[1]},{u[3]})'
            e=re.sub(r'\bdivide_rn_f32\(','div_(',e); e=re.sub(r'\bbitwise_and\(','band(',re.sub(r'\bbitwise_or\(','bor(',re.sub(r'\bbitwise_xor\(','bxor(',e))); e=re.sub(r'\b(from_f8e4m3|to_f8e4m3|to_f4e2m1)\(','same(',e); e=re.sub(r'\babs\(','fabs(',ex(e))
        if ty in('i32','i64','i8','u8','i16','u16','u32'): e=f'trunc((D)({e}))'
        if ty=='bool': e=f'(({e})!=0)'
        (lets if let and ty in('i32','i64') else names).add(v); names.add(v); cur.append(f'{v}={e};')
    pop(0); close(); r=[]
    for hd,decl,b in blocks:
        if hd and hd[3]:
            seed=hd[3] if not re.match(r'[A-Za-z_]',hd[3]) else f'{hd[3]}{tag}({",".join(hd[1][1:])})'; key='+'.join(f'((uint64_t){p})*{c}ull' for p,c in zip(hd[1],(1,1<<14,1<<27,1<<40,1<<53)))
            r.append(f'static D {hd[0]}{tag}({",".join("L "+p for p in hd[1])}){{if({hd[1][0]}<0)return {seed}; static std::unordered_map<uint64_t,D> held; uint64_t key={key}; auto at=held.find(key); if(at!=held.end())return at->second;{decl}\n'+'\n'.join(b)+f'\nreturn held[key]={hd[2]};}}')
        elif hd: r.append(f'static D {hd[0]}{tag}({",".join("L "+p for p in hd[1])}){{{decl}\n'+'\n'.join(b)+f'\nreturn {hd[2]};}}')
        else: r.append(f'static void main{tag}(){{{decl}\n'+'\n'.join(b)+'\n}')
    order=[x for x in r if x.startswith('static D')]; mainf=[x for x in r if x.startswith('static void')]
    protos=[x.split('{')[0]+';' for x in order]
    return '\n'.join(protos+order+mainf)
def own(body):
    "The body with a subroutine for each list of buffers it is called with: a call gives them in the order in which the subroutine meets its own."
    subs={}; main=[]; cur=main
    for l in body.rstrip().split('\n'):
        m=re.match(r'sub (\w+)\(',l)
        if m: cur=subs[m[1]]=[]
        elif l and not l.startswith(' '): cur=main
        cur.append(l)
    lst=lambda x:[y.strip() for y in x.split(',') if y.strip()]
    def met(ls):
        r=[]
        for l in ls:
            m=re.search(r'= load ([\w~.`]+)\[',l) or re.search(r'= call \w+\[(.*?)\]\(',l)
            for b in (lst(m[1]) if m else []):
                if b not in r: r.append(b)
        return r
    formal={n:met(ls) for n,ls in subs.items()}; made={}; out=[]; seeds={}
    for n,ls in subs.items():
        m=re.search(r' seed (\w+)\[(.*?)\]:$',ls[0])
        if m: seeds[n]=(m[1],lst(m[2])); formal[n]+=[b for b in lst(m[2]) if b not in formal[n]]
    def put(ls,by):
        r=[]
        for l in ls:
            m=re.search(r'= load ([\w~.`]+)\[',l)
            if m: l=l[:m.start(1)]+by.get(m[1],m[1])+l[m.end(1):]
            m=re.search(r'= call (\w+)\[(.*?)\]\(',l)
            if m:
                real=tuple(by.get(b,b) for b in lst(m[2])); l=l[:m.start(1)]+inst(m[1],real)+'['+', '.join(real)+l[m.end(2):]
            r.append(l)
        return r
    def inst(n,real):
        if (n,real) not in made:
            assert len(real)==len(formal[n]),n
            made[n,real]=f'{n}_{len(made)}'; name=made[n,real]; b=put(subs[n],dict(zip(formal[n],real))); b[0]=b[0].replace('sub '+n,'sub '+name,1)
            if n in seeds:
                by=dict(zip(formal[n],real)); q,bs=seeds[n]; b[0]=b[0].replace(f' seed {q}[',f' seed {inst(q,tuple(by[x] for x in bs))}[')
            out.extend(b)
        return made[n,real]
    m=put(main,{}); return '\n'.join(out+m)+'\n'
INT={'i64','i32','u8','f4e2m1x2'}
def go(a):
    i,k,body,labels,cap=a; f=f'cc/n{i}'
    names=list(k['buffers']); shapes={n:[SIZE if not isinstance(z,int) else z for z in k['shapes'][n]] for n in names}
    outs=set(re.findall(r'^\s*`?([\w~.]+)`?\[.*?\] = ',k['body'],re.M)); lab={}
    for n,l in labels.items():
        if l is not None: lab[f'b{l}']=n
    b1={n:(j,shapes[n],k['buffers'][n],n in outs) for j,n in enumerate(names)}; b2={b:b1[n] for b,n in lab.items()}
    if any(len(shapes[n])==0 for n in names): pass
    sz=set(re.findall(r'\b(?:\.\.|in \d+\.\.)([A-Za-z_]\w*)',k['body']))|{z for n in names for z in k['shapes'][n] if isinstance(z,str)}|set(re.findall(r'\b(n_pages1?|num_tokens|cache_tokens)\b',k['body'])); sz|={z['sym'] for n in names for z in k['shapes'][n] if isinstance(z,dict)}|set(re.findall(r'\bn_\w+\b',k['body']))-set(names); sz2=set(re.findall(r'\bN\d+\b',body))
    sz-={'minimum','maximum'}; sz2-={'minimum','maximum'}
    g=[HEAD]; tail=[]
    for n,(j,sh,ty,o) in b1.items():
        size=1
        for z in sh: size*=z
        first=f'hi({j},i,{256 if ty in("u8","f4e2m1x2") else 3})' if ty in INT else f'h({j},i)'
        if o:
            if size>6e7: return i,'too large',''
            g.append(f'static std::vector<D> A{j}a,A{j}b; static bool side{j}=0; static inline D at{j}(L i){{return (i<0||i>={size})?(out_of++,0):{first};}}'); 
            for s in 'ab': g.append(f'static inline void put{j}{s}(L i,D v){{if(i<0||i>={size})out_of++;else A{j}{s}[i]=v;}}')
            tail.append(f'for(L i=0;i<{size};i++){{D a=A{j}a[i],b=A{j}b[i];all++;if(a==-7e77&&b==-7e77){{never++;continue;}}if(std::isnan(a)&&std::isnan(b)||a==b){{nan+=!std::isfinite(a);continue;}}if(!(fabs(a-b)<=1e-7*(fabs(a)+fabs(b))+1e-9)){{if(!bad++)printf("first {n[:30]} %lld %.12g %.12g ",i,a,b);}}}}')
            tail.insert(0,f'A{j}a.assign({size},-7e77);A{j}b.assign({size},-7e77);')
        else: g.append(f'static inline D at{j}(L i){{return (i<0||i>={size})?(out_of++,0):{first};}}')
    if any(re.search(r'load `?'+re.escape(o)+r'`?\[',k['body']) for o in outs): return i,'reads what it stores',''
    try: g+=[code(own(k['body']),b1,'a',sz),code(body,b2,'b',sz2)]
    except Exception as e: return i,'not translated',repr(e)[:80]
    pre=[x for x in tail if x.startswith('A')]; post=[x for x in tail if x.startswith('for')]
    g.append('int main(){L all=0,bad=0,nan=0,never=0;'+''.join(pre)+'maina();mainb();'+'\n'.join(post)+'printf("%lld %lld %lld %lld %lld\\n",all,bad,nan,never,out_of);}')
    open(f+'.cc','w').write('\n'.join(g)); p=subprocess.run(['clang++','-O2','-w','-ffp-contract=off','-o',f,f+'.cc'],capture_output=True,text=True)
    if p.returncode: return i,'not compiled',next((l for l in p.stderr.split('\n') if 'error' in l),'')[-120:]
    try: r=subprocess.run([f],capture_output=True,text=True,timeout=cap).stdout.split()
    except subprocess.TimeoutExpired: return i,'too long',''
    finally: os.remove(f)
    if len(r)<5: return i,'crashed',''
    al,bad,nan,never,oo=map(int,r[-5:])
    if bad: return i,'OTHER NUMBERS',' '.join(r)
    os.remove(f+'.cc')
    return i,'the same numbers'+(', most not finite' if nan*2>al-never else ''),f'{al} {oo}'
if __name__=='__main__':
    # run6.py FULL KEYS seconds limit [ids]
    K=[json.loads(l) for l in open('kernels.jsonl')]; R={r['at']:r for r in json.load(open(sys.argv[1])) if 'body' in r}; A=json.load(open(sys.argv[2])); cap=float(sys.argv[3]); limit=float(sys.argv[4])
    old={r['at']:r for r in map(json.loads,open('meas4.jsonl'))}; from cost import cost
    ids=[i for i in R if 'pad(' not in K[i]['body']]; big=lambda i:max([R[i]['cost'][1]]+[old[i]['stored'][1]] if i in old and 'stored' in old[i] else [R[i]['cost'][1]]); cheap=[i for i in ids if big(i)<limit or 'recur(' in K[i]['body']] if len(sys.argv)<6 else [int(x) for x in sys.argv[5:]]; print('written',len(R),'cheap enough',len(cheap),flush=True)
    with mp.Pool(int(os.environ.get("JOBS","6"))) as p: Z=list(p.imap_unordered(go,[(i,K[i],R[i]['body'],A[i]['labels'],cap) for i in cheap]))
    c=collections.Counter((v,'recurrence' if 'recur(' in K[i]['body'] else 'carried' if 'carried' in A[i]['text'] else 'window' if 'window' in K[i]['body'] else 'plain','key back' if R[i]['back']=='SAME' else 'ANOTHER KEY') for i,v,_ in Z); ex=collections.defaultdict(list); [ex[v].append((i,w)) for i,v,w in sorted(Z)]
    for k,n in sorted(c.items()): print(n,k)
    for v in ex: print(v,ex[v][:6])
    json.dump(Z,open('run6.json','w'))
