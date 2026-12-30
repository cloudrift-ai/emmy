"""Does the body written from the key compute the stored kernel's numbers? Both as one C++ program. An f32 value is a double with no rounding; a narrower type rounds,
and so does a store to a buffer of it. An operation on f16 values alone is one at f16. So a rounding that is lost or moved gives other numbers, on the same random inputs. Each buffer is told by a shape of its own, so a label of the key says which one it is."""
import json,re,sys,subprocess,os,collections,itertools,multiprocessing as mp
import write as W, least as M
SIZE=8
HEAD='''#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <string>
#include <unistd.h>
#define EDGE (CELLS<20?1:4)
#ifndef INPUT
#define INPUT 1.0
#endif
typedef long long L; typedef double D; static L out_of=0;
static inline D h(uint64_t b,uint64_t i){uint64_t x=(i+1)*0x9E3779B97F4A7C15ull^(b+7)*0xC2B2AE3D27D4EB4Full; x^=x>>29; x*=0xBF58476D1CE4E5B9ull; x^=x>>32; return ((D)(x&0xFFFFF)/524288.0-1.0)*INPUT;}
static inline D hi(uint64_t b,uint64_t i,L m){return floor((h(b,i)/INPUT+1)*0.5*m);}
static inline D where(D c,D a,D b){return c!=0?a:b;} static inline D maximum(D a,D b){return a>b?a:b;} static inline D minimum(D a,D b){return a<b?a:b;}
static inline D rsqrt(D a){return 1/sqrt(a);} static inline D sigmoid(D a){return 1/(1+exp(-a));} static inline D square(D a){return a*a;} static inline D relu(D a){return a>0?a:0;}
static const D inf=INFINITY;
static inline D rn(D a,int m,int lo,D top,bool sat){if(a==0||!std::isfinite(a))return a; int e; frexp(a,&e); e-=1; if(e<lo)e=lo; D u=ldexp(1.0,e-m); D r=nearbyint(a/u)*u; if(fabs(r)>top)return sat?copysign(top,a):copysign(INFINITY,a); return r;}
static inline D r_f16(D a){return rn(a,10,-14,65504,0);} static inline D r_bf16(D a){return rn(a,7,-126,3.3895313892515355e38,0);} static inline D r_f8e4m3(D a){return rn(a,3,-6,448,1);} static inline D r_f4e2m1(D a){return rn(a,1,0,6,1);}
static L CELLS=%s; static inline bool want(L i,L size){if(size<=CELLS||i<EDGE||i>=size-EDGE)return true; uint64_t x=(uint64_t)i*0x9E3779B97F4A7C15ull; x^=x>>31; x*=0xBF58476D1CE4E5B9ull; x^=x>>30; return x%(uint64_t)(size/CELLS)==0;}
static inline D same(D a){return a;} static inline D div_(D a,D b){return a/b;} static inline D shr(D a,D b){return (D)((L)a>>(L)b);} static inline D shl(D a,D b){return (D)((L)a<<(L)b);} static inline D bor(D a,D b){return (D)((L)a|(L)b);} static inline D bxor(D a,D b){return (D)((L)a^(L)b);} static inline D band(D a,D b){return (D)((L)a&(L)b);}
'''.replace('CELLS=%s','CELLS='+os.environ.get('CELLS','300'))
def rd(t,e): return f'r_{t}({e})' if t in('f16','bf16','f8e4m3','f4e2m1') else e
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
    ty_={}; ret={}
    for l in lines:   # the names of a body are typed one block at a time, below
        pass
    def kind(e,forced=None):
        "The type of an expression: what an operation on these operands is computed at."
        if forced: return forced
        e=re.sub(r'\[[^\[\]]*\]','',e); ts=[ty_.get(x) for x in re.findall(r'[A-Za-z_][\w.]*',e) if x in ty_ or re.match(r'(v|in|acc)\d',x)]; ts=[t for t in ts if t not in('int','bool','lit')]
        if re.search(r' (<=?|>=?|==|!=) ',e) and not e.startswith('where('): return 'bool'
        if not ts: return 'lit'
        if set(ts)=={'f16'} and re.search(r'(?:^|[(,+-] ?)(\w+) \* \1\b|\bpow\(',e): return 'f32'   # a square or a power that states no type: `types::assigned`
        if len(set(ts))==1 and (ts[0]=='f16' or not re.search(r' [-+*/] |^\w+\(',e) or re.match(r'(where|maximum|minimum|abs)\(',e)): return ts[0]
        return 'f32'
    funs=[]; cur=[]; names=set(); lets=set(); head=None; blocks=[]
    def close():
        nonlocal cur,names,lets,head
        if head is None and not cur: return
        decl=''.join(f' D {v}=0;' for v in sorted(names-lets))+''.join(f' L {v}=0;' for v in sorted(lets)); blocks.append((head,decl,cur)); cur=[]; names=set(); lets=set(); head=None
    i=0; stack=[]; scope=[]
    def pop(ind):
        while stack and stack[-1]>=ind: cur.append('}'); stack.pop()
    while i<len(lines):
        l=lines[i]; ind=len(l)-len(l.lstrip()); s=l.strip(); i+=1; pop(ind)
        m=re.match(r'sub (\w+)\((.*?)\) -> (\w+)(?: seed (\S+?)(?:\[.*\])?)?:$',s)
        if m:
            ret.update({head[0]:ty_.get(head[2])} if head else {}); close(); ty_.clear(); ps=[p.split(' in ')[0].strip() for p in m[2].split(', ') if p.strip()]; head=(m[1],ps,m[3],m[4]); continue
        if ind==0 and head is not None: ret[head[0]]=ty_.get(head[2]); close(); ty_.clear()
        s=re.sub(r'(?: of [^\s:]+)?(?: window\(.*\))?:$',':',s) if s.startswith('for ') else s; m=re.match(r'for (\w+) in (.+?)\.\.(.+):$',s)
        if m:
            v,a,b=m.groups(); b=re.sub(r'~\d+$','',b)
            for j in range(i,len(lines)):
                if len(lines[j])-len(lines[j].lstrip())<=ind: break
                u=re.match(r'\s*(\w+) <- (\w+)\(.* over (.*)$',lines[j])
                if u and v in re.split(r', ?',u[3]) and re.split(r', ?',u[3])[0]==v: names.add(u[1]); cur.append(f'{u[1]}={dict(add="0",maximum="-1e30",minimum="1e30")[u[2]]};')
            cur.append(f'for(L {v}={ex(a)};{v}<{ex(b)};{v}++){{'); stack.append(ind); scope[:]=[(d,x) for d,x in scope if d<ind]+[(ind,v)]
            j=i
            while j<len(lines) and len(lines[j])-len(lines[j].lstrip())>ind: j+=1
            blk=lines[i:j]; kid=len(blk[0])-len(blk[0].lstrip()) if blk else 0; st=[(len(x)-len(x.lstrip()),re.match(r'\s*([\w~.]+)\[(.*)\] = ',x)) for x in blk if not re.match(r'\s*let ',x)]; st=[(d,q) for d,q in st if q and q[1] in buf]
            inside={x for _,x in scope}; over={x for y in blk for u in [re.match(r'\s*\w+ <- .* over (.*)$',y)] if u for x in re.split(r', ?',u[1])}
            if st and all(d==kid for d,_ in st) and not over&inside and all(set(re.findall(r'[A-Za-z_]\w*',q[2]))<=inside|set(sizes)|{'int'} for _,q in st):
                n_=lambda b:'*'.join(['1LL']+[str(z) for z in buf[b][1]]); cur.append('if(!('+'||'.join(f'want({flat(q[1],q[2])},{n_(q[1])})' for _,q in st)+'))continue;')
            continue
        m=re.match(r'if (.*):$',s)
        if m: cur.append(f'if({ex(m[1])}){{'); stack.append(ind); continue
        m=re.match(r'(\w+) <- (\w+)\((\w+), (.*)\) over',s)
        if m: ty_[m[1]]='f32'; names.add(m[1]); cur.append(f'{m[1]}={dict(add=f"{m[3]}+({ex(m[4])})",maximum=f"maximum({m[3]},{ex(m[4])})",minimum=f"minimum({m[3]},{ex(m[4])})")[m[2]]};'); continue
        m=re.match(r'([\w~.]+)\[(.*)\] = (.*)$',s)
        if m and m[1] in buf and not s.startswith('let '): cur.append(f'put{buf[m[1]][0]}{tag}({flat(m[1],m[2])},{rd(buf[m[1]][2],ex(m[3]))});'); continue
        m=re.match(r'(let )?(?:(\w+) )?(\w+) = (.*)$',s)
        if not m: raise ValueError(s)
        let,ty,v,e=m.groups(); raw=e; t_=None
        if e=='select:':
            arms=[]
            while i<len(lines) and ' when ' in lines[i] and len(lines[i])-len(lines[i].lstrip())>ind: arms.append(lines[i].strip().split(' when ')); i+=1
            t_=kind('where('+', '.join(a for a,_ in arms)+')'); e='0'
            for a,c in reversed(arms): e=a if c=='true' else f'({ex(c)})?({ex(a)}):({e})'
        elif e.startswith('load '):
            u=re.match(r'load ([\w~.]+)\[(.*)\]$',e); t_=buf[u[1]][2]; e=load(u[1],u[2])
        elif e.startswith('recur('): t_='f32'; e=f'{stands[head[0]]}{tag}({ex(e[6:-1])})'
        elif e.startswith('call '):
            u=re.match(r'call (\w+)\[.*?\]\((.*)\)$',e); t_=ret.get(u[1]) or 'f32'; e=f'{u[1]}{tag}({ex(u[2])})'
        else:
            u=re.match(r'(\w+) (>>|&|\||\^|<<) (\w+)$',e)
            if u: e=f'{ {">>":"shr","&":"band","|":"bor","^":"bxor","<<":"shl"}[u[2]]}({u[1]},{u[3]})'
            e=re.sub(r'\bdivide_rn_f32\(','div_(',e); e=re.sub(r'\bbitwise_and\(','band(',re.sub(r'\bbitwise_or\(','bor(',re.sub(r'\bbitwise_xor\(','bxor(',e))); e=re.sub(r'\b(from_f8e4m3|to_f8e4m3|to_f4e2m1)\(','same(',e); e=re.sub(r'\babs\(','fabs(',ex(e))
        if raw.startswith('to_f8e4m3('): t_='f8e4m3'
        if raw.startswith('to_f4e2m1('): t_='f4e2m1'
        if raw.startswith('from_'): t_='f32'
        t=ty or t_ or kind(raw); ty_[v]='int' if t in('i32','i64','i8','u8','i16','u16','u32','f4e2m1x2') else t; e=rd(t,e)
        if ty in('i32','i64','i8','u8','i16','u16','u32'): e=f'trunc((D)({e}))'
        if ty=='bool': e=f'(({e})!=0)'
        (lets if let and ty in('i32','i64') else names).add(v); names.add(v); cur.append(f'{v}={e};')
    pop(0)
    if head is not None: ret[head[0]]=ty_.get(head[2])
    close(); r=[]
    for hd,decl,b in blocks:
        if hd and hd[3]:
            seed=hd[3] if not re.match(r'[A-Za-z_]',hd[3]) else f'{hd[3]}{tag}({",".join(hd[1][1:])})'; key='+'.join(f'((uint64_t){p})*{c}ull' for p,c in zip(hd[1],(1,1<<14,1<<27,1<<40,1<<53)))
            r.append(f'static D {hd[0]}{tag}({",".join("L "+p for p in hd[1])}){{if({hd[1][0]}<0)return {seed}; static std::unordered_map<uint64_t,D> held; uint64_t key={key}; auto at=held.find(key); if(at!=held.end())return at->second;{decl}\n'+'\n'.join(b)+f'\nreturn held[key]={hd[2]};}}')
        elif hd and any('for(' in x for x in b) and len(hd[1])<5 and all(p for p in hd[1]):
            key='+'.join(['0ull']+[f'((uint64_t){p}+1)*{c}ull' for p,c in zip(hd[1],(1,1<<16,1<<32,1<<48))]); r.append(f'static D {hd[0]}{tag}({",".join("L "+p for p in hd[1])}){{static std::unordered_map<uint64_t,D> held; uint64_t key={key}; auto at=held.find(key); if(at!=held.end())return at->second;{decl}\n'+'\n'.join(b)+f'\nreturn held[key]={hd[2]};}}')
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
    deep={}
    def steps(n):
        "Whether a subroutine reads a step before, itself or through one that it calls: it then belongs to the recurrence it is called from."
        if n not in deep: deep[n]=False; deep[n]=any('recur(' in l for l in subs[n]) or any(steps(m[1]) for l in subs[n] for m in [re.search(r'= call (\w+)\[',l)] if m and m[1] not in seeds)
        return deep[n]
    def put(ls,by,rec=None):
        r=[]
        for l in ls:
            m=re.search(r'= load ([\w~.`]+)\[',l)
            if m: l=l[:m.start(1)]+by.get(m[1],m[1])+l[m.end(1):]
            m=re.search(r'= call (\w+)\[(.*?)\]\(',l)
            if m:
                real=tuple(by.get(b,b) for b in lst(m[2])); l=l[:m.start(1)]+inst(m[1],real,rec)+'['+', '.join(real)+l[m.end(2):]
            r.append(l)
        return r
    def inst(n,real,rec=None):
        of=rec if n not in seeds and steps(n) else None
        if (n,real,of) not in made:
            assert len(real)==len(formal[n]),n
            made[n,real,of]=f'{n}_{len(made)}'; name=made[n,real,of]; b=put(subs[n],dict(zip(formal[n],real)),name if n in seeds else of); b[0]=b[0].replace('sub '+n,'sub '+name,1)
            if n in seeds:
                by=dict(zip(formal[n],real)); q,bs=seeds[n]; b[0]=b[0].replace(f' seed {q}[',f' seed {inst(q,tuple(by[x] for x in bs))}[')
            out.extend(b)
        return made[n,real,of]
    m=put(main,{}); return '\n'.join(out+m)+'\n'
OPT=os.environ.get('OPT','-O1')
def pch():
    import hashlib
    h='cc/head_'+hashlib.md5((OPT+HEAD).encode()).hexdigest()[:10]
    if not os.path.exists(h+'.pch'):
        q=f'{h}.{os.getpid()}'; open(q+'.hpp','w').write(HEAD); subprocess.run(['clang++',OPT,'-w','-ffp-contract=off','-x','c++-header',q+'.hpp','-o',q+'.pch'],check=True); os.replace(q+'.pch',h+'.pch')
    return h+'.pch'
def built(f):
    try: return subprocess.run(['clang++',OPT,'-w','-ffp-contract=off','-include-pch',pch(),'-o',f,f+'.cc'],capture_output=True,text=True,timeout=int(os.environ.get('CC','20')))
    except subprocess.TimeoutExpired: return subprocess.CompletedProcess([],1,'','error: over 20 seconds')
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
    sz={x for x in sz if not re.fullmatch(r'[ap]\d+',x)}; sz2|=sz; sz-={'minimum','maximum'}; sz2-={'minimum','maximum'}
    g=[]; tail=[]
    for n,(j,sh,ty,o) in b1.items():
        size=1
        for z in sh: size*=z
        first=f'(116+hi({j},i,10))' if ty=='u8' and 'scale' in n else f'hi({j},i,{256 if ty in("u8","f4e2m1x2") else 3})' if ty in INT else rd(ty,f'h({j},i)')
        if o:
            g.append(f'static std::unordered_map<L,D> A{j}a,A{j}b; static inline D at{j}(L i){{return (i<0||i>={size})?(out_of++,0):{first};}}'); 
            for s in 'ab': g.append(f'static inline void put{j}{s}(L i,D v){{if(i<0||i>={size})out_of++;else if(want(i,{size}))A{j}{s}[i]=v;}}')
            tail.append(f'for(auto&q:A{j}a){{L i=q.first; D a=q.second; all++; auto w=A{j}b.find(i); if(w==A{j}b.end()){{if(!bad++)printf("first {n[:30]} %lld not_written ",i);continue;}} D b=w->second; if(std::isnan(a)&&std::isnan(b)||a==b){{nan+=!std::isfinite(a);continue;}}if(!(fabs(a-b)<=1e-7*(fabs(a)+fabs(b))+1e-9)){{if(!bad++)printf("first {n[:30]} %lld %.12g %.12g ",i,a,b);}}}} for(auto&q:A{j}b)if(!A{j}a.count(q.first)&&!bad++)printf("first {n[:30]} %lld written_only_new ",q.first);')
        else: g.append(f'static inline D at{j}(L i){{return (i<0||i>={size})?(out_of++,0):{first};}}')
    if any(re.search(r'load `?'+re.escape(o)+r'`?\[',k['body']) for o in outs): return i,'reads what it stores',''
    try: g+=[code(own(k['body']),b1,'a',sz),code(body,b2,'b',sz2)]
    except Exception as e: return i,'not translated',repr(e)[:80]
    pre=[]; post=[x for x in tail if x.startswith('for')]
    g.append(f'int main(){{alarm({int(cap)+1});'+('CELLS=1LL<<60;' if re.search(r'^\s*if .*:$',k['body'],re.M) else '')+'L all=0,bad=0,nan=0,never=0;'+''.join(pre)+'maina();mainb();'+'\n'.join(post)+'printf("%lld %lld %lld %lld %lld\\n",all,bad,nan,never,out_of);}')
    open(f+'.cc','w').write('\n'.join(g)); p=built(f)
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
