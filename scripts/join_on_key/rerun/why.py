"""why.py CHECKOUT FOLDER kernels... : writes each kernel again, and where its key does not come back prints the innermost lines of the two texts that differ, by content and not by number. S is the stored text, W the written one."""
import rerun,re,os,sys,json

def deep(t):
    "Each line with its operands' digests in place of their names; the depth tells the innermost difference."
    D={}; out=[]
    for l in t.split('\n'):
        m=re.match(r'(v\d+) = (.*)$',l); e=m[2] if m else l; ops=re.findall(r'\bv\d+\b',e); d=1+max([D[o][1] for o in ops if o in D],default=0)
        c=' '.join(sorted('*'.join(sorted(z.split('*'))) for z in re.split(r'[ ,;()\[\]]+',re.sub(r'\bv\d+\b',lambda q:D.get(q[0],('?',0))[0],e.replace('()',''))))); h=rerun.digest(c)[:6]
        if m: D[m[1]]=(h,d)
        out.append((h,d,l))
    return out
if __name__=='__main__':
    os.environ['RERUN']=json.dumps(dict(checkout=os.path.abspath(sys.argv[1]),golden='',folder=os.path.abspath(sys.argv[2]))); rerun.ready(); A={r['at']:r for r in rerun.lines('keys.jsonl')}
    for i in map(int,sys.argv[3:]):
        a=A[i]['text']; r=rerun.written((i,a,None)); print(i,r.get('how'),r.get('back'),r.get('no',''))
        if r.get('back')!='another key': continue
        k=rerun.key(dict(body=r['body'],buffers=rerun.types(a))); back={'b%s'%l:n for n,l in k['labels'].items() if l is not None}
        x,y=deep(a),deep(re.sub(r'\bb\d+\b',lambda q:back.get(q[0],q[0]),k['text'])); X={h for h,_,_ in x}; Y={h for h,_,_ in y}
        for name,p in(('S',[z for z in x if z[0] not in Y]),('W',[z for z in y if z[0] not in X])):
            print(' ',name,len(p),'lines'); [print('   ',l[:220]) for h,d,l in sorted(p,key=lambda z:z[1])[:6]]
