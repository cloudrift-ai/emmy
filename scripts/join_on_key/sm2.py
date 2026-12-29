import json,collections,sys
R=[json.loads(l) for l in open(sys.argv[1] if len(sys.argv)>1 else 'meas.jsonl')]
print(len(R),collections.Counter(r.get('no','ok') for r in R).most_common(7))
for n in('vlw','vwl','lvw'):
    ok=[r for r in R if n in r]; print(n,len(ok),collections.Counter(r[n+'_no'] for r in R if n+'_no' in r).most_common(6),'capped',sum(r[n+'_capped'] for r in ok),'time',round(sum(r[n+'_s'] for r in R if n+'_s' in r)),sorted((r.get(n+'_s',0),r['at']) for r in R)[-4:],'ways>1',sum(r[n+'_ways']>1 for r in ok))
near=lambda a,b,t=.02:abs(a-b)<=t*max(a,b,1)
def cmp(name,a,b,sel):
    out=[]
    for j,x in enumerate('VWL'):
        c=collections.Counter()
        for r in sel:
            p,q=a(r)[j],b(r)[j]; c['same' if (near(p,q) if j<2 else p==q) else 'less' if p<q else 'more']+=1
        big=sum(a(r)[j]>2*b(r)[j] for r in sel); out.append(f"{x}: less {c['less']} same {c['same']} more {c['more']} (over 2x {big})")
    print(name,len(sel),' | '.join(out))
A=[r for r in R if 'vlw' in r and not r['recur']]; B=[r for r in A if r['old']]
cmp('least against stored',lambda r:r['vlw_text'],lambda r:r['stored'],A)
cmp('least against old form',lambda r:r['vlw_text'],lambda r:r['old'],B)
cmp('greedy against old form',lambda r:r['greedy'],lambda r:r['old'],B)
cmp('least against greedy',lambda r:r['vlw_text'],lambda r:r['greedy'],A)
C=[r for r in A if 'vwl' in r and 'lvw' in r]
cmp('trips, work, loops against trips, loops, work (search)',lambda r:r['vwl'],lambda r:r['vlw'],C)
cmp('most shared against trips first (search)',lambda r:r['lvw'],lambda r:r['vlw'],C)
d=[r for r in C if r['lvw']!=r['vlw']]; print('kernels where most sharing costs',len(d),[(r['at'],round(r['lvw'][1]/r['vlw'][1],2),r['vlw'][2],r['lvw'][2]) for r in sorted(d,key=lambda r:-r['lvw'][1]/r['vlw'][1])[:14]])
d=[r for r in C if r['vwl']!=r['vlw']]; print('work first differs',len(d),[(r['at'],[round(x/y,3) for x,y in zip(r['vwl'],r['vlw'])]) for r in d[:12]])
bad=sorted(((r['vlw_text'][1]/r['old'][1],r['at'],r['vlw_text'],r['old']) for r in B if r['vlw_text'][1]>1.02*r['old'][1]),reverse=True); print('more work than old',len(bad)); [print(round(x[0],2),x[1],['%.3g'%y for y in x[2]],['%.3g'%y for y in x[3]]) for x in bad[:16]]
bad=sorted(((r['vlw_text'][0]/r['old'][0],r['at'],r['vlw_text'],r['old']) for r in B if r['vlw_text'][0]>1.02*r['old'][0]),reverse=True); print('more trips than old',len(bad)); [print(round(x[0],2),x[1],['%.3g'%y for y in x[2]],['%.3g'%y for y in x[3]]) for x in bad[:16]]
print('search V against text V off',[(r['at'],r['vlw'][0]/r['vlw_text'][0]) for r in A if not near(r['vlw'][0],r['vlw_text'][0])][:8], sum(not near(r['vlw'][0],r['vlw_text'][0]) for r in A))
