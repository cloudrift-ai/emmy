import json,collections
R={r['at']:r for r in map(json.loads,open('fewest.jsonl'))}; M={r['at']:r for r in map(json.loads,open('meas3.jsonl'))}; B={int(k):v for k,v in json.load(open('bounds.json')).items()}
ok={i:r for i,r in R.items() if all(isinstance(r[k],list) for k in('first','plain','sunk'))}; print(len(R),'all three',len(ok),collections.Counter((k,str(r[k])[:12]) for r in R.values() for k in('first','plain','sunk') if not isinstance(r[k],list)))
print('plain loops = lvw',sum(r['plain'][0]==M[i]['lvw'][2] for i,r in ok.items() if 'lvw' in M[i]))
print('fewest by loops alone: many',sum(r['first'][2]>1 for r in ok.values()),'with trips after',sum(r['plain'][2]>1 for r in ok.values()))
x=[(r['first'][1]/r['plain'][1],i) for i,r in ok.items() if r['first'][1]>1.001*r['plain'][1]]; print('loops alone takes more trips than loops, trips',len(x),sorted(x)[-4:],sorted(x)[:3])
s=[(r['plain'][0]-r['sunk'][0],r['sunk'][1]/r['plain'][1],i) for i,r in ok.items() if r['sunk'][0]<r['plain'][0]]; print('sinking saves a loop',len(s),collections.Counter(a for a,_,_ in s),sorted(b for _,b,_ in s)[len(s)//2] if s else '',sorted(s,key=lambda q:-q[1])[:3],sorted(s,key=lambda q:len(M[q[2]]['body']))[:4])
v=[i for i,r in ok.items() if 'vlw' in M[i] and M[i]['vlw'][2]>r['plain'][0]]; print('fewest loops below trips first',len(v))
gr=[i for i,r in ok.items() if M[i]['greedy'] and M[i]['greedy'][2]>r['plain'][0]]; print('greedy has more loops than the fewest',len(gr),'against sunk',sum(M[i]['greedy'][2]>r['sunk'][0] for i,r in ok.items() if M[i]['greedy']))
t=sorted(r['sunk'][4] for r in ok.values()); print('time',t[len(t)//2],t[int(.95*len(t))],t[-1],'sum',sum(t)); t=sorted(r['plain'][4] for r in ok.values()); print('time plain',t[len(t)//2],t[int(.95*len(t))],t[-1])
print('capped',sum(r['sunk'][3] for r in ok.values()),sum(r['plain'][3] for r in ok.values()))
