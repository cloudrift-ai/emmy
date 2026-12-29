import json,glob,collections
R=[json.loads(l) for f in glob.glob(__import__('sys').argv[1]+'/many.*.jsonl') for l in open(f)]; C=collections.Counter
for cut in (True,False):
    q=[r for r in R if r['cut']==cut]; print('--- with a stored cut' if cut else '--- no stored cut',len(q)); print('errors',[(r['at'],s,r[s]['error'][:110]) for r in q for s in('stored','new') if 'error' in r[s]][:12])
    q=[r for r in q if 'error' not in r['stored'] and 'error' not in r['new']]
    print('same exact identity',sum(r['stored']['identity']==r['new']['identity'] for r in q),'of',len(q)); g=lambda r,s:r[s]['grid']
    print('grid',C('same' if g(r,'stored')==g(r,'new') else 'other order' if sorted(g(r,'stored'))==sorted(g(r,'new')) else 'other axes' for r in q))
    print('offers',C('same' if r['stored']['offers']==r['new']['offers'] else 'same keys, other values' if r['stored']['offers'].keys()==r['new']['offers'].keys() else 'other keys' for r in q))
    def takes(o,k): return all(a in o and (b in o[a] or b=='') or b=='' for a,b in k.items() if a.split('@')[0] in('WORK','TILE','REDUCE','STAGE','RASTER'))
    print('rows of the whole kernel',sum(len(r['rows']) for r in q),'still offered: stored',sum(takes(r['stored']['offers'],k) for r in q for k in r['rows']),'new',sum(takes(r['new']['offers'],k) for r in q for k in r['rows']))
    print('per cell work, new over stored',C('same' if .98<r['new']['percell']/max(r['stored']['percell'],1)<1.02 else 'less' if r['new']['percell']<r['stored']['percell'] else 'more to 2x' if r['new']['percell']<2*r['stored']['percell'] else 'over 2x' for r in q))
    print('golden pieces by key (stored, new)',C((a[0],b[0]) for r in q for a,b in zip(r['stored']['routes'],r['new']['routes'])))
    print('lost',[(r['at'],g(r,'stored'),g(r,'new')) for r in q for a,b in zip(r['stored']['routes'],r['new']['routes']) if a[0]=='all' and b[0]!='all'][:14])

    big=lambda o:any(k.startswith('TILE') and len(v)>1 for k,v in o.items()); tw=lambda o:any('twist' in k for k in o)
    print('a TILE choice: stored',sum(big(r['stored']['offers']) for r in q),'of them the new body too',sum(big(r['stored']['offers']) and big(r['new']['offers']) for r in q),'else after cuts',C(r['new'].get('tile_after') for r in q if big(r['stored']['offers']) and not big(r['new']['offers'])))
    print('  none',[r['at'] for r in q if big(r['stored']['offers']) and not big(r['new']['offers']) and not r['new'].get('tile_after')][:30])
    print('softmax or variance recipe: stored',sum(tw(r['stored']['offers']) for r in q),'new',sum(tw(r['new']['offers']) for r in q),'lost',[r['at'] for r in q if tw(r['stored']['offers']) and not tw(r['new']['offers'])][:20])
