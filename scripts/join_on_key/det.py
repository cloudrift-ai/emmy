import json,hashlib,sys,write as W,least as M
T=json.load(open('stored-texts.json')); h=hashlib.sha256(); n=0
for i in range(0,1642,9):
    if 'text' not in T[i] or len(T[i]['text'])>9000: continue
    try: h.update(W.write(T[i]['text'],M.Least((0,2,1))).text().encode()); n+=1
    except (W.No,M.Over): pass
print(n,h.hexdigest()[:16])
