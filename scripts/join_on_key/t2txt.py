import write as W
def txt(s,d=3):
    def nd(n):
        if n.k in W.OWN or n.k=='size': return OWNN.get(n.k,n.k)+str(n.a[0])
        if d<=0: return n.k+'..'
        return n.k+'('+', '.join(txt(x,d-1) if isinstance(x,W.Sum) else str(x) for x in n.a)+')'
    return ' + '.join([f'{q}*'*(q!=1)+'*'.join(nd(n)+(f'^{k}' if k>1 else '') for n,k in t) for t,q in s.terms]+([str(s.lit)] if s.lit or not s.terms else []))
OWNN={'trip':'t','coordinate':'c','size':'N','state':'z'}
