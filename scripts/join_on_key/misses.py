"Kernels that compute one thing under two keys, or two things under one: misses.py, with ALT naming the built key."
import newkey
newkey.init()
BF={'b1':'f32','b2':'f32','b3':'f32','b4':'f32'}
def k(b,bf=BF): x=newkey.one((dict(body=b,buffers=bf),1<<22)); return x.get('text') or x['refused']
def nest(rng,*l,out='b3[a1] = acc0',n='0..16'): return 'for a1 in %s:\n  for a0 in %s:\n'%(n,rng)+''.join('    %s\n'%x for x in l)+'    acc0 <- add(acc0, v9) over a0\n  '+out+'\n'
def two(i,j,rng='0..64'): return nest(rng,'in0 = load b1[%s]'%i,'in1 = load b2[%s]'%j,'v9 = in0 * in1')
def pick(t,x,y,i): return 'in8 = load b2[0]\nin7 = load b4[0]\n'+nest('0..64','in0 = load b1[%s]'%i,'let bool v1 = %s'%t,'v2 = where(v1, %s, %s)'%(x,y),'v9 = in0 * v2')
def cell(i): return 'for a0 in 0..64:\n  for a1 in 0..64:\n    in0 = load b1[%s]\n    b3[a0, a1] = in0\n'%i
def cut(rng,*l): return nest(rng,'in0 = load b1[a1, a0]',*l)
def tot(e,f): return 'for a1 in 0..4:\n  for a0 in 0..256:\n    in0 = load b1[a1, a0]\n    acc0 <- add(acc0, %s) over a0\n  v1 = acc0%s\n  b3[a1] = v1\n'%(e,f)
def ch(t): return 'for a0 in 0..64:\n  for a1 in 0..64:\n    in0 = load b1[a0]\n    in1 = load b2[a0]\n    in2 = load b4[a0]\n    let bool v0 = %s\n    let bool v1 = a1 < 32\n    v2 = where(v0, in0, in1)\n    v3 = where(v1, v2, in2)\n    b3[a0, a1] = v3\n'%t
def shared(one):
    a='    in0 = load b1[a0, a1]\n    acc0 <- add(acc0, in0) over a1\n'; b='    in1 = load b2[a0, a1]\n    in2 = load b4[a1 / 128]\n    v0 = in1 * in2\n    acc1 <- add(acc1, v0) over a1\n'
    h='  for a1 in 0..2048:\n'; return 'for a0 in 0..64:\n'+(h+a+b if one else h+a+h+b)+'  v1 = acc0 * acc1\n  b3[a0] = v1\n'
def dg(j): return 'for a0 in 0..2:\n  for a1 in 0..24:\n    in0 = load b1[%s]\n    b3[a0, a1] = in0\n'%j
def bo(l): return 'for a0 in 0..64:\n  for a1 in 0..64:\n    in0 = load b1[a0, a1]\n    in1 = load b2[a0, a1]\n    %s\n    f32 v3 = v2\n    b3[a0, a1] = v3\n'%l
C=[('A  two computations, must be 2 keys: a choice of whole numbers divided',2,[cell('2 * ((a1 < 4 ? a0 : 0) / 2)'),cell('a1 < 4 ? a0 : 0')]),
('B  a loop from its other end, with a test',1,[two('a0','a0 < 32 ? 31 - a0 : 0'),two('63 - a0','a0 < 32 ? 0 : a0 - 32')]),
('C  two choices, one in the other',1,[cell('a1 < 24 ? (a1 < 8 ? 0 : a1) : 0'),cell('a1 < 8 ? 0 : (a1 < 24 ? a1 : 0)')]),
('D  a loop that starts at 640 * a1, read by / 128',1,[two('a0','a0 / 128','640 * a1..640 * a1 + 640'),two('640 * a1 + a0','(640 * a1 + a0) / 128','0..640')]),
('E  a choice and the opposite choice',1,[pick('a0 - 32 < 0','in8','in7','63 - a0'),pick('a0 - 32 < 0','in7','in8','a0')]),
('F  a sum with a test of its own trip',1,[cut('0..80','let bool v1 = a0 - 73 < 0','v9 = where(v1, in0, 0.0)'),cut('0..73','v9 = 1.0 * in0')]),
('H  a test read under another test',1,[ch('(a1 < 32 ? a1 : 0) < 16'),ch('a1 < 16')]),
('J  a low digit whose number loses whole units',1,[dg('a0 + (8 * a0 + a1) / 16'),dg('(24 * a0 + a1) / 16')]),
('K  a test taken from one, as a bool',1,[bo('let i32 v0 = 1\n    bool v1 = in0 == in1\n    bool v2 = v0 - v1'),bo('bool v2 = in0 != in1')]),
('L  two sums in one loop, one reads it by digits',1,[shared(True),shared(False)]),
('G  the constant of a sum of whole numbers',1,[tot('v0',''),tot('v0',' + 2048')])]
I={'b1':'i64','b2':'i64','b3':'i64','b4':'i64'}
G=['for a1 in 0..4:\n  for a0 in 0..256:\n    in0 = load b1[a1, a0]\n    let i64 v7 = 8\n    v0 = in0 + v7\n    acc0 <- add(acc0, v0) over a0\n  i64 v1 = acc0\n  b3[a1] = v1\n','for a1 in 0..4:\n  for a0 in 0..256:\n    in0 = load b1[a1, a0]\n    acc0 <- add(acc0, in0) over a0\n  i64 v2 = acc0\n  let i64 v7 = 2048\n  v1 = v2 + v7\n  b3[a1] = v1\n']
for name,want,bs in C:
    bf=BF
    if name[0]=='G': bs,bf=G,I
    t=[k(b,bf) for b in bs]; print('%-76s keys %d, must be %d%s'%(name,len(set(t)),want,'   '+t[0][:90] if 'not told' in t[0] else ''))
