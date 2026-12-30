"""lost.py CHECKOUT: the lost matches of the key that stored kernels meet, each as two bodies that are one computation. A pair that says SAME is mended."""
import rerun,os,json,sys; os.environ['RERUN']=json.dumps(dict(checkout=os.path.abspath(sys.argv[1]),golden='',folder='.')); rerun.ready()
F32=dict(x='f32',o='f32')
def pair(name,kernels,a,b,buf=F32):
    q=[rerun.key(dict(body=z,buffers=buf)) for z in(a,b)]; r=[x.get('text') or 'NO KEY '+x['refused'] for x in q]
    print('SAME ' if r[0]==r[1] else 'OTHER',name,'|',kernels); [print('   ',x) for x in r if x.startswith('NO KEY')]
ONE='''let f32 v9 = %s
for a0 in 0..64:
  in0 = load x[a0 / 8, a0 %% 8]
  let bool v6 = a0 < 9
  v5 = where(v6, in0, v9)
  v1 = exp(v5)
  o[a0 / 8, a0 %% 8] = v1
'''
TWO='''let f32 v9 = %s
for a0 in 0..8:
  for a1 in 0..8:
    in0 = load x[a0, a1]
    let bool v6 = 8 * a0 + a1 < 9
    v5 = where(v6, in0, v9)
    v1 = exp(v5)
    o[a0, a1] = v1
'''
pair('one loop or its two digits, with a finite number','must be SAME',ONE%'-1e+30',TWO%'-1e+30')
pair('V. one loop or its two digits, where the body spells an infinity','1619, 1632, 1637',ONE%'-inf',TWO%'-inf')
A='''for a0 in 0..32:
  f16 in0 = load x[a0]
  f16 in1 = load y[a0]
  f16 in2 = load z[a0]
  f16 in3 = load w[a0]
  let bool v0 = a0 < 16
  f16 v1 = in0 * in1
  v2 = where(v0, v1, in3)
  f16 v3 = in2 * v2
  f32 v4 = v3
  acc0 <- add(acc0, v4) over a0
o[0] = acc0
'''
B='''for a0 in 0..16:
  f16 in0 = load x[a0]
  f16 in1 = load y[a0]
  f16 in2 = load z[a0]
  f16 v1 = in0 * in1
  f16 v3 = in2 * v1
  f32 v4 = v3
  acc0 <- add(acc0, v4) over a0
  f16 in4 = load z[a0 + 16]
  f16 in3 = load w[a0 + 16]
  f16 v5 = in4 * in3
  f32 v6 = v5
  acc1 <- add(acc1, v6) over a0
v7 = acc0 + acc1
o[0] = v7
'''
pair('W. a product at f16 of a product at f16, with a choice between them that goes when the loop is cut','65, 66',A,B,dict(x='f16',y='f16',z='f16',w='f16',o='f32'))
G='''for a1 in 0..64:
  in0 = load x[%s]
  let f32 v9 = 0.0
  let bool v8 = a1 < 4
  let bool v7 = a1 < 3
  v1 = where(v7, v9, in0)
  v0 = where(v8, v1, v9)
  o[a1] = v0
'''
pair('P. where 3 <= a1 < 4: an index a1 - 3, or 0','1634',G%'(a1 < 3 ? 0 : (a1 < 4 ? a1 - 3 : 0))',G%'0')
H='''for a0 in 0..32:
  for a1 in 0..64:
    in0 = load x[%s, a1]
    let f32 v9 = 0.0
    let bool v8 = a1 < 4
    v0 = where(v8, in0, v9)
    o[a0, a1] = v0
'''
pair('X. a quotient of a choice, or a choice of quotients','1634',H%'(a1 < 4 ? a0 : 0) / 2',H%'(a1 < 4 ? a0 / 2 : 0)')
pair('X. an index under a test that the store asks too, or the index alone','1634',H%'(a1 < 4 ? a0 : 0) / 2',H%'a0 / 2')
E='''for a0 in 0..64:
  for a1 in 0..%s:
    in0 = load x[a1]
    acc0 <- add(acc0, in0) over a1
  o[a0] = acc0
'''
pair('Q. the smaller of two by the test a < b, or by a <= b','none that is known; 1279 and 1281 before my writer said minimum',E%'(M * a0 + M - N < 0 ? M * a0 + M : N)',E%'(N - (M * a0 + M) < 0 ? N : M * a0 + M)')
