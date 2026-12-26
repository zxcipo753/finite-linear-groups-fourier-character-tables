"""Independent stress test of (8.2) on GL2. Standard Python, no imports from the submission.
The regular representation of F_l[C_q] is used, followed by removal of its trivial
component. q is prime. We never adjoin roots of unity or divide by q-1 or 2.
"""
from random import Random
from collections import defaultdict
from itertools import product

def rank(rows,l):
    pivots={}
    for row in rows:
        if l==2:
            x=sum((a%l)<<i for i,a in enumerate(row))
            while x:
                i=x.bit_length()-1
                if i not in pivots:
                    pivots[i]=x
                    break
                x ^= pivots[i]
        else:
            x=[v%l for v in row]
            for i in range(len(row)):
                if x[i]:
                    if i not in pivots:
                        c=pow(x[i],-1,l)
                        pivots[i]=[(c*v)%l for v in x]
                        break
                    c=x[i]
                    x=[(a-c*b)%l for a,b in zip(x,pivots[i])]
    return len(pivots)

def run(q,l,D,Z):
    # D input determinant, Z multiplier determinant, E output determinant
    order=(q*q-1)*(q*q-q)
    assert order%l==0 and q%l!=0
    U=range(1,q); E=D*Z%q; qi=pow(q,-1,l)
    inv=lambda x:pow(x,-1,q)
    d=next(x for x in U if pow(x,(q-1)//2,q)!=1)
    square=lambda t: [x for x in U if x*x%q==t]
    # z consists of one independently shifted coefficient at every compatible index.
    rng=Random(190001+q*1000+D*100+Z*10+l)
    z={v:rng.randrange(q) for v in U}
    zs={c:rng.randrange(q) for c in square(Z)}
    buckets=lambda:defaultdict(lambda:[0]*q)
    exact=buckets()
    # Direct Bruhat product. Open index [[0,a],[b,0]], a=-D/b.
    # [[0,u],[v,0]] [[1,k],[0,1]] [[0,a],[b,0]] has lower pivot v*k*b.
    # k=0 is diagonal so has no open output.
    for b in U:
        a=-D*inv(b)%q
        for v,k in product(U,U):
            u=-Z*inv(v)%q
            B=v*k*b%q
            left=u*b*inv(B)%q
            right=v*a*inv(B)%q
            assert (-left*B*right)%q==(-u*b*v*a*inv(B))%q==(-E*inv(B))%q
            exact[B,b][(z[v]-k+left+right)%q]+=qi
        for c in zs:exact[c*b%q,b][zs[c]]+=1
    approx=buckets()
    for eps in (1,-1):
        # Split torus as pairs of eigenvalues, nonsplit as a+b sqrt(d).
        if eps==1:
            norm=lambda a:a[0]*a[1]%q
            tr=lambda a:sum(a)%q
            mul=lambda a,b:(a[0]*b[0]%q,a[1]*b[1]%q)
            conj=lambda a:a[::-1]
            scalar=lambda c:(c,c)
        else:
            norm=lambda a:(a[0]**2-d*a[1]**2)%q
            tr=lambda a:2*a[0]%q
            mul=lambda a,b:((a[0]*b[0]+d*a[1]*b[1])%q,(a[0]*b[1]+a[1]*b[0])%q)
            conj=lambda a:(a[0],-a[1]%q)
            scalar=lambda c:(c,0)
        rec=lambda a:mul(conj(a),scalar(inv(norm(a))))
        T=[a for a in product(range(q),repeat=2) if norm(a)]
        X=[a for a in T if norm(a)==inv(E) and a<conj(a)]
        Y=[a for a in T if norm(a)==D and a!=conj(a)]
        assert 2*len(X)==q-eps-len(square(E)) and len(Y)==q-eps-len(square(D))
        # A(t,w) for open t is eps/q times a single phase as t is cyclic.
        # For a scalar c the Green weights are 1+eps*q on the scalar and
        # 1 on the nontrivial Jordan block. On augmentation zero this gives 1.
        symbol=buckets()
        for w in T:
            if norm(w)!=Z:continue
            for v in U:symbol[w][(z[v]-tr(w)*inv(v))%q]+=eps*qi
            for c in zs:
                if w==scalar(c):symbol[w][zs[c]]+=1
        for x,y in product(X,Y):
            w=rec(mul(x,y))
            assert norm(w)==Z
            terms=[(i,c*qi) for i,c in enumerate(symbol[w]) if c%l]
            for B,b in product(U,U):
                # lower pivot of inverse output open index is -B/E.
                off=E*tr(x)*inv(B)-tr(y)*inv(b)
                A=approx[B,b]
                for i,c in terms:A[(off+i)%q]+=c
    def expanded(mult):
        # Columns use the basis [s]-[0], s!=0. Nonzero rows determine [0].
        for B,t in product(U,U):
            row=[]
            for b in U:
                y=mult[B,b]
                row.extend((y[(t-s)%q]-y[t])%l for s in U)
            yield row
    r=rank(([x-y for x,y in zip(a,b)] for a,b in zip(expanded(exact),expanded(approx))),l)
    m=(q-1)**2
    # At most 1 Steinberg twist, 2 defective dual torus orbits, and at most
    # one nonscalar Jordan column for each repeated root on each side.
    bound=(q-1)*(3+len(square(E))+len(square(D)))
    control=rank(expanded(exact),l)    # replace entire approximation by zero
    print('q=%d ell=%d D=%d Z=%d E=%d dimension=%d rank=%d bound=%d zero-control=%d'%(q,l,D,Z,E,m,r,bound,control),flush=True)
    assert r<=bound<m and bound<control<=m
    return control>bound

if __name__=='__main__':
    tests=[]
    for p in [11,13]:
        ns=next(x for x in range(2,p) if not any(t*t%p==x for t in range(1,p)))
        for ell in [2,3]:
            for D,Z in product([1,ns],repeat=2):tests.append(run(p,ell,D,Z))
    assert len(tests)==16 and all(tests)
    print('All %d nonvacuous rank tests and deletion controls passed.'%len(tests))
