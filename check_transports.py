"""GL3 determinant-slice block test of Section 9. No submission imports.
All nontrivial additive characters are represented at once by the group algebra
modulo the all-ones line. The lookup is built by direct double-coset enumeration.
"""
from itertools import product,permutations
from random import Random
from collections import defaultdict,Counter
from functools import lru_cache

def test(q,ell):
    assert (q**3*(q*q-1)*(q**3-1))%ell==0 and q%ell
    rng=Random(6510+q)
    F=range(q);U=range(1,q)
    A=[[i^j if q==4 else (i+j)%q for j in F] for i in F]
    M=[[i*j%q for j in F] for i in F] if q!=4 else [[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
    neg=[r.index(0) for r in A]
    inv=[0]+[r.index(1) for r in M[1:]]
    def mm(g,h):
        a,b,c,d,e,f,k,l,m=h
        return tuple(t for i,j,r in zip(g[::3],g[1::3],g[2::3]) for t in
            (A[A[M[i][a]][M[j][d]]][M[r][k]],A[A[M[i][b]][M[j][e]]][M[r][l]],A[A[M[i][c]][M[j][f]]][M[r][m]]))
    one=(1,0,0,0,1,0,0,0,1)
    def det(g):
        a,b,c,d,e,f,k,l,m=g
        diff=lambda x,y:A[x][neg[y]]
        return A[A[M[a][diff(M[e][m],M[f][l])]][M[b][diff(M[f][k],M[d][m])]]][M[c][diff(M[d][l],M[e][k])]]
    upper=[((1,x,z,0,1,y,0,0,1),A[x][y]) for x,y,z in product(F,repeat=3)]
    @lru_cache(None)
    def lookup(D):
        tbl={}; byrep={};bad=Counter()
        for w in permutations(range(3)):
            for abc in product(U,repeat=3):
                t=tuple(abc[j] if i==w[j] else 0 for i,j in product(range(3),repeat=2))
                if det(t)!=D:continue
                phases=defaultdict(set)
                for u,i in upper:
                    ut=mm(u,t)
                    for v,j in upper:phases[mm(ut,v)].add(A[i][j])
                lengths=set(map(len,phases.values()))
                assert lengths in ({1},{q})
                if lengths=={1}:byrep[t]=len(phases)
                else:bad[len(phases)]+=1
                for g,vals in phases.items():
                    assert g not in tbl
                    tbl[g]=(t,next(iter(vals))) if len(vals)==1 else None
        assert len(tbl)==q**3*(q*q-1)*(q**3-1)
        assert sum(v==q**6 for v in byrep.values())==(q-1)**2
        return tbl,byrep,bad
    # D3-orbit of a cyclic unipotent with trivial mirabolic centralizer.
    base=(1,0,0,1,1,0,0,1,1)
    supp=set()
    for a,b,c,d,x,y in product(F,repeat=6):
        if A[M[a][d]][neg[M[b][c]]]!=1:continue
        g=(a,b,x,c,d,y,0,0,1)
        gi=(d,neg[b],A[M[b][y]][neg[M[d][x]]],neg[c],a,A[M[c][x]][neg[M[a][y]]],0,0,1)
        assert mm(g,gi)==one
        supp.add(mm(mm(g,base),gi))
    assert len(supp)==q**3*(q*q-1)
    h=(0,1,0,neg[2],1,0,0,0,1)
    hi=(inv[2],neg[inv[2]],0,1,0,0,0,0,1)
    k=(1,1,0,1,A[1][1],0,0,0,1)
    assert mm(h,hi)==one and det(k)==1
    fp={mm(mm(h,g),hi) for g in supp}
    assert not (fp&supp)
    D=det(h)
    nt,ct,bad1=lookup(1);dt,ot,bad2=lookup(D)
    a=rng.sample(list(nt),41)
    # Canonical representative modulo the constant vector.
    def trim(z):
        return {t:tuple((v-c[0])%ell for v in c) for t,c in z.items() if any((v-c[0])%ell for v in c)}
    def project(inputs,tbl):
        out=defaultdict(lambda:[0]*q)
        for g in inputs:
            if tbl[g]:
                t,c=tbl[g];out[t][c]+=1
        return trim(out)
    # Actual convolution in the original determinant-one space, then transport.
    lhs=project((mm(mm(h,mm(g,x)),k) for g in supp for x in a),dt)
    b=project((mm(mm(h,x),k) for x in a),dt)
    def apply(z):
        out=defaultdict(lambda:[0]*q)
        qi=pow(q**3,-1,ell)
        for s,row in z.items():
            for t,col in b.items():
                for u,i in upper:
                    val=dt[mm(mm(s,u),t)]
                    if not val:continue
                    r,j=val;shift=A[j][neg[i]]
                    for l,x in enumerate(row):
                        for m,y in enumerate(col):out[r][A[A[l][m]][shift]]+=x*y*qi
        return trim(out)
    rhs=apply(project(fp,nt))
    assert lhs==rhs and lhs
    ctrl=apply(project(supp,nt))
    mismatch=sum(lhs.get(t)!=ctrl.get(t) for t in ot)
    print('q=%d ell=%d orbit=%d slice=%d compatible(1,D)=%s incompatible(1,D)=%s outputs=%d wrong-transport discrepancies=%d'%(q,ell,len(supp),len(nt),(len(ct),len(ot)),(sum(bad1.values()),sum(bad2.values())),len(lhs),mismatch),flush=True)
    assert mismatch>0
    assert (len(ct),len(ot))=={3:(9,9),4:(18,15),5:(25,25)}[q]
    return mismatch
if __name__=='__main__':
    for q,l in [(3,2),(4,3),(5,2)]:
        test(q,l)
